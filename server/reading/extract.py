"""Turns a downloaded file into markdown text plus the links found in it."""
import csv
import hashlib
import io
import re
import threading
import warnings
from collections import Counter
from dataclasses import dataclass, field

from bs4 import BeautifulSoup, NavigableString, Tag, XMLParsedAsHTMLWarning

from server.reading.fetch import ReadProblem

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)  # XHTML pages read fine as HTML


@dataclass
class Link:
    url: str
    label: str
    in_text: bool = True  # False for links in page widgets rather than in a paragraph, list or table


@dataclass
class Extracted:
    title: str
    text: str
    links: list[Link] = field(default_factory=list)
    pages: list[tuple[int, int]] = field(default_factory=list)  # (offset in text, page number)
    kind: str = "web"

    @property
    def content_hash(self) -> str:
        plain = re.sub(r"\]\([^)]*\)", "]", self.text)  # link targets can carry per-visit tokens
        return hashlib.sha256(re.sub(r"\W+", " ", plain).lower().encode()).hexdigest()


def extract(body: bytes, content_type: str, name: str, base_url: str = "") -> Extracted:
    """`name` is a file name or address; it decides the format when the content type is vague."""
    suffix = re.search(r"\.([a-z0-9]{2,8})(?:$|[?#])", name.lower())
    extension = suffix.group(1) if suffix else ""
    if body[:1024].lstrip().startswith(b"%PDF") or content_type == "application/pdf":
        return _pdf(body)
    if body[:4] == b"PK\x03\x04":
        kind = _office_kind(body)
        if kind == "docx":
            return _docx(body)
        if kind == "xlsx":
            return _xlsx(body)
        if kind == "pptx":
            return _pptx(body)
        raise ReadProblem("failed", "This is an archive, not a document")
    if "html" in content_type or extension in ("html", "htm"):
        return html(_decode(body, content_type), base_url)
    if extension == "csv" or content_type == "text/csv":
        return _csv(_decode(body, content_type), ",")
    if extension == "tsv" or content_type == "text/tab-separated-values":
        return _csv(_decode(body, content_type), "\t")
    if content_type.startswith("text/") or extension in ("txt", "md", "markdown"):
        text = _decode(body, content_type)
        if re.match(r"\s*<(!doctype html|html)", text, re.I):
            return html(text, base_url)
        return _plain(text)
    raise ReadProblem("failed", "This type of file can't be read")


def _decode(body: bytes, content_type: str) -> str:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return body.decode(encoding)
        except UnicodeDecodeError:
            continue
    return body.decode("utf-8", errors="replace")


def _office_kind(body: bytes) -> str:
    import zipfile
    try:
        with zipfile.ZipFile(io.BytesIO(body)) as archive:
            # A few KB can unpack to gigabytes, so check before handing it to a parser.
            if sum(item.file_size for item in archive.infolist()) > 400 * 1024 * 1024:
                raise ReadProblem("failed", "This file unpacks to more than can be read")
            names = archive.namelist()
    except zipfile.BadZipFile:
        raise ReadProblem("failed", "This file is damaged") from None
    for folder, kind in (("word/", "docx"), ("xl/", "xlsx"), ("ppt/", "pptx")):
        if any(name.startswith(folder) for name in names):
            return kind
    return ""


# ── HTML ────────────────────────────────────────────────────────────────

_DROP = ["title", "script", "style", "noscript", "template", "svg", "iframe", "form", "button", "select", "input", "dialog"]
_CHROME = ["nav", "footer", "aside", "header"]
_CHROME_ROLES = {"navigation", "banner", "contentinfo", "search", "complementary", "dialog"}
_CHROME_NAME = re.compile(
    r"(^|[-_ ])(cookie|consent|breadcrumbs?|sidebar|side-nav|navbar|site-nav|toc|share|social|newsletter|advert|ads|"
    r"skip-link|pagination|related-posts|comments?|browse|prevnext|pager|mw-editsection|navbox|reflist|references|"
    r"interlanguage-link|vector-menu|portlet-lang|wb-langlinks-edit|hatnote|shortdescription|noprint|ambox|sitesub|catlinks|printfooter|authority-control|"
    r"language-(?:list|picker|switcher|selector))([-_ ]|$)", re.I)
_BLOCKS = {"p", "div", "section", "article", "main", "ul", "ol", "table", "pre", "blockquote", "h1", "h2", "h3", "h4",
           "h5", "h6", "dl", "figure", "details", "hr", "body", "center", "address", "figcaption", "summary", "header",
           "footer", "aside", "nav", "tbody", "li", "dt", "dd", "fieldset"}

_TEXT = ["p", "li", "td", "th", "dd", "dt", "blockquote", "h1", "h2", "h3", "h4", "h5", "h6"]


def html(source: str, base_url: str = "") -> Extracted:
    soup = BeautifulSoup(source, "lxml")
    title = _html_title(soup)
    base_tag = soup.find("base", href=True)
    if base_tag:
        from urllib.parse import urljoin
        base_url = urljoin(base_url, base_tag["href"])
    for tag in soup(_DROP):
        tag.decompose()
    # <body> is optional in HTML, and without it the parser files everything under <head>.
    body = soup.body if soup.body and soup.body.get_text(strip=True) else soup
    main = _main_content(body)
    writer = _HtmlWriter(base_url)
    writer.walk(main)
    text = writer.finish()
    if main is not body and len(text) < 200:  # perhaps a wrong guess about where the content is
        _drop_furniture(body)
        wider = _HtmlWriter(base_url)
        wider.walk(body)
        if len(wider.finish()) > len(text) * 3:
            writer, text = wider, wider.finish()
    if not title:
        heading = re.search(r"^#{1,3} (.+)$", text, re.M)
        title = heading.group(1) if heading else text[:70].split("\n")[0]
    return Extracted(_tidy(title), text, writer.links)


def _html_title(soup: BeautifulSoup) -> str:
    social = soup.find("meta", property="og:title")
    if social and social.get("content"):
        return social["content"]
    return soup.title.get_text() if soup.title else ""


def _main_content(body: Tag) -> Tag:
    total = len(body.get_text(" ", strip=True)) or 1
    candidates = body.select("main, [role=main], article, #content, #main, .markdown-body, .main-content")
    best = max(candidates, key=lambda tag: len(tag.get_text(" ", strip=True)), default=None)
    root = best if best is not None and len(best.get_text(" ", strip=True)) > min(600, total * 0.4) else body
    _drop_furniture(root)
    return root


def _drop_furniture(root: Tag) -> None:
    """Removes menus, footers, cookie notices and anything hidden, unless it is most of the page."""
    total = len(root.get_text(" ", strip=True)) or 1
    for tag in root.find_all(True):
        if tag.decomposed:
            continue
        attrs = tag.attrs or {}
        names = " ".join([*(attrs.get("class") or []), str(attrs.get("id") or "")])
        hidden = "hidden" in attrs or attrs.get("aria-hidden") == "true" or re.search(
            r"display:\s*none", str(attrs.get("style") or ""))
        chrome = (tag.name in _CHROME and not tag.find("h1")) or attrs.get("role") in _CHROME_ROLES or (
            tag.name in ("div", "ul", "ol", "li", "section", "span", "table") and _CHROME_NAME.search(names))
        # "[12]" pointing at a footnote, and "Skip to content".
        said = tag.get_text(strip=True) if tag.name in ("sup", "a") else ""
        marker = (tag.name == "sup" and re.fullmatch(r"\[[^\]]{1,30}\]|:\s*[\d\s,–-]{1,20}", said)) or (
            tag.name == "a" and str(attrs.get("href") or "").startswith("#") and re.match(r"skip\b", said, re.I))
        if hidden or marker or (chrome and len(tag.get_text(" ", strip=True)) < total * 0.5):
            tag.decompose()


class _HtmlWriter:
    def __init__(self, base_url: str):
        self.base_url = base_url
        self.links: list[Link] = []
        self._blocks: list[str] = []

    def finish(self) -> str:
        return re.sub(r"\n{3,}", "\n\n", "\n\n".join(block for block in self._blocks if block.strip())).strip()

    def walk(self, node: Tag) -> None:
        run: list = []  # consecutive inline children form one paragraph

        def flush() -> None:
            self._add(re.sub(r" *\n *", "\n", re.sub(r" {2,}", " ", self._inline_all(run))))
            run.clear()

        for child in node.children:
            if isinstance(child, Tag) and (child.name in _BLOCKS or child.find(list(_BLOCKS))):
                flush()
                self._block(child)
            elif isinstance(child, (Tag, NavigableString)):
                run.append(child)
        flush()

    def _add(self, text: str) -> None:
        text = re.sub(r"^[•▪●◦‣]\s*", "- ", text.strip())
        if text:
            self._blocks.append(text)

    def _block(self, tag: Tag) -> None:
        name = tag.name
        if re.fullmatch(r"h[1-6]", name):
            text = _one_line(self._inline(tag))
            self._add(f"{'#' * int(name[1])} {text}" if text else "")
        elif name in ("ul", "ol"):
            self._add("\n".join(self._list(tag, 0)))
        elif name == "table":
            self._table(tag)
        elif name == "pre":
            self._add("```\n" + tag.get_text().strip("\n") + "\n```")
        elif name == "figcaption" and not (tag.parent and tag.parent.find("table")):
            return  # what a picture shows says nothing without the picture
        elif name == "blockquote":
            inner = _HtmlWriter(self.base_url)
            inner.walk(tag)
            self.links += inner.links
            self._add("\n".join(f"> {line}" for line in inner.finish().split("\n")))
        elif name == "dt":
            self._add(f"**{_one_line(self._inline(tag))}**")
        elif name != "hr":
            self.walk(tag)

    def _list(self, tag: Tag, depth: int) -> list[str]:
        lines, number = [], 1
        for item in tag.find_all(["li", "ul", "ol"], recursive=False):
            if item.name != "li":
                lines += self._list(item, depth + 1)
                continue
            mark, run = f"{number}." if tag.name == "ol" else "-", []

            def flush() -> None:
                nonlocal mark, number
                text = _one_line(self._inline_all(run))  # noqa: B023
                run.clear()  # noqa: B023
                if text:
                    lines.append(f"{'  ' * depth}{mark} {text}" if mark else f"{'  ' * (depth + 1)}{text}")  # noqa: B023
                    number += bool(mark)
                    mark = ""

            for child in self._item_parts(item):
                if isinstance(child, Tag) and child.name in ("ul", "ol"):
                    flush()
                    lines += self._list(child, depth + 1)
                elif isinstance(child, Tag) and child.name == "pre":
                    flush()
                    lines += ["```", *child.get_text().strip("\n").split("\n"), "```"]
                elif isinstance(child, Tag) and child.name == "p" and run:
                    flush()
                    run.append(child)
                else:
                    run.append(child)
            flush()
        return lines

    def _item_parts(self, item: Tag):
        """The pieces of a list entry in order, looking inside wrappers that hold lists, code or paragraphs."""
        for child in item.children:
            if isinstance(child, Tag) and child.name in ("div", "section", "span") and child.find(["ul", "ol", "pre", "p"]):
                yield from self._item_parts(child)
            else:
                yield child

    def _table(self, tag: Tag) -> None:
        rows = [row for row in tag.find_all("tr") if row.find_parent("table") is tag]
        if not rows:
            return
        widest = max(len(row.find_all(["th", "td"], recursive=False)) for row in rows)
        if widest <= 1 or tag.find("table"):  # a table used for layout
            self.walk_cells(tag)
        else:
            self._add(table(*self._grid(rows)))

    def _grid(self, rows: list[Tag]) -> tuple[list[list[str]], bool]:
        """Every row with cells that span several columns or rows repeated in each, and whether the first is a header."""
        grid: list[list[str]] = []
        kinds: list[tuple[bool, bool]] = []  # for each row: all its cells are headings, one cell covers several columns
        hanging: dict[int, tuple[int, str]] = {}  # column -> rows still to fill, text
        for row in rows:
            cells = row.find_all(["th", "td"], recursive=False)
            line: list[str] = []

            def fill() -> None:
                while len(line) in hanging:  # noqa: B023
                    left, held = hanging.pop(len(line))  # noqa: B023
                    if left > 1:
                        hanging[len(line)] = (left - 1, held)  # noqa: B023
                    line.append(held)  # noqa: B023

            for cell in cells:
                fill()
                text = _one_line(self._inline(cell))
                across, down = (min(int(cell[name]), 60) if str(cell.get(name)).isdigit() else 1
                                for name in ("colspan", "rowspan"))
                for step in range(max(1, across)):
                    if down > 1:
                        hanging[len(line)] = (down - 1, text)
                    line.append(text if step == 0 or len(cells) > 1 else "")  # a title across the whole table is said once
            fill()
            if any(line):
                grid.append(line)
                heads = all(cell.name == "th" for cell in cells) or row.find_parent("thead") is not None
                spans = any(str(cell.get("colspan")).isdigit() and int(cell["colspan"]) > 1 for cell in cells)
                kinds.append((heads, spans))
        if not grid:
            return [], False
        top = 0
        while top < len(grid) - 1 and kinds[top][0] and top < 3:
            top += 1
        if not top and not any(row.find("th") for row in rows):
            top = 1 if _looks_like_header(grid) else 0
            if top and kinds[0][1] and len(grid) > 2 and len([cell for cell in grid[0] if cell]) > 1:
                top = 2  # groups of columns, named again underneath
        if top > 1:
            width = max(map(len, grid[:top]))
            merged = [" – ".join(dict.fromkeys(row[i] for row in grid[:top] if i < len(row) and row[i]))
                      for i in range(width)]
            return [merged, *grid[top:]], True
        return grid, top == 1

    def walk_cells(self, tag: Tag) -> None:
        for cell in tag.find_all(["td", "th"]):
            if cell.find_parent("table") is tag:
                self.walk(cell)

    def _inline_all(self, nodes) -> str:
        # Line breaks in the page's source are only spaces; a real one is a <br>.
        return "".join(self._inline(node) if isinstance(node, Tag) else re.sub(r"\s+", " ", node)
                       for node in nodes if isinstance(node, Tag) or type(node) is NavigableString)

    def _inline(self, tag: Tag) -> str:
        if tag.name == "br":
            return "\n"
        if tag.name == "img":
            icon = tag.find_parent(["a", "td", "th"])  # or a thumbnail
            alt = "" if icon else (tag.get("alt") or "").strip()
            return f"[Image: {alt}]" if len(alt) > 12 else ""
        inner = re.sub(r"[ \t\r\f\v\xa0]+", " ", self._inline_all(tag.children))
        if tag.name == "sup" and re.fullmatch(r"\s*[-−–]?\d{1,3}\s*", inner):
            before = tag.previous_sibling
            if isinstance(before, NavigableString) and re.search(r"\d\s*$", before):
                return f"^{inner.strip()}"  # 10¹² must not become 1012
        if tag.name == "a" and tag.get("href"):
            from server.reading.urls import parse
            address, label = parse(tag["href"], self.base_url or None), _one_line(inner)
            same_page = tag["href"].startswith("#")
            if address and label and not same_page:
                self.links.append(Link(address.url, label[:200], tag.find_parent(_TEXT) is not None))
                return f"[{label.replace('[', '(').replace(']', ')')}]({address.url.replace(')', '%29')})"
            if address and not same_page:
                self.links.append(Link(address.url, address.url))
            return inner
        if tag.name == "code" and inner.strip():
            return f"`{inner.strip()}`"
        if tag.name in _BLOCKS:
            return f" {inner} "
        return inner


def _looks_like_header(grid: list[list[str]]) -> bool:
    """False when the first row is an ordinary row, such as a price list that starts straight away."""
    if len(grid) < 2:
        return False
    for column, cell in enumerate(grid[0]):
        below = [row[column] for row in grid[1:] if column < len(row) and row[column]]
        figures = sum(bool(re.search(r"\d", text)) for text in below)
        if re.search(r"\d", cell) and below and figures >= len(below) * 0.6:
            return False
    return True


def table(rows: list[list[str]], header: bool = True) -> str:
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    if not header:
        rows = [[""] * width, *rows]
    lines = []
    for index, row in enumerate(rows):
        cells = [cell.replace("|", "\\|") for cell in row] + [""] * (width - len(row))
        lines.append("| " + " | ".join(cells) + " |")
        if index == 0:
            lines.append("|" + " --- |" * width)
    return "\n".join(lines)


def _one_line(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _tidy(title: str) -> str:
    return _one_line(title)[:200]


# ── Plain text and CSV ──────────────────────────────────────────────────

_BARE_URL = re.compile(r"https?://[^\s<>\"'\])}]+")


def _text_links(text: str) -> list[Link]:
    found = [Link(url, label) for label, url in re.findall(r"\[([^\]\n]{1,200})\]\((https?://[^)\s]+)\)", text)]
    known = {link.url for link in found}
    for url in _BARE_URL.findall(text):
        url = url.rstrip(".,;:")
        if url not in known:
            known.add(url)
            found.append(Link(url, url))
    return found


def _plain(text: str) -> Extracted:
    text = text.replace("\r\n", "\n").replace("\x00", "").strip()
    heading = re.search(r"^#{1,2} (.+)$", text, re.M)
    title = heading.group(1) if heading else text.split("\n")[0][:100]
    return Extracted(_tidy(title), text, _text_links(text), kind="text")


def _csv(text: str, delimiter: str) -> Extracted:
    rows = [[_one_line(cell) for cell in row] for row in csv.reader(io.StringIO(text), delimiter=delimiter)]
    rows = [row for row in rows if any(row)][:20_000]
    if not rows:
        raise ReadProblem("empty", "This table is empty")
    return Extracted("", table(rows), _text_links(text), kind="sheet")


# ── Office files ────────────────────────────────────────────────────────

def _docx(body: bytes) -> Extracted:
    import mammoth
    try:
        result = mammoth.convert_to_html(
            io.BytesIO(body), convert_image=mammoth.images.img_element(lambda _image: {"src": ""}),
            style_map="p[style-name='Title'] => h1:fresh")
    except Exception:
        raise ReadProblem("failed", "This Word file is damaged or locked") from None
    page = html(f"<body>{result.value}</body>")
    page.kind = "word"
    return page


def _xlsx(body: bytes) -> Extracted:
    from openpyxl import load_workbook
    try:
        book = load_workbook(io.BytesIO(body), data_only=True)
    except Exception:
        raise ReadProblem("failed", "This spreadsheet is damaged or locked") from None
    parts, links, budget = [], [], 20_000
    for sheet in book.worksheets:
        rows = []
        for row in sheet.iter_rows(max_row=budget):
            cells = []
            for cell in row:
                value = "" if cell.value is None else _cell(cell.value)
                target = cell.hyperlink.target if cell.hyperlink else None
                if target and target.startswith("http"):
                    links.append(Link(target, value or target))
                    value = f"[{value or 'link'}]({target})"
                else:
                    links += _text_links(value) if "http" in value else []
                cells.append(value)
            while cells and not cells[-1]:
                cells.pop()
            if any(cells):
                rows.append(cells)
        budget = max(1, budget - len(rows))
        if rows:
            parts.append(f"## {sheet.title}\n\n{table(rows)}")
    return Extracted("", "\n\n".join(parts), links, kind="sheet")


def _cell(value) -> str:
    if hasattr(value, "strftime"):
        midnight = not hasattr(value, "hour") or (value.hour, value.minute, value.second) == (0, 0, 0)
        return value.strftime("%Y-%m-%d") if hasattr(value, "year") and midnight else str(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return _one_line(str(value))


def _pptx(body: bytes) -> Extracted:
    from pptx import Presentation
    try:
        deck = Presentation(io.BytesIO(body))
    except Exception:
        raise ReadProblem("failed", "This presentation is damaged or locked") from None
    parts, links, title = [], [], ""

    def shapes(group):
        for shape in group:
            if shape.shape_type == 6:  # a group of shapes
                yield from shapes(shape.shapes)
            else:
                yield shape

    for number, slide in enumerate(deck.slides, 1):
        heading = slide.shapes.title
        name = _one_line(heading.text_frame.text) if heading is not None else ""
        title = title or name
        lines = [f"## Slide {number}{': ' + name if name else ''}"]
        for shape in shapes(slide.shapes):
            if heading is not None and shape.shape_id == heading.shape_id:
                continue
            if shape.has_text_frame:
                for paragraph in shape.text_frame.paragraphs:
                    text = ""
                    for run in paragraph.runs:
                        target = run.hyperlink.address
                        if target and target.startswith("http") and run.text.strip():
                            links.append(Link(target, run.text.strip()))
                            text += f"[{run.text.strip()}]({target})"
                        else:
                            text += run.text
                    if text.strip():
                        lines.append(f"{'  ' * paragraph.level}- {_one_line(text)}")
            elif getattr(shape, "has_table", False) and shape.has_table:
                lines += ["", table([[_one_line(cell.text) for cell in row.cells] for row in shape.table.rows]), ""]
        if slide.has_notes_slide:
            notes = _one_line(slide.notes_slide.notes_text_frame.text)
            if notes:
                lines += ["", f"Speaker notes: {notes}"]
        parts.append(lines[0] + "\n\n" + "\n".join(lines[1:]))
    return Extracted(_tidy(title), "\n\n".join(parts).strip(), links, kind="slides")


# ── PDF ─────────────────────────────────────────────────────────────────

_NUMBERED = re.compile(r"^(\d{1,2}(\.\d{1,2}){0,3})\.?\s+[A-Z][^.!?]{2,80}$")


# PDFium may only be used by one thread at a time; two at once can end the whole process.
_pdfium = threading.Lock()


def _pdf(body: bytes) -> Extracted:
    page_links = _pdf_links(body)
    with _pdfium:
        raw, labels, meta_title, printed_title = _pdf_text(body, page_links)

    raw = _whole_words(raw)
    repeated = _running_lines(raw)
    text, pages, links = "", [], []
    for index, lines in enumerate(raw):
        content = _pdf_page([line for line in lines if _shape(line) not in repeated])
        found = labels[index]
        links += found
        inline = {link.url for link in _text_links(content)}
        hidden = [link for link in found if link.url not in inline]
        if hidden:
            unique = dict.fromkeys(f"[{link.label.replace('[', '(').replace(']', ')')}]({link.url})" for link in hidden)
            content += "\n\nLinks on this page: " + ", ".join(unique)
        links += [link for link in _text_links(content) if link.url not in {known.url for known in links}]
        if not content.strip():
            continue
        text += "\n\n" if text else ""
        pages.append((len(text), index + 1))
        text += content.strip()
    unhelpful = re.compile(r"\.(docx?|pptx?|indd|tex|pdf|qxd)$|^untitled|^microsoft (word|powerpoint)|^slide 1$", re.I)
    title = next((name for name in (meta_title, printed_title) if len(name) > 4 and not unhelpful.search(name)),
                 text[:90].split("\n")[0].lstrip("# "))
    found = Extracted(_tidy(title), text, links, pages, kind="pdf")
    if len(re.sub(r"\W", "", text)) < 20 * max(1, min(len(raw), 5)):
        raise ScannedPdf(found, len(raw))
    return found


def _whole_words(raw: list[list[str]]) -> list[list[str]]:
    """Puts back together the words a PDF splits at the end of a line, which pdfium marks with a control character."""
    known = " ".join(line for page in raw for line in page).lower()

    def join(match: re.Match) -> str:
        left, right = match.groups()
        # "proof-of-work" is written with its hyphen elsewhere; "exam-ple" isn't.
        return f"{left}-{right}" if f"{left}-{right}".lower() in known else left + right

    split, mark = re.compile(r"([\w-]+)[\x02\ufffe]([\w-]+)"), re.compile(r"[\x02\ufffe]")
    return [[mark.sub("", split.sub(join, line)) for line in page] for page in raw]


def _pdf_text(body: bytes, page_links: dict) -> tuple[list[list[str]], list[list[Link]], str, str]:
    """Lines and link labels of each page, then the title from the file's details and the one printed on page one."""
    import pypdfium2 as pdfium
    try:
        document = pdfium.PdfDocument(body)
    except pdfium.PdfiumError:
        raise ReadProblem("failed", "This PDF is damaged or protected by a password") from None
    try:
        printed_title = _largest_text(document[0]) if len(document) else ""
        raw, labels = [], []
        for index in range(min(len(document), 1500)):
            page = document[index]
            textpage = page.get_textpage()
            raw.append([line.strip() for line in textpage.get_text_bounded().replace("\r\n", "\n").split("\n")])
            labels.append([Link(url, _one_line(textpage.get_text_bounded(*box))[:200] or url)
                           for url, box in page_links.get(index, [])])
            textpage.close()
            page.close()
        return raw, labels, _one_line(document.get_metadata_value("Title") or ""), printed_title
    finally:
        document.close()


class ScannedPdf(ReadProblem):
    """The PDF holds pictures of text. A model that can see may still be able to read it."""

    def __init__(self, partial: Extracted, page_count: int):
        super().__init__("empty", "This PDF is a scan with no selectable text")
        self.partial, self.page_count = partial, page_count


def _largest_text(page) -> str:
    """The words set in the biggest type on the first page, which is nearly always the title."""
    from pypdfium2.raw import FPDF_PAGEOBJ_TEXT
    sized, textpage = [], page.get_textpage()
    for item in page.get_objects(filter=[FPDF_PAGEOBJ_TEXT], max_depth=3, textpage=textpage):
        words = _one_line(item.extract())
        if len(words) > 1 or words.isalpha():
            matrix = item.get_matrix()
            upright = abs(matrix.b) < 0.01 * max(abs(matrix.a), 0.01)  # not a sideways stamp or watermark
            if upright:
                sized.append((round(item.get_font_size() * abs(matrix.d), 1), words))
    if not sized:
        return ""
    biggest = max(size for size, _ in sized)
    title = _one_line(" ".join(words for size, words in sized if size >= biggest * 0.97))
    return title if 4 < len(title) < 200 else ""


def _pdf_links(body: bytes) -> dict[int, list[tuple[str, tuple[float, float, float, float]]]]:
    from pypdf import PdfReader
    found: dict[int, list] = {}
    try:
        for index, page in enumerate(PdfReader(io.BytesIO(body)).pages):
            for reference in page.get("/Annots") or []:
                note = reference.get_object()
                action = note.get("/A")
                url = action.get_object().get("/URI") if action else None
                if note.get("/Subtype") == "/Link" and url and str(url).startswith("http"):
                    x0, y0, x1, y1 = (float(v) for v in note["/Rect"])
                    box = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
                    found.setdefault(index, []).append((str(url), box))
    except Exception:  # odd annotations should not stop the text from being read
        return found
    return found


def _shape(line: str) -> str:
    return re.sub(r"\d+", "#", line)


def _running_lines(pages: list[list[str]]) -> set[str]:
    """Headers and footers: lines at the edge of most pages, ignoring the page number."""
    if len(pages) < 4:  # too few to compare, but a bare page number is never part of the text
        edges = {line for lines in pages for line in [line for line in lines if line][-1:]}
        return {_shape(line) for line in edges if re.fullmatch(r"(page\s*)?\d{1,4}(\s*(/|of)\s*\d{1,4})?", line, re.I)}
    seen = Counter()
    for lines in pages:
        filled = [line for line in lines if line]
        seen.update({_shape(line) for line in filled[:2] + filled[-2:]})
    return {line for line, count in seen.items() if count > len(pages) * 0.6}


def _is_heading(line: str) -> bool:
    if _NUMBERED.match(line):
        return True
    names = re.findall(r"[^\W\d_]{3,}", line)
    return 4 < len(line) < 80 and line.isupper() and len(names) > 1 and sum(map(len, names)) > len(line) * 0.7


def _is_table_row(line: str) -> bool:
    cells = line.split()
    figures = sum(bool(re.fullmatch(r"[-+(]?[$€£₹]?\d[\d.,:/%·)-]*|[-–—]|n/a", cell, re.I)) for cell in cells)
    return figures > 1 and figures >= len(cells) * 0.35


def _pdf_page(lines: list[str]) -> str:
    """Rebuilds paragraphs from visual lines, leaving headings, bullets and table rows on their own."""
    longest = max((len(line) for line in lines), default=0)
    out: list[str] = []
    paragraph = ""
    for line, following in zip([*lines, ""], [*lines[1:], "", ""]):
        alone = _is_heading(line) or _is_table_row(line)
        if not line or alone or re.match(r"^([•▪●◦‣·–-]|\(?[a-z0-9]{1,2}[.)])\s+", line):
            if paragraph:
                out.append(paragraph)
            paragraph = ""
        if alone:
            out.append(f"### {line}" if _is_heading(line) else line)
        elif line:
            if paragraph.endswith("-") and line[:1].islower():
                paragraph = paragraph[:-1] + line
            else:
                paragraph = f"{paragraph} {line}" if paragraph else line
            ends = len(line) < longest * 0.7 and line[-1] in ".!?:"  # a short line that finishes a sentence
            titled = len(line) < longest * 0.5 and line[-1] not in ",;-–—(&" and following[:1].isupper()
            if ends or titled:
                out.append(paragraph)
                paragraph = ""
    return "\n".join(out)

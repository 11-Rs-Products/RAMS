"""Splits a document into passages along its own structure.

A passage is always an exact slice of the document (`text[start:end]`), so the reader can highlight it
and neighbouring passages can be joined again. Headings and table headers travel alongside.
"""
import bisect
import hashlib
import re
from dataclasses import dataclass

TARGET = 1600
SMALL = 500  # a new heading only starts a new passage once the current one has this much


@dataclass
class Passage:
    heading: str
    prefix: str
    text: str
    start: int
    end: int
    page: int | None

    @property
    def text_hash(self) -> str:
        return hashlib.sha256(f"{self.heading}\n{self.prefix}\n{self.text}".encode()).hexdigest()


@dataclass
class _Block:
    kind: str  # heading | table | code | text
    start: int
    end: int
    level: int = 0


def split(text: str, pages: list[tuple[int, int]] | None = None) -> list[Passage]:
    offsets = [offset for offset, _ in pages or []]

    def page_at(position: int) -> int | None:
        return pages[max(0, bisect.bisect_right(offsets, position) - 1)][1] if pages else None

    passages: list[Passage] = []
    trail: list[tuple[int, str]] = []  # open headings, as (level, title)
    start = end = -1
    heading = ""

    def flush() -> None:
        nonlocal start, end
        if start >= 0 and text[start:end].strip():
            passages.append(Passage(heading, "", text[start:end], start, end, page_at(start)))
        start = end = -1

    for block in blocks(text, marks_headings(text)):
        size = block.end - block.start
        if block.kind == "heading":
            if start >= 0 and end - start >= SMALL:
                flush()
            title = text[block.start:block.end].lstrip("#").strip()
            trail = [item for item in trail if item[0] < block.level] + [(block.level, _plain(title))]
        elif start >= 0 and block.end - start > TARGET and not _only_headings(text[start:end]):
            flush()
        if start < 0:
            start = block.start
            heading = " › ".join(title for _, title in trail)
        elif block.kind == "heading" and _only_headings(text[start:end]):
            heading = " › ".join(title for _, title in trail)
        if size > TARGET:
            lead = start
            start = end = -1
            for passage in _split_large(text, block, lead):
                passages.append(Passage(heading, passage[0], text[passage[1]:passage[2]], passage[1], passage[2],
                                        page_at(passage[1])))
        else:
            end = block.end
    flush()
    return passages


def _plain(text: str) -> str:
    return re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text).strip("*` ")


def _only_headings(text: str) -> bool:
    return all(not line.strip() or line.startswith("#") for line in text.split("\n"))


def marks_headings(text: str) -> bool:
    return len(re.findall(r"^#{1,6} \S", text, re.M)) >= 4


def blocks(text: str, marked: bool = False):
    """Yields headings, tables, code and paragraphs (a list is one paragraph) with their offsets.

    `marked` means the document marks its own headings, so short lines needn't be guessed to be some."""
    if marked:
        yield from _marked_blocks(text)
        return
    waiting = None  # a short line that may turn out to be the heading of what follows
    for block in _marked_blocks(text):
        if waiting:
            body = text[block.start:block.end]
            if block.kind == "table" or (block.kind == "text" and (len(body) > 70 or "\n" in body)):
                waiting.kind, waiting.level = "heading", 7
            yield waiting
            waiting = None
        if block.kind == "text" and _TITLE_LINE.fullmatch(text[block.start:block.end]):
            waiting = block
        else:
            yield block
    if waiting:
        yield waiting


# Up to nine words, starting with a capital, without the punctuation of a sentence, list or link.
_TITLE_LINE = re.compile(r"(?=.{4,70}$)[A-Z\u00c0-\u00de][^\s|:;.!?\[\]]*(?: [^\s|:;.!?\[\]]+){0,8}")


def _marked_blocks(text: str):
    position, current = 0, None
    in_code = False
    for line in text.splitlines(keepends=True):
        start, position = position, position + len(line)
        stripped = line.strip()
        end = start + len(line.rstrip())
        if in_code or stripped.startswith("```"):
            if not in_code:
                if current:
                    yield current
                current, in_code = _Block("code", start, end), True
            else:
                current.end = max(current.end, end)
                if stripped.startswith("```"):
                    yield current
                    current, in_code = None, False
            continue
        mark = re.match(r"(#{1,6})\s+\S", line)
        kind = "heading" if mark else "table" if stripped.startswith("|") else "text"
        if not stripped:
            if current:
                yield current
            current = None
        elif kind == "heading":
            if current:
                yield current
            yield _Block("heading", start, end, len(mark.group(1)))
            current = None
        elif current and current.kind == kind:
            current.end = end
        else:
            if current:
                yield current
            current = _Block(kind, start, end)
    if current:
        yield current


def _split_large(text: str, block: _Block, lead: int):
    """Cuts an oversized block at rows, lines or sentences. `lead` keeps a heading above it attached."""
    body = text[block.start:block.end]
    prefix, breaks = "", None
    if block.kind == "table":
        rows = body.split("\n")
        prefix = "\n".join(rows[:2]) if len(rows) > 2 and re.fullmatch(r"\|[\s|:-]+\|?", rows[1].strip()) else ""
        breaks = [match.end() for match in re.finditer(r"\n", body)]
    elif block.kind == "code" or body.count("\n") > len(body) / 400:
        breaks = [match.end() for match in re.finditer(r"\n", body)]
    else:
        breaks = [match.end() for match in re.finditer(r"[.!?。！？][\"')\]]*\s+", body)]
    if not breaks or max(b - a for a, b in zip([0, *breaks], [*breaks, len(body)])) > TARGET * 1.5:
        breaks = sorted({*breaks, *(match.end() for match in re.finditer(r"\s+", body))})
    begin, last = 0, 0
    first = True
    for point in [*breaks, len(body)]:
        while point - begin > TARGET and last > begin:
            yield ("" if first else prefix), (lead if first else block.start + begin), block.start + last
            begin, first = last, False
        if point - begin > TARGET * 2:  # no break points at all, such as one enormous word
            while point - begin > TARGET:
                yield ("" if first else prefix), (lead if first else block.start + begin), block.start + begin + TARGET
                begin, first = begin + TARGET, False
        last = point
    if body[begin:].strip():
        yield ("" if first else prefix), (lead if first else block.start + begin), block.end


def searchable(title: str, passage_heading: str, prefix: str, text: str) -> str:
    """What gets indexed: the passage with its place in the document, without link addresses."""
    body = re.sub(r"\]\((?:https?|mailto)[^)]*\)", "]", text)
    header = re.sub(r"\|[\s|:-]+\|?\s*$", "", prefix).strip()
    return "\n".join(part for part in (f"{title} › {passage_heading}".strip(" ›"), header, body) if part)

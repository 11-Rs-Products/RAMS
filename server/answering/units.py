"""Takes a passage apart into sentences, list entries and table rows, each knowing what stands above it."""
import re
from collections.abc import Iterator
from dataclasses import dataclass, field

from server.answering.index import Shelf
from server.answering.language import plain, sentences, words
from server.reading.chunk import blocks


@dataclass(slots=True)
class Unit:
    """A sentence, list item, line or table row: the smallest thing that can be an answer."""
    kind: str  # sentence | item | line | row | code
    start: int  # within the passage
    end: int
    text: str  # as shown: markdown links kept, bullets and marks removed
    words: frozenset[str]
    order: tuple[str, ...]
    block: int  # units of one paragraph, list or table share this
    heading: frozenset[str] = frozenset()  # the nearest heading
    above: frozenset[str] = frozenset()  # the headings over that one
    lead: str = ""  # the line that introduces it: "You will need:"
    lead_words: frozenset[str] = frozenset()
    lead_start: int = -1
    cells: list[str] = field(default_factory=list)
    header: list[str] = field(default_factory=list)
    is_question: bool = False
    numbered: bool = False
    section: str = ""  # the nearest heading, as written


_ITEM = re.compile(r"^(\s*)([-*+•▪●◦‣–]|\(?(?:\d{1,2}|[a-zA-Z]|[ivx]{1,4})[.)])\s+")
_RULE_ROW = re.compile(r"^\|[\s|:-]+\|?$")


def units_of(shelf: Shelf, row: dict) -> list[Unit]:
    if row["id"] not in shelf.units:
        shelf.units[row["id"]] = list(_take_apart(row, len(shelf.headings(row["document_id"])) > 3 and shelf.marked(row["document_id"])))
    return shelf.units[row["id"]]


def _cells(line: str) -> list[str]:
    return [cell.replace("\\|", "|").strip() for cell in re.split(r"(?<!\\)\|", line.strip().removeprefix("|").removesuffix("|"))]


def _take_apart(row: dict, marked: bool = False) -> Iterator[Unit]:
    text = row["text"]
    titles = [part for part in row["heading"].split(" › ") if part]
    begins_with_heading = True
    stack: list[tuple[int, str]] = [(0, title) for title in titles[:-1]] + ([(1, titles[-1])] if titles else [])
    lead, lead_start, number = "", -1, 0
    said_before = ""  # the sentence just before the lead-in, which often says what the list is about

    def make(kind: str, start: int, end: int, shown: str, **extra) -> Unit:
        order = tuple(words(plain(shown)))
        return Unit(kind, start, end, shown, frozenset(order), order, number,
                    frozenset(words(plain(stack[-1][1]))) if stack else frozenset(),
                    frozenset(word for _, title in stack[:-1] for word in words(plain(title))),
                    lead, frozenset(words(plain(f"{said_before} {lead}"))), lead_start,
                    section=plain(stack[-1][1]) if stack else "", **extra)

    for block in blocks(text, marked):
        body = text[block.start:block.end]
        number += 1
        if block.kind == "heading":
            title = body.lstrip("#").strip()
            if begins_with_heading and titles and plain(title) in (titles[-1], *titles):
                if plain(title) == titles[-1]:
                    stack = [(0, name) for name in titles[:-1]] + [(block.level, title)]
            else:
                if not begins_with_heading or not stack or stack[-1][0] == 1:
                    stack = [item for item in stack if item[0] == 0] + [item for item in stack if 1 < item[0] < block.level]
                stack.append((block.level, title))
            lead, said_before = title if title.endswith("?") else "", ""
            lead_start = block.start if lead else -1
            continue
        begins_with_heading = False
        if block.kind == "table":
            yield from _table_rows(row, block, body, make)
            lead = ""
            continue
        if block.kind == "code":
            yield make("code", block.start, block.end, body)
            continue
        position, listed, block_lead = block.start, False, lead
        nested, previous = [(0, number, lead, lead_start)], ""
        for line, start in _lines(body):
            start += block.start
            item = _ITEM.match(line)
            if item:
                shown = line[item.end():].strip()
                depth = len(item.group(1))
                if listed and depth > nested[-1][0] and previous.endswith(":"):  # a list inside a list has its own lead-in
                    nested.append((depth, number, lead, lead_start))
                    number, lead, lead_start = number + 100, sentences_end(previous), max(0, start - len(previous) - 1)
                while len(nested) > 1 and depth < nested[-1][0]:
                    _, number, lead, lead_start = nested.pop()
                if not listed:
                    nested = [(depth, number, lead, lead_start)]
                listed, previous = True, shown
                yield make("item", start, start + len(line.rstrip()), shown, numbered=item.group(2)[0].isdigit())
                continue
            spans = sentences(line)
            for place, (a, b) in enumerate(spans):
                said = line[a:b].strip()
                kind = "line" if len(spans) == 1 and "\n" in body and len(said) < 120 and said[-1] not in ".!?" else "sentence"
                question = said.endswith("?")
                yield make(kind, start + a, start + b, said, is_question=question)
                previous = said
                if said.endswith(":") or question:
                    lead, lead_start = said, start + a
                    said_before = line[spans[place - 1][0]:spans[place - 1][1]] if place and not question else ""
            position = start + len(line)
        if listed:
            _, number, lead, lead_start = nested[0]
        last = body.rstrip().split("\n")[-1]
        if listed or (block_lead and lead == block_lead and not block_lead.endswith("?")):
            lead, lead_start = "", -1  # it has introduced what it was there to introduce
        if not listed and not lead and len(last) < 400:
            ends = sentences(last)
            if ends:  # an ordinary sentence can introduce the list or table after it too
                lead, said_before = last[ends[-1][0]:ends[-1][1]].strip(), ""
                lead_start = position - len(last) + ends[-1][0]


def sentences_end(text: str) -> str:
    """The last sentence of a list entry, which is the one that introduces the list under it."""
    spans = sentences(text)
    return text[spans[-1][0]:spans[-1][1]] if spans else text


def _lines(body: str) -> Iterator[tuple[str, int]]:
    """Lines of a paragraph, with sentences that were wrapped across lines joined up again."""
    held, begin, position = "", 0, 0
    for line in body.split("\n"):
        wrapped = held and not _ITEM.match(line) and (
            line[:1].islower() or (len(held.split("\n")[-1]) > 60 and held.rstrip()[-1:] not in ".!?:;|"))
        if wrapped:
            held += " " + line  # one character for the line break, so offsets stay right
        else:
            if held.strip():
                yield held, begin
            held, begin = line, position
        position += len(line) + 1
    if held.strip():
        yield held, begin


def _table_rows(row: dict, block, body: str, make) -> Iterator[Unit]:
    lines, position = [], block.start
    for line in body.split("\n"):
        lines.append((line, position))
        position += len(line) + 1
    header: list[str] = []
    if len(lines) > 1 and _RULE_ROW.match(lines[1][0].strip()):
        header = _cells(lines[0][0])
        lines = lines[2:]
    elif row["prefix"]:
        header = _cells(row["prefix"].split("\n")[0])
    header = header if any(header[1:]) else []  # one title across the whole table names no columns
    group = ""  # "Population" on a row of its own says what "2023 estimate" under it is about
    for place, (line, start) in enumerate(lines):
        cells = _cells(line)
        if not header and len(cells) == 2 and place + 1 < len(lines) and re.match(r"\|\s*[•·]", lines[place + 1][0].strip()) and not re.match(r"[•·]", cells[0]):
            cells = [cells[0], ""]  # "GDP (nominal) | 2026 estimate" is only the title of the lines below it
        shown = line.strip()
        if not header and group and re.match(r"[•·–-]\s*", cells[0]):
            cells[0] = f"{group}, {re.sub(r'^[•·–-]\s*', '', cells[0])}"
            shown = f"| {' | '.join(cells)} |"
        elif not header and len(cells) > 1 and cells[0]:
            group = plain(cells[0])
        if any(cells) and not _RULE_ROW.match(line.strip()):
            yield make("row", start, start + len(line.rstrip()), shown, cells=cells, header=header)

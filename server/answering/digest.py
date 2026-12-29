"""Summaries and first questions, made from the documents' own sentences and headings."""
import math
import re
from collections import Counter

from server.answering.compose import Reply, _shown, compose
from server.answering.index import Hit, Shelf, find
from server.answering.language import plain, words
from server.answering.matching import DEFINES, NOISE, Found
from server.answering.question import Question
from server.answering.simplify import shorten
from server.answering.units import Unit, units_of


def _reads_well(text: str) -> bool:
    """Not a form's dotted line, a code sample, a spaced-out title or a request for feedback."""
    letters = sum(char.isalpha() or char == " " for char in text)
    single = sum(len(word) == 1 for word in text.split())
    return not (NOISE.match(text) or letters < len(text) * 0.75 or single > len(text.split()) * 0.25 or re.search(r"…|\.{3,}|_{3,}|`", text)
                or re.search(r"cookies|help us improve|subscribe|your visit today|all rights reserved", text, re.I))


def _central(shelf: Shelf, rows: list[dict]) -> list[Found]:
    """Sentences by how much they share with the rest of what is being summarised."""
    pool: list[tuple[Unit, dict]] = [(unit, row) for row in rows for unit in units_of(shelf, row)
                                     if unit.kind == "sentence" and not unit.is_question and 7 <= len(unit.order) <= 48
                                     and not unit.text.endswith(":") and _reads_well(plain(unit.text))]
    if not pool:
        return []
    counts = Counter(word for unit, _ in pool for word in unit.words)
    many = len(pool)
    title = frozenset(words(plain(shelf.documents[rows[0]["document_id"]]["title"])))
    found = []
    for place, (unit, row) in enumerate(pool):
        shared = sum(math.log(1 + counts[word]) for word in unit.words if counts[word] > 1 and counts[word] < many * 0.6 + 2)
        value = (shared + 1.5) / (len(unit.words) ** 0.6 + 2)
        value *= 1.8 if place and unit.section != pool[place - 1][0].section else 1  # how a section opens says what it's about
        value *= 1.35 if place == 0 else 1.15 if place < 3 else 1
        value *= 1 + 0.25 * len(unit.words & title) / max(1, len(title))
        value *= 1.12 if DEFINES.search(unit.text) else 1
        value *= 1.7 if _INTRODUCES.match(unit.text) else 0.75 if re.match(r"(?:this|these|it|they|however|but|also|for example|if|note)\b", unit.text, re.I) else 1
        found.append(Found(unit, Hit(row, shelf.documents[row["document_id"]]), 0, 0, value))
    return sorted(found, key=lambda item: -item.score)


_INTRODUCES = re.compile(r"(?:this|the|our|in this|here)\s(?:\w+\s)?(?:guide|document|paper|policy|report|handbook|page|article|manual|agreement|"
                         r"study|book|course|website|site|section|programme|program)\b,?\s(?:covers|explains|describes|sets out|is|are|was|we|presents|provides|"
                         r"outlines|gives|contains|introduces|tells|shows|aims)|^(?:we (?:propose|present|introduce|show|describe))\b", re.I)


def _varied(ranked: list[Found], count: int, room: int) -> list[Found]:
    """The strongest sentences that don't repeat each other, back in reading order."""
    picked: list[Found] = []
    for item in ranked:
        if len(picked) == count:
            break
        if len(item.unit.text) > room or any(len(item.unit.words & other.unit.words) > 0.5 * min(len(item.unit.words), len(other.unit.words))
                                             for other in picked):
            continue
        room -= len(item.unit.text)
        picked.append(item)
    return sorted(picked, key=lambda item: (item.hit.document["ordinal"], item.hit.row["ordinal"], item.unit.start))


def _lead(ranked: list[Found], shelf: Shelf) -> list[Found]:
    """How a document that opens with an introduction begins: its first sentence, and the most telling one after it."""
    start = [item for item in ranked if item.hit.row["id"] in shelf.introduction(item.hit.document["id"]) and not item.unit.above]
    if not start:
        return []
    start.sort(key=lambda item: (item.hit.row["ordinal"], item.unit.start))
    section = start[0].unit.section
    lead = [item for item in start if item.unit.section == section]
    title = frozenset(words(plain(lead[0].hit.document["title"])))
    if not lead or (section and not frozenset(words(section)) & title and not re.search(r"abstract|overview|introduction|summary|about", section, re.I)):
        return []
    if len(lead) < 2:
        return [lead[0], *[item for item in ranked if item is not lead[0]][:1]]
    return [lead[0], max(lead[1:6], key=lambda item: item.score)]


def _said(item: Found, limit: int) -> str:
    return shorten(item.unit.text, limit=limit)


def summarise(question: Question, shelves: list[Shelf], reply: Reply) -> bool:
    """Two short sentences on the whole, then a line for each main part."""
    subject = [term for term in question.terms if term.weight >= 0.5 and not term.implied]
    if subject:  # "summarise the leave policy": only the parts about that
        hits = find(shelves, subject, limit=8)
        strongest = hits[0].score if hits else 0
        hits = [hit for hit in hits if hit.score > strongest * 0.45]
        if not hits:
            return False
        shelf = next(shelf for shelf in shelves if hits[0].document["id"] in shelf.documents)
        chosen = _varied(_central(shelf, [hit.row for hit in hits if hit.document["id"] in shelf.documents]), 4, 1100)
        reply.add("\n".join(f"- {_said(item, 20)} {reply.cite(item.hit, item.unit.start, item.unit.end)}" for item in chosen))
        return bool(chosen)

    papers = sorted(((shelf, key) for shelf in shelves for key in shelf.documents), key=lambda pair: pair[0].documents[pair[1]]["ordinal"])
    shelf, first = papers[0]
    rows = [row for row in shelf.rows if row["document_id"] == first]
    if not rows:
        return False
    ranked = _central(shelf, rows)
    opening = _lead(ranked, shelf) or _varied(ranked[:12], 2, 620)
    if opening:
        reply.add(" ".join(f"{_said(item, 24)} {reply.cite(item.hit, item.unit.start, item.unit.end)}" for item in opening))
    lines: list[tuple[tuple, str]] = []
    if len(papers) == 1:
        told, seen = {id(item.unit) for item in opening}, set()
        for item in ranked:
            section = plain(item.unit.section or item.hit.row["heading"].split(" › ")[-1])
            if section in seen or id(item.unit) in told or not section or section in shelf.documents[first]["title"]:
                continue
            seen.add(section)
            lines.append(((item.hit.row["ordinal"], item.unit.start), f"- **{section}**: {_said(item, 16)} {reply.cite(item.hit, item.unit.start, item.unit.end)}"))
            if len(lines) == 5:
                break
    else:
        for place, (shelf, key) in enumerate(papers[1:6]):
            central = _central(shelf, [row for row in shelf.rows if row["document_id"] == key])
            if central:
                item = _varied(central[:8], 1, 420) or central[:1]
                name = re.split(r"\s[-|–]\s", plain(shelf.documents[key]["title"]))[0]
                lines.append(((place, 0), f"- **{_shown(name)}**: {_said(item[0], 16)} {reply.cite(item[0].hit, item[0].unit.start, item[0].unit.end)}"))
    reply.add("\n".join(line for _, line in sorted(lines)))
    return bool(reply.parts)


def introduce(shelf: Shelf) -> dict:
    """A short summary, and three questions that are known to have an answer here."""
    if not shelf.rows:
        return {"summary": "", "questions": []}
    first = min(shelf.documents, key=lambda key: shelf.documents[key]["ordinal"])
    rows = [row for row in shelf.rows if row["document_id"] == first][:14]
    central = _central(shelf, rows)
    opening = _lead(central, shelf) or _varied(central[:10], 2, 420)
    summary = " ".join(_said(item, 24) for item in opening)
    questions: list[str] = []
    for asked in _possible_questions(shelf):
        if len(questions) == 3:
            break
        if asked.lower() in (other.lower() for other in questions):
            continue
        reply = compose(asked, [], [shelf])
        if reply.found and reply.citations and len(" ".join(reply.parts)) > 25:
            questions.append(asked)
    return {"summary": summary[:600], "questions": questions}


def _mid_sentence(name: str) -> str:
    """A heading as it would be written inside a sentence. Names such as GitHub or NHS keep their capitals."""
    return " ".join(word if re.search(r"[A-Z]", word[1:]) or (index and word[:1].isupper() and not name.istitle()) else word.lower()
                    for index, word in enumerate(name.split()))


def _possible_questions(shelf: Shelf):
    """Best first: questions the documents ask themselves, one about a table, then what headings are about."""
    asked, tables, facts, headed = [], [], [], []
    papers = sorted(shelf.documents, key=lambda key: shelf.documents[key]["ordinal"])[:6]
    for key in papers:
        for row in [row for row in shelf.rows if row["document_id"] == key][:30]:
            for unit in units_of(shelf, row):
                if unit.is_question and 4 <= len(unit.text.split()) <= 13:
                    asked.append(_shown(plain(unit.text)))
                elif unit.kind == "row" and len(unit.header) > 2 and unit.cells[0] and len(tables) < 3:
                    column = next((i for i in range(1, len(unit.cells)) if re.search(r"\d", unit.cells[i]) and i < len(unit.header) and unit.header[i]), 0)
                    name, title = plain(unit.cells[0]), plain(unit.header[column]) if column else ""
                    if title and len(title) < 34 and len(name) < 34 and not re.search(r"[\d/(:]", title + name):
                        tables.append(f"What is the {_mid_sentence(title)} for {name}?")
                elif unit.kind == "row" and not unit.header and len(facts) < 3 and sum(bool(cell) for cell in unit.cells) == 2:
                    name = plain(unit.cells[0])
                    if re.fullmatch(r"[A-Z][a-z]+(?: [\w-]+){0,3}", name) and len(plain(unit.cells[1])) < 90:
                        facts.append(f"What is the {_mid_sentence(name)}?")
            heading = plain(row["heading"].split(" › ")[-1])
            if heading.endswith("?") and 3 <= len(heading.split()) <= 13:
                asked.append(heading)
            elif re.match(r"(?:how|when|where|why|who|what) ", heading, re.I) and 3 <= len(heading.split()) <= 10:
                asked.append(f"{heading}?" if re.match(r"(?:how|what|when|where|why) (?:to|do|does|is|are|can|will|should|must)\b|who can\b", heading, re.I) else "")
            elif 1 < len(heading.split()) <= 5 and heading.lower() not in plain(shelf.documents[key]["title"]).lower() and not re.search(r"\d|overview|introduction|contents|references|conclusion|see also|links|notes", heading, re.I):
                if not re.match(r"(?:if|you|your|our|we|i|step|part|figure|table|note|other|more|find|further|help|contact|about|getting|using|related)\b", heading, re.I):
                    headed.append(f"What does it say about {_mid_sentence(heading)}?")
    yield from [text for text in dict.fromkeys(asked) if text][:2]
    yield from tables[:1]
    yield from facts[:1]
    yield from dict.fromkeys(headed)
    yield from [f"What does {short.upper()} stand for?" for short in list(shelf.acronyms)[:3] if short.isalpha() and 2 < len(short) < 7][:1]

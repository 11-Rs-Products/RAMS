"""Answers from the documents' own words, with nothing but this code: no language model, no outside service.

1. `question` works out what is being asked and what the answer should look like.
2. `index.find` brings back the passages that cover its words, synonyms included.
3. Each passage is taken apart into sentences, list items and table rows, and every one is scored: how much of the
   question it covers (itself, or through its heading, table column or lead-in) and whether it holds the kind of thing
   asked for, such as an amount or a date.
4. The best is shown as it was written, with the key words in bold and what belongs with it: the rest of the list,
   the condition in the next sentence, the matching cell of the table.

When too little of the question is covered it says so, instead of offering the nearest unrelated sentence.
"""
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import pairwise

from server.answering.index import Hit, Shelf, find, prepare, rarities, rarity
from server.answering.language import STOP, plain, sentences, synonyms, words
from server.answering.question import _HIGH, _LOW, Question, Term, main_clause, read_question, tidied
from server.reading.chunk import blocks

_STRICT = (("money",), ("percent",), ("contact",), ("number",), ("measure",))  # kinds of answer that are easy to recognise
SURE = 0.62  # share of the question that must be covered to answer it
CLOSE = 0.42  # enough to be worth showing as "the closest thing"
LONGEST_LIST = 14
_COUNTS = dict(enumerate(["two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"], 2))


# ── Taking passages apart ───────────────────────────────────────────────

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


@dataclass(slots=True)
class Found:
    unit: Unit
    hit: Hit
    own: float  # share of the question covered by the unit's own words
    covered: float  # the same, counting its heading, lead-in and column names
    score: float
    span: tuple[int, int] | None = None  # the words that answer the question, within `unit.text`
    fits: bool = False  # holds the kind of thing asked for
    asked: bool = False  # sits under this same question in the document


_ITEM = re.compile(r"^(\s*)([-*+•▪●◦‣–]|\(?(?:\d{1,2}|[a-zA-Z]|[ivx]{1,4})[.)])\s+")
_RULE_ROW = re.compile(r"^\|[\s|:-]+\|?$")


def units_of(shelf: Shelf, row: dict) -> list[Unit]:
    if row["id"] not in shelf.units:
        shelf.units[row["id"]] = list(_take_apart(row))
    return shelf.units[row["id"]]


def _cells(line: str) -> list[str]:
    return [cell.replace("\\|", "|").strip() for cell in re.split(r"(?<!\\)\|", line.strip().removeprefix("|").removesuffix("|"))]


def _take_apart(row: dict) -> Iterator[Unit]:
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
                    lead, frozenset(words(plain(f"{said_before} {lead}"))), lead_start, **extra)

    for block in blocks(text):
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
        for line, start in _lines(body):
            start += block.start
            item = _ITEM.match(line)
            if item:
                listed = True
                shown = line[item.end():].strip()
                yield make("item", start, start + len(line.rstrip()), shown, numbered=item.group(2)[0].isdigit())
                continue
            spans = sentences(line)
            for place, (a, b) in enumerate(spans):
                said = line[a:b].strip()
                kind = "line" if len(spans) == 1 and "\n" in body and len(said) < 120 and said[-1] not in ".!?" else "sentence"
                question = said.endswith("?")
                yield make(kind, start + a, start + b, said, is_question=question)
                if said.endswith(":") or question:
                    lead, lead_start = said, start + a
                    said_before = line[spans[place - 1][0]:spans[place - 1][1]] if place and not question else ""
            position = start + len(line)
        last = body.rstrip().split("\n")[-1]
        if listed or (block_lead and lead == block_lead and not block_lead.endswith("?")):
            lead, lead_start = "", -1  # it has introduced what it was there to introduce
        if not listed and not lead and len(last) < 400:
            ends = sentences(last)
            if ends:  # an ordinary sentence can introduce the list or table after it too
                lead, said_before = last[ends[-1][0]:ends[-1][1]].strip(), ""
                lead_start = position - len(last) + ends[-1][0]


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
    for line, start in lines:
        cells = _cells(line)
        if any(cells) and not _RULE_ROW.match(line.strip()):
            yield make("row", start, start + len(line.rstrip()), line.strip(), cells=cells, header=header)


# ── What an answer looks like ───────────────────────────────────────────

_NUMBER_WORDS = "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|fifty|sixty|hundred|thousand|half|several"
_AMOUNT = rf"(?:\d[\d,.]*\d|\d|{_NUMBER_WORDS})"
_COUNT = r"(?:\d[\d,.]*\d|\d|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
_RANGE = rf"{_AMOUNT}(?:\s?(?:-|–|to|or)\s?{_AMOUNT})?"
_SPAN = r"(?:second|minute|hour|day|week|fortnight|month|year|term|semester|quarter|decade|century|sec|min|hr|yr)s?"
_MONTHS = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_SHAPES = {
    "money": rf"(?:[$€£₹¥]|\b(?:rs\.?|inr|usd|eur|gbp|aud|cad)\s?)\s?\d[\d,.]*\d?(?:\s?(?:million|billion|crore|lakh|k|m|bn)\b)?"
             rf"(?:\s?[-–]\s?[$€£₹¥]?\s?\d[\d,.]*\d)?"
             rf"|\b{_AMOUNT}\s?(?:million |billion |crore |lakh )?(?:euros?|dollars?|pounds?|rupees?|yen|cents?|pence|usd|eur|gbp|inr|crores?|lakhs?)\b"
             r"|(?<!-)\bfree(?: of charge)?\b(?!-)|\bhalf (?:the|of the)? ?\w+",
    "age": r"\b(?:aged?|ages|over|under|at least|age of|turn(?:ing)?|between)\s(?:the age of\s)?\d{1,3}\b(?:\s?(?:-|–|to|and|or)\s?(?:\d{1,3}|over|older|under))?|"
           r"\b\d{1,3}\s(?:years? old|years? of age|or over|or older|and over|or under)\b",
    "percent": r"\b\d[\d.,]*(?:\s?[-–]\s?\d[\d.]*)?\s?(?:%|per ?cent\b|percentage points)",
    "duration": rf"\b{_RANGE}\s?[-]?\s?(?:(?:working|business|calendar|full|consecutive)\s)?{_SPAN}\b(?:/\w+){{0,2}}",
    "frequency": rf"\b(?:every|each)\s(?:{_AMOUNT}\s|other\s|single\s)?\w+|\b(?:once|twice|{_AMOUNT} times)\s(?:a|an|per|every|each)\s\w+"
                 r"|\b(?:hourly|daily|weekly|monthly|quarterly|yearly|annually)\b",
    "date": rf"\b{_RANGE}\s(?:(?:working|calendar)\s)?{_SPAN}\s(?:before|after|prior to|from|of)\b|\b\d{{1,2}}(?:st|nd|rd|th)?\s(?:of\s)?{_MONTHS}\b(?:,?\s\d{{4}})?(?:,?\s(?:at\s)?\d{{1,2}}:\d\d(?::\d\d)?(?:\s\w{{2,4}}\b)?)?"
            rf"|\b{_MONTHS}\s\d{{1,2}}(?:st|nd|rd|th)?\b(?:,?\s\d{{4}})?|\b{_MONTHS}\s\d{{4}}\b|\b(?:each|every|in|by|until|before|since|from)\s{_MONTHS}\b"
            r"|\b\d{4}-\d\d-\d\d\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b|\b(?:mon|tues|wednes|thurs|fri|satur|sun)days?\b"
            r"|\b\d{1,2}(?:[:.]\d\d)?\s?(?:am|pm|a\.m\.|p\.m\.)|\b\d{1,2}:\d\d\b|\b(?:in|since|by|until|from|during|around)\s(?:1[5-9]|20)\d\d\b|\b(?:1[5-9]|20)\d\d\b",
    "condition": r"\b(?:when|if|unless|whenever|as soon as|for any|(?:more|less|fewer) than \d|(?:over|within|after|before|until|under|at least) \d)[^,.;]{2,60}",
    "reason": r"\b(?:because|since|due to|owing to|so that|as a result|caused by|in order to|therefore|to avoid|to ensure|to prevent|led to|resulted in|which means)\b",
    "contact": r"[\w.+-]+@[\w-]+\.[\w.-]+\w|https?://[^\s)\]]+|(?<!\d)(?:\+?\d[\d ()-]{7,}\d)(?!\d)",
    "number": rf"(?:[≤≥<>~≈]\s?)?\b{_COUNT}(?:\s?(?:-|–|to|or)\s?{_COUNT})?(?:\s?(?:°\s?[CF]?|%|[kKMGcmµn]?(?:g|m|W|Hz|B|J|V|L|bit|b)\b|kg|km|mm|cm|nm|feet|ft|miles?|metres?|meters?|lakh|crore|million|billion))?",
    "measure": r"(?:[≤≥<>~≈]\s?)?\b\d[\d,.]*(?:\s?(?:-|–|to|by|×|x)\s?\d[\d,.]*)*\s?(?:°\s?[CF]?|K\b|(?:sq\.? )?(?:kilo|centi|milli|nano)?(?:met(?:re|er)s?|gram(?:me)?s?)|"
               r"[kcmnµ]?m[²³23]?\b|k?g\b|tonnes?|tons?|lbs?\b|pounds|ounces|oz\b|feet|foot|ft\b|inch(?:es)?|in\b|miles?|mi\b|yards?|acres?|hectares?|"
               r"km/h|mph|m/s|knots?|[kKMGT]?(?:bytes?|bits?|B)\b|[kMG]?W\b|light.years?)",
    "place": r"\b(?:in|at|from|near|inside|within|on|to)\s(?:the\s)?(?:[A-Z][\w.-]+(?:\s(?:of\s|and\s|the\s)?[A-Z][\w.-]+)*|\w+(?:\s\w+)?)",
}
_SHAPES = {name: re.compile(pattern, 0 if name in ("place", "number", "measure") else re.I) for name, pattern in _SHAPES.items()}
_NAME = re.compile(r"\b(?:Dr|Mr|Mrs|Ms|Prof)\.?\s[A-Z][\w'’-]+(?:\s[A-Z][\w'’-]+)*"
                   r"|(?<![.!?]\s)(?<!^)\b[A-Z][\w'’.-]*(?:\s(?:of|the|de|van|von|bin|al|da)(?=\s[A-Z])|\s[A-Z][\w'’.-]*)+"
                   r"|^[A-Z][\w'’-]+(?:\s[A-Z][\w'’-]+)+|\b[A-Z]{3,}\b")
_ROLE = re.compile(r"\b(?:by|from|to|with|contact|ask|the|your|a|an)\s((?:[a-z-]+\s){0,2}(?:head|manager|director|officer|supervisor|department|office|team|committee|"
                   r"board|coordinator|administrator|secretary|president|minister|doctor|nurse|employer|teacher|dean|principal|chair|registrar|council|authority|agency)"
                   r"(?:\s(?:of|for)\s(?:the\s)?\w+(?:\s\w+)?)?)\b")


def _answer_span(unit: Unit, question: Question, text: str) -> tuple[int, int, str] | None:
    """Where in `text` the thing asked for is: the amount, the date, the name."""
    asked = {word for term in question.terms for word in term.forms if term.forms[word] == 1}
    anchors = [match.start() for match in re.finditer(r"[^\W_]+(?:[.'’-][^\W_]+)*", text) if set(words(match.group())) & asked]
    links = [match.span() for match in re.finditer(r"\]\([^)]*\)", text)]

    def nearest(found: list[tuple[int, int]]) -> tuple[int, int] | None:
        found = [(a, b) for a, b in found if b > a and not any(x < b and a < y for x, y in links)]
        # Something already in the question isn't its answer: "what if I miss two check-ins?"
        fresh = [(a, b) for a, b in found if not set(words(text[a:b])) or not set(words(text[a:b])) <= asked]
        if not fresh:
            return None
        return min(fresh, key=lambda span: (min((abs(anchor - span[0]) for anchor in anchors), default=0), span[0]))

    for want in question.wants:
        if want in ("person", "name"):
            names = [match.span() for match in _NAME.finditer(text)]
            roles = [match.span(1) for match in _ROLE.finditer(text)]
            span = nearest(names) or (nearest(roles) if want == "person" else None)
        elif want == "number" and question.unit:
            near = [match.span() for match in _SHAPES["number"].finditer(text)
                    if _counted(question.unit) & set(words(" ".join(text[match.end():].split()[:3]) + " " + " ".join(text[:match.start()].split()[-2:])))]
            span = nearest(near)
            if span:  # "142 credits" rather than a bare 142
                noun = re.match(r"\s(?:[\w-]+\s){0,2}?([\w-]+)", text[span[1]:])
                if noun and set(words(noun.group(1))) & _counted(question.unit):
                    span = (span[0], span[1] + noun.end())
            span = span or nearest([match.span() for match in _SHAPES["number"].finditer(text)])
        elif want == "duration" and question.unit and question.unit not in ("leave", "time"):
            span = nearest([match.span() for match in _SHAPES["duration"].finditer(text)
                            if _counted(question.unit) & set(words(re.sub(r"(?<=\d)(?=[a-z])", " ", match.group())))])
        else:
            span = nearest([match.span() for match in _SHAPES[want].finditer(text)])
            noun = re.match(r"\s([a-z]{3,})\b", text[span[1]:]) if span and want == "number" else None
            if noun and noun.group(1) not in STOP:
                span = (span[0], span[1] + noun.end())  # "79 characters"
        if span:
            return *span, want
    return None


def _counted(noun: str) -> set[str]:
    """What is being counted, with its other names: hours, hrs."""
    forms = words(noun)[:1]
    return {*forms, *(word for form in forms for other in synonyms(form) if len(other) == 1 for word in other)}


# ── Scoring ─────────────────────────────────────────────────────────────

_REFERS = re.compile(r"(?:it|they|this|these|that|those|he|she)\b", re.I)


def _opening(text: str) -> str:
    """Which question word something is asked with."""
    found = re.search(r"\b(who|what|when|where|why|how|which|can|do|does|is|are|will|should)\b", text.lower())
    return found.group(1) if found else ""


_DEFINES = re.compile(r"\b(?:is|are|was|were|means?|refers? to|describes?|stands? for|is called|known as|is defined as|consists? of|happens when)\b")
_NOISE = re.compile(r"^(?:click here|read more|learn more|view|download|see details|back to|refer\b|skip|share|print|contents?$|links on this page)", re.I)


def _candidates(question: Question, shelves: list[Shelf], hits: list[Hit]) -> list[Found]:
    weights = [term.weight * value for term, value in zip(question.terms, rarities(shelves, question.terms), strict=True)]
    whole = sum(weights) or 1
    home = {key: shelf for shelf in shelves for key in shelf.documents}
    strongest = max((hit.score for hit in hits), default=1) or 1
    subject = [term for term in question.terms if term.weight >= 0.5 and not term.implied]
    key_words = [term for term in question.terms if term.key]
    found: list[Found] = []
    for hit in hits:
        shelf = home[hit.document["id"]]
        title = frozenset(words(plain(hit.document["title"])))
        about = sum(term.credit(title) for term in subject) / len(subject) if subject else 0  # a whole document on the subject
        entries = shelf.headings(hit.document["id"])
        before: Unit | None = None
        since_question = since_heading = 9
        section = None
        for unit in units_of(shelf, hit.row):
            since_question = 0 if unit.is_question else since_question + 1
            since_heading = 1 if unit.heading != section else since_heading + 1
            section = unit.heading
            if unit.is_question or not unit.words:
                before = unit
                continue
            if not re.search(r"[^\W\d_]", unit.text) or (len(unit.order) < 9 and unit.kind != "row" and unit.words in entries):
                continue  # "1." on a line of its own, or a line in a table of contents
            own = covered = asked_here = 0.0
            header = frozenset(words(" ".join(plain(name) for name in unit.header)))
            refers = _REFERS.match(unit.text)  # "It costs £66.50": the sentence before says what "it" is
            for term, weight in zip(question.terms, weights, strict=True):
                here = max(term.credit(unit.words), 0.9 * term.credit(header))
                asked_here += weight * term.credit(unit.lead_words) if unit.lead.endswith("?") else 0
                around = max(0.85 * term.credit(unit.lead_words), 0.8 * term.credit(unit.heading), 0.6 * term.credit(unit.above),
                             0.6 * term.credit(title),
                             (0.9 if refers else 0.55) * term.credit(before.words) if before is not None and before.block == unit.block else 0)
                own += weight * here
                covered += weight * max(here, around)
            opens = since_heading < 3 and sum(term.credit(unit.heading) for term in subject) >= 0.8 * len(subject)
            under = unit.lead_words if unit.lead.endswith("?") else unit.heading
            if under and asked_here / whole >= 0.45 and all(any(term.credit(frozenset((word,))) > 0.7 for term in question.terms) for word in under):
                asked_here = max(asked_here, 0.8 * whole)  # "What should I pack?" for "What should I pack for a trip?"
                covered = max(covered, asked_here)
            same = _opening(unit.lead) == _opening(question.text)  # "Who is it for?" doesn't answer "What is it?"
            own, covered = max(own, 0.9 * asked_here if same else 0) / whole, covered / whole
            if opens:  # the heading is the question, and this is how its section begins
                own = max(own, 0.85 * covered)
            if covered < 0.2 or (own == 0 and covered < 0.5):
                before = unit
                continue
            score = 0.72 * covered + 0.28 * own + 0.06 * hit.score / strongest
            fit = None
            introduces = unit.text.rstrip().endswith(":") and question.wants[:1] in (("person",), ("place",), ("reason",), ("name",))
            if introduces:
                score += 0.28  # "from the following professionals:"
            elif question.wants and unit.kind != "row":
                fit = _answer_span(unit, question, unit.text)
                if question.wants[0] in ("person", "name", "place", "reason"):  # these are harder to recognise, so count for less
                    score += 0.1 if fit else -0.02
                else:
                    place = question.wants.index(fit[2]) if fit else 0
                    score += (0.0 if place and fit[2] == "number" else (0.2, 0.12, 0.0)[place]) if fit else -0.2
            elif question.wants:
                fit = _answer_span(unit, question, " | ".join(unit.cells[1:]) or unit.text)
                score += 0.17 if fit else -0.12
            if opens:
                score += 0.18 - 0.06 * since_heading
            score += 0.07 * about + (0.05 if hit.document["ordinal"] == 0 else 0)  # the document they gave, over ones it links to
            if unit.kind == "row" and not header and len(unit.cells) > 1:
                key = frozenset(words(plain(unit.cells[0])))
                if key and all(any(term.credit(frozenset((word,))) >= 0.7 for term in question.terms) for word in key):
                    score += 0.4 if question.kind not in ("how", "why") else 0  # a fact box, and the question names this very fact
                    covered = max(covered, SURE)
            if unit.kind == "row" and header and any(term.weight == 1 and term.credit(frozenset(words(plain(unit.cells[0])))) > 0.7 for term in question.terms):
                score += 0.07  # this row is about the thing asked for
            if asked_here / whole > 0.7:  # the document asks the same question, and this is what it says next
                score += max(0.08, 0.4 - 0.05 * since_question) * (1 if same else 0.35)
            score += _style(unit, question, subject) + (0.1 if key_words and all(term.credit(unit.words) for term in key_words) else 0)
            found.append(Found(unit, hit, own, covered, score, (fit[0], fit[1]) if fit and unit.kind != "row" else None,
                               bool(fit), asked_here / whole > 0.7 and same))
            before = unit
    found.sort(key=lambda item: (-item.score, item.hit.document["ordinal"], item.hit.row["ordinal"], item.unit.start))
    return found


def _style(unit: Unit, question: Question, subject: list[Term]) -> float:
    """Small nudges for how a unit is written."""
    count, value = len(unit.order), 0.0
    if unit.kind == "row":
        return 0.05
    if unit.kind == "code":
        return -0.25
    if count > 22:
        value -= min(0.14, (count - 22) * 0.005)
    if len(unit.text) > 12 and sum(map(str.isupper, unit.text)) > 0.5 * sum(map(str.isalpha, unit.text)):
        value -= 0.2
    if count < 3 and not question.wants:
        value -= 0.12
    if _NOISE.match(plain(unit.text)) or (" | " in unit.text and "](" in unit.text):
        value -= 0.3  # a button or a menu
    if unit.text.rstrip().endswith(":"):
        value += 0.04 if question.kind in ("list", "how") else -0.06
    if count < 16 and count:  # a short line about exactly this beats one about something longer-named
        matched = sum(1 for word in unit.order if any(word in term.forms for term in question.terms))
        value += 0.09 * matched / count
    limited = re.match(r"(?:for|if|when|unless|where|some|in (?:some|certain))\b\s*([^,]{0,120})", unit.text, re.I)
    if limited and count > 8 and "condition" not in question.wants and not any(
            term.credit(frozenset(words(limited.group(1)))) > 0.9 for term in subject):
        value -= 0.06  # a special case nobody asked about: the general rule comes first
    if question.kind == "define" and subject:
        text = re.sub(r"\s*\([^()]*\)", "", plain(unit.text))  # "Photosynthesis (/ˌfoʊtə…/) is": skip how it is said
        verb = _DEFINES.search(text)
        if verb:
            opening = frozenset(words(text[:verb.start()]))
            if opening and len(opening) <= 9:
                exact = sum(any(term.credit(frozenset((word,))) > 0.7 for term in subject) for word in opening) / len(opening)
                says_what = re.match(r"(?:(?:is|are|was|were) (?:an?|the|any|when|where|how|one)|means?|refers?|stands?|describes?)\b", text[verb.start():])
                value += (0.18 + 0.2 * exact if says_what else 0.04 + 0.06 * exact) * sum(term.credit(opening) for term in subject) / len(subject)
        naming = re.search(r"\b(?:known as|called|termed|referred to as|abbreviated as)\s+(?:an?\s|the\s)?((?:\S+\s?){1,5})", text)
        if naming:
            value += 0.2 * sum(term.credit(frozenset(words(naming.group(1)))) for term in subject) / len(subject)
        if any(term.phrases and re.search(rf"{re.escape(term.word)}\s*\(|\({re.escape(term.word)}s?\)", text, re.I) for term in subject):
            value += 0.4  # spelled out here: "CCC (Credit Clearing Capability)"
    if question.kind == "how" and (unit.numbered or re.match(r"(?:to|you can|you should|you must|use|first|by)\b", unit.text, re.I)):
        value += 0.05
    neighbours = [(a.forms, b.forms) for a, b in pairwise(subject)]
    if neighbours:  # question words that belong together stay together
        together = sum(any(unit.order[i] in a and set(unit.order[i + 1:i + 3]) & b.keys() for i in range(count - 1)) for a, b in neighbours)
        value += 0.08 * together / len(neighbours)
    return value


# ── Writing the reply ───────────────────────────────────────────────────

@dataclass
class Reply:
    text: str = ""
    citations: list[dict] = field(default_factory=list)
    found: bool = True

    def cite(self, hit: Hit, start: int, end: int) -> str:
        """Records where something came from and returns its mark."""
        begin, stop = hit.row["start"] + start, hit.row["start"] + end
        for old in self.citations:
            if old["document_id"] == hit.document["id"] and old["start"] <= begin and stop <= old["end"]:
                return f"[{old['number']}]"
        number = len(self.citations) + 1
        # A passage can run over several short sections: name the one this comes from.
        heading, inner = hit.row["heading"], re.findall(r"^#+ (.+)$", hit.row["text"][:start], re.M)
        if inner and plain(inner[-1]) not in heading:
            heading = " › ".join([*heading.split(" › ")[:-1], plain(inner[-1])])
        self.citations.append({
            "number": number, "document_id": hit.document["id"], "source_id": hit.document["source_id"],
            "title": hit.document["title"], "url": hit.document["url"], "kind": hit.document["kind"],
            "heading": heading, "page": hit.row["page"], "start": begin, "end": stop,
            "quote": hit.row["text"][start:end].strip()[:600]})
        return f"[{number}]"

    def add(self, text: str) -> None:
        if text and text not in self.text:
            self.text += ("\n\n" if self.text else "") + text


def compose(text: str, history: list[dict], shelves: list[Shelf]) -> Reply:
    greeting = _small_talk(text)
    if greeting:
        return Reply(greeting)
    before: Question | None = None
    for turn in [turn for turn in history if turn["role"] == "user"][-4:]:
        before = read_question(turn["content"], before)[-1]
    reply, missed = Reply(), []
    for question in read_question(tidied(text), before):
        prepare(shelves, question.terms)
        if _reply_to(question, shelves, reply):
            continue
        core = main_clause(question.text)
        if core != question.text:  # the details around a question can hide it
            shorter = read_question(core, before)[0]
            prepare(shelves, shorter.terms)
            if _reply_to(shorter, shelves, reply):
                continue
        missed.append(question)
    if missed and not reply.text:
        _not_found(missed[0], shelves, reply)
    elif missed:
        reply.add("These documents don't answer the rest: " + " ".join(question.text.rstrip("?.") + "?" for question in missed))
    return reply


def _small_talk(text: str) -> str:
    low = re.sub(r"[^a-z ]", "", text.lower()).strip()
    if re.fullmatch(r"(?:hi|hey|hello|hiya|good (?:morning|afternoon|evening)|namaste)(?: there| rams)?", low):
        return "Hello. Ask anything about what you've added, and I'll show you where the answer is written."
    if re.fullmatch(r"(?:ok |okay )?(?:thanks|thank you|thx|cheers|great|perfect)(?: so much| a lot| very much)?", low):
        return "You're welcome."
    if re.fullmatch(r"(?:who|what) are you|what (?:can|do) you do|how do you work|help(?: me)?|what is rams", low):
        return ("I'm RAMS. I read the documents you add, follow the links inside them, and answer from what they say, with the passage "
                "each answer came from. Ask for a fact, a rule, a list, a comparison or a summary.")
    return ""


def _reply_to(question: Question, shelves: list[Shelf], reply: Reply) -> bool:
    from server.answering.digest import summarise
    subject = [term for term in question.terms if term.weight >= 0.5 and not term.implied]
    if _byline(question, subject, shelves, reply):
        return True
    if question.kind == "summary" or not subject:
        return summarise(question, shelves, reply)
    if question.kind == "compare" and _compare(question, shelves, reply):
        return True
    hits = _with_facts(find(shelves, question.terms), question, shelves)
    if question.topic and _section(subject, hits, shelves, reply):
        return True
    ranked = _candidates(question, shelves, hits)
    if question.extreme:
        if _extreme(question, shelves, ranked, reply):
            return True
        # Nothing to compare, so the documents have to say it themselves.
        word = re.search(rf"\b({_HIGH}|{_LOW})\b", question.text, re.I)
        if word and word.group().lower() not in ("most", "least", "top"):
            question.terms.append(read_question(word.group().split()[-1])[0].terms[0])
            question.terms[-1].weight = 1.0
            question.extreme = 0
            return _reply_to(question, shelves, reply)
    if question.kind == "list" and _write_list(ranked[0] if ranked else None, question, hits, shelves, reply):
        return True
    ranked = [item for item in ranked if item.covered >= CLOSE]
    if question.wants[:1] in _STRICT:
        ranked = [item for item in ranked if item.fits] or ranked
    if not ranked or not _enough(ranked[0], question, shelves):
        return False
    best = ranked[0]
    if best.unit.kind == "row":
        _write_row(best, question, ranked, shelves, reply)
    elif not _write_list(best, question, hits, shelves, reply):
        _write_sentences(best, question, ranked, shelves, reply)
    return True


def _section(subject: list[Term], hits: list[Hit], shelves: list[Shelf], reply: Reply) -> bool:
    """The part of a document headed with this very subject: how it opens, and its first list or table."""
    best, value, seen = None, 0.0, set()
    for hit in hits:
        units = units_of(next(shelf for shelf in shelves if hit.document["id"] in shelf.documents), hit.row)
        for place, unit in enumerate(units):
            if not unit.heading or unit.is_question or (hit.row["id"], unit.heading) in seen:
                continue
            seen.add((hit.row["id"], unit.heading))
            exact = sum(term.credit(unit.heading) >= 0.9 for term in subject) / len(subject)
            part = [other for other in units[place:] if other.heading == unit.heading and other.kind != "code"]
            if exact < 1 or sum(len(other.text) for other in part) < 60:
                continue
            begins = 0.3 if hit.row["text"][:unit.start].strip() else 0  # its heading is right here, not in an earlier passage
            fit = 1 + begins + 0.5 / len(unit.heading) + (0.4 if hit.document["ordinal"] == 0 else 0) + (0.15 if part[0].kind == "sentence" else 0) + (
                0.25 if any(other.kind in ("row", "item") for other in part) else 0) + 0.02 * hit.score / (hits[0].score or 1)
            if fit > value:
                best, value = (part, hit), fit
    if not best:
        return False
    part, hit = best
    opening: list[Unit] = []
    for unit in part:
        if unit.kind != "sentence" or len(opening) == 3 or sum(len(other.text) for other in opening) > 320:
            break
        opening.append(unit)
    group = next((unit for unit in part if unit.kind in ("row", "item", "line")), None)
    block = [unit for unit in part if group and unit.block == group.block]
    if len(block) < 2:
        block = []
    if not opening and not block:
        return False
    if opening and opening[-1].text.rstrip().endswith(":"):
        if not block:  # what it introduces fell into the next passage
            shelf = next(shelf for shelf in shelves if hit.document["id"] in shelf.documents)
            after = next((row for row in shelf.rows if row["document_id"] == hit.document["id"] and row["ordinal"] == hit.row["ordinal"] + 1), None)
            rest = units_of(shelf, after) if after else []
            rest = [unit for unit in rest if unit.block == rest[0].block and unit.kind in ("row", "item", "line")]
            if len(rest) < 2:
                return False
            reply.add(f"{' '.join(_shown(unit.text) for unit in opening)} {reply.cite(hit, opening[0].start, opening[-1].end)}")
            reply.add(_listing(rest, Hit(after, hit.document), reply))
            return True
        reply.add(f"{' '.join(_shown(unit.text) for unit in opening)} {reply.cite(hit, opening[0].start, block[-1].end)}")
        reply.add(_listing(block, hit, None))
        return True
    if opening:
        paragraphs = [" ".join(_shown(unit.text) for unit in opening if unit.block == number) for number in dict.fromkeys(unit.block for unit in opening)]
        reply.add("\n\n".join(paragraphs) + f" {reply.cite(hit, opening[0].start, opening[-1].end)}")
    if block:
        lead = block[0].lead
        if lead and lead.endswith(":") and all(lead != unit.text for unit in opening):
            reply.add(_shown(lead))
        reply.add(_listing(block, hit, reply))
    return True


def _with_facts(hits: list[Hit], question: Question, shelves: list[Shelf]) -> list[Hit]:
    """Adds fact boxes with an entry for exactly what is asked. They are dense, so an ordinary search ranks them low."""
    have = {hit.row["id"] for hit in hits}
    terms = [term for term in question.terms if term.weight >= 0.3]
    for shelf in shelves:
        if shelf.facts is None:
            shelf.facts = [(frozenset(words(plain(unit.cells[0]))), row) for row in shelf.rows if "|" in row["text"]
                           for unit in units_of(shelf, row) if unit.kind == "row" and not unit.header and len(unit.cells) > 1 and any(unit.cells[1:])]
        for key, row in shelf.facts:
            if row["id"] not in have and key and all(any(term.credit(frozenset((word,))) >= 0.7 for term in terms) for word in key):
                have.add(row["id"])
                hits.append(Hit(row, shelf.documents[row["document_id"]], 0.0))
    return hits


_AUTHOR = re.compile(r"(?i)^\W*(?:authors?|written by|by|prepared by)\b\s*:?\W*(\S.{2,})")


def _byline(question: Question, subject: list[Term], shelves: list[Shelf], reply: Reply) -> bool:
    """Who wrote it: said at the top of a document, usually without a word like "author"."""
    about_author = [term for term in subject if {"write", "author"} & term.forms.keys()]
    if not about_author or any(term not in about_author and not {"email", "contact"} & term.forms.keys() for term in subject) or question.wants[:1] not in (("person",), ("contact",), ()):
        return False
    shelf = shelves[0]
    row = next((row for row in shelf.rows if shelf.documents[row["document_id"]]["ordinal"] == 0 and row["ordinal"] == 0), None)
    if len(shelves) > 1 or not row:
        return False
    hit, position = Hit(row, shelf.documents[row["document_id"]]), 0
    title = set(words(hit.document["title"]))
    for count, line in enumerate(row["text"].split("\n")):
        start, position = position, position + len(line) + 1
        shown = _shown(line)
        if count > 14 or not shown:
            continue
        labelled = _AUTHOR.match(plain(shown))
        wanted = re.search(_SHAPES["contact"], shown) if question.wants[:1] == ("contact",) else None
        # A line of nothing but names, below the title.
        people = re.sub(r"\S+@\S+|(?:https?://|www\.)\S+", "", plain(shown)).strip()
        named = count and re.fullmatch(r"(?:[A-Z][\w'’.-]+(?:\s[A-Z][\w'’.-]*){1,3}[\d*†‡∗,\s]*(?:and\s|&\s)?)+", people) and not (
            set(words(people)) <= title)
        if wanted or (question.wants[:1] != ("contact",) and (labelled or named)):
            text = wanted.group() if wanted else labelled.group(1) if labelled else people
            reply.add(f"**{text.strip(' *,')}** {reply.cite(hit, start, start + len(line))}")
            return True
    return False


def _enough(best: Found, question: Question, shelves: list[Shelf]) -> bool:
    # "How much…" is only answered by an amount, however well a sentence matches otherwise.
    if question.wants[:1] in _STRICT and not best.fits:
        return False
    if best.covered >= SURE:
        return True
    # Something named in the question that these documents never mention can't be answered by a near miss.
    if any(term.name and not _known(term, shelves) for term in question.terms):
        return False
    return best.covered >= SURE - (0.12 if best.fits else 0.05)


def _known(term: Term, shelves: list[Shelf]) -> bool:
    return any(form in shelf.postings for shelf in shelves for form, value in term.forms.items() if value >= 0.7) or any(
        all(form in shelf.postings for form in phrase) for shelf in shelves for phrase, _ in term.phrases)


def _bold(text: str, span: tuple[int, int] | None) -> str:
    if not span or "**" in text or "`" in text:
        return text
    a, b = span
    while a < b and text[a] in " ,;:":
        a += 1
    while b > a and text[b - 1] in " ,;:.":
        b -= 1
    if (b < len(text) and text[b].isalnum() and text[b - 1].isalnum()) or b - a < 1 or b - a > 64 or b - a > len(text) * 0.85 or text[:a].count("[") > text[:a].count("]"):
        return text
    return f"{text[:a]}**{text[a:b]}**{text[b:]}"


def _shown(text: str) -> str:
    """Safe to show inside an answer: no headings, no bracketed numbers that look like our own citations."""
    text = re.sub(r"\[(\d{1,3})\](?!\()", r"(\1)", text)
    return re.sub(r"\s+", " ", re.sub(r"^#+\s*", "", text)).strip()


def _opened(text: str) -> str:
    """A list entry shown on its own starts like a sentence."""
    return text[:1].upper() + text[1:] if re.match(r"[a-z]+[\s,]", text) else text


_CONTINUES = re.compile(r"^(?:however|but|unless|except|otherwise|if|this|these|that|they|it|also|and|or|for example|in addition|then|after that|you will|"
                        r"you must|only|note)\b", re.I)


def _write_sentences(best: Found, question: Question, ranked: list[Found], shelves: list[Shelf], reply: Reply) -> None:
    units = _around(best, shelves)
    place = units.index(best.unit)
    first = last = place
    roomy = question.kind in ("how", "why", "define", "fact") and not question.among  # the next sentence may be the next answer
    # The heading is the question: its section, from the top, is the answer.
    subject = [term for term in question.terms if term.weight >= 0.5]
    under = sum(term.credit(best.unit.heading) for term in subject) / len(subject) if subject else 0
    if under >= 0.8 and not best.fits and question.kind != "define":
        while first > 0 and units[first - 1].heading == best.unit.heading and units[first - 1].kind == "sentence" and place - first < 3:
            first -= 1
    # "This is called…" makes no sense without the sentence before it.
    while first > 0 and place - first < 2 and units[first - 1].block == units[first].block and _REFERS.match(units[first].text):
        first -= 1
    length = sum(len(unit.text) for unit in units[first:last + 1])
    if best.asked:  # the document answers this very question: give its whole answer
        while first > 0 and units[first - 1].lead == best.unit.lead and not units[first - 1].is_question and best.unit.lead:
            first -= 1
        while last + 1 < len(units) and units[last + 1].lead == best.unit.lead and not units[last + 1].is_question and units[
                last + 1].kind in ("sentence", "item", "line") and sum(len(unit.text) for unit in units[first:last + 2]) < 700:
            last += 1
        roomy = False
    while last + 1 < len(units) and roomy:
        following = units[last + 1]
        if following.kind not in ("sentence",) or following.heading != best.unit.heading or following.is_question:
            break
        joined = following.block == units[last].block
        needed = _CONTINUES.match(following.text) and joined
        related = sum(term.credit(following.words) for term in subject) >= 0.7
        brief = length < (240 if question.kind in ("how", "why") or under >= 0.8 else 110) and (under >= 0.8 or (joined and related))
        if not (needed or brief) or length + len(following.text) > 620 or last - first >= 4:
            break
        last += 1
        length += len(following.text)
    said = ""
    for index in range(first, last + 1):
        unit = units[index]
        if not re.search(r"[^\W\d_]", unit.text):
            continue  # a number standing on its own
        shown = _shown(_bold(unit.text, best.span) if index == place else unit.text)
        gap = "" if not said else "\n" if unit.kind == "item" and units[index - 1].kind == "item" else " " if unit.block == units[index - 1].block else "\n\n"
        said += gap + (f"- {shown}" if unit.kind == "item" and last > first else shown)
    if first == place and best.unit.kind in ("line", "item") and len(best.unit.order) < 9 and best.unit.lead and best.unit.lead.endswith(":"):
        said = f"{_shown(best.unit.lead).rstrip(':')}: {said}"
    # Words that only tie the sentence to the one before it.
    tied = re.match(r"(?:for example|however|also|in addition|additionally|but|so|and|therefore|as a result|moreover|furthermore),?\s+(?=\w)", said, re.I)
    if tied:
        said = said[tied.end()].upper() + said[tied.end() + 1:]
    # A sentence that ends in a colon is only half an answer without what comes after it.
    block = [unit for unit in units[last + 1:] if unit.block == units[last + 1].block] if last + 1 < len(units) else []
    listed = units[last].text.rstrip().endswith(":") and block and block[0].kind != "code"
    reply.add(f"{_opened(said)} {reply.cite(best.hit, units[first].start, (block[-1] if listed else units[last]).end)}")
    if listed:
        reply.add(_listing(block, best.hit, None))
    _add_support(best, question, ranked, shelves, reply, {id(unit) for unit in units[first:last + 1]})


def _listing(block: list[Unit], hit: Hit, reply: Reply | None, marks: dict[int, tuple[int, int]] | None = None) -> str:
    """The entries of a list or table. `reply` is left out when the line above already says where it came from."""
    mark = f" {reply.cite(hit, block[0].start, block[-1].end)}" if reply else ""
    shown = block[:LONGEST_LIST]
    if block[0].kind == "row":
        return _markdown_table(block[0].header, [unit.cells for unit in shown]) + (f"\n\n{mark.strip()}" if mark else "")
    lines = [f"{f'{i}.' if block[0].numbered else '-'} {_shown(_bold(unit.text, (marks or {}).get(id(unit))))}" for i, unit in enumerate(shown, 1)]
    lines[-1] += mark
    if len(block) > len(shown):
        lines.append(f"- and {len(block) - len(shown)} more in the document")
    return "\n".join(lines)


def _write_list(best: Found | None, question: Question, hits: list[Hit], shelves: list[Shelf], reply: Reply) -> bool:
    """Shows a whole list when the question is about the list rather than one entry in it."""
    marks = {id(best.unit): best.span} if best and best.span else None
    if question.kind != "list":
        if not best:
            return False
        units = _around(best, shelves)
        at = units.index(best.unit)
        introduces = best.unit.text.rstrip().endswith(":") and at + 1 < len(units)
        block = [unit for unit in units if unit.block == (units[at + 1] if introduces else best.unit).block]
        if len(block) < 2 or block[0].kind not in ("item", "line"):
            return False
        # The entry matched only through its lead-in, so the lead-in's whole list is the answer.
        through_lead = best.own < 0.5 * best.covered and not best.fits
        if not (introduces or (question.kind == "how" and block[0].numbered) or through_lead):
            return False
        _show_list(block, best.hit, reply, marks)
        return True

    subject = [(term, term.weight * value) for term, value in zip(question.terms, rarities(shelves, question.terms), strict=True)]
    whole = sum(weight for _, weight in subject) or 1
    focus = _counted(question.unit) if question.unit else set()
    chosen, value = None, 0.0
    for hit in hits:
        shelf = next(shelf for shelf in shelves if hit.document["id"] in shelf.documents)
        title = frozenset(words(plain(hit.document["title"])))
        groups: dict[int, list[Unit]] = {}
        for unit in units_of(shelf, hit.row):
            if unit.kind in ("item", "line"):
                groups.setdefault(unit.block, []).append(unit)
        for block in groups.values():
            if len(block) < 2:
                continue
            first = block[0]
            around = first.heading | first.lead_words
            about = first.heading | (first.lead_words if first.lead.endswith("?") else frozenset())
            exact = about and all(any(term.credit(frozenset((word,))) > 0.7 for term in question.terms) for word in about)
            fit = 0.16 * bool(exact) + sum(weight * max(term.credit(first.lead_words), 0.9 * term.credit(first.heading), 0.6 * term.credit(first.above),
                                   0.5 * term.credit(title)) for term, weight in subject) / whole
            if any(term.key and not term.credit(around) for term in question.terms):
                continue  # "what do I need" isn't answered by just any list on the subject
            fit += 0.25 * bool(first.numbered and focus & {"step", "procedure", "process", "method"})
            fit += 0.2 * sum(bool(unit.words & focus) for unit in block) / len(block)  # "Foundation Level", "Diploma Level"…
            counts = {word for word in re.findall(r"\w+", first.lead.lower()) if word in (_COUNTS.get(len(block)), str(len(block)))}
            fit += (0.14 if counts else 0.1 if first.lead.endswith(":") else 0) + 0.04 * (first.kind == "item") - 0.3 * bool(_NOISE.match(first.text))
            if fit > value + 0.001:
                chosen, value = (block, hit), fit
    if not chosen or value < max(0.6, best.covered - 0.3 if best else 0):
        return False
    _show_list(*chosen, reply, marks)
    return True


def _around(item: Found, shelves: list[Shelf]) -> list[Unit]:
    return units_of(next(shelf for shelf in shelves if item.hit.document["id"] in shelf.documents), item.hit.row)


def _show_list(block: list[Unit], hit: Hit, reply: Reply, marks: dict[int, tuple[int, int]] | None = None) -> None:
    first = block[0]
    if first.lead and not first.lead.endswith("?") and first.lead_start >= 0 and (first.lead.endswith(":") or len(first.lead) < 220):
        reply.add(f"{_shown(first.lead)} {reply.cite(hit, first.lead_start, block[-1].end)}")
        return reply.add(_listing(block, hit, None, marks))
    reply.add(_listing(block, hit, reply, marks))


def _add_support(best: Found, question: Question, ranked: list[Found], shelves: list[Shelf], reply: Reply, used: set[int]) -> None:
    """Another sentence or two, only when they answer the question about as well and say something new."""
    exact = bool(question.wants) and best.fits
    said, added = set(best.unit.words), 0
    for item in ranked[1:25]:
        if added == (1 if exact else 2) or item.score < best.score * (0.93 if exact else 0.86) or item.covered < SURE or best.asked:
            break
        unit = item.unit
        if id(unit) in used or unit.kind == "code" or unit.text.endswith(":") or (exact and not item.fits):
            continue
        if unit.kind == "row":
            if exact:
                _write_row(item, question, ranked[:1], shelves, reply)
                added += 1
            continue
        if len(unit.order) < 5 or len(unit.words & said) > 0.72 * len(unit.words):
            continue
        reply.add(f"{_opened(_shown(_bold(unit.text, item.span)))} {reply.cite(item.hit, unit.start, unit.end)}")
        said |= unit.words
        added += 1


# ── Tables ──────────────────────────────────────────────────────────────

def _markdown_table(header: list[str], rows: list[list[str]]) -> str:
    width = max([len(header), *(len(row) for row in rows)])
    used = [i for i in range(width) if any(i < len(row) and row[i] for row in rows)]

    def line(cells: list[str]) -> str:
        return "| " + " | ".join((_shown(cells[i]).replace("|", "\\|") if i < len(cells) else "") for i in used) + " |"
    return "\n".join([line(header), "|" + " --- |" * len(used), *(line(row) for row in rows)])


def _column(question: Question, header: list[str], shelves: list[Shelf], skip: set[int] = frozenset()) -> tuple[int, float]:
    """The column whose name best matches the question."""
    best = (-1, 0.0)
    for index, name in enumerate(header):
        held = frozenset(words(plain(name)))
        if index in skip or not held:
            continue
        value = sum(term.weight * rarity(shelves, term) * term.credit(held) for term in question.terms)
        value -= 0.02 * len(held)
        if value > best[1]:
            best = (index, value)
    return best


def _whole_table(unit: Unit, hit: Hit, shelves: list[Shelf]) -> list[tuple[Unit, Hit]]:
    """All rows of the table a row belongs to, including those that fell into neighbouring passages."""
    shelf = next(shelf for shelf in shelves if hit.document["id"] in shelf.documents)
    rows = [(other, hit) for other in units_of(shelf, hit.row) if other.block == unit.block]
    if not unit.header:
        return rows
    near = {row["ordinal"]: row for row in shelf.rows if row["document_id"] == hit.document["id"]}
    for step in (-1, 1):
        ordinal = hit.row["ordinal"] + step
        while ordinal in near:
            more = [(other, Hit(near[ordinal], hit.document)) for other in units_of(shelf, near[ordinal]) if other.kind == "row" and other.header == unit.header]
            if not more:
                break
            rows = more + rows if step < 0 else rows + more
            ordinal += step
    return rows


def _write_row(best: Found, question: Question, ranked: list[Found], shelves: list[Shelf], reply: Reply) -> None:
    unit = best.unit
    cells, header = unit.cells, unit.header
    filled = [i for i, cell in enumerate(cells) if cell]
    mark = reply.cite(best.hit, unit.start, unit.end)
    # Columns that pick out this row ("Lisbon") rather than hold its answer.
    keys = {i for i in filled if any(term.weight >= 0.5 and term.credit(frozenset(words(plain(cells[i])))) >= 0.55 for term in question.terms)}
    if question.kind == "list" and header:
        column, value = _column(question, header, shelves)
        rows = [other for other, _ in _whole_table(unit, best.hit, shelves)]
        about_row = any(term.weight == 1 and term.credit(frozenset(words(plain(cells[0])))) for term in question.terms)
        if column >= 0 and not about_row and len(rows) > 1:
            entries = list(dict.fromkeys(_shown(row.cells[column]) for row in rows if column < len(row.cells) and row.cells[column]))
            reply.add(f"{_shown(header[column])}:")
            reply.add("\n".join(f"- {entry}" for entry in entries[:LONGEST_LIST]) + f" {mark}")
            return
    if not header and len(filled) == 2:
        reply.add(f"{_shown(cells[filled[0]]).rstrip(':')}: **{_shown(cells[filled[1]]).replace('**', '')}** {mark}")
        return
    name = next((i for i in sorted(keys)), filled[0])
    if header:
        column, value = _column(question, header, shelves, keys if len(keys) < len(filled) else set())
        named = value / (sum(term.weight * rarity(shelves, term) for term in question.terms) or 1)
        fitting = [i for i in filled if i not in keys and question.wants and any(
            want in _SHAPES and _SHAPES[want].search(cells[i]) for want in question.wants[:2])]
        if (column < 0 or named < 0.12 or (fitting and column not in fitting)) and len(fitting) == 1:
            column, named = fitting[0], 1.0
        if column >= 0 and named >= 0.12 and column < len(cells) and cells[column]:
            label = _shown(header[column])
            value_text = _shown(cells[column]).replace("**", "")
            identity = _shown(cells[name]) if name != column else _shown(cells[filled[0]])
            reply.add(f"{label} for {identity}: **{value_text}** {mark}")
            alike = [item for item in ranked[1:12] if item.unit.kind == "row" and item.unit.block == unit.block and item.hit is best.hit
                     and item.score > best.score - 0.03 and column < len(item.unit.cells) and item.unit.cells[column]]
            for item in alike[:4]:
                reply.add(f"{label} for {_shown(item.unit.cells[name])}: **{_shown(item.unit.cells[column]).replace('**', '')}** "
                          f"{reply.cite(item.hit, item.unit.start, item.unit.end)}")
            return
    same = [item.unit for item in ranked[:12] if item.unit.kind == "row" and item.unit.block == unit.block and item.hit is best.hit
            and item.score > best.score - 0.06]
    reply.add(_markdown_table(header or [""] * len(cells), [row.cells for row in same[:5]]) + f"\n\n{mark}")


def _figure(cell: str) -> float | None:
    match = re.search(r"-?\d[\d,]*(?:\.\d+)?", cell.replace("−", "-"))
    return float(match.group().replace(",", "")) if match else None


def _extreme(question: Question, shelves: list[Shelf], ranked: list[Found], reply: Reply) -> bool:
    """The highest or lowest in a column, worked out by comparing every row."""
    for item in ranked[:30]:
        if item.unit.kind != "row" or not item.unit.header:
            continue
        rows = _whole_table(item.unit, item.hit, shelves)
        header = item.unit.header
        plain_words = Question(question.text, "fact", (), [term for term in question.terms if not re.search(
            r"est$|most|least|cheap|expensive", term.word)])
        numeric = {i for i in range(len(header)) if sum(i < len(row.cells) and _figure(row.cells[i]) is not None for row, _ in rows) >= max(2, len(rows) * 0.6)}
        column, value = _column(plain_words, header, shelves, {i for i in range(len(header)) if i not in numeric})
        if column < 0 or value < 0.5 or len(rows) < 2:
            continue
        valued = [(figure, row, hit) for row, hit in rows if column < len(row.cells) and (figure := _figure(row.cells[column])) is not None]
        figure, row, hit = (max if question.extreme > 0 else min)(valued, key=lambda entry: entry[0])
        tied = [_shown(other.cells[0]) for value, other, _ in valued if value == figure]
        word = "highest" if question.extreme > 0 else "lowest"
        reply.add(f"**{' and '.join(tied[:4])}**, with the {word} {_lower(header[column])} of the {len(valued)} listed: "
                  f"{_shown(row.cells[column])} {reply.cite(hit, row.start, row.end)}")
        return True
    return False


def _lower(name: str) -> str:
    name = _shown(name)
    return name if re.match(r"[A-Z]{2}|\W", name) else name[:1].lower() + name[1:]


def _compare(question: Question, shelves: list[Shelf], reply: Reply) -> bool:
    """Each side on its own line, from the same place in the documents where possible."""
    side_words = [frozenset(words(side)) for side in question.sides]
    shared = [term for term in question.terms if term.weight == 1 and not any(term.credit(side) for side in side_words)]
    lines = []
    for side in question.sides:
        made = read_question(side)[0]
        made.terms += [Term(term.word, 0.8, term.forms, term.phrases, term.name) for term in shared]
        prepare(shelves, made.terms)
        made.kind = "fact" if shared else "define"
        ranked = _candidates(made, shelves, find(shelves, made.terms))
        names = [term for term in made.terms if term.weight == 1]
        best = next((item for item in ranked if item.covered >= SURE and all(
            term.credit(item.unit.words | item.unit.heading | item.unit.lead_words) >= 0.5 for term in names)), None)
        if not best:
            return False
        part = Reply(citations=reply.citations)
        if best.unit.kind == "row":
            _write_row(best, made, ranked, shelves, part)
        else:
            _write_sentences(best, made, ranked[:1], shelves, part)
        lines.append(f"**{side[:1].upper() + side[1:]}**\n\n{part.text}")
    reply.add("\n\n".join(lines))
    return True


# ── Nothing found ───────────────────────────────────────────────────────

def _not_found(question: Question, shelves: list[Shelf], reply: Reply) -> None:
    reply.found = False
    absent = [term.word for term in question.terms if term.weight == 1 and not _known(term, shelves)]
    text = "These documents don't say."
    if absent:
        named = " or ".join(f"“{word}”" for word in absent[:3])
        text = f"These documents don't say. Nothing in them mentions {named}."
    reply.add(text)
    known = [term for term in question.terms if term.word not in absent]
    if not known or not any(term.weight == 1 for term in known):
        return
    near = Question(question.text, "fact", (), known)
    ranked = [item for item in _candidates(near, shelves, find(shelves, known)) if item.unit.kind != "code" and len(item.unit.order) > 3]
    if ranked and ranked[0].covered >= 0.6 and ranked[0].own >= 0.3:
        best = ranked[0]
        shown = " – ".join(_shown(cell) for cell in best.unit.cells if cell) if best.unit.kind == "row" else _shown(best.unit.text)
        reply.add(f"The closest thing they cover:\n\n> {shown} {reply.cite(best.hit, best.unit.start, best.unit.end)}")


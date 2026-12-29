"""Writes the answer: short, in one piece, and shaped like a reply to the question.

There is no language model here, only this code. `matching` finds the sentence, list or table cell that answers the
question. What comes out is then one of these, simplest first:

- the question turned into a statement around the answer: "You can borrow a camera for up to 14 days."
- what something is, without its family tree: "A lion is a large cat."
- the document's own sentence, with brackets, asides and extra facts cut away
- the entries of a list or the row of a table

Everything else that bears on the question goes under "more", which people see only if they ask for it.
"""
import re
from dataclasses import dataclass, field

from server.answering.grammar import Asked, is_plural, sentence, state
from server.answering.index import Hit, Shelf, find, prepare, rarities, rarity
from server.answering.language import bare, plain, stem, words
from server.answering.matching import NOISE, SHAPES, STRICT, SURE, Found, Topic, _caption, _DIVIDED, _FAMED, _KINDS, agent_of, answer_span, candidates, counted, look, subject_of, turned_away
from server.answering.question import _HIGH, _LOW, Question, Term, main_clause, read_question, tidied
from server.answering.simplify import definition, shorten
from server.answering.units import Unit, units_of

MORE = "\n\n<!--more-->\n\n"  # what follows is shown only on request
LONGEST_LIST = 8
_COUNTS = dict(enumerate(["two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"], 2))


# ── The reply ───────────────────────────────────────────────────────────

@dataclass
class Reply:
    parts: list[str] = field(default_factory=list)
    more: list[str] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    found: bool = True

    @property
    def text(self) -> str:
        return "\n\n".join(self.parts) + (MORE + "\n\n".join(self.more) if self.more else "")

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
        if text and text not in self.parts:
            self.parts.append(text)

    def add_more(self, text: str) -> None:
        if text and text not in self.more and len(self.more) < 3:
            self.more.append(text)


def compose(text: str, history: list[dict], shelves: list[Shelf]) -> Reply:
    greeting = _small_talk(text)
    if greeting:
        return Reply([greeting])
    before: Question | None = None
    for turn in [turn for turn in history if turn["role"] == "user"][-4:]:
        before = read_question(turn["content"], before)[-1]
    reply, missed = Reply(), []
    if before is None:
        text = _with_subject(text, shelves)
    text = _with_capitals(text, shelves)
    for question in read_question(tidied(text), before):
        if _reply_to(question, shelves, reply):
            continue
        core = main_clause(question.text)
        if core != question.text and _reply_to(read_question(core, before)[0], shelves, reply):
            continue  # the details around a question can hide it
        missed.append(question)
    if missed and not reply.parts:
        _not_found(missed[0], shelves, reply)
    elif missed:
        reply.add("The documents don't answer the rest: " + " ".join(question.text.rstrip("?.") + "?" for question in missed))
    return reply


def _with_subject(text: str, shelves: list[Shelf]) -> str:
    """"How long does it live?" asked straight away can only mean what the document is about."""
    papers = [paper for shelf in shelves for paper in shelf.documents.values() if paper["ordinal"] == 0]
    if len(papers) != 1 or (not _ends_with_it(text) and not re.search(r"\b(?:do|does|did|is|are|was|were|can|has|have|will) (?:it|they|he|she)\b(?! (?:cost|take|say|cover|about|mean|possible|necessary|mandatory|safe|ok))", text, re.I)):
        return text
    title = re.split(r"\s[-|–—]\s|:\s", plain(papers[0]["title"]))[0].strip()
    if not 0 < len(title.split()) <= 4 or read_question(text)[0].kind == "summary":
        return text
    return re.sub(r"\b(it|they|he|she)\b", title, text, count=1, flags=re.I)


def _with_capitals(text: str, shelves: list[Shelf]) -> str:
    """"taj mahal" as the document writes it, if it never writes it any other way."""
    for shelf in shelves:
        for paper in shelf.documents.values():
            for name in re.findall(r"[A-Z][\w'’-]+(?: [A-Z][\w'’-]+)*", plain(paper["title"])) if paper["ordinal"] == 0 else ():
                if re.search(rf"(?<!\w){re.escape(name.lower())}\b", text) and not any(
                        re.search(rf"(?<![\w/.-]){re.escape(name.lower())}(?:e?s)?(?![\w/.-])", row["text"]) for row in shelf.rows):
                    text = re.sub(rf"\b{re.escape(name.lower())}\b", name, text)
    return text


def _ends_with_it(text: str) -> bool:
    """"What causes it?", "how to prevent it"."""
    return bool(re.search(r"\b(?:causes?|prevents?|treats?|cures?|avoid|spreads?|invented|discovered|founded|wrote|made|created|use|uses?|do|about) it\W*$", text, re.I))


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
    if not subject and not question.wants and re.search(r"\b(?:documents?|pages?|files?|pdf|links?|articles?|papers?|this|it)\b", question.text, re.I):
        question.kind = "summary"
    if not subject and question.kind != "summary":
        # "How old do I have to be?" names nothing, so it's about whatever the document is.
        titles = {term.word: term for shelf in shelves for paper in shelf.documents.values() if paper["ordinal"] == 0 for term in read_question(
            re.split(r"\s[-|–—]\s", plain(paper["title"]))[0])[0].terms if term.weight >= 0.5}
        for term in list(titles.values())[:3]:
            term.weight = 0.5
            question.terms.append(term)
        subject = list(titles.values())[:3]
    if question.kind == "summary":
        prepare(shelves, question.terms)
        return summarise(question, shelves, reply)
    if question.kind == "compare" and _compare(question, shelves, reply):
        return True
    ranked, hits, topic, asked = look(question, shelves)
    if question.topic and question.unit not in _KINDS and _section([term for term in question.terms if term.weight >= 0.5 and not term.implied], hits, shelves, reply):
        return True
    if (question.kind == "define" or _names_someone(question, asked)) and not question.extreme and _define(question, asked, ranked, shelves, reply):
        return True
    if question.wants[:1] == ("name",) and topic and _called(question, topic, hits, shelves, reply):
        return True
    if question.extreme:
        if _extreme(question, shelves, ranked, reply):
            return True
        # Nothing to compare, so the documents have to say it themselves.
        word = re.search(rf"\b({_HIGH}|{_LOW})\b", question.text, re.I)
        if word and word.group().lower() in ("most", "least", "top"):
            superlative = re.compile(r"\b(?:largest|biggest|leading|top|highest|greatest|least|smallest|fewest|lowest)\b", re.I)
            doing = topic.action if topic and topic.action else next((term for term in question.terms if asked and asked.verb and stem(asked.verb) in term.forms), None)

            def tops(text: str) -> bool:
                """"the world's largest producer", not "the most damaging pest" in a sentence that also mentions producers."""
                return any(not doing or doing.credit(frozenset(words(" ".join(text[match.end():].split()[:4])))) >= 0.75 for match in superlative.finditer(text))
            ranked = [item for item in ranked if item.unit.kind != "row" and tops(plain(item.unit.text))]
        elif word:
            wanted = word.group().split()[-1].lower()
            alike = {stem(other): 0.9 for group in (("largest", "biggest", "greatest"), ("smallest", "tiniest"), ("highest", "tallest")) if wanted in group for other in group}
            question.terms.append(Term(wanted, 1.0, {**alike, stem(wanted): 1.0}))
            question.extreme, question.kind = 0, "fact"
            return _reply_to(question, shelves, reply)
    inline = _lists_inline(question, ranked) if question.kind == "list" else None
    if inline:
        _write_sentence(inline, question, asked, ranked, shelves, reply)
        return True
    if _headed(question, asked, topic, shelves, reply):
        return True
    if question.kind == "list" and ranked and ranked[0].unit.kind == "row" and not ranked[0].unit.header and ranked[0].covered >= 0.8 and ranked[0].score > 1.5:
        return _write_row(ranked[0], question, asked, ranked, shelves, reply)  # "Official languages: Hindi, English"
    if question.kind == "list" and _kinds(question, topic, shelves, reply):
        return True
    if question.kind == "list" and _write_list(ranked[0] if ranked else None, question, hits, shelves, reply):
        return True
    if question.wants[:1] in STRICT:
        ranked = [item for item in ranked if item.fits] or ranked
    if question.wants[:1] in (("duration",), ("date",), ("frequency",), ("age",), ("measure",), ("percent",)) and ranked:
        exact = [item for item in ranked if item.kind_of == question.wants[0] and item.covered >= SURE - 0.17]
        ranked = exact if exact and exact[0].score > ranked[0].score * 0.72 else ranked
    if asked and asked.wh in ("how", "why") and asked.verb == "die" and topic and _was_killed(asked, topic, hits, shelves, reply):
        return True
    if question.wants[:1] == ("person",) and asked and asked.verb and not asked.aux and re.match(r"who\b", asked.wh) and asked.verb.lower() not in _LIGHT:
        action = next((term for term in question.terms if asked.verb.lower() in (term.word, *term.forms) or stem(asked.verb) in term.forms), None)
        things = [term for term in question.terms if term is not action and term.weight >= 0.5 and not term.implied]
        said_so = [(item, agent) for item in ranked[:40] if item.covered >= SURE - 0.12 and (agent := agent_of(item.unit, action, things))]
        # "Built for: Mumtaz Mahal" doesn't say who built it.
        facts = [item for item in ranked[:6] if item.unit.kind == "row" and item.covered >= SURE and item.fits and not re.search(
            r"\b(?:for|in|on|at|from|to|with|of|after)\b", plain(item.unit.cells[0]))]
        exactly = [item for item in facts if re.search(r"\bby$|(?:or|er)s?$", plain(item.unit.cells[0]).strip()) and not re.match(r"develop|publish|own|maintain", plain(item.unit.cells[0]), re.I)]
        facts = exactly or facts  # "Designed by" says who made it; "Developer" says who looks after it now
        if said_so and (not facts or facts[0].score < said_so[0][0].score):
            item, agent = said_so[0]
            said = _cased(state(asked, agent, "person") or f"**{agent}**", item.hit.row["text"])
            reply.add(f"{said} {reply.cite(item.hit, item.unit.start, item.unit.end)}")
            reply.add_more(f"{_whole(item.unit, _around(item, shelves))} {reply.cite(item.hit, item.unit.start, item.unit.end)}")
            return True
        near = _NEARLY.get(asked.verb.lower()) or _NEARLY.get(stem(asked.verb))
        if near and not facts:  # "commissioned by Shah Jahan" isn't "built by", so it's told in the document's own words
            alike = Term(near.split()[0], 1.0, {stem(word): 1.0 for word in near.split()})
            for item in ranked[:40]:
                agent = agent_of(item.unit, alike, things)
                if agent and f"by {agent}" in re.sub(r"\bby (?:the )?(?:[a-z-]+ ){0,4}(?=[A-Z])", "by ", plain(item.unit.text)):
                    reply.add(f"{_mark(shorten(plain(item.unit.text), _asked_words(question), agent, limit=20), agent)} {reply.cite(item.hit, item.unit.start, item.unit.end)}")
                    reply.add_more(f"{_whole(item.unit, _around(item, shelves))} {reply.cite(item.hit, item.unit.start, item.unit.end)}")
                    return True
        if asked.wh == "who":
            ranked = facts  # nobody is named unless the document says they did it
    if asked and asked.wh == "where" and asked.aux in ("is", "are") and not asked.verb:
        ranked = [item for item in ranked if item.unit.kind == "row" or _where(plain(item.unit.text), asked) or (item.about >= 0.7 and re.search(
            r"\b(?:located|situated|lies|stands|is an? [^,.]{3,60}?) (?:in|near|at|on) (?:the )?[A-Z][a-z]+", plain(item.unit.text)))]
        boxed = [item for item in ranked if item.unit.kind == "row" and not item.unit.header and re.fullmatch(r"locations?|address|coordinates|place|situated", plain(item.unit.cells[0]).strip(), re.I)
                 and re.search(r"[A-Z]", plain(item.unit.cells[1]))]
        ranked = sorted(boxed, key=lambda item: (item.hit.document["ordinal"], item.hit.row["ordinal"]))[:1] + ranked
    if _FAMED.search(question.text) and topic and not any(_FOR.search(plain(item.unit.text)) and item.about >= 0.7 for item in ranked[:12]):
        # Nobody says "known for", but the first line about someone says why they matter.
        first = next((item for item in sorted(ranked, key=lambda item: (item.hit.document["ordinal"], item.hit.row["ordinal"], item.unit.start))
                      if item.about >= 0.95 and item.unit.kind == "sentence" and re.search(r"\b(?:is|was|are|were) (?:an?|the)\b", plain(item.unit.text))), None)
        if first:
            did = re.search(r"\swho\s((?!is\b|was\b|were\b|are\b)[^.;]{10,220})", bare(plain(first.unit.text)))
            said = sentence(f"{subject_of(first.unit.text)[0].split(',')[0]} {did.group(1)[0]}{shorten(did.group(1), limit=26)[1:]}") if did else shorten(plain(first.unit.text), limit=34)
            reply.add(f"{_cased(said, first.hit.row['text'])} {reply.cite(first.hit, first.unit.start, first.unit.end)}")
            reply.add_more(f"{_whole(first.unit, _around(first, shelves))} {reply.cite(first.hit, first.unit.start, first.unit.end)}")
            return True
    if question.kind != "how":  # "Find out how…" and "Check if…" send people away instead of answering
        ranked = [item for item in ranked if item.unit.kind == "row" or not NOISE.match(plain(item.unit.text))]
    if not ranked or not _enough(ranked[0], question, shelves):
        return False
    best = ranked[0]
    if best.unit.kind == "row":
        if _write_row(best, question, asked, ranked, shelves, reply):
            return True
        ranked = [item for item in ranked if item.unit.kind != "row"]
        if not ranked or not _enough(ranked[0], question, shelves):
            return False
        best = ranked[0]
    if (question.kind != "why" or SHAPES["reason"].search(best.unit.lead)) and _write_list(best, question, hits, shelves, reply):
        return True
    _write_sentence(best, question, asked, ranked, shelves, reply)
    return True


_FOR = re.compile(r"\b(?:known|famous|renowned|noted|celebrated|remembered) for\b", re.I)
# Not the same as doing it, but the closest a document may come to saying who did.
_NEARLY = {"built": "commission construct design order", "made": "create design develop", "created": "found establish design develop introduce propose",
           "invented": "propose introduce develop conceive devise", "discovered": "identify isolate propose", "started": "found establish launch"}


def _kinds(question: Question, topic: Topic | None, shelves: list[Shelf], reply: Reply) -> bool:
    """The types of something, from the names of a document's own sections: "Shield volcanoes", "Mud volcanoes", "Supervolcanoes"."""
    if not re.fullmatch(r"types?|kinds?|sorts?|categories|forms|varieties", question.unit or ""):
        return False
    subject = [term for term in question.terms if term.weight >= 0.5 and not term.implied and not term.type_word]
    if len(subject) != 1:
        return False
    root = next(iter(subject[0].forms))
    for shelf in shelves:
        kinds: dict[str, tuple[Hit, int, int]] = {}
        for row in shelf.rows:
            if shelf.documents[row["document_id"]]["ordinal"]:
                continue
            for match in re.finditer(r"^#{3,5}\s+(.+)$", row["text"], re.M):
                name = re.sub(r"\s*\([^)]*\)", "", plain(match.group(1))).strip()
                last = words(name)[-1:] or [""]
                if len(name.split()) <= 4 and last[0].endswith(root) and words(name) != [root] and not re.match(r"(?:the|other|types?|kinds?|list|famous|notable|examples?)\b", name, re.I):
                    kinds.setdefault(name, (Hit(row, shelf.documents[row["document_id"]]), match.start(1), match.end(1)))
        if len(kinds) >= 3:
            shown = list(kinds.items())[:8]
            reply.add("\n".join(f"- {name} {reply.cite(*place)}" for name, place in shown))
            return True
    return False


# What a section about it is usually called.
_SECTIONS = {
    "treat": "treatment treatments therapy management", "caus": "cause causes origin origins etiology", "cause": "cause causes origin origins etiology",
    "prevent": "prevention", "diagnos": "diagnosis", "measur": "measure measures measurement", "make": "production preparation processing brewing manufacture making",
    "produc": "production cultivation", "spread": "transmission spread", "work": "mechanism operation function structure design principle principles", "form": "formation", "symptom": "symptoms signs",
    "discover": "discovery", "grow": "cultivation", "eat": "diet feeding food", "reproduc": "reproduction", "typ": "types classification", "type": "types classification",
}


def _headed(question: Question, asked: Asked | None, topic: Topic | None, shelves: list[Shelf], reply: Reply) -> bool:
    """In a document about asthma, the section called "Treatment" is where "how is asthma treated" is answered."""
    if question.kind not in ("how", "why", "list") or (not asked and not question.unit):
        return False
    turn = asked.verb.split(" ")[-1] if asked and asked.verb else question.unit
    names = next((frozenset(words(value)) for key, value in _SECTIONS.items() if turn and stem(turn).startswith(key) and len(stem(turn)) <= len(key) + 2), None)
    if not names:
        return False
    subject = [term for term in question.terms if term.weight >= 0.3 and not term.implied and not term.type_word and not (frozenset(term.forms) & names)
               and term.word != turn and stem(term.word) != stem(turn)]
    for shelf in shelves:
        for row in shelf.rows:
            title = frozenset(words(plain(shelf.documents[row["document_id"]]["title"])))
            units = units_of(shelf, row)
            for place, unit in enumerate(units):
                heading = unit.heading
                if not heading & names or len(heading) > 4 or (place and units[place - 1].section == unit.section):
                    continue
                extra = [word for word in heading - names if not any(term.credit(frozenset((word,))) >= 0.8 for term in subject)]
                if extra or not all(term.credit(title | heading) >= 0.8 for term in subject):
                    continue
                part = [other for other in units[place:] if other.section == unit.section and not NOISE.match(plain(other.text)) and other.kind != "code"]
                hit = Hit(row, shelf.documents[row["document_id"]])
                told = [other for other in part if other.kind == "sentence" and len(other.order) > 4 and not other.is_question and not _caption(other)][:6]
                part = [other for other in part if other.kind not in ("item", "line") or not turned_away(other.lead, question.text)]
                block = [other for other in part if other.kind in ("item", "line") and other.block == next((u.block for u in part if u.kind in ("item", "line")), -1)]
                if not told and len(block) < 2 and not any(other.kind == "row" for other in part):
                    continue
                wanted = _asked_words(question)
                table = [other for other in part if other.kind == "row" and other.header and other.cells and other.cells[0]]
                if question.kind == "list" and len(table) > 1 and len(block) < 2:  # a table of the types: its first column names them
                    names = list(dict.fromkeys(plain(other.cells[0]) for other in table))[:10]
                    reply.add("\n".join(f"- {name}" for name in names) + f" {reply.cite(hit, table[0].start, table[-1].end)}")
                    reply.add_more(_markdown_table(table[0].header, [other.cells for other in table[:10]]))
                    return True
                if len(block) > 1 and (question.kind == "list" or block[0].lead.endswith(":")):
                    _show_list(block, hit, question, reply)
                else:
                    # Two sentences at most, starting with the one that speaks of the thing itself.
                    first = max(range(len(told)), key=lambda i: (2 * bool(told[i].words & names) + any(term.credit(told[i].words) >= 0.8 for term in subject), -i))
                    chosen = told[first:first + 2]
                    said = [shorten(plain(other.text), wanted, limit=24) for other in chosen]
                    if len(" ".join(said).split()) > 44:
                        said, chosen = said[:1], chosen[:1]
                    reply.add(f"{' '.join(said)} {reply.cite(hit, chosen[0].start, chosen[-1].end)}")
                full = " ".join(_shown(other.text) for other in told)
                if full:
                    reply.add_more(f"{full} {reply.cite(hit, told[0].start, told[-1].end)}")
                return True
    return False


def _lists_inline(question: Question, ranked: list[Found]) -> Found | None:
    """A sentence that is itself the list: "The most common early symptoms are fever, headache and chills."."""
    focus = counted(question.unit) if question.unit else set()
    for item in ranked[:12]:
        if item.unit.kind != "sentence" or item.covered < 0.8 or not focus:
            continue
        opening, rest = subject_of(item.unit.text)
        if focus & set(words(opening)) and re.match(r"(?:are|include|includes|were)$", rest[0] if rest else "", re.I) and re.search(
                r",.*\b(?:and|or)\b", " ".join(rest)) and not item.unit.text.rstrip().endswith(":"):
            return item
    return None


def _called(question: Question, topic: Topic, hits: list[Hit], shelves: list[Shelf], reply: Reply) -> bool:
    """The name that goes with a thing: "the Pragyan rover", "the rover, Pragyan"."""
    head = re.escape(topic.terms[-1].word)
    counts: dict[str, list] = {}
    for hit in hits:
        for unit in units_of(next(shelf for shelf in shelves if hit.document["id"] in shelf.documents), hit.row):
            for match in re.finditer(rf"\b{head}s?(?: is| was)?(?:,| \(| called| named| known as)\s*(?:the )?([A-Z][\w'’-]+(?: [A-Z][\w'’-]+)*)|(?<=[a-z] )([A-Z][\w'’-]+) {head}\b",
                                     plain(unit.text)):
                counts.setdefault(match.group(1) or match.group(2), []).append((hit, unit))
    if not counts:
        return False
    name, seen = max(counts.items(), key=lambda pair: len(pair[1]))
    if len(seen) < 2:
        return False
    hit, unit = seen[0]
    reply.add(f"The {' '.join(term.word for term in topic.terms)} is called **{name}**. {reply.cite(hit, unit.start, unit.end)}")
    return True


def _was_killed(asked: Asked, topic: Topic, hits: list[Hit], shelves: list[Shelf], reply: Reply) -> bool:
    """How someone died, where the documents say somebody else did it."""
    killing = Term("kill", 1.0, {stem(word): 1.0 for word in ("kill", "murder", "assassinate", "shot", "execute")})
    for hit in hits:
        for unit in units_of(next(shelf for shelf in shelves if hit.document["id"] in shelf.documents), hit.row):
            agent = agent_of(unit, killing, topic.terms)
            word = re.search(r"\b(assassinated|murdered|shot|killed|executed)\b", plain(unit.text))
            if agent and word:
                said = _cased(sentence(f"{asked.subject} was {word.group(1)} by **{agent}**"), hit.row["text"])
                reply.add(f"{said} {reply.cite(hit, unit.start, unit.end)}")
                reply.add_more(f"{_shown(unit.text)} {reply.cite(hit, unit.start, unit.end)}")
                return True
    return False


_LIGHT = frozenset(["get", "gets", "have", "has", "need", "needs", "want", "wants", "use", "uses", "pay", "pays", "is", "are", "can", "do", "does"])


def _names_someone(question: Question, asked: Asked | None) -> bool:
    """"Who is Marie Curie?" asks what she is, unlike "Who is the head of department?"."""
    return bool(asked and asked.wh == "who" and asked.aux in ("is", "are", "was", "were") and not asked.verb and not re.match(
        r"(?:the|a|an|my|your|our|in|on|it|this|that|responsible|eligible|allowed|entitled)\b", asked.subject, re.I))


def _enough(best: Found, question: Question, shelves: list[Shelf]) -> bool:
    # "How much…" is only answered by an amount, however well a sentence matches otherwise.
    if question.wants[:1] in STRICT and (not best.fits or (best.unit.kind != "row" and best.own < 0.3 and best.covered < 0.75)):
        return False
    if question.unit in _KINDS and question.kind == "list" and best.unit.kind != "row" and not _DIVIDED.search(plain(best.unit.text)) and not counted(question.unit) & best.unit.words:
        return False  # it mentions the thing, but no types of it
    if question.wants[:1] == ("duration",) and re.search(r"\btakes?\b", question.text) and not best.fits:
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


# ── Wording ─────────────────────────────────────────────────────────────

def _shown(text: str) -> str:
    """Safe to show inside an answer: no headings, no bracketed numbers that look like our own citations."""
    text = re.sub(r"\[(\d{1,3})\](?!\()", r"(\1)", text)
    return re.sub(r"\s+", " ", re.sub(r"^#+\s*", "", text)).strip()


def _cased(text: str, source: str) -> str:
    """Gives names typed in lower case the capitals they have in the document: "mount everest"."""
    def fix(match: re.Match) -> str:
        word = match.group()
        proper = word[:1].upper() + word[1:]
        for form in (proper, word.upper()):
            if len(word) > 1 and re.search(rf"(?:^|\s)[a-z]+[,;]? {re.escape(form)}\b", source) and not re.search(rf"(?<![\w-]){re.escape(word)}\b", source):
                return form
        return word
    return re.sub(r"(?<![\w*])[a-z][\w'’-]*", fix, text)


def _qualified(text: str, value: str) -> str:
    """The value with the words that limit it: "up to 14 days", not "14 days"."""
    match = re.search(rf"\b((?:up to|upto|at least|at most|no more than|not more than|more than|less than|about|around|approximately|over|under|nearly|almost|"
                      rf"within|a maximum of|a minimum of)\s+){re.escape(value)}", text, re.I)
    if not match or re.match(r"a (?:max|min)", match.group(1), re.I):
        return value
    return f"{match.group(1).lower().replace('upto', 'up to').strip()} {value}"


def _mark(text: str, value: str) -> str:
    """Puts the words that answer the question in bold."""
    value = value.strip(" ,.;:")
    if not value or "**" in text or len(value) > 70 or len(value) > len(text) * 0.85:
        return text
    found = re.search(rf"(?<!\w){re.escape(value)}(?!\w)", text)
    return f"{text[:found.start()]}**{value}**{text[found.end():]}" if found else text


_FIGURES = re.compile(r"\d(?:[\d,.:]*\d)?")


def _faithful(said: str, *sources: str) -> bool:
    """Every figure in an answer must stand in the document (or the question) exactly as written."""
    known = set(_FIGURES.findall(" ".join(sources)))
    return all(figure in known for figure in _FIGURES.findall(re.sub(r"\[\d+\]", "", said)))


def _named(text: str, name: str) -> str:
    """Puts the name back where a sentence starts with "it" or "they"."""
    if not name or len(name.split()) > 6:
        return text
    name = re.sub(r"^(?:An?)\b", "The", name[:1].upper() + name[1:])
    several = is_plural(name)
    text = re.sub(r"^(It|He|She)['’]s\b", r"\1 is", text)
    match = re.match(r"(It|They|He|She|Its|Their|His|Her)\b", text)
    if not match:
        return text
    word = match.group(1)
    if word in ("Its", "Their", "His", "Her"):
        return f"{name}{'’' if several and name.endswith('s') else '’s'}{text[match.end():]}"
    if (word == "They") != several:
        return text  # not clearly the same thing
    return name + text[match.end():]


def _asked_words(question: Question) -> frozenset[str]:
    return frozenset(form for term in question.terms if term.weight >= 0.3 for form, value in term.forms.items() if value >= 0.8)


def _whole(unit: Unit, units: list[Unit]) -> str:
    """The document's own wording, with the sentence before it when it leans on that."""
    place = units.index(unit)
    first = place
    while first and place - first < 2 and units[first - 1].block == unit.block and re.match(r"(?:it|they|this|these|that|those|such|he|she)\b", units[first].text, re.I):
        first -= 1
    return " ".join(_shown(other.text) for other in units[first:place + 1])


# ── One thing said ──────────────────────────────────────────────────────

def _same_subject(best: Found, asked: Asked, text: str, question: Question) -> bool:
    """Whether a sentence speaks of what the question does. "Going with a celebrity guide can cost £100,000" isn't what climbing costs."""
    opening, _ = subject_of(text)
    if 0 < best.about < 0.95 and re.search(r"\d", opening) and not frozenset(words(opening)) <= _asked_words(question):
        return False  # "Python 3.0, released in 2008" isn't when Python was released
    if best.about >= 0.7 or not opening or _refers(opening) or not asked.subject:
        return True
    if re.match(r"(?:the )?(?:total |average |usual )?(?:cost|price|fee|rate|charge)", opening, re.I):
        return True
    if re.fullmatch(r"(?:i|we|you|one)", asked.subject, re.I):
        return bool(re.match(r"(?:you|a |an |each |every |most |all )?\s*(?:\w+ )?(?:you|learners?|students?|employees?|workers?|applicants?|people|staff|anyone|visitors?|users?|members?)\b", opening, re.I)
                    ) or bool(frozenset(words(opening)) & _asked_words(question))
    return bool(frozenset(words(opening)) & frozenset(words(f"{asked.subject} {asked.rest}")))


_LIMITED = re.compile(r"(?:^(?:for|if|when|unless|where|with|under|some|in (?:some|certain|this|these))\b[^,]{3,120},|\b(?:if|unless|except|provided|only when|only if|depending on)\b.{3,90})", re.I)


def _write_sentence(best: Found, question: Question, asked: Asked | None, ranked: list[Found], shelves: list[Shelf], reply: Reply) -> None:
    unit, units = best.unit, _around(best, shelves)
    text = plain(unit.text)
    joined = unit.kind == "item" and re.search(r"\b(?:if|when|to|you|that|must|for|are|is|can|by|with|be|who|because|unless|cannot|not)\s*:$", plain(unit.lead))
    if joined:  # "You cannot use this service if:" + "you're outside the UK"
        text = f"{plain(unit.lead).rstrip(' :')} {text[0].lower() + text[1:]}"
    span = answer_span(unit, question, text) if question.wants else None
    value = text[span[0]:span[1]].strip(" ,.;:") if span else ""
    if best.asked:
        return _write_section_answer(best, units, question, reply)

    if asked and asked.wh == "how" and asked.verb == "die" and (cause := re.search(r"\b(?:of|from) ((?:an? |the )?(?!the \d)[a-z][\w-]+(?: [\w-]+){0,2})(?=[,.;]| (?:likely|after|in|at|on|caused|following)\b|$)", text)):
        value, span = cause.group(1), (*cause.span(1), "cause")
    wanted = _asked_words(question)
    key = frozenset(form for term in question.terms if asked and asked.verb and term.word in (asked.verb, asked.verb + "s") for form in term.forms)
    short = shorten(text, wanted, value, key=key, examples=question.kind == "list")
    said = ""
    if asked and asked.wh == "where":
        said = _where(text, asked)
    elif value and asked:
        # The question turned round, unless the sentence offers several answers that need telling apart.
        kind = SHAPES.get(span[2])
        rivals = {match.group().strip() for match in kind.finditer(text)} if kind and span[2] not in ("person", "name", "place", "condition", "reason") else set()
        if span[2] == "date" and re.search(rf"{re.escape(value)}\s?[–-]\s?\w|\w\s?[–-]\s?{re.escape(value)}", text):
            rivals = set()  # one end of "(1 September 1939 – 2 September 1945)", already told apart
        # A rule that holds only "for long texts" or "if you apply by post" is never restated without saying so.
        limited = _LIMITED.search(text) and not (set(words(_LIMITED.search(text).group(0))) <= _asked_words(question) | {value.lower()})
        # "Commissioned in 1631, to be built in memory of…" doesn't say it was built in 1631.
        planned = asked.verb and re.search(rf"\bto be {re.escape(asked.verb)}\b", text, re.I) and asked.aux in ("was", "were", "did")
        if (len(rivals) < 2 or len(short.split()) > 24) and not limited and not planned and _same_subject(best, asked, text, question):
            said = state(asked, _qualified(text, value) if span[2] in ("number", "duration", "money", "percent", "measure") else value, span[2]) or ""
        if len(short.split()) <= 12 and best.about >= 0.7 and not re.match(r"(?:it|they|he|she|this)\b", short, re.I):
            said = ""  # the document already says it simply
    if not said:
        said = _yes_or_no(question, asked, best, short) or _named(short, best.stands_for)
        if value and span[2] not in ("reason", "condition"):
            said = _mark(said, _qualified(said, value) if _qualified(said, value) in said else value)
    said = _cased(said, best.hit.row["text"])
    if not _faithful(said, text, question.text):
        said = _mark(sentence(text), value)
    start = unit.start
    unclear = re.match(r"(?:It|They)\b(?! (?:costs?|takes?))", said) and not best.stands_for
    if (unclear or re.match(r"(?:This|These|That|Those|Such)\b", said)) and units.index(unit) and units[units.index(unit) - 1].block == unit.block:
        earlier = units[units.index(unit) - 1]
        said, start = f"{shorten(plain(earlier.text), wanted)} {said}", earlier.start
    famed = re.search(r"\b(?:best |well |widely |mainly |chiefly )?(?:known|famous|renowned|noted|celebrated|remembered) for ([^.;]{5,160})", text, re.I) if _FAMED.search(question.text) else None
    if famed and (person := re.search(r"\b(?:is|was|are|were)\s+(.+?)(?:\s+(?:famous|known|remembered|renowned|important)\b)", question.text, re.I)):
        about = subject_of(text)[0].split(",")[0] or person.group(1)
        said = _cased(sentence(f"{about} is best known for **{shorten(famed.group(1), limit=18).rstrip('.')[0].lower() + shorten(famed.group(1), limit=18).rstrip('.')[1:]}**"), text)
    elif question.kind == "why" and not SHAPES["reason"].search(text):
        said = f"The document doesn't give a reason. What it does say: {said[0].lower() + said[1:] if re.match(r'(?:The|A|An|In|It)\b', said) else said}"
    lead_in = "" if joined else unit.lead if unit.kind in ("line", "item") and unit.lead.endswith(":") and len(unit.order) < 9 else ""
    if lead_in and not re.match(r".*\*\*", said) and len(plain(lead_in).split()) < 14:
        said = sentence(f"{plain(lead_in).rstrip(':')}: {said[0].lower() + said[1:]}")
    block, owner = _what_follows(unit, units, best.hit, shelves)
    if block and owner is not best.hit:
        reply.add(f"{said.rstrip('.')}: {reply.cite(best.hit, start, unit.end)}")
        reply.add(f"{_listing(block, question)} {reply.cite(owner, block[0].start, block[-1].end)}")
        return
    reply.add(f"{said.rstrip('.') + ':' if block else said} {reply.cite(best.hit, start, (block[-1] if block else unit).end)}")
    if block:
        reply.add(_listing(block, question))
    whole = _whole(unit, units)
    if len(plain(whole).split()) > len(plain(said).split()) + 7:
        reply.add_more(f"{whole} {reply.cite(best.hit, start, unit.end)}")
    _also(best, question, ranked, shelves, reply)


def _write_section_answer(best: Found, units: list[Unit], question: Question, reply: Reply) -> None:
    """The document asks this very question itself: its own answer, shortened."""
    place = units.index(best.unit)
    first = last = place
    lead = best.unit.lead
    while first and units[first - 1].lead == lead and lead and not units[first - 1].is_question:
        first -= 1
    while last + 1 < len(units) and units[last + 1].lead == lead and not units[last + 1].is_question:
        last += 1
    part = [unit for unit in units[first:last + 1] if re.search(r"[^\W\d_]", unit.text) and not NOISE.match(plain(unit.text))] or [best.unit]
    mark = reply.cite(best.hit, part[0].start, part[-1].end)
    if len(part) > 1 and all(unit.kind in ("item", "line") for unit in part):
        reply.add(f"{_listing(part, question)} {mark}")
        return
    wanted = _asked_words(question)
    said = [shorten(plain(unit.text), wanted, limit=26) for unit in part if unit.kind == "sentence" or len(unit.order) > 3][:4]
    kept: list[str] = []
    for text in said:
        if kept and sum(len(other.split()) for other in kept) + len(text.split()) > 34:
            break
        kept.append(text)
    reply.add(f"{' '.join(kept)} {mark}")
    if len(part) > len(kept):
        reply.add_more(" ".join(_shown(unit.text) for unit in part[:8]) + f" {mark}")


def _also(best: Found, question: Question, ranked: list[Found], shelves: list[Shelf], reply: Reply) -> None:
    """One or two more passages that bear on it, kept out of sight until asked for."""
    said = set(best.unit.words)
    for item in ranked[1:14]:
        if len(reply.more) >= 3 or item.score < best.score * 0.8 or item.covered < SURE:
            break
        unit = item.unit
        if unit.kind in ("row", "code") or unit.text.endswith(":") or len(unit.order) < 5 or len(unit.words & said) > 0.7 * len(unit.words):
            continue
        reply.add_more(f"{_whole(unit, _around(item, shelves))} {reply.cite(item.hit, unit.start, unit.end)}")
        said |= unit.words


_PLACED = re.compile(
    r"\b(?:native to|found (?:only |mainly |mostly )?(?:in|at|on|across|throughout)|occurs? (?:in|across|throughout)|lives? (?:in|on|across)|inhabits?|"
    r"located (?:in|at|on|near)|situated (?:in|at|on|near)|based (?:in|at)|distributed (?:in|across|throughout)|restricted to|"
    r"ranges? (?:across|throughout|over)|originat\w+ (?:in|from)|born (?:in|at)|died (?:in|at)|held (?:in|at)|takes? place (?:in|at)|launched from|grown in|headquartered in|lies (?:in|on))\s+"
    r"((?:[^,.;()]|,(?= [A-Z]))+)")


def _where(text: str, asked: Asked) -> str:
    match = _PLACED.search(bare(text))
    if not match:
        return ""
    there = re.split(r"\s(?:where|which|that|who|and (?:is|was|it|has|have|are|were)|because|since|with|from|until|between|as|to|for|when|by|on \d)\b", match.group(1))[0].strip()
    if not 0 < len(there.split()) <= 14:
        return ""
    before = re.search(r"\b(in|at|on|near|across|throughout|from)\s+$", text[:text.find(match.group(1))] or "")
    return state(asked, f"{before.group(1) if before else 'in'} {there}", "place") or ""


def _yes_or_no(question: Question, asked: Asked | None, best: Found, said: str) -> str:
    """"Yes" or "No" only when the sentence is squarely about the same thing and says all of it."""
    if not asked or asked.wh or not asked.aux or best.own < 0.9:
        return ""
    opening, rest = subject_of(said)
    yours = re.fullmatch(r"(?:i|we|you)", asked.subject, re.I)
    held_by = frozenset(words(re.split(r"\s(?:of|in|on|for|from|with)\s", opening)[0]))
    asked_about = frozenset(words(asked.subject))
    same = (best.about >= 0.95 and _refers(best.unit.text)) or bool(asked_about and asked_about <= held_by and len(held_by) <= len(asked_about) + 1) or (yours and re.match(r"(?:you|learners?|students?|employees?|workers?|applicants?|people|staff|anyone|visitors?|users?)\b", opening, re.I))
    if not same:
        return ""
    opposite = r"\b(?:not|never|no longer|cannot|can't|isn't|aren't|don't|doesn't|won't|must not|may not|n't)\b"
    held, denied = said, re.search(opposite, " ".join(rest[:6]), re.I)
    # "Although it was claimed he was engaged, Newton never married": a "never" anywhere else leaves it to the reader.
    if not denied and re.search(opposite + r"|\b(?:although|though|claimed|alleged|rumou?red|without|hardly|rarely)\b", held, re.I):
        return ""
    # "You can be fined" isn't a yes to "can I drive without one".
    if re.match(r"(?:can|may|could)$", asked.aux) and not denied:
        allowed = re.search(r"\b(?:can|may|could)\s+(?:also\s|still\s|usually\s|only\s)?([a-z]+)", held)
        if not allowed or stem(allowed.group(1)) != stem(asked.verb):
            return ""
    if re.search(r"\b(?:without|not|never|no|avoid|stop)\b|n't", question.text, re.I) or (re.search(r"\b(?:if|unless|except|only|some|sometimes|depends|usually|may)\b", held, re.I) and not denied):
        return ""
    return f"{'No' if denied else 'Yes'}. {_named(said, best.stands_for)}"


# ── What something is ───────────────────────────────────────────────────

def _refers(text: str) -> bool:
    return bool(re.match(r"(?:it|they|he|she|this|these)\b", text, re.I))


def _opens_on(subject: list[Term], shelves: list[Shelf], question: Question, reply: Reply) -> bool:
    """How the section called "Smart contracts" begins, when nothing says outright what one is."""
    for shelf in shelves:
        for row in sorted(shelf.rows, key=lambda row: (shelf.documents[row["document_id"]]["ordinal"], row["ordinal"])):
            units = units_of(shelf, row)
            for place, unit in enumerate(units):
                # "Salt Satyagraha (Salt March/Civil Disobedience Movement)" is three names for one thing.
                names = [frozenset(words(name)) for name in re.split(r"[()/]", unit.section) if name.strip()]
                if not any(len(name) <= len(subject) + 1 and all(term.credit(name) >= 0.9 for term in subject) for name in names) or (place and units[place - 1].section == unit.section):
                    continue
                if not (place or row["text"].lstrip().startswith("#")):
                    continue  # carried on from an earlier passage
                told = [other for other in units[place:] if other.section == unit.section and other.kind == "sentence" and len(other.order) > 4
                        and not other.is_question and not NOISE.match(plain(other.text))][:10]
                phrase = " ".join(term.word for term in subject)
                begin = next((i for i, other in enumerate(told) if phrase in plain(other.text).lower()), 0)
                begin -= bool(begin and re.match(r"(?:this|it|they|these|he|she)\b", plain(told[begin].text), re.I))
                told = told[begin:begin + 3]
                if not told or not any(term.credit(told[0].words) >= 0.8 for term in subject):
                    continue
                hit = Hit(row, shelf.documents[row["document_id"]])
                count = 2 if len(told) > 1 and (len(told[0].order) < 9 or phrase not in plain(told[0].text).lower()) else 1
                said = " ".join(shorten(plain(other.text), _asked_words(question), limit=26) for other in told[:count])
                reply.add(f"{said} {reply.cite(hit, told[0].start, told[count - 1].end)}")
                reply.add_more(f"{' '.join(_shown(other.text) for other in told)} {reply.cite(hit, told[0].start, told[-1].end)}")
                return True
    return False


def _spell_out(named: str, spelled: str, ranked: list[Found], reply: Reply) -> bool:
    if not ranked:
        return False
    source = next((item for item in ranked if spelled.lower() in plain(item.unit.text).lower()), ranked[0])
    reply.add(f"{named.upper() if len(named) < 7 else named} stands for **{spelled}**. {reply.cite(source.hit, source.unit.start, source.unit.end)}")
    reply.add_more(f"{_shown(source.unit.text)} {reply.cite(source.hit, source.unit.start, source.unit.end)}")
    return True


def _define(question: Question, asked: Asked | None, ranked: list[Found], shelves: list[Shelf], reply: Reply) -> bool:
    named = asked.subject if asked and asked.subject and not asked.verb and asked.wh in ("what", "who") else re.sub(
        r"^(?:.*\babout|.*?\b(?:explain|describe|define|definition of|meaning of|what does|mean by|is meant by))\s+", "", question.text.strip(" ?.!"), flags=re.I)
    named = re.sub(r"\s+(?:mean|stand for|refer to)$", "", named, flags=re.I).strip()
    subject = [term for term in question.terms if term.weight >= 0.5 and not term.implied and not (asked and asked.verb == "stand" and term.word.startswith("stand"))]
    if not named or not subject or len(named.split()) > 6:
        return False

    spelled = next((shelf.spelled[term.word] for shelf in shelves for term in subject if len(subject) == 1 and term.word in shelf.spelled), "")
    if spelled and re.search(r"\bstands? for\b|\bshort for\b|\bfull (?:form|name)\b|\bacronym\b", question.text, re.I):
        return _spell_out(named, spelled, ranked, reply)
    if asked and asked.verb == "stand" and len(subject) == 1:  # "Deoxyribonucleic acid (…; DNA) is"
        for item in ranked:
            full = re.match(rf"([A-Z][\w'’-]+(?: [\w'’-]+){{0,5}})\s*\((?:[^()]*\W)?{re.escape(subject[0].word.upper())}\W", plain(item.unit.text))
            if full:
                return _spell_out(subject[0].word, full.group(1), [item], reply)
    options = []
    called = re.sub(r"(?:\\ |\\-|-| )", "[- ]", re.escape(re.sub(r"^(?:the|an?) ", "", named, flags=re.I)))
    subject_words = frozenset(next(iter(term.forms)) for term in subject)
    for item in ranked:
        if item.unit.kind in ("row", "code") or item.covered < SURE:
            continue
        text = bare(plain(item.unit.text))
        opening, rest = subject_of(text)
        introduced = re.search(rf"\b(?:propose|present|introduce|describe|develop|created?|is|are)\s(an?\s[^,]{{5,80}}),\s(?:the\s|called\s|an?\s)?{re.escape(re.sub(r'^(?:the|an?) ', '', named, flags=re.I))}\b(,\s[^.;]{{5,110}})?", text, re.I)
        defined = re.search(rf"\bdefined? (?:an?\s|the\s)?{called}\s(?:as|to be|to mean)\s(.{{5,}})", text, re.I)
        bracketed = re.search(r"((?:[^.;]|\.(?=\d)){8,}?)\s*\((?:also |sometimes |commonly )?(?:known as|called|or)\s+([^)]*)\)", plain(item.unit.text))
        flipped = re.search(r"^(.{12,}?)(?:\s(?:is|are|was|were)|\s[-–—]|,)\s(?:known as|called|termed|referred to as)\s(?:an?\s|the\s)?[‘'\"“]?([\w -]{2,40}?)[’'\"”]?(?:[.,;]|$)", text)
        labelled = re.match(r"([^:–]{2,60}?)\s*(?::|\s–|\s-)\s+(\S.{8,})", text)
        # "The hyperinflation in Venezuela is…" is one case of it, not what it is.
        narrower = re.search(r"\s(?:in|of|at|on|from|for|with|during)\s", opening) and not re.search(r"\s(?:in|of|at|on|from|for|with|during)\s", named)
        if item.about >= 0.95 and not narrower and rest and re.match(r"(?:is|are|was|were|means|refers|stands|describes)$", rest[0], re.I):
            what = definition(text, named) if not _refers(text) else None
            solid = re.match(r"(?:an?|the|any|one|when|where|how)\b|\S+['’]s?\s", what or "") or (rest[0].lower() in ("are", "were") and not re.match(
                r"(?:held|made|found|used|known|given|kept|built|seen|\w+ed)\b", what or "", re.I))
            if what and solid and not subject_words <= frozenset(words(what)) and not re.match(r"(?i:also|something|a (?:thing|topic|matter|subject)\b)|(?:born|best known|a notable|an example|an? \w+ example|one of|not|often|also|usually|sometimes|\w+ed\b|\w+ly\b|able|due|limited|near|in|on|at|home|bounded|bordered|located|part|known|considered|divided|available|subject|used|important|common|now|still|one of the most)\b", what):
                options.append((item.score + 0.3 + (0.2 if re.match(r"(?:an?|the|any|one|when|where)\b", what) else 0), item, opening, rest[0], what))
        elif item.about >= 0.7 and rest and re.match(r"(?:consists?|comprises?|involves?|describes|means)$", rest[0], re.I):
            options.append((item.score - 0.05, item, "", "", shorten(text, limit=24)))
        elif flipped and all(term.credit(frozenset(words(flipped.group(2)))) >= 0.8 for term in subject) and len(
                words(flipped.group(2))) <= len(subject) and not re.match(r"(?:this|it|these|that|they|such)\b", flipped.group(1), re.I):
            options.append((item.score + 0.15, item, named, "is", shorten(flipped.group(1), limit=22).rstrip(".")))
        elif defined:
            options.append((item.score + 0.3, item, named, "is", shorten(defined.group(1), limit=22).rstrip(".")))
        elif introduced:
            options.append((item.score + 0.25, item, named, "is", shorten(introduced.group(1) + (introduced.group(2) or ""), limit=22).rstrip(".")))
        elif bracketed and any(len(name) <= len(subject) and all(term.credit(name) >= 0.8 for term in subject) for name in (
                frozenset(words(re.sub(r"\b(?:entitlement|scheme|system|method|process|rule|service|program(?:me)?)\b", "", part))) for part in re.split(r",\s|\sor\s", bracketed.group(2)))):
            what = re.sub(r"^.*\b(?:to|is|are|have|get|receive|called)\s(?=\S+\s\S)", "", bracketed.group(1))
            options.append((item.score + 0.2, item, named, "is", shorten(what, limit=22).rstrip(".")))
        elif aside := re.search(rf"(?:^|\b(?:the|an?|called|of)\s){called}[’'\"”]?\s[-–—]\s((?:an?|the)\s[^.;]{{8,110}})", re.sub(r"(?<!\w)[‘’'“”\"]|[‘’'“”\"](?!\w)", "", text), re.I):
            options.append((item.score + 0.3, item, named, "is", shorten(aside.group(1), limit=22).rstrip(".")))
        elif re.search(rf"\b(?:called|known as|termed)\s(?:the\s|an?\s)?[‘'\"“]?{called}[’'\"”]?(?:[.,;:)]|$|\s(?:and|or|is|are|which|that|because|when)\b)", text, re.I):
            options.append((item.score + 0.1, item, "", "", shorten(text, _asked_words(question), limit=26)))
        elif labelled and (labelled.group(2)[0].isupper() or not re.search(r":\s", text[:len(labelled.group(1)) + 3])) and all(term.credit(frozenset(words(labelled.group(1)))) >= 0.8 for term in subject) and len(words(labelled.group(1))) <= len(subject):
            options.append((item.score + 0.1, item, labelled.group(1).strip(), ":", shorten(labelled.group(2), limit=24)))
    full = [option for option in options if option[3] and option[1].about >= 0.95 and re.match(r"(?:an?|the|any|one|when)\b", option[4])]
    if full:  # the first time a document says what something is, it says it best
        first = min(full, key=lambda option: (option[1].hit.document["ordinal"], option[1].hit.row["ordinal"], option[1].unit.start))
        options = [(option[0] + 0.15 if option is first else option[0], *option[1:]) for option in options]
    if spelled and not any(re.match(r"(?:an?|the)\b", option[4]) and option[3] for option in options):
        options = []
    if not options:
        if spelled and _spell_out(named, spelled, ranked, reply):
            return True
        telling = next((item for item in ranked[:3] if item.covered >= SURE and item.about >= 0.95 and item.unit.kind != "row"), None)
        if telling or not ranked or not all(_known(term, shelves) for term in subject) or question.kind != "define" or not (
                asked and asked.wh == "what" and asked.verb in ("", "mean", "stand")):
            return False
        if _opens_on(subject, shelves, question, reply):
            return True
        best = ranked[0]
        if best.unit.kind == "row" or best.covered < SURE or not (
                NOISE.match(plain(best.unit.text)) or best.score < 0.75 or (len(named.split()) <= 3 and not re.search(r"\b(?:of|for|in|on|to)\b", named) and best.about < 0.95)):
            return False
        reply.add(f"The documents mention {_cased(named, best.hit.row['text'])}, but don't explain what it is.")
        reply.add_more(f"{_shown(best.unit.text)} {reply.cite(best.hit, best.unit.start, best.unit.end)}")
        return True
    _, best, opening, verb, what = max(options, key=lambda option: option[0])
    source = best.hit.row["text"]
    if not verb:
        said = _named(what, best.stands_for)
        around = _around(best, shelves)
        earlier = around[around.index(best.unit) - 1] if around.index(best.unit) else None
        if _refers(said) and earlier and earlier.block == best.unit.block:
            said = f"{shorten(plain(earlier.text), limit=24)} {said}"
    elif verb == ":":
        what = what[0].lower() + what[1:] if re.match(r"(?:The|A|An|In|When|Where)\b", what) else what
        said = f"{sentence(_cased(named, source))[:-1]}: {what}" if not re.match(r"(?:the|a|an) \w+ (?:is|are|has|can)\b", what) else f"In {_cased(named, source)}, {what}"
    else:
        # In the question's own words where its article fits: "a lion", rather than the document's "the lion".
        name = _cased(named, source) if re.match(r"an?\s", named, re.I) and verb.lower() in ("is", "was") else opening.split(",")[0] or named
        if re.fullmatch(r"(?:the )?" + re.escape(named), name, re.I) and not re.match(r"the\s", named, re.I) and not name.lower().startswith("the "):
            name = _cased(named, source) if name.islower() else name
        if len(subject) == 1 and re.search(rf"\W{re.escape(subject[0].word.upper())}\)", plain(best.unit.text)) and not subject[0].credit(frozenset(words(name))) >= 0.95:
            name = named.upper() if len(named) < 7 else named  # they asked about "DNA", so it's "DNA is…"
        what = what[0].lower() + what[1:] if re.match(r"(?:[A-Z][a-z]+ing|You|They|We|Your|A|An|The|Any)\b", what) else what
        what = f"when {what}" if re.match(r"(?:you|they|we|your)\b", what) else what
        said = f"{sentence(name).rstrip('.')} {verb.lower()} **{what}**." if len(what) <= 70 else sentence(f"{name} {verb.lower()} {what}")
    if not _faithful(said, best.hit.row["text"], question.text):
        said = sentence(plain(best.unit.text))
    reply.add(f"{said} {reply.cite(best.hit, best.unit.start, best.unit.end)}")
    units = _around(best, shelves)
    place = units.index(best.unit)
    whole = _shown(best.unit.text)
    if place + 1 < len(units) and units[place + 1].block == best.unit.block and len(whole) < 420:
        whole += " " + _shown(units[place + 1].text)
    reply.add_more(f"{whole} {reply.cite(best.hit, best.unit.start, best.unit.end)}")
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
    opening = [unit for unit in part if unit.kind == "sentence"][:2] if part[0].kind == "sentence" else []
    group = next((unit for unit in part if unit.kind in ("row", "item", "line")), None)
    block = [unit for unit in part if group and unit.block == group.block]
    owner = hit
    if opening and opening[-1].text.rstrip().endswith(":") and len(block) < 2:  # what it introduces fell into the next passage
        shelf = next(shelf for shelf in shelves if hit.document["id"] in shelf.documents)
        after = next((row for row in shelf.rows if row["document_id"] == hit.document["id"] and row["ordinal"] == hit.row["ordinal"] + 1), None)
        rest = units_of(shelf, after) if after else []
        block = [unit for unit in rest if unit.block == rest[0].block and unit.kind in ("row", "item", "line")]
        owner = Hit(after, hit.document) if after else hit
    block = block if len(block) > 1 else []
    if not opening and not block:
        return False
    if opening:
        # Before a list, one sentence is enough: the one that leads into it, or the first.
        told = [next((unit for unit in opening if unit.text.rstrip().endswith(":")), opening[0])] if block else opening
        reply.add(" ".join(shorten(plain(unit.text), limit=26) for unit in told) + f" {reply.cite(hit, told[0].start, told[-1].end)}")
        full = " ".join(_shown(unit.text) for unit in part if unit.kind == "sentence")[:900]
        if len(full.split()) > 40:
            reply.add_more(f"{full} {reply.cite(hit, opening[0].start, opening[-1].end)}")
    if block:
        reply.add(f"{_listing(block, None)}{chr(10) * 2 if block[0].kind == 'row' else ' '}{reply.cite(owner, block[0].start, block[-1].end)}")
    return True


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
        wanted = re.search(SHAPES["contact"], shown) if question.wants[:1] == ("contact",) else None
        # A line of nothing but names, below the title.
        people = re.sub(r"\S+@\S+|(?:https?://|www\.)\S+", "", plain(shown)).strip()
        named = count and re.fullmatch(r"(?:[A-Z][\w'’.-]+(?:\s[A-Z][\w'’.-]*){1,3}[\d*†‡∗,\s]*(?:and\s|&\s)?)+", people) and not (
            set(words(people)) <= title)
        if wanted or (question.wants[:1] != ("contact",) and (labelled or named)):
            text = wanted.group() if wanted else labelled.group(1) if labelled else people
            reply.add(f"**{text.strip(' *,')}** {reply.cite(hit, start, start + len(line))}")
            return True
    if question.wants[:1] == ("person",):
        for row in shelf.rows:
            signed = re.search(r"Author(?:['’]s|s['’]?)? Address(?:es)?:?\s*\n+\s*([A-Z][\w.'’-]+(?: [A-Z][\w.'’-]+){1,3})", row["text"])
            if signed and row["document_id"] == hit.document["id"]:
                reply.add(f"**{signed.group(1)}** {reply.cite(Hit(row, hit.document), *signed.span(1))}")
                return True
    return False


# ── Lists ───────────────────────────────────────────────────────────────

def _around(item: Found, shelves: list[Shelf]) -> list[Unit]:
    return units_of(next(shelf for shelf in shelves if item.hit.document["id"] in shelf.documents), item.hit.row)


def _what_follows(unit: Unit, units: list[Unit], hit: Hit, shelves: list[Shelf]) -> tuple[list[Unit], Hit]:
    """A sentence that ends in a colon is only half an answer without what comes after it, even in the next passage."""
    place = units.index(unit)
    if not unit.text.rstrip().endswith(":"):
        return [], hit
    if place + 1 < len(units):
        block = [other for other in units[place + 1:] if other.block == units[place + 1].block]
        return (block if block[0].kind != "code" else []), hit
    shelf = next(shelf for shelf in shelves if hit.document["id"] in shelf.documents)
    after = next((row for row in shelf.rows if row["document_id"] == hit.document["id"] and row["ordinal"] == hit.row["ordinal"] + 1), None)
    rest = units_of(shelf, after) if after else []
    block = [other for other in rest if other.block == rest[0].block and other.kind in ("item", "line", "row")]
    return block, Hit(after, hit.document) if block else hit


def _entry(text: str, wanted: frozenset[str], limit: int) -> str:
    """"Supervised learning: The computer is presented with…" keeps its name and a short explanation."""
    text = plain(text)
    if len(text.split()) <= 6 and len(bare(text).split()) < 2:
        return text  # the brackets are the whole point: "b (single lowercase letter)"
    match = re.match(r"([^:.]{2,60}?)(?::| –| —)\s+(\S.*)", text)
    if match and match.group(1).count("(") == match.group(1).count(")") and len(match.group(1).split()) <= 8 and not re.search(r"https?$", match.group(1)):
        first = re.split(r"(?<=[a-z)][.!?])\s+(?=[A-Z])", match.group(2))[0]
        return f"**{match.group(1).strip()}**: {shorten(first, wanted, limit=limit)}"
    first = re.split(r"(?<=[a-z)][.!?])\s+(?=[A-Z])", text)[0]
    short = shorten(first, wanted, limit=limit + 4)
    return short.rstrip(".") if len(short.split()) < 9 and not first.rstrip().endswith(".") else short


def _listing(block: list[Unit], question: Question | None) -> str:
    """The entries of a list, each cut to its point, or a table."""
    block = _numbered(block)
    if block[0].kind == "row":
        return _markdown_table(block[0].header, [unit.cells for unit in block[:12]])
    steps = block[0].numbered
    entries = [unit for unit in block if re.search(r"[^\W\d_]", unit.text)]
    longest = 12 if steps else LONGEST_LIST
    wanted = _asked_words(question) if question else frozenset()
    said = [_shown(_entry(unit.text, wanted, 14)) for unit in entries[:longest]]
    names = [plain(unit.text).split()[0] for unit in entries[:longest]]
    if any(re.search(r"\w_\w|^[a-z]+[A-Z]", name) for name in names):  # "lower_case, mixedCase": names in code keep the capitals they have
        said = [plain(unit.text)[0] + line[1:] if line[:1].isalpha() else line for unit, line in zip(entries, said, strict=False)]
    else:
        said = [re.sub(r"^(\**)([a-z])(?![A-Z])", lambda match: match.group(1) + match.group(2).upper(), line) for line in said]
    lines = [f"{f'{i}.' if steps else '-'} {line}" for i, line in enumerate(said, 1)]
    if len(entries) > longest:
        lines.append(f"- and {len(entries) - longest} more")
    return "\n".join(lines)


def _write_list(best: Found | None, question: Question, hits: list[Hit], shelves: list[Shelf], reply: Reply) -> bool:
    """Shows a whole list when the question is about the list rather than one entry in it."""
    if question.kind != "list":
        if not best:
            return False
        units = _around(best, shelves)
        at = units.index(best.unit)
        introduces = best.unit.text.rstrip().endswith(":") and at + 1 < len(units)
        block = [unit for unit in units if unit.block == (units[at + 1] if introduces else best.unit).block]
        if len(block) < 2 or block[0].kind not in ("item", "line"):
            return False
        # Several entries each give a figure, one for every case: "£1,570 in London", "£1,203 outside London".
        kind = SHAPES.get(question.wants[0]) if question.wants and best.fits else None
        def about(unit: Unit) -> set[str]:
            return {term.word for term in question.terms if term.weight >= 0.5 and term.credit(unit.words) >= 0.8}
        alike = all(about(unit) == about(best.unit) for unit in block)
        if kind and best.unit.kind == "item" and not introduces and alike and sum(bool(kind.search(plain(unit.text))) for unit in block) > 1 and len(block) <= 6 and best.own < 0.9:
            _show_list(block, best.hit, question, reply)
            return True
        # The entry matched only through its lead-in, so the lead-in's whole list is the answer.
        through_lead = best.own < 0.5 * best.covered and not best.fits and question.kind != "define"
        if not (introduces or (question.kind == "how" and block[0].numbered) or through_lead):
            return False
        _show_list(block, best.hit, question, reply)
        return True

    subject = [(term, term.weight * value) for term, value in zip(question.terms, rarities(shelves, question.terms), strict=True)]
    whole = sum(weight for _, weight in subject) or 1
    focus = counted(question.unit) if question.unit else set()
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
            fit += (0.14 if counts else 0.1 if first.lead.endswith(":") else 0) + 0.04 * (first.kind == "item")
            if question.unit and re.fullmatch(r"types?|kinds?|sorts?|categories|forms|stages|levels|parts", question.unit) and first.lead:
                # "The material thrown out is of three types" isn't a list of types of volcano.
                opening = frozenset(words(subject_of(first.lead)[0]))
                named = [term for term, _ in subject if term.weight >= 0.5 and not term.type_word]
                if opening and named and not any(term.credit(opening | frozenset(words(first.lead.split(" of ")[-1])) if " of " in first.lead else opening) >= 0.8 for term in named):
                    fit -= 0.35
            if turned_away(first.lead, question.text):
                fit -= 0.35
            if re.search(r"\bwhat (?:to|should|do|can)\b.*\bdo\b", question.text, re.I) and re.match(r"what (?:to|you should) do\b", first.section, re.I):
                fit += 0.3
            if fit > value + 0.001:
                chosen, value = (block, hit), fit
    if not chosen or value < max(0.6, best.covered - 0.3 if best else 0):
        return False
    _show_list(chosen[0], chosen[1], question, reply)
    return True


def _numbered(block: list[Unit]) -> list[Unit]:
    """Numbered steps end where the numbers do. In a PDF the next paragraph can look like part of the list."""
    if not block or not block[0].numbered:
        return block
    return block[:next((place for place, unit in enumerate(block) if not unit.numbered), len(block))]


def _show_list(block: list[Unit], hit: Hit, question: Question, reply: Reply) -> None:
    block = _numbered(block)
    first = block[0]
    start = first.start
    if first.lead and not first.lead.endswith("?") and first.lead_start >= 0 and len(first.lead) < 320:
        start = first.lead_start
        lead = shorten(plain(first.lead).rstrip(":"), _asked_words(question), limit=22).rstrip(".")
        reply.add(f"{lead}: {reply.cite(hit, start, block[-1].end)}")
        reply.add(_listing(block, question))
        return
    reply.add(f"{_listing(block, question)} {reply.cite(hit, start, block[-1].end)}")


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


_NOUNISH = re.compile(r"(?!(?:born|died|known for|founded|opened|established|launched|named|released|written|directed)\b)(?!.*\b(?:is|are|was|were|how|what|when|who|required|do|does)\b).{2,60}$", re.I)


def _told_in(cell: str, question: Question, asked: Asked | None, identity: str) -> str:
    """The count in a long table cell, taken from the words after the verb that was asked about."""
    counting = "|".join(re.escape(word) for word in {question.unit, question.unit.rstrip("s")})
    counts = list(re.finditer(rf"\b\d[\d,]*\s(?:[\w-]+\s){{0,2}}(?:{counting})\b", cell, re.I))
    if not counts:
        return shorten(cell, limit=26)
    verb = next((match.end() for match in re.finditer(r"[\w'’-]+", cell) if asked and asked.verb and match.group().lower().startswith(asked.verb.lower())), -1)
    if verb < 0 and len({match.group() for match in counts}) > 1:
        return f"{identity}: {shorten(cell, limit=30)}"
    after = [match for match in counts if match.start() > verb] or counts
    return f"{identity}: **{after[0].group()}**."


def _write_row(best: Found, question: Question, asked: Asked | None, ranked: list[Found], shelves: list[Shelf], reply: Reply) -> bool:
    unit = best.unit
    cells, header = unit.cells, unit.header
    filled = [i for i, cell in enumerate(cells) if cell]
    mark = reply.cite(best.hit, unit.start, unit.end)
    source = best.hit.row["text"]
    # Columns that pick out this row ("Lisbon") rather than hold its answer.
    keys = {i for i in filled if any(term.weight >= 0.5 and term.credit(frozenset(words(plain(cells[i])))) >= 0.55 for term in question.terms)}

    def tell(label: str, identity: str, cell: str) -> str:
        """The cell as a sentence: the question turned round, or "The hotel limit for Oslo is 190 euros."."""
        people = [label for label in re.findall(r"\[([^\]]+)\]\(", cell) if re.fullmatch(r"[A-Z][\w'’.-]+(?: [A-Z][\w'’.-]+)+", label)]
        if question.wants[:1] == ("person",) and asked and people:
            return _cased(state(asked, " and ".join(people[:3]), "person") or f"**{' and '.join(people[:3])}**", source)
        if re.fullmatch(r"\s*\[[^\]]+\]\([^)]*\)(?:\s+\[[^\]]+\]\([^)]*\))+\s*", cell):
            cell = ", ".join(re.findall(r"\[([^\]]+)\]\(", cell))  # one link after another: "Hindi, English"
        cell = re.sub(r"\s*\d{1,3}°\d.*$", "", plain(cell)).strip()  # map coordinates
        probe = Unit("sentence", 0, len(cell), cell, frozenset(words(cell)), tuple(words(cell)), 0)
        span = answer_span(probe, question, cell) if question.wants else None
        value, want = (cell[span[0]:span[1]].strip(" ,"), span[2]) if span else (cell, "")
        if len(cell.split()) <= 6 and want not in ("date", "person", "name", "measure", "number") and not (set(words(cell)) & _asked_words(question)):
            value = cell
        if want == "number" and question.unit and not re.match(r"\W*\d", cell):
            value = cell
            if len(cell.split()) > 8:  # "Watch on 2 supported devices at a time": told as it stands, never as a sentence of ours
                return _told_in(cell, question, asked, identity)
        value = shorten(value, limit=20).rstrip(".") if len(value.split()) > 16 else value
        if asked and asked.wh == "where" and asked.aux in ("is", "are") and not asked.verb and len(cell) < 90 and not re.match(r"(?:in|at|on|near)\b", cell, re.I):
            value, want = f"in {cell}", "place"  # Location: Agra
        elif asked and asked.wh == "where" and (after := re.search(r"(?:\b\d{4}\b|\(aged \d+\))\s*(?:\([^)]*\)\s*)?([A-Z].{2,80})$", cell)):
            value, want = f"in {after.group(1).strip()}", "place"  # "7 November 1867 Warsaw, Poland"
        label = plain(label).strip(" :")
        if re.fullmatch(r"(?:\w+ed|built|written|made|sung|drawn) by", label, re.I) and asked:  # "Designed by"
            thing = asked.rest or asked.subject or plain(best.hit.document["title"]).split(" - ")[0]
            return sentence(f"{thing} {'were' if is_plural(thing) else 'was'} {label.lower()} **{value}**")
        said = state(asked, value, want) if asked else None
        if said:
            return _cased(said, source)
        if re.fullmatch(r"\w+ed|built|made|written", label, re.I) and asked and (thing := asked.subject or asked.rest):  # "Invented: 19th century"
            joined = f" in the **{value}**" if re.match(r"\d+(?:st|nd|rd|th) century", value) else f": **{value}**"
            return sentence(f"{thing} {'were' if is_plural(thing) else 'was'} {label.lower()}{joined}")
        if re.match(r"(?:how|what|when|where|why|who)\b", label, re.I):
            return shorten(cell, limit=26)
        if _NOUNISH.match(label) and len(value) < 90:
            lower = " ".join(word if re.search(r"[A-Z].*[A-Z]|\d", word) else word.lower() for word in label.split())
            verb = "are" if is_plural(label) else "is"
            return sentence(f"the {lower}{f' for {identity}' if identity else ''} {verb} **{value}**")
        return f"{label}{f' for {identity}' if identity else ''}: **{value}**" if len(value) < 90 else f"{label}{f' for {identity}' if identity else ''}: {value}"

    if question.kind == "list" and header:
        column, value = _column(question, header, shelves)
        rows = [other for other, _ in _whole_table(unit, best.hit, shelves)]
        about_row = any(term.weight == 1 and term.credit(frozenset(words(plain(cells[0])))) for term in question.terms)
        if column >= 0 and not about_row and len(rows) > 1:
            entries = list(dict.fromkeys(plain(row.cells[column]) for row in rows if column < len(row.cells) and row.cells[column]))
            reply.add("\n".join(f"- {entry}" for entry in entries[:12]) + f" {mark}")
            return True
    if not header and len(filled) == 2 and "(" in plain(cells[0]):  # "GDP (PPP)" and "GDP (nominal)" are different figures
        whose = bare(plain(cells[0]))
        alike = [item for item in ranked[:14] if item.unit.kind == "row" and item.hit is best.hit and bare(plain(item.unit.cells[0])) == whose and len(item.unit.cells) > 1]
        if len(alike) > 1:
            reply.add("\n".join(f"- {plain(item.unit.cells[0])}: **{bare(plain(item.unit.cells[1]))}**" for item in alike[:4]) + f" {mark}")
            return True
    if not header and len(filled) == 2:
        reply.add(f"{tell(cells[filled[0]], '', cells[filled[1]])} {mark}")
        return True
    name = next((i for i in sorted(keys)), filled[0])
    if header and asked and re.match(r"how (?:big|large|heavy)", asked.wh):  # length and weight, for each column
        sizes = [other for other, _ in _whole_table(unit, best.hit, shelves) if re.search(r"\b(?:length|weight|height|size|mass|long|tall|width)\b", plain(other.cells[0]), re.I)]
        if sizes:
            reply.add(_markdown_table(header, [other.cells for other in sizes[:4]]) + f"\n\n{mark}")
            return True
    if header:
        column, value = _column(question, header, shelves, keys if len(keys) < len(filled) else set())
        named = value / (sum(term.weight * rarity(shelves, term) for term in question.terms) or 1)
        fitting = [i for i in filled if i not in keys and question.wants and any(
            want in SHAPES and SHAPES[want].search(cells[i]) for want in question.wants[:2])]
        fitting = [i for i in filled if i != name] if len(filled) == 2 and question.unit and question.wants[:1] == ("number",) else fitting
        if (column < 0 or named < 0.12 or (fitting and column not in fitting)) and len(fitting) == 1:
            column, named = fitting[0], 1.0
        if column >= 0 and named >= 0.12 and column < len(cells) and cells[column]:
            identity = plain(cells[name]) if name != column else plain(cells[filled[0]])
            if question.wants[:1] in (("number",), ("measure",), ("money",), ("percent",)) and not re.search(r"\d", re.sub(r"\([^)]*\)", "", plain(cells[column]))):
                return False  # an amount was asked for, and this entry holds none
            reply.add(f"{tell(header[column], identity, cells[column])} {mark}")
            alike = [item for item in ranked[1:12] if item.unit.kind == "row" and item.unit.block == unit.block and item.hit is best.hit
                     and item.score > best.score - 0.03 and column < len(item.unit.cells) and item.unit.cells[column]]
            for item in alike[:3]:
                reply.add_more(f"{plain(header[column])} for {plain(item.unit.cells[name])}: {plain(item.unit.cells[column])} "
                               f"{reply.cite(item.hit, item.unit.start, item.unit.end)}")
            return True
    if question.wants[:1] in (("person",), ("date",), ("place",)) or (question.wants and not best.fits):
        return False  # a table with no column for what was asked
    same = [item.unit for item in ranked[:12] if item.unit.kind == "row" and item.unit.block == unit.block and item.hit is best.hit
            and item.score > best.score - 0.06]
    reply.add(_markdown_table(header or [""] * len(cells), [row.cells for row in same[:5]]) + f"\n\n{mark}")
    return True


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
        _, row, hit = (max if question.extreme > 0 else min)(valued, key=lambda entry: entry[0])
        top = _figure(row.cells[column])
        tied = [plain(other.cells[0]) for value, other, _ in valued if value == top]
        label = plain(header[column])
        label = label if re.match(r"[A-Z]{2}|\W", label) else label[:1].lower() + label[1:]
        reply.add(f"**{' and '.join(tied[:4])}** {'has' if len(tied) == 1 else 'have'} the {'highest' if question.extreme > 0 else 'lowest'} {label}: "
                  f"{plain(row.cells[column])}. {reply.cite(hit, row.start, row.end)}")
        ordered = sorted(valued, key=lambda entry: -entry[0] * question.extreme)
        reply.add_more(_markdown_table([header[0], header[column]], [[other.cells[0], other.cells[column]] for _, other, _ in ordered[:10]]))
        return True
    return _extreme_entry(question, shelves, ranked, reply)


def _extreme_entry(question: Question, shelves: list[Shelf], ranked: list[Found], reply: Reply) -> bool:
    """The same for a plain list: "Mobile: ₹149/month", "Basic: ₹199/month"."""
    kind = SHAPES.get((question.wants or ("money",))[0])
    for item in ranked[:30]:
        if item.unit.kind not in ("item", "line") or not kind:
            continue
        block = [unit for unit in _around(item, shelves) if unit.block == item.unit.block]
        entries = []
        for unit in block:
            match = re.match(r"([^:]{2,50}?)\s*(?::|–|-)\s+(.+)", plain(unit.text))
            amount = kind.search(match.group(2)) if match else None
            if amount and _figure(amount.group()) is not None:
                entries.append((_figure(amount.group()), match.group(1), match.group(2), unit))
        if len(entries) < 2 or len(entries) < len(block) * 0.7:
            continue
        _, name, value, unit = (max if question.extreme > 0 else min)(entries, key=lambda entry: entry[0])
        reply.add(f"**{name}** is the {'highest' if question.extreme > 0 else 'lowest'}, at {value.rstrip('.')}. {reply.cite(item.hit, unit.start, unit.end)}")
        reply.add_more("\n".join(f"- {name}: {value}" for _, name, value, _ in entries))
        return True
    return False


# ── Comparing ───────────────────────────────────────────────────────────

def _compare(question: Question, shelves: list[Shelf], reply: Reply) -> bool:
    """A line for each side, from the same place in the documents where possible."""
    side_words = [frozenset(words(side)) for side in question.sides]
    shared = [term for term in question.terms if term.weight == 1 and not any(term.credit(side) for side in side_words)]
    lines, more = [], []
    for side in question.sides:
        made = read_question(f"what is {side}" if not shared else side)[0]
        made.terms += [Term(term.word, 0.8, term.forms, term.phrases, term.name) for term in shared]
        part = Reply(citations=reply.citations)
        ranked, _, _, asked = look(made, shelves)
        names = [term for term in made.terms if term.weight == 1 and term not in shared]
        fair = [item for item in ranked if item.covered >= SURE and all(
            term.credit(item.unit.words | item.unit.heading | item.unit.lead_words) >= 0.5 for term in names)]
        if not fair:
            return False
        if shared or not _define(made, asked, ranked, shelves, part):
            made.kind = "fact"
            if fair[0].unit.kind == "row":
                _write_row(fair[0], made, None, fair, shelves, part)
            else:
                _write_sentence(fair[0], made, None, fair[:1], shelves, part)
        if not part.parts:
            return False
        said = re.sub(rf"^(?:In\s)?(?:an?\s|the\s)?{re.escape(side)}(?::|,)\s*", "", part.parts[0].replace("**", ""), flags=re.I)
        lines.append(f"- **{side[:1].upper() + side[1:]}**: {said[:1].upper() + said[1:]}")
        more += part.more[:1]
    reply.add("\n".join(lines))
    for text in more:
        reply.add_more(text)
    return True


# ── Nothing found ───────────────────────────────────────────────────────

def _not_found(question: Question, shelves: list[Shelf], reply: Reply) -> None:
    reply.found = False
    absent = [term.word for term in question.terms if term.weight == 1 and not term.implied and not _known(term, shelves)]
    named = " or ".join(f"“{word}”" for word in absent[:2])
    reply.add(f"The documents don't say.{f' Nothing in them mentions {named}.' if named else ''}")
    known = [term for term in question.terms if term.word not in absent]
    if not any(term.weight == 1 for term in known):
        return
    near = Question(question.text, "fact", (), known)
    ranked = [item for item in candidates(near, shelves, find(shelves, known)) if item.unit.kind != "code" and len(item.unit.order) > 3]
    if ranked and ranked[0].covered >= 0.6 and ranked[0].own >= 0.3:
        best = ranked[0]
        shown = " – ".join(plain(cell) for cell in best.unit.cells if cell) if best.unit.kind == "row" else _shown(best.unit.text)
        reply.add_more(f"The closest thing they cover: {shown} {reply.cite(best.hit, best.unit.start, best.unit.end)}")

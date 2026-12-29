"""Finds the sentence, list entry or table row that answers a question.

Sharing words isn't enough: "lions were hunted" says nothing about how lions hunt. So besides the words covered, a
sentence is judged on whether it is about the thing asked about, whether that thing is doing rather than being done to,
and whether it holds the kind of answer wanted.
"""
import re
from dataclasses import dataclass
from itertools import pairwise

from server.answering.grammar import _AUX, _DETERMINERS, _PREPOSITIONS, Asked, is_verb, take_apart
from server.answering.index import Hit, Shelf, find, prepare, rarities
from server.answering.language import STOP, bare, plain, stem, synonyms, words
from server.answering.question import Question, Term
from server.answering.units import Unit, units_of

STRICT = (("money",), ("percent",), ("contact",), ("number",), ("measure",), ("age",), ("name",))  # kinds of answer that are easy to recognise
SURE = 0.62  # share of the question that must be covered to answer it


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
    about: float = 0.0  # how squarely the sentence is about the thing asked about
    kind_of: str = ""  # which kind of answer it holds
    stands_for: str = ""  # what "it" or "they" at the start refers to


# ── What an answer looks like ───────────────────────────────────────────

_NUMBER_WORDS = "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|fifty|sixty|hundred|thousand|half|several"
_AMOUNT = rf"(?:\d{{1,3}}(?:[ \u00a0]\d{{3}})+(?!\d)|\d[\d,.]*\d|\d|{_NUMBER_WORDS})"
_COUNT = (r"(?:\d{1,3}(?:[ \u00a0]\d{3})+(?!\d)|\d[\d,.]*\d|\d|(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
          r"seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|hundred)\b)")
_RANGE = rf"{_AMOUNT}(?:\s?(?:-|–|to|or)\s?{_AMOUNT})?"
_SPAN = r"(?:second|minute|hour|day|week|fortnight|month|year|term|semester|quarter|decade|century|sec|min|hr|yr)s?"
_MONTHS = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
SHAPES = {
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
    "date": rf"\b(?:1\d|20)\d\d\s?[–-]\s?(?:1\d|20)\d\d\b(?![-–]\d)|\bwithin {_RANGE}\s(?:(?:working|calendar)\s)?{_SPAN}\b|\b{_RANGE}\s(?:(?:working|calendar)\s)?{_SPAN}\s(?:before|after|prior to|from|of)\b|\b\d{{1,2}}(?:st|nd|rd|th)?\s(?:of\s)?{_MONTHS}\b(?:,?\s\d{{4}})?(?:,?\s(?:at\s)?\d{{1,2}}:\d\d(?::\d\d)?(?:\s\w{{2,4}}\b)?)?"
            rf"|\b{_MONTHS}\s\d{{1,2}}(?:st|nd|rd|th)?\b(?:,?\s\d{{4}})?|\b{_MONTHS}\s\d{{4}}\b|\b(?:each|every|in|by|until|before|since|from)\s{_MONTHS}\b"
            r"|\b\d{4}-\d\d-\d\d\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b|\b(?:mon|tues|wednes|thurs|fri|satur|sun)days?\b"
            r"|\b\d{1,2}(?:[:.]\d\d)?\s?(?:am|pm|a\.m\.|p\.m\.)|\b\d{1,2}:\d\d\b|\b(?:in|since|by|until|from|during|around)\s(?:1[5-9]|20)\d\d\b|\b(?:1[5-9]|20)\d\d\b",
    "condition": r"\b(?:when|if|unless|whenever|as soon as|for any|(?:more|less|fewer) than \d|(?:over|within|after|before|until|under|at least) \d)[^,.;]{2,60}",
    "reason": r"\b(?:used (?:to|for)|serves? (?:to|as)|helps?(?: to)?|allows?|enables?|in order to|intended to|designed to|in (?:the )?memory of|in honou?r of|to commemorate|reasons? (?:for|why|was|is)|caused? by|causes? (?:of|include)|because|since (?:it|they|this|he|she|the \w+ (?:is|are|was|were|has|have))|results? (?:from|of)|triggered by|driven by|due to|owing to|so that|as a result|caused by|in order to|therefore|to avoid|to ensure|to prevent|led to|resulted in|which means)\b",
    "contact": r"[\w.+-]+@[\w-]+\.[\w.-]+\w|https?://[^\s)\]]+|(?<!\d)(?:\+?\d[\d ()-]{7,}\d)(?!\d)",
    "number": rf"(?:[≤≥<>~≈]\s?)?\b{_COUNT}(?:\s?(?:-|–|to|or)\s?{_COUNT})?(?:\s?(?:°\s?[CF]?|%|[kKMGcmµn]?(?:g|m|W|Hz|B|J|V|L|bit|b)\b|kg|km|mm|cm|nm|feet|ft|miles?|metres?|meters?|lakh|crore|million|billion))?",
    "measure": r"(?:[≤≥<>~≈]\s?)?\b\d[\d,.]*(?:\^[-−–]?\d+)?(?:\s?(?:-|–|to|by|×|x)\s?\d[\d,.]*(?:\^[-−–]?\d+)?)*\s?(?:km/h|mph|m/s|knots?|°\s?[CF]?|K\b|(?:sq\.? )?(?:kilo|centi|milli|nano)?(?:met(?:re|er)s?|gram(?:me)?s?)|"
               r"[kcmnµ]?m[²³23]?\b|k?g\b|tonnes?|tons?|lbs?\b|pounds|ounces|oz\b|feet|foot|ft\b|inch(?:es)?|in\b|miles?|mi\b|yards?|acres?|hectares?|"
               r"km/h|mph|m/s|knots?|[kKMGT]?(?:bytes?|bits?|B)\b|[kMG]?W\b|light.years?)",
    "place": rf"\b(?:in|at|near|inside|within|on|to(?=\s(?:the\s)?[A-Z]))\s(?!(?:the\s|early\s|late\s|mid-?\s?)*(?:\d|{_MONTHS}\b))(?:the\s)?(?:[A-Z][\w.-]+(?:\s(?:of\s|and\s|the\s)?[A-Z][\w.-]+)*|\w+(?:\s\w+)?)",
}
SHAPES = {name: re.compile(pattern, 0 if name in ("place", "number", "measure") else re.I) for name, pattern in SHAPES.items()}
_NAME = re.compile(r"\b(?:Dr|Mr|Mrs|Ms|Prof)\.?\s[A-Z][\w'’-]+(?:\s[A-Z][\w'’-]+)*"
                   r"|(?<![.!?]\s)(?<!^)\b[A-Z][\w'’.-]*(?:\s(?:of|the|de|van|von|bin|al|da)(?=\s[A-Z])|\s[A-Z][\w'’.-]*)+"
                   r"|^[A-Z][\w'’-]+(?:\s[A-Z][\w'’-]+)+|\b[A-Z]{3,}\b")
_ROLE = re.compile(r"\b(?:by|from|to|with|contact|ask|the|your|a|an)\s((?:[a-z-]+\s){0,2}(?:head|manager|director|officer|supervisor|department|office|team|committee|"
                   r"board|coordinator|administrator|secretary|president|minister|doctor|nurse|employer|teacher|dean|principal|chair|registrar|council|authority|agency)"
                   r"(?:\s(?:of|for)\s(?:the\s)?\w+(?:\s\w+)?)?)\b")


def answer_span(unit: Unit, question: Question, text: str) -> tuple[int, int, str] | None:
    """Where in `text` the thing asked for is: the amount, the date, the name."""
    asked = {word for term in question.terms for word in term.forms if term.forms[word] == 1}
    anchors = [match.start() for match in re.finditer(r"[^\W_]+(?:[.'’-][^\W_]+)*", text) if set(words(match.group())) & asked]
    links = [match.span() for match in re.finditer(r"\]\([^)]*\)", text)]

    want = ""

    def nearest(found: list[tuple[int, int]]) -> tuple[int, int] | None:
        found = [(a, b) for a, b in found if b > a and not any(x < b and a < y for x, y in links)]
        # Something already in the question isn't its answer: "what if I miss two check-ins?"
        fresh = [(a, b) for a, b in found if not set(words(text[a:b])) or not set(words(text[a:b])) <= asked]
        if not fresh:
            return None
        def away(span: tuple[int, int]) -> float:
            """How far the nearest of the question's words is. "Rover 26 kg": a figure belongs to the word before it."""
            bracketed = text[:span[0]].count("(") > text[:span[0]].count(")")
            bare = 60 if want == "date" and re.fullmatch(r"\d{4}", text[span[0]:span[1]]) else 0  # "in 1922 he won the 1921 prize"
            return bare + min(((span[0] - anchor) if anchor < span[0] else 4 * (anchor - span[0]) for anchor in anchors), default=0) + 90 * bracketed
        return min(fresh, key=lambda span: (away(span), span[0]))

    def ends() -> tuple[int, int, str] | None:
        """"(1 September 1939 – 2 September 1945)" holds two answers: when it started and when it ended."""
        day = rf"(?:\d{{1,2}}\s{_MONTHS}\s\d{{4}}|{_MONTHS}\s\d{{1,2}},?\s\d{{4}}|{_MONTHS}\s\d{{4}}|\b\d{{4}})"
        first = re.search(r"\b(?:start|began|begin|begun|commence|born|birth|open|launch)", question.text, re.I)
        last = re.search(r"\b(?:end|ended|over|finish|stop|die|died|death|close)", question.text, re.I)
        pair = re.search(rf"({day})\s?(?:–|-|to|until)\s?({day})", text, re.I) if bool(first) != bool(last) else None
        return (*pair.span(1 if first else 2), "date") if pair else None

    if question.wants[:1] == ("date",) and (one := ends()):
        return one
    for want in question.wants:
        if want in ("person", "name"):
            names = [match.span() for match in _NAME.finditer(text)]
            after = re.search(r"\bnamed (?:after|for|in honou?r of)\b", text)
            if after and "after" in question.text:
                names = [span for span in names if span[0] > after.start()][:1]
            for place, (_, end) in enumerate(names[:-1]):  # "Edmund Hillary and Tenzing Norgay" are one answer
                if re.fullmatch(r",?\s(?:and|&)\s", text[end:names[place + 1][0]]):
                    names[place] = names[place + 1] = (names[place][0], names[place + 1][1])
            roles = [match.span(1) for match in _ROLE.finditer(text)]
            span = nearest(names) or (nearest(roles) if want == "person" else None)
        elif want == "number" and question.wants[0] == "duration" and re.search(r"\btakes?\b", question.text):
            continue  # "how long does it take" wants a length of time and nothing else
        elif want == "number" and question.unit:
            counting = counted(question.unit) | {form for term in question.terms if term.weight >= 0.5 and question.unit in ("people", "persons")
                                                 for form, value in term.forms.items() if value >= 0.8}
            near = [match.span() for match in SHAPES["number"].finditer(text)
                    if not re.match(r"\s?(?:%|per ?cent)", text[match.end() - 1:]) and not match.group().endswith("%") and counting & set(words(" ".join(text[match.end():].split()[:3]) + " " + " ".join(text[:match.start()].split()[-2:])))]
            exact = [span for span in near if question.unit in ("people", "persons") and re.match(r"\s(?:people|persons|men|women|civilians|deaths)\b", text[span[1]:])]
            span = nearest(exact or near)
            if span:  # "142 credits" rather than a bare 142
                noun = re.match(r"\s(?:[\w-]+\s){0,2}?([\w-]+)", text[span[1]:])
                if noun and set(words(noun.group(1))) & counted(question.unit):
                    span = (span[0], span[1] + noun.end())
            if not span:
                continue  # a number of something else
        elif want == "duration" and question.unit and question.unit not in ("leave", "time"):
            span = nearest([match.span() for match in SHAPES["duration"].finditer(text)
                            if counted(question.unit) & set(words(re.sub(r"(?<=\d)(?=[a-z])", " ", match.group())))])
        else:
            span = nearest([match.span() for match in SHAPES[want].finditer(text) if want not in ("number", "measure") or (not re.fullmatch(
                r"(?:1[5-9]|20)\d\d", match.group()) and not re.match(rf"\s{_MONTHS}\b", text[match.end():], re.I))])  # a year or a day isn't an amount
            noun = re.match(r"\s([a-z]{3,})\b", text[span[1]:]) if span and want == "number" else None
            if noun and noun.group(1) not in STOP:
                span = (span[0], span[1] + noun.end())  # "79 characters"
        if span:
            return *span, want
    return None


def counted(noun: str) -> set[str]:
    """What is being counted, with its other names: hours, hrs."""
    forms = words(noun)[:1]
    return {*forms, *(word for form in forms for other in synonyms(form) if len(other) == 1 for word in other)}


# ── Scoring ─────────────────────────────────────────────────────────────

@dataclass(slots=True)
class Topic:
    """What the question is about, and what that thing does: lions, hunt."""
    terms: list[Term]
    action: Term | None
    active: bool  # the thing asked about is the one doing it
    bare: bool = False  # nothing narrows it down: "hyperinflation", not "hyperinflation in Venezuela"
    named: frozenset[str] = frozenset()  # every word of it, "type" in "type 2 diabetes" included
    head: str = ""  # the main word of what is asked about: "name" in "the Tibetan name for Everest"


# What an answer says instead of the question's own verb. "Where do lions live" is answered by "native to".
_SENSES = {
    ("where", "come"): "native originate origin cultivate grow", ("where", "live"): "native inhabit occur range habitat distribute restrict", ("where", "grow"): "native cultivate produce occur",
    ("how long", "live"): "lifespan longevity", ("what", "eat"): "prey feed diet consume food forage herbivore carnivore",
    ("how", "hunt"): "stalk ambush attack chase prey kill", ("how", "die"): "death cause assassinate kill murder", ("why", "die"): "death cause",
    ("how long", "take"): "duration time completion within", ("how", "work"): "function operate use allow", ("what", "do"): "work responsible duty role", ("how", "spread"): "transmit infect contagious",
}
# How the answer to some questions is nearly always put.
_SAYS = {
    ("what", "caus"): r"\b(?:caused by|due to|results? (?:from|of)|triggered by|driven by|because of|causes? (?:of \w+ )?(?:is|are|include)|leads? to)\b",
    ("what", "cause"): r"\b(?:caused by|due to|results? (?:from|of)|triggered by|driven by|because of|causes? (?:of \w+ )?(?:is|are|include)|leads? to)\b",
    ("what", "eat"): r"\b(?:prey|diet|food)s?\s(?:\w+\s){0,3}(?:consists?|includes?|comprises?|made up)|\bfeeds? (?:\w+ )?on\b|\bprey(?:s|ing)? (?:\w+ )?on\b|\beats? (?!up\b|all\b|their\b|more\b|less\b|it\b)[a-z]",
    ("how", "die"): r"\b(?:died|death)\b.{0,90}\b(?:of|from|by|caused)\b",
    ("who", "named"): r"\bnamed (?:after|for|in honou?r of)\b", ("who", "name"): r"\bnamed (?:after|for|in honou?r of)\b",
    ("where", "find"): r"\b(?:found|located|lies?|occurs?|stored) (?:in|on|at|within|inside)\b",
    ("where", "born"): r"\bborn (?:in|at)\b", ("where", "come"): r"\b(?:originat\w+ (?:in|from)|native to|cultivated in|comes? from|first \w+ in)\b",
    ("where", "live"): r"\b(?:native to|found in|occurs? in|inhabits?|lives? in|restricted to|ranges? (?:from|across))\b",
    ("how", "hunt"): r"\b(?:hunts? (?:in|together|alone|by|at)|stalks?|ambush)",
}
_SIZES = "weigh weight long length tall height size mass large measure diameter area"


_KINDS = frozenset(("types", "type", "kinds", "kind", "sorts", "categories", "forms", "varieties", "classes"))
_DIVIDED = re.compile(r"\b(?:divided|classified|categori[sz]ed|grouped|split|fall|come) (?:in)?to\b|\b(?:classified|categori[sz]ed|grouped) (?:according to|by|as)\b|\bcome in\b|"
                      r"\b(?:two|three|four|five|six|several|main) (?:\w+ ){0,2}(?:types|kinds|categories|classes|forms|varieties)\b", re.I)
_FAMED = re.compile(r"\b(?:famous|known|remembered|renowned) for\b|\bwhy (?:is|was) .* (?:famous|important|well known)\b", re.I)


def topic_of(question: Question) -> tuple[Topic | None, Asked | None]:
    """Also adds to the question's words the ones its answer is likely to use."""
    asked = take_apart(question.text)
    if not asked:
        return None, None
    famed = _FAMED.search(question.text) and re.search(r"\b(?:is|was|are|were)\s+(.+?)\s+(?:so |most |best )?(?:famous|known|remembered|renowned|important|well known)\b", question.text, re.I)
    if famed:  # what matters is who, and that they are "known for" something
        asked = Asked("what", "is", famed.group(1), "", "")
        for term in question.terms:
            if re.fullmatch(r"famous|known|remembered|renowned|important|well", term.word):
                term.weight = 0.12
    named = frozenset(words(asked.subject))
    counting = re.match(r"how (?:many|much) (.+)", asked.wh)
    counting = counting if asked.aux in ("is", "are", "was", "were", "has", "have") else None
    if counting:  # "how many lions are left" is about lions
        named |= frozenset(words(counting.group(1)))
    if not asked.subject and asked.wh in ("what", "who") and asked.verb and stem(asked.verb) in ("caus", "cause", "trigger"):
        named |= frozenset(words(asked.rest))  # "what causes asthma" is about asthma
    pronoun = re.fullmatch(r"(?:i|you|we|one|someone|people|there)", asked.subject, re.I)
    terms = [term for term in question.terms if term.weight >= 0.3 and not term.implied and next(iter(term.forms)) in named]
    if question.unit in _KINDS and len(terms) > 1:  # "the types of machine learning" is about machine learning
        for term in terms:
            if term.word == question.unit:
                term.type_word, term.weight = True, 0.4
        terms = [term for term in terms if term.word != question.unit]
        named = frozenset(form for term in terms for form in term.forms)
    if question.follows and (not terms or re.fullmatch(r"(?:it|they|he|she|this|that|these|those|one)", asked.subject, re.I)):
        terms = [term for term in question.terms if term.weight < 0.6 and term.weight >= 0.25 and not term.implied]
        pronoun = None
    verb = asked.verb.split(" ")[-1]
    action = next((term for term in question.terms if verb and next(iter(term.forms)) in (stem(verb), verb)), None)
    if action and verb not in ("have", "has", "get", "do", "does", "did", "be", "go", "make", "use", "used", "need", "say", "become"):
        action.weight = max(action.weight, 0.6)
    remaining = re.match(r"how many ([\w -]+?)$", asked.wh) if re.search(r"\b(?:left|remain(?:ing)?|exist|there(?: in the (?:world|wild))?|alive)\W*$", question.text, re.I) else None
    if remaining:  # "how many tigers are left" is asked of the population
        question.terms.append(Term("population", 1.0, {stem("population"): 1.0, stem("individuals"): 0.8}))
        for term in question.terms:
            if term.word in ("left", "remain", "remaining", "exist", "alive"):
                term.weight = 0.12
        question.unit = ""
    if asked.wh == "how many people" and verb in ("live", "lives"):
        question.terms.append(Term("population", 1.0, {"populat": 1.0, stem("population"): 1.0, stem("inhabitants"): 0.9, stem("residents"): 0.9}))
        for term in question.terms:
            if term.word in ("live", "lives"):
                term.weight = 0.12
        question.unit = "population"
        action = None
    senses = _SENSES.get((asked.wh, stem_verb(verb))) or (_SIZES if re.match(r"how (?:big|large|heavy|tall|high)", asked.wh) else "")
    if senses:
        if action is None:
            word = asked.verb or asked.wh.split()[-1]
            action = next((term for term in question.terms if term.word == word), None)
            if action is None:
                action = Term(word, 0.8, {stem(word): 1.0})
                question.terms.append(action)
        action.weight = max(action.weight, 0.8)
        for word in senses.split():
            action.forms.setdefault(stem(word), 0.9)
    if (pronoun and not counting) or not terms:
        return None, asked
    main = words(re.split(r"\s(?:of|in|on|at|for|from|with|to)\s", asked.subject)[0])
    return Topic(terms, action, not asked.passive, not re.search(r"\s(?:of|in|on|at|for|from|with|to|during)\s", asked.subject),
                 frozenset(words(asked.subject)), main[-1] if main and not question.follows else ""), asked


def stem_verb(verb: str) -> str:
    return next((plain_form for plain_form in (verb, verb.removesuffix("s"), verb.removesuffix("d"), verb.removesuffix("ed")) if is_verb(plain_form)), verb)


def subject_of(text: str) -> tuple[str, list[str]]:
    """The words a sentence opens with, up to its verb: what it is about."""
    text = bare(plain(text))
    label = re.match(r"([^:.]{2,60}):\s", text)
    if label and len(label.group(1).split()) <= 7 and not any(word in _AUX for word in label.group(1).lower().split()):
        return label.group(1), text[label.end():].split()  # "BS Degree: 142 credits"
    lead = re.match(r"(?:in|at|on|during|since|as|from|by|after|before|under|within|with|for|when|while|although|though|because|if|unlike|like|despite|"
                    r"according|among|between|historically|today|currently|however|also|traditionally|generally|typically)\b[^,]{0,90},\s+", text, re.I)
    if lead:
        text = text[lead.end():]
    tokens = text.split()
    for index, token in enumerate(tokens[:16]):
        low = token.lower().strip(",;:'’\"“”‘.")
        if index and (low in _AUX or (is_verb(low) and not low.endswith("ing") and tokens[index - 1].lower() not in _DETERMINERS | _PREPOSITIONS and (
                re.search(r"(?:s|ed|d|t|e)$", low)))):
            end = index
            while end > 1 and (re.fullmatch(r"[a-z]{3,}ly", tokens[end - 1]) or tokens[end - 1].lower() in ("also", "then", "later", "usually", "often", "still", "now", "only", "generally", "typically", "always", "never")):
                end -= 1
            return " ".join(tokens[:end]).strip(" ,"), tokens[index:]
    return "", tokens


def _aboutness(unit: Unit, topic: Topic, inherited: float, introducing: bool = False) -> tuple[float, str]:
    """From 0 to 1, and the opening words themselves."""
    if unit.kind == "row":
        named = frozenset(words(" ".join(plain(name) for name in [*unit.header, *unit.cells[:1]])))
        return (0.9 if all(term.credit(named) >= 0.8 for term in topic.terms) else 0.5), ""
    if len(topic.terms) == 1 and (full := re.match(rf"([A-Z][\w'’-]+(?: [\w'’-]+){{0,5}})\s*\((?:[^()]*\W)?{re.escape(topic.terms[0].word.upper())}\W", plain(unit.text) + " ")):
        return 1.0, full.group(1)  # "Deoxyribonucleic acid (DNA) is…"
    opening, _ = subject_of(unit.text)
    if _REFERS.match(unit.text):
        return inherited * 0.95, ""
    if re.match(r"(?:its|their|his|her)\b", unit.text, re.I):
        return inherited * 0.85, ""
    if not opening and unit.text.rstrip().endswith(":"):
        opening = plain(unit.text).rstrip(" :")
    if not opening:
        return (0.5 if unit.kind in ("line", "item") else 0.1), ""
    opening = opening.split(",")[0] if re.match(r"[^,]+, .+", opening) else opening  # "India, officially the Republic of India,"
    head_part = re.split(r"\s(?:of|in|on|at|for|from|with|by|to|that|which|who)\s", opening)[0]
    content = [word for word in words(re.sub(r"['’]s\b", "", head_part))]
    everything = frozenset(words(opening))
    held = [term for term in topic.terms if term.credit(everything) >= 0.8]
    if not content:
        return 0.0, opening
    if topic.action and any(value >= 0.95 and form == content[-1] for form, value in topic.action.forms.items()) and re.search(r"ing\b", head_part):
        return (0.9 if topic.active else 0.5), opening  # "Roaring is used to…"
    if topic.bare and len(held) < len(topic.terms) and len(content) == 1 and topic.terms[-1].credit(frozenset(content)) >= 0.95 and re.fullmatch(r"[A-Z]\S*|[Tt]he \S+", head_part):
        return 0.95, opening  # "Einstein was born in Ulm", for Albert Einstein
    if introducing and len(held) < len(topic.terms) and topic.terms[-1].credit(frozenset(content[-1:])) >= 0.95 and re.fullmatch(r"[A-Z]\S+(?: [A-Z]\S+)+", head_part):
        return 1.0, opening  # the page called "Mahatma Gandhi" begins "Mohandas Karamchand Gandhi was"
    if len(held) < len(topic.terms):
        return 0.15 * len(held), opening
    main = content[-1] == topic.head or any(term.credit(frozenset(content[-1:])) >= (0.95 if topic.head else 0.8) for term in topic.terms)
    if main and all(word[:1].isupper() for word in head_part.split() if word.lower() not in _DETERMINERS | {"and"}) and head_part.split()[-1][:1].isupper() and len(
            head_part.split()) <= 4 and not re.match(r"the\s", head_part, re.I) and not any(term.credit(frozenset(words(head_part.split()[0]))) for term in topic.terms):
        return 1.0, opening  # a fuller name for the same person: "Mohandas Karamchand Gandhi"
    extra = [word for word in content if word != topic.head and word not in topic.named and not any(term.credit(frozenset((word,))) >= 0.8 for term in topic.terms)]
    if main and topic.bare and head_part != opening:
        return 0.72, opening  # one case of it: "the hyperinflation in Venezuela"
    return (1.0 if main and not extra else 0.72 if main else 0.45 if head_part != opening else 0.3), opening


# Not something that happened: "feared he may be killed by", "attempted to shoot".
_SUPPOSED = re.compile(r"\b(?:may|might|could|would|if|whether|feared?|fears|attempt\w*|tried|tries|try|plan\w*|plot\w*|threat\w*|alleged\w*|accus\w+|suspect\w*|claim\w*|"
                       r"not|never|nearly|almost|wanted|hoped|intend\w*|believed|rumou?red|supposed\w*|said to)\b[^.;]*$", re.I)


def agent_of(unit: Unit, action: Term | None, things: list[Term]) -> str:
    """Who a sentence says did it to `things`: before the verb ("Godse shot Gandhi") or after "by" ("Gandhi was shot by…").

    Empty when it doesn't say so in as many words. Naming the wrong person is worse than naming nobody."""
    if not action or unit.kind == "row":
        return ""
    text = bare(plain(unit.text))
    did = [match for match in re.finditer(r"[\w'’-]+", text) if action.credit(frozenset(words(match.group()))) >= 0.75]
    name = r"((?:(?:Dr|Mr|Mrs|Ms|Prof|Sir)\.?\s)?[A-Z][\w'’.-]+(?:\s(?:of|the|de|van|von|bin|al|da)?\s?[A-Z][\w'’.-]*)*(?:(?:,|,? and)\s[A-Z][\w'’.-]+(?:\s[A-Z][\w'’.-]*)+)*)"
    opening, rest = subject_of(text)

    maker = {"creat": "creator", "found": "founder", "invent": "inventor", "design": "designer", "direct": "director", "discover": "discoverer", "develop": "developer",
             "write": "author", "compos": "composer", "paint": "painter"}
    nouns = [noun for root, noun in maker.items() if action.credit(frozenset((root, stem(root)))) >= 0.95]
    for noun in nouns:  # "Python creator Guido van Rossum", "the inventor of the telephone, Alexander Graham Bell"
        if (called := re.search(rf"([A-Z][\w ]{{1,40}}?)\s(?:co-)?{noun}\s{name}", text)) and all(term.credit(frozenset(words(called.group(1)))) >= 0.9 for term in things):
            return called.group(2)

    def done_to(where: str) -> bool:
        held = frozenset(words(where))
        return all(term.credit(held) >= 0.75 for term in things)

    if (author := re.search(rf"\bAuthors?(?:['’]s? Address(?:es)?)?\s*:?\s+{name}", text)) and {"write", "author"} & action.forms.keys():
        return author.group(1)
    did = [match for match in did if not _SUPPOSED.search(text[max(0, match.start() - 70):match.start()])]
    for match in did:
        by = re.match(rf"(?:\s[\w'’-]+){{0,4}}?\sby\s(?:(?:an?|the)\s[\w\s]{{0,40}}?(?:known as|named|called)\s)?(?:the\s)?(?:[a-z]+\s){{0,3}}?{name}", text[match.end():])
        if by and done_to(text[:match.start()]):
            return by.group(1).strip()
        # "Nathuram Godse, a militant from Pune, who assassinated Gandhi"
        who = re.search(rf"{name}(?:,[^.;]{{0,110}}?)?,?\swho\s(?:\w+\s){{0,2}}?$", text[:match.start()])
        if who and done_to(re.split(r"[,;.]", text[match.end():match.end() + 90])[0]):
            return who.group(1).strip()
    verb = next((place for place, word in enumerate(rest[:4]) if word.lower() not in _AUX and not word.lower().endswith("ly") and word.lower() not in (
        "also", "first", "then", "later")), 9)
    if opening and verb < len(rest) and not _SUPPOSED.search(" ".join([opening[-50:], *rest[:verb]])) and action.credit(frozenset(words(rest[verb]))) >= 0.75 and not any(
            word.lower() in ("is", "are", "was", "were", "been", "be") for word in rest[:verb]) and done_to(re.split(r"[,;]\s", " ".join(rest[verb:verb + 14]) + " ")[0]):
        first = re.split(r",\s", opening)[0]
        found = re.fullmatch(rf"(?:the\s)?{name}", first)
        if found and all(term.credit(frozenset(words(first))) >= 0.9 for term in things):
            return ""  # "The Python Software Foundation created…": not who made Python
        if found:
            return found.group(1)
        if re.match(r"(?:the|a|an|your|our|someone|anyone|only)\s[a-z]", first, re.I) and len(first.split()) <= 9:
            return first[0].lower() + first[1:]  # "the head of department approves"
    role = re.search(r"\b(?:approval|permission|consent|signature|authori[sz]ation) (?:from|of|by) (the [a-z][\w -]{3,50}?)(?=[,.;]|$)", text)
    return role.group(1) if role and done_to(text) else ""


def _done_to(unit: Unit, topic: Topic) -> bool:
    """Whether the sentence is about something done to the thing asked about: "lions were hunted" for "how do lions hunt"."""
    if not topic.action or not topic.active or unit.kind == "row":
        return False
    low = bare(plain(unit.text)).lower()
    tokens = [token.strip(",.;:'’\"“”") for token in low.split()]
    own = {form for form, value in topic.action.forms.items() if value == 1.0}
    acts = [i for i, token in enumerate(tokens) if stem(token) in own]
    things = [i for i, token in enumerate(tokens) if any(term.credit(frozenset(words(token))) >= 0.95 for term in topic.terms)]
    if not acts or not things:
        return False
    first = acts[0]
    passive = any(token in ("is", "are", "was", "were", "be", "been", "being") for token in tokens[max(0, first - 3):first]) and tokens[first][-2:] in ("ed", "en", "ht", "ld")
    noun = first > 0 and first - 1 in things and tokens[first].endswith("ing")  # "lion hunting"
    after = min(things) > first and min(things) - first <= 6  # "hunting lions", "kill and eat lions"
    return passive or noun or after


def _someone_else(unit: Unit, topic: Topic) -> bool:
    """Whether the verb belongs to somebody else: "his mother had died", "the girl died of scarlet fever"."""
    if not topic.action or not topic.active or unit.kind == "row":
        return False
    own = {form for form, value in topic.action.forms.items() if value == 1.0}
    clauses = []
    for part in re.split(r"[,;:]\s|\b(?:that|who|which|where|when|because|while|although|and|but)\b", bare(plain(unit.text))):
        tokens = part.split()
        place = next((i for i, token in enumerate(tokens) if stem(token.strip(",.;:'’\"“”").lower()) in own), None)
        if place is not None:
            clauses.append(" ".join(tokens[:place]))
    if not clauses:
        return False
    return not any(not before or any(term.credit(frozenset(words(before))) >= 0.8 for term in topic.terms) or re.match(
        r"(?:he|she|it|they|to|then|also|later|is|was|were|are|had|has|usually|often|may|can)\b", before, re.I) for before in clauses)


def _acts(unit: Unit, topic: Topic) -> float:
    """Whether the thing asked about is what does it, close to the start: "lions stalk their prey", "its prey consists of"."""
    if not topic.action or unit.kind == "row":
        return 0.0
    opening, rest = subject_of(unit.text)
    near = " ".join(rest[:4]) if opening else " ".join(rest[:6])
    credit = max(topic.action.credit(frozenset(words(near))), 0.95 * topic.action.credit(frozenset(words(opening))))
    return credit


_BACK_MATTER = re.compile(r"(?:references?|bibliography|further reading|external links|see also|notes|sources|citations|works cited|gallery|footnotes|"
                          r"contents|related (?:pages|links|articles)|navigation)", re.I)
_CITATION = re.compile(r"^[A-Z][\w'’-]+, [A-Z][\w'’-]+\. |\b(?:ISBN|ISSN|doi|Retrieved|Archived from|et al\.|pp\.\s?\d)\b|^[A-Z][\w'’-]+, (?:[A-Z]\.\s?-?)+|^(?:Video|Photo|Image|Map|Skeletal mount) of\b|^\^")


def _clutter(unit: Unit) -> bool:
    """A book reference, a picture caption or a stray label: words, but not something said."""
    if unit.section and _BACK_MATTER.fullmatch(unit.section.strip(" :")):
        return True
    return bool(_CITATION.search(plain(unit.text)))


def _caption(unit: Unit) -> bool:
    text = plain(unit.text)
    return unit.kind != "row" and text[-1:] not in ".!?:" and not any(token in _AUX for token in text.lower().split()) and not subject_of(text)[0]


_REFERS = re.compile(r"(?:it|they|this|these|that|those|he|she)\b", re.I)


def _opening(text: str) -> str:
    """Which question word something is asked with."""
    found = re.search(r"\b(who|what|when|where|why|how|which|can|do|does|is|are|will|should)\b", text.lower())
    return found.group(1) if found else ""


DEFINES = re.compile(r"\b(?:is|are|was|were|means?|refers? to|describes?|stands? for|is called|known as|is defined as|consists? of|happens when)\b")
NOISE = re.compile(r"^(?:(?:(?:media|page|content) )?(?:(?:last|next) (?:reviewed|updated|review)|review due)|(?:image|photo|video):|published\b.{0,20}\d|click here|read more|learn more|view|download|see details|back to|refer\b|skip|share|print|find out|check (?:if|what|whether|how|online|the|your)|use .{3,40} to (?:message|contact|find|check)|questions and answers|contents?$|links on this page)", re.I)


def turned_away(lead: str, asked: str) -> bool:
    """"Eat and drink less:" isn't what to eat, and "Some people get side effects like:" isn't how it is treated."""
    return bool(re.match(r"\s*(?:what|which|how|where)\b", asked, re.I) and re.search(
        r"\b(?:less|avoid|do not|don['’]t|cannot|must not|should not|side effects?)\b", lead, re.I) and not re.search(
        r"\b(?:less|avoid|not|never|cannot|can['’]t|don['’]t|side effects?|risks?|stop|prevent)\b", asked, re.I))


def openings(shelves: list[Shelf], topic: Topic, hits: list[Hit]) -> list[Hit]:
    """The first passages of documents that are about the topic itself. They say the main things about it."""
    have = {hit.row["id"] for hit in hits}
    added = []
    for shelf in shelves:
        about = {key for key, paper in shelf.documents.items() if all(term.credit(frozenset(words(plain(paper["title"])))) >= 0.8 for term in topic.terms)}
        added += [Hit(row, shelf.documents[row["document_id"]], 0.0) for row in shelf.rows
                  if row["document_id"] in about and row["id"] in shelf.introduction(row["document_id"]) and row["id"] not in have]
    return hits + added[:12]


def candidates(question: Question, shelves: list[Shelf], hits: list[Hit], topic: Topic | None = None,
               asked: Asked | None = None) -> list[Found]:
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
        on_topic = 0.8 if topic and all(term.credit(title) >= 0.8 for term in topic.terms) else 0.0
        inherited, stands_for = on_topic, ""
        before: Unit | None = None
        since_question = since_heading = 9
        section = None
        for unit in units_of(shelf, hit.row):
            since_question = 0 if unit.is_question else since_question + 1
            since_heading = 1 if unit.heading != section else since_heading + 1
            section = unit.heading
            if unit.is_question or not unit.words or (unit.kind == "item" and NOISE.match(plain(unit.lead))):
                before = unit
                continue
            if _clutter(unit) or (unit.kind == "row" and sum(bool(cell) for cell in unit.cells) < 2):
                continue
            if before is None or before.block != unit.block:
                inherited, stands_for = max(on_topic, inherited * 0.6 if before is not None else 0), stands_for
            fit_topic, opening = _aboutness(unit, topic, inherited, bool(on_topic) and hit.row["id"] in shelf.introduction(hit.document["id"])) if topic else (0.0, "")
            if opening:
                # "You apply for a child passport if… It costs £66.50": "it" can also be what the last sentence spoke of.
                spoken = 0.75 if topic and all(term.credit(unit.words) >= 0.9 for term in topic.terms) else 0.0
                inherited, stands_for = (fit_topic, opening) if fit_topic >= spoken else (spoken, "")
            if not re.search(r"[^\W\d_]", unit.text) or (len(unit.order) < 9 and unit.kind != "row" and unit.words in entries):
                continue  # "1." on a line of its own, or a line in a table of contents
            own = covered = asked_here = 0.0
            header = frozenset(words(" ".join(plain(name) for name in unit.header)))
            refers = _REFERS.match(unit.text)  # "It costs £66.50": the sentence before says what "it" is
            for term, weight in zip(question.terms, weights, strict=True):
                here = max(term.credit(unit.words), 0.9 * term.credit(header))
                if unit.kind == "item" and unit.lead.endswith(":"):  # "You cannot use this if:" and its entries are one sentence
                    here = max(here, 0.9 * term.credit(unit.lead_words))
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
            same = _opening(unit.lead) in ("", _opening(question.text))  # "Who is it for?" doesn't answer "What is it?"
            own, covered = max(own, 0.9 * asked_here if same else 0) / whole, covered / whole
            if opens:  # the heading is the question, and this is how its section begins
                own = max(own, 0.85 * covered)
            if covered < 0.2 or (own == 0 and covered < 0.5):
                before = unit
                continue
            score = 0.72 * covered + 0.28 * own + 0.06 * hit.score / strongest
            fit = None
            introduces = unit.text.rstrip().endswith(":") and (question.wants[:1] in (("person",), ("place",), ("reason",), ("name",)) or bool(
                question.wants and unit.section and _opening(unit.section) and _opening(unit.section) == _opening(question.text) and all(term.credit(unit.heading) >= 0.8 for term in subject)))
            if introduces:
                score += 0.28  # "from the following professionals:"
            elif question.wants and unit.kind != "row":
                fit = answer_span(unit, question, unit.text)
                if question.wants[0] in ("person", "name", "place", "reason"):  # these are harder to recognise, so count for less
                    score += 0.1 if fit else -0.02
                else:
                    place = question.wants.index(fit[2]) if fit else 0
                    score += (0.0 if place and fit[2] == "number" else (0.2, 0.12, 0.0)[place]) if fit else -0.2
            elif question.wants:
                fit = answer_span(unit, question, " | ".join(unit.cells[1:]) or unit.text)
                if fit and question.unit and not any(re.match(r"\W*\d", cell) and counted(question.unit) & set(words(name))
                                                     for name, cell in zip(unit.header or unit.cells, unit.cells, strict=False)) and not any(
                        counted(question.unit) & set(words(" ".join(plain(after).split()[:2]))) for cell in unit.cells for after in re.findall(r"\b\d[\d,]*\s(.{3,60})", plain(cell))):
                    fit = None  # "how many courses" needs a column of numbers of courses
                score += 0.17 if fit else -0.12
            if opens:
                score += 0.18 - 0.06 * since_heading
            score += 0.07 * about + (0.05 if hit.document["ordinal"] == 0 else 0)  # the document they gave, over ones it links to
            if unit.kind == "row" and not header and len(unit.cells) > 1:
                key = frozenset(words(bare(plain(unit.cells[0]))))
                if not any(term.weight >= 0.3 and term.credit(key) >= 0.7 for term in question.terms):
                    score -= 0.5  # an entry about something else, whatever its text happens to mention
                told = [word for word in key if word not in _QUALIFIERS and not word.isdigit()]
                about_it = topic.terms if topic else [term for term in subject if not (asked and asked.verb and term.word == asked.verb)]
                if told and about_it and all(term.credit(key | title) >= 0.8 for term in about_it) and question.kind not in ("how", "why") and "after" not in question.text and all(
                        any(term.credit(frozenset((word,))) >= 0.9 for term in question.terms) for word in told):
                    score += 0.35  # "Population", in the fact box of a page about India
                if told and all(any(term.credit(frozenset((word,))) >= 0.7 for term in question.terms) for word in told):
                    score += 0.4 if question.kind not in ("how", "why") else 0  # a fact box, and the question names this very fact
                    covered = max(covered, SURE)
            if unit.kind == "row" and header and any(term.weight == 1 and term.credit(frozenset(words(plain(unit.cells[0])))) > 0.7 for term in question.terms):
                score += 0.07  # this row is about the thing asked for
            if asked_here / whole > 0.7:  # the document asks the same question, and this is what it says next
                score += max(0.08, 0.4 - 0.05 * since_question) * (1 if same else 0.35)
            score += _style(unit, question, subject) + (0.1 if key_words and all(term.credit(unit.words) for term in key_words) else 0)
            if topic and unit.kind != "row" and _REFERS.match(unit.text) and (not stands_for or inherited < 0.5) and not re.match(
                    r"it (?:costs?|takes?)\b", unit.text, re.I):
                score -= 0.2  # nobody can tell what "it" is
            if unit.kind == "item" and turned_away(unit.lead, question.text):
                score -= 0.3
            if topic and unit.kind != "row":
                score += 0.4 * (fit_topic - 0.5)
                if topic.bare and fit and opening and 0 < fit_topic <= 0.45 and re.search(r"\sof\s", opening) and question.wants[0] in ("measure", "number", "percent", "age"):
                    score -= 0.4  # "The brain of an elephant weighs…"
                if _done_to(unit, topic) or _someone_else(unit, topic):
                    score -= 0.45
                pattern = _SAYS.get((asked.wh, stem_verb(asked.verb.split(" ")[-1]))) if asked else None
                if pattern:
                    score += 0.35 if re.search(pattern, plain(unit.text), re.I) else 0
                if topic.action:
                    score += 0.22 * _acts(unit, topic) - 0.08
                if on_topic and not unit.above and unit.kind == "sentence" and hit.row["id"] in shelf.introduction(hit.document["id"]) and (
                        not unit.section or frozenset(words(unit.section)) <= title):
                    score += 0.14  # the opening of a document about this very thing
            elif topic and asked and re.match(r"how (?:big|large|heavy)", asked.wh) and re.search(
                    r"\b(?:weight|length|height|size|mass|long|tall)\b", plain(unit.cells[0]), re.I):
                score += 0.15
            if unit.section and _opening(unit.section) and _opening(unit.section) == _opening(question.text) and unit.kind != "row":
                score += 0.1  # under "Who can apply", for a question that starts with "who"
                if subject and since_heading < 4 and all(term.credit(unit.heading) >= 0.8 for term in subject):
                    score += 0.35 - 0.05 * since_heading if fit or not question.wants or unit.text.rstrip().endswith(":") else 0  # "When to get an MOT", for "when do I need an MOT"
                    covered = max(covered, SURE)
            if question.wants[:1] == ("person",) and re.match(r"(?:you|your|if you)\b", unit.text, re.I):
                score -= 0.12
            if question.unit in _KINDS and topic and fit_topic >= 0.7 and _DIVIDED.search(plain(unit.text)):
                score += 0.5
                covered = max(covered, SURE)
            if re.search(r"\b(?:is|are|do|does)\b", question.text) and unit.kind != "row" and re.search(r"\b(?:was|were)\b", unit.text) and (
                    old := re.search(r"\bin (1\d{3}|200\d|201\d)\b", unit.text)) and old.group(1) not in question.text:
                score -= 0.25  # "361 million in 1951" isn't what the population is
            if re.search(r"\b(?:is|are|can|may|could)\b (?:\w+ )?(?:also|now|being)\b", unit.text) and "also" not in question.text:
                score -= 0.2 if question.kind in ("how", "define") else 0.12
            if re.search(r"n['’]t\b|\bnot\b|\bnever\b", question.text) and not question.wants:  # "what happens if I don't pay"
                score += 0.2 if re.search(r"n['’]t\b|\b(?:not|never|no|miss(?:ed)?|late|fail(?:ed|s)?|without|unpaid)\b", f"{unit.text} {unit.section}", re.I) else -0.15
            if _FAMED.search(question.text) and re.search(r"\b(?:known|famous|renowned|noted|celebrated|remembered) for\b", unit.text, re.I):
                score += 0.6 if fit_topic >= 0.7 or not topic else 0
                covered = max(covered, SURE)
            if question.kind == "why":
                score += 0.25 if SHAPES["reason"].search(unit.text) else -0.1
            if unit.kind in ("sentence", "line", "item") and question.kind != "list" and _caption(unit):
                score -= 0.25
            found.append(Found(unit, hit, own, covered, score, (fit[0], fit[1]) if fit and unit.kind != "row" else None,
                               bool(fit), asked_here / whole > 0.7 and same, fit_topic, fit[2] if fit else "",
                               stands_for if _REFERS.match(unit.text) or re.match(
                                   r"(?:its|their|his|her)\b", unit.text, re.I) else ""))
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
    if re.search(r"\bsee\b.{3,}|for (?:more|further) (?:information|details)", unit.text, re.I) and "contact" not in question.wants:
        value -= 0.2  # sends the reader elsewhere
    pair = [term.word for term in subject][-2:]
    if len(pair) == 2 and re.search(rf"(?<!^)\b[A-Z][a-z]+ {re.escape(' '.join(pair))}", re.sub(re.escape(" ".join(pair)), " ".join(pair), plain(unit.text), flags=re.I)) and not (
            re.search(rf"\b[A-Z][a-z]+ {re.escape(' '.join(pair))}", question.text)):
        value -= 0.2  # "a Child Student visa" isn't "a student visa"
    if len(unit.text) > 12 and sum(map(str.isupper, unit.text)) > 0.5 * sum(map(str.isalpha, unit.text)):
        value -= 0.2
    if count < 3 and not question.wants:
        value -= 0.12
    if NOISE.match(plain(unit.text)) or (" | " in unit.text and "](" in unit.text):
        value -= 0.3  # a button or a menu
    if unit.text.rstrip().endswith(":"):
        value += 0.04 if question.kind in ("list", "how") else -0.06
    if count < 16 and count:  # a short line about exactly this beats one about something longer-named
        matched = sum(1 for word in unit.order if any(word in term.forms for term in question.terms))
        value += 0.09 * matched / count
    if (stage := re.search(r"\bat birth\b|\bnewborns?\b|\bas (?:a )?child(?:ren)?\b", unit.text, re.I)) and not re.search(re.escape(stage.group()), question.text, re.I):
        value -= 0.2
    limited = re.match(r"(?:for|if|when|unless|where|some|in (?:some|certain))\b\s*([^,]{0,120})", unit.text, re.I)
    who = re.search(r"\bwho (?:is|are) (entitled|eligible|allowed|exempt)\b", question.text, re.I)
    if who and re.search(rf"\b(?:workers?|people|persons?|anyone|everyone|staff|employees?|students?|you|those|citizens|residents|applicants?|members?)\b.{{0,200}}\b(?:is|are|['’]re)\s(?:\w+\s)?{who.group(1)}\b", unit.text, re.I):
        value += 0.55 if re.match(r"(?:almost all|all|most|anyone|everyone)\b", unit.text, re.I) else 0.35  # "Almost all workers … are legally entitled to"
    if limited and count > 8 and ("condition" not in question.wants or who) and not any(
            term.credit(frozenset(words(limited.group(1)))) > 0.9 for term in subject):
        value -= 0.16  # a special case nobody asked about: the general rule comes first
    if question.kind == "define" and subject:
        if re.search(r"\b(?:is|are|was|were|can|may)\s+(?:also|sometimes|often|still|now)\b", unit.text):
            value -= 0.25  # "Neural networks are also used as…" comes after someone has said what they are
        text = bare(plain(unit.text))  # "Photosynthesis (/ˌfoʊtə…/) is": skip how it is said
        verb = DEFINES.search(text)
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


def look(question: Question, shelves: list[Shelf]) -> tuple[list[Found], list[Hit], Topic | None, Asked | None]:
    """Everything that might answer the question, best first."""
    prepare(shelves, question.terms)
    topic, asked = topic_of(question)
    hits = with_facts(find(shelves, question.terms, limit=40 if question.kind == "list" else 24 if topic else 14), question, shelves)
    if topic:
        hits = openings(shelves, topic, hits)
    return candidates(question, shelves, hits, topic, asked), hits, topic, asked


_QUALIFIERS = frozenset(words("official total estimate estimated common main average current annual census"))  # "Official languages", "Population, 2026 estimate"


def with_facts(hits: list[Hit], question: Question, shelves: list[Shelf]) -> list[Hit]:
    """Adds fact boxes with an entry for exactly what is asked. They are dense, so an ordinary search ranks them low."""
    have = {hit.row["id"] for hit in hits}
    terms = [term for term in question.terms if term.weight >= 0.3]
    for shelf in shelves:
        if shelf.facts is None:
            shelf.facts = [(frozenset(words(bare(plain(unit.cells[0])))), row) for row in shelf.rows if "|" in row["text"]
                           for unit in units_of(shelf, row) if unit.kind == "row" and not unit.header and len(unit.cells) > 1 and any(unit.cells[1:])]
        for key, row in shelf.facts:
            if row["id"] not in have and key and (told := [word for word in key if word not in _QUALIFIERS and not word.isdigit()]) and all(
                    any(term.credit(frozenset((word,))) >= 0.7 for term in terms) for word in told):
                have.add(row["id"])
                hits.append(Hit(row, shelf.documents[row["document_id"]], 0.0))
    return hits

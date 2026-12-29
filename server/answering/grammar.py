"""Just enough grammar to take a question apart, and to say an answer as a sentence of its own.

"How long can I borrow a camera?" and "14 days" become "You can borrow a camera for 14 days."
"""
import re
from dataclasses import dataclass

from server.answering.language import _IRREGULAR, stem

# Everyday verbs in their plain form. Enough to tell "the degree cost" from "the degree program".
VERBS = frozenset("""
accept access accrue achieve acquire act adapt add address adopt advance advertise advise affect afford agree aim allow announce answer
appeal appear apply appoint appreciate approach approve argue arise arrange arrive ask assess assign assist assume attach attack attend attract
authorise authorize avoid award ban bake base bathe be bear beat become begin behave believe belong bend bite blow boil book borrow break breathe
breed bring broadcast build burn buy calculate call cancel capture care carry catch cause celebrate change charge check choose claim classify
clean climb close coin collaborate collapse collect combine come communicate compare compete complain complete compose comprise compute conclude
conduct confirm connect consider consist constitute construct consume contact contain continue contribute control convert cook cooperate copy
correct cost count cover crash create cross cry cultivate cut damage deal decide declare decline decrease define delay deliver demand
demonstrate deny depart depend deploy derive describe design destroy detect determine develop die differ digest disappear discover discuss
dismiss display distribute divide do dominate download draw dream dress drink drive drop earn eat edit elect eliminate emerge emit employ
enable encode encourage end enforce engage enjoy enrol enroll ensure enter escape establish estimate evaluate evolve examine exceed exchange
exist exit expand expect experience expire explain explore export express extend extract face fail fall fear feed feel fight fill find finish
fit fix float flow fly follow forbid force forget form found fund function gain gather generate get give go govern graduate grow guide handle
happen harm harvest hatch have hear heat help hide hire hold host house hunt identify ignore illustrate imagine implement import improve
include increase indicate infect influence inform inhabit inherit inspect install interact introduce invent invest invite involve issue join
jump keep kill know land last launch lay lead lean learn leave lend let lie lift limit link listen live locate log lose love lower
maintain make manage manufacture mark marry mate matter mean measure meet melt merge migrate mix monitor move multiply name need nest note
notify observe obtain occupy occur offer open operate orbit order organise organize originate overtake owe own participate pass pay perform
permit pick place plan plant play point pollinate possess post practise predict prefer prepare present preserve press prevent prey print
proceed process produce program prohibit promote propose protect prove provide publish pull purchase push put qualify raise range reach react
read receive recognise recognize recommend record recover recycle reduce refer refund refuse register reject relate release rely remain
remember remove renew rent repair repay repeat replace reply report represent reproduce request require rescue research reserve reside resign
resist resolve respond rest restrict review reward result resume retire return reveal revise ride ring rise roar roast roll rotate rule run sail sell send
separate serve set settle shape share shine shoot shout show shut sign sing sink sit sleep slow smell smoke solve speak specify spend split
spread stand start state stay steal stick stop store strengthen strike study submit succeed suffer suggest suit supply support surround survive
suspend sustain swim switch take talk target taste teach tell tend terminate test thank think threaten throw touch track trade train transfer
transform translate transmit transport travel treat trigger trust try turn type understand update upgrade upload use validate value vary
verify view visit vote wait wake walk want warn wash waste watch wear weigh win withdraw wonder work worry write yield
""".split())  # noqa: SIM905
_VERB_STEMS = frozenset(stem(verb) for verb in VERBS)
_AUX = frozenset(["is", "are", "was", "were", "be", "been", "am", "do", "does", "did", "has", "have", "had", "can", "could", "will", "would", "shall", "should", "may", "might", "must"])
_DETERMINERS = frozenset(["a", "an", "the", "this", "that", "these", "those", "my", "your", "his", "her", "its", "our", "their", "some", "any", "each", "every", "no"])
_PREPOSITIONS = frozenset(["of", "in", "on", "at", "to", "for", "from", "with", "by", "about", "into", "over", "under", "between", "during", "after", "before", "near", "through", "per", "as", "than"])
_BECOMES = {"i": "you", "me": "you", "my": "your", "mine": "yours", "we": "you", "us": "you", "our": "your", "myself": "yourself",
            "am": "are"}
# Verbs whose past isn't plain + ed, taken from the table of irregular forms: "went" for "go".
_PAST = {"begin": "began", "build": "built", "buy": "bought", "come": "came", "give": "gave", "go": "went", "get": "got", "hold": "held",
         "keep": "kept", "lead": "led", "leave": "left", "lose": "lost", "make": "made", "meet": "met", "pay": "paid", "rise": "rose", "run": "ran",
         "see": "saw", "sell": "sold", "send": "sent", "spend": "spent", "take": "took", "win": "won", "write": "wrote", "become": "became",
         "find": "found", "fall": "fell", "grow": "grew", "break": "broke", "choose": "chose", "die": "died", "fly": "flew", "cost": "cost",
         "put": "put", "set": "set", "cut": "cut", "shut": "shut", "let": "let", "read": "read", "think": "thought", "teach": "taught",
         "bring": "brought", "catch": "caught", "fight": "fought", "have": "had", "do": "did", "say": "said", "sleep": "slept", "feel": "felt"}


def is_verb(word: str) -> bool:
    if word in _AUX or _IRREGULAR.get(word, word) in VERBS or word.removesuffix("s") in VERBS:
        return True
    if re.search(r"(?:ment|tion|sion|ness|ance|ence|er|or|al|ist|ism|ity)s?$", word):
        return False  # an assessment, a producer
    return stem(word) in _VERB_STEMS


def third_person(verb: str) -> str:
    if verb in ("have", "do", "go"):
        return {"have": "has", "do": "does", "go": "goes"}[verb]
    if re.search(r"(?:s|x|z|ch|sh)$", verb):
        return f"{verb}es"
    return f"{verb[:-1]}ies" if re.search(r"[^aeiou]y$", verb) else f"{verb}s"


def past(verb: str) -> str:
    if verb in _PAST:
        return _PAST[verb]
    if verb.endswith("e"):
        return f"{verb}d"
    if re.search(r"[^aeiou]y$", verb):
        return f"{verb[:-1]}ied"
    return f"{verb}{verb[-1]}ed" if re.fullmatch(r"(?:stop|plan|ship|drop|ban|submit|refer|occur|prefer)", verb) else f"{verb}ed"


def is_plural(noun_phrase: str) -> bool:
    words = noun_phrase.lower().split()
    if not words or words[0] in ("a", "an", "each", "every", "this", "that", "it", "he", "she"):
        return False
    if words[0] in ("these", "those", "they", "we", "you", "people", "many") or re.search(r"\band\b", noun_phrase):
        return True
    head = re.split(r"\s(?:of|in|on|at|for|from|with|to)\s", noun_phrase.lower())[0].split()[-1]
    return head in ("people", "children", "men", "women") or (bool(re.search(r"(?:[^su]s|ies)$", head)) and not re.search(r"(?:is|ics|news)$", head))


# ── Questions ───────────────────────────────────────────────────────────

@dataclass
class Asked:
    """The parts of a question: "How long | does | a lion | live | in the wild"."""
    wh: str  # what, where, how long, how many credits… empty for a yes-or-no question
    aux: str
    subject: str
    verb: str
    rest: str

    @property
    def passive(self) -> bool:
        return self.aux in ("is", "are", "was", "were", "be", "been") and bool(self.verb)


_WH = re.compile(r"^(how (?:many|much)(?: (?!(?:is|are|was|were|do|does|did|will|would|can|could|should|has|have|to)\b)[\w-]+){0,4}"
                 r"|how (?:long|often|far|old|big|tall|high|large|deep|wide|heavy|fast|hot|cold|soon|quickly|efficient|likely|common|effective)"
                 r"|(?:which|what)(?: (?!is|are|was|were|do|does|did|will|would|can|could|should|has|have|'s)[\w'-]+){1,3}(?= (?:is|are|was|were|do|does|did|will|would|can|could|should|has|have)\b)"
                 r"|what's|who's|where's|what|who|whom|whose|when|where|why|how|which)\b\s*", re.I)


_ADVERBS = frozenset(["first", "last", "ever", "usually", "normally", "originally", "finally", "actually", "currently", "officially", "also", "still", "already"])


def take_apart(text: str) -> Asked | None:
    """The parts of a question, with an adverb kept beside its verb: "it | first climbed"."""
    asked = _take_apart(text)
    if asked and asked.verb and asked.subject and asked.subject.split()[-1].lower() in _ADVERBS and len(asked.subject.split()) > 1:
        *subject, adverb = asked.subject.split()
        asked.subject, asked.verb = " ".join(subject), f"{adverb.lower()} {asked.verb}"
    return asked


def _take_apart(text: str) -> Asked | None:
    """None when the wording isn't one of the usual shapes; the answer is then given in the document's words."""
    text = re.sub(r"\s+", " ", text.replace("’", "'")).strip(" ?.!,")
    if re.match(r"(?:the )?(?:main |different |various )?(?:types|kinds|sorts|symptoms|causes|benefits|advantages|disadvantages|examples|features|uses|stages|rules|requirements) of ", text, re.I):
        text = f"what are the {re.sub(r'^the ', '', text, flags=re.I)}"
    match = _WH.match(text)
    wh, rest = (match.group(1).lower(), text[match.end():]) if match else ("", text)
    if re.match(r"how (?:many|much) ", wh):  # "how many people live in India": the counted thing ends where the verb starts
        named = wh.split()
        cut = next((i for i in range(3, len(named)) if named[i] != "of" and named[i - 1] != "of" and (
            _IRREGULAR.get(named[i], named[i]) in VERBS or named[i] in _PREPOSITIONS or (is_verb(named[i]) and named[i].endswith("ed")))), len(named))
        wh, rest = " ".join(named[:cut]), " ".join([*named[cut:], rest]).strip()
    if wh.endswith("'s"):
        wh, rest = wh[:-2], f"is {rest}"
    words = rest.split()
    if not words:
        return None
    aux = words[0].lower()
    if aux not in _AUX:
        if wh and (wh.startswith(("who", "which", "what", "how many")) and len(words) > 1):  # "who wrote this paper", "which rocket launched it"
            for index, word in enumerate(words[:4]):
                if (is_verb(word.lower()) or (word.endswith("ed") and wh == "who")) and (index or wh == "who" or wh.startswith("how many ")):
                    return Asked(" ".join([wh, *words[:index]]).lower(), "", "", " ".join(words[index:index + 1]), " ".join(words[index + 1:]))
        return None
    words = words[1:]
    if not words:
        return None
    if wh in ("who", "what", "which") and aux not in ("is", "are", "was", "were", "do", "does", "did", "has", "have", "had") and words[0].lower() in VERBS:
        return Asked(f"{wh} {aux}", "", "", words[0].lower(), " ".join(words[1:]))  # "who can give a fit note"
    low = [word.lower().strip(",") for word in words]
    if aux in ("do", "does", "did", "can", "could", "will", "would", "shall", "should", "may", "might", "must"):
        start = 1
        for index in range(start, len(words)):
            if low[index] in VERBS and low[index - 1] not in _DETERMINERS and low[index - 1] not in _PREPOSITIONS:
                # "the training cost": keep going if another verb follows straight after and this could be a noun.
                if index + 1 < len(words) and low[index + 1] in VERBS and low[index - 1] in ("the", "a", "an"):
                    continue
                return Asked(wh, aux, " ".join(words[:index]), low[index], " ".join(words[index + 1:]))
        if aux in ("do", "does", "did") and len(words) > 1 and re.fullmatch(r"[a-z]{3,}", low[-1]) and not low[-1].endswith("s") and low[-2] not in _DETERMINERS | _PREPOSITIONS:
            return Asked(wh, aux, " ".join(words[:-1]), low[-1], "")  # "why do volcanoes erupt": after "do" there has to be a verb
        return None
    if aux in ("has", "have", "had"):
        for index in range(0 if wh.startswith("how many") else 1, len(words)):
            if re.search(r"(?:ed|en|wn|ne)$", low[index]) or low[index] in _IRREGULAR or low[index] in _PAST.values():
                return Asked(wh, aux, " ".join(words[:index]), low[index], " ".join(words[index + 1:]))
        return Asked(wh, aux, " ".join(words), "", "")
    for index in range(1, len(words)):  # is, are, was, were: "launched" or "located", but not in "the revised fee"
        if (re.search(r"(?:ed|wn|ught)$", low[index]) or low[index] in ("born", "held", "made", "built", "found", "given", "paid", "sent", "written",
                                                                      "taken", "kept", "sold", "set", "used", "known", "called", "named")) and low[
                index - 1] not in _DETERMINERS and is_verb(low[index]) | (low[index] in ("born", "known")):
            return Asked(wh, aux, " ".join(words[:index]), low[index], " ".join(words[index + 1:]))
    if re.match(r"(?:what|which) \w", wh) and re.search(r"(?:ed|en|wn|ught)$", low[0]) and len(words) > 1:
        return Asked(wh, aux, "", low[0], " ".join(words[1:]))  # "what languages are spoken in India"
    if len(words) > 1 and wh and re.search(r"[^e]ed$", low[-1]) and low[-2] not in _DETERMINERS:
        return Asked(wh, aux, " ".join(words[:-1]), low[-1], "")  # "when are rates reviewed"
    if not wh and len(words) > 1:  # "are lions endangered", "is the certificate mandatory"
        size = 2 if low[0] in _DETERMINERS else 1
        while size < len(words) - 1 and low[size] not in ("a", "an", "the") and not re.search(r"(?:able|ible|ory|ous|ful|ive|al|ed|ic|ent|ant)$", low[size]):
            size += 1
        return Asked(wh, aux, " ".join(words[:size]), "", " ".join(words[size:]))
    return Asked(wh, aux, " ".join(words), "", "")


# ── Answers as sentences ────────────────────────────────────────────────

def you(text: str) -> str:
    """"my claim" as someone else would say it: "your claim"."""
    return " ".join(_BECOMES.get(word.lower(), word) for word in text.split())


def sentence(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip(" ,;:")
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    if not text:
        return ""
    text = re.sub(r"^(\W*)([a-z])", lambda match: match.group(1) + match.group(2).upper(), text)
    return text + ("" if text[-1] in ".!?:" else ".")


def _agree(subject: str, verb: str, aux: str) -> str:
    """The verb as it goes with its subject once "do", "does" or "did" is gone."""
    if " " in verb:
        adverb, verb = verb.rsplit(" ", 1)
        return f"{adverb} {_agree(subject, verb, aux)}"
    if aux == "did":
        return past(verb)
    if aux == "does":
        return third_person(verb)
    return verb


def _on(date: str) -> str:
    if re.match(r"(?:in|on|at|by|before|after|since|until|each|every|from|within|during|around|between)\b", date, re.I):
        return date
    if re.search(r"\b(?:before|after|of|from)\b", date):
        return date
    return f"on {date}" if re.match(r"\d{1,2}\s\D|\w+ \d{1,2}\b(?!\d)|\d{4}-\d\d-\d\d|(?:mon|tues|wednes|thurs|fri|satur|sun)day", date, re.I) else f"in {date}"


def state(asked: Asked, value: str, want: str) -> str | None:
    """The question turned into a statement around `value`. None when there's no safe way to put it."""
    wh, aux, verb = asked.wh, asked.aux, asked.verb
    subject, rest = you(asked.subject), you(asked.rest)
    marked = f"**{value}**"
    verb_aux = _BECOMES.get(aux, aux)
    if subject in ("you", "they") and aux in ("is", "was"):
        verb_aux = {"is": "are", "was": "were"}[aux]

    years = re.fullmatch(r"(\d{4})\s?[–-]\s?(\d{4})", value) if want == "date" else None
    if years:
        marked = f"between **{years.group(1)} and {years.group(2)}**"
    elif want == "date":
        marked = marked if _on(value) == value else f"{_on(value).split(' ')[0]} {marked}"
    if want in ("person", "name") and re.match(r"who\b", wh) and not aux and not subject:  # who approves late claims
        modal = wh.partition(" ")[2]
        return sentence(f"{marked} {modal} {verb} {rest}")
    if wh == "who" and aux in ("is", "are", "was", "were") and verb and rest in ("after", "for", "by"):
        return sentence(f"{subject} {aux} {verb} {rest} {marked}")  # who is it named after
    if wh in ("who", "what") and aux in ("is", "are", "was", "were") and not verb and subject and not re.fullmatch(r"(?:it|they|this|that|he|she)", subject, re.I):
        return sentence(f"{subject} {aux} {marked}")
    if re.match(r"how (?:many|old|tall|high|deep|wide|heavy|far)\b", wh) and not re.search(r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|half|no)\b", value, re.I):
        return None
    if wh.startswith("how many") or (wh.startswith("how much ") and wh != "how much"):
        noun = wh.split(" ", 2)[2] if len(wh.split(" ", 2)) > 2 else ""
        noun = "" if noun == "money" else noun
        first = noun.split()[0].rstrip("s") if noun else ""
        if noun and noun.split()[-1].rstrip("s") in value.lower():
            amount = marked
        elif first and first in value.lower():
            amount = f"{marked} {' '.join(noun.split()[1:])}".strip()  # "5.6 weeks" of "weeks of paid holiday"
        else:
            amount = f"{marked} {'of ' if want == 'measure' else ''}{noun}".strip()
        if aux in ("is", "are", "was", "were", "has", "have") and not verb and not re.match(r"there\b", subject):
            return sentence(f"{amount} {verb_aux} {subject}") if re.match(r"(?:needed|required|available|allowed|in|on|for|included)\b", subject) else None
        if not aux and verb:
            return sentence(f"{amount} {verb} {rest}")  # how many people died
        if subject.startswith("there"):
            return sentence(f"there {aux} {amount} {subject.removeprefix('there').strip()}")
        if verb and aux in ("has", "have") and not subject:
            return sentence(f"{amount} {aux} {verb} {rest}")
        rest = re.sub(r"^for (?=in |at |on |per |each |every )|\s?\bfor$", "", rest)
        if verb and aux in ("do", "does", "did"):
            return sentence(f"{subject} {_agree(subject, verb, aux)} {amount} {rest}")
        if verb and aux in ("can", "could", "should", "must", "may", "will"):
            return sentence(f"{subject} {aux} {verb} {'for ' if verb in ('register', 'apply', 'enrol', 'pay') else ''}{amount} {rest}")
        return None
    if wh == "how much" and aux in ("does", "do", "did") and verb == "cost":
        return sentence(f"{subject} {_agree(subject, verb, aux)} {marked} {rest}")
    if wh in ("how much", "how old", "how tall", "how high", "how deep", "how wide", "how heavy", "how far") and aux in ("is", "are", "was", "were") and not verb:
        measure = wh.split()[1]
        return sentence(f"{subject} {verb_aux} {marked}{f' {measure}' if measure in ('tall', 'high', 'deep', 'wide') and want == 'measure' else ''}")
    if wh == "how long" and aux in ("does", "did", "will") and verb == "take" and subject == "it":
        marked = re.sub(r"\*\*within ", "**up to ", marked)
        return sentence(f"it {_agree(subject, verb, aux) if aux != 'will' else 'will take'} {marked} {rest}")
    if wh == "how long" and verb and want == "duration":
        if verb in ("last", "take"):
            return sentence(f"{subject} {_agree(subject, verb, aux) if aux in ('do', 'does', 'did') else f'{aux} {verb}'} {marked} {rest}")
        rest = re.sub(r"\s?\bfor$", "", rest)
        if verb == "have" or re.search(r"\bto\b", rest):
            return None
        said = _agree(subject, verb, aux) if aux in ("do", "does", "did") else f"{verb_aux} {verb}"
        return sentence(f"{subject} {said} {rest} for {marked}")
    if wh == "how long" and aux in ("is", "are", "was", "were") and not verb and want == "duration":
        return sentence(f"{re.sub(r' (valid|open|available|closed)( for)?$', '', subject)} {aux} {(re.search(r'(valid|open|available|closed)(?: for)?$', subject) or ['', ''])[1]} for {marked}")
    if wh == "how often" and verb and want == "frequency":
        said = _agree(subject, verb, aux) if aux in ("do", "does", "did") else f"{verb_aux} {verb}"
        return sentence(f"{subject} {said} {rest} {marked}")
    if wh == "when" and want == "date":
        if verb and aux in ("is", "are", "was", "were"):
            return sentence(f"{subject} {aux} {verb} {rest} {marked}")
        if verb and aux in ("do", "does", "did"):
            return sentence(f"{subject} {_agree(subject, verb, aux)} {rest} {marked}")
        if not verb and aux in ("is", "are", "was", "were"):
            return sentence(f"{subject} {aux} {marked}")
        return None
    if wh == "where" and want == "place":
        there = value if re.match(r"(?:in|at|on|near|across|throughout|from)\b", value, re.I) else f"in {value}"
        there = f"{there.split(' ')[0]} **{' '.join(there.split(' ')[1:])}**"
        if verb and aux in ("is", "are", "was", "were"):
            return sentence(f"{subject} {aux} {verb} {there}")
        if verb and aux in ("do", "does", "did"):
            return sentence(f"{subject} {_agree(subject, verb, aux)} {'place ' if rest.startswith('place') else ''}{there}")
        if not verb and aux in ("is", "are", "was", "were"):
            return sentence(f"{subject} {aux} {there}")
    return None

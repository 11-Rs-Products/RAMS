"""Works out what a question is asking for: its key words, the shape of its answer, and what it carries over."""
import re
from dataclasses import dataclass, field

from server.answering.language import FILLER, ITSELF, STOP, stem, synonym_phrases, synonyms, tokens, word_forms

CARRIED = 0.5  # how much words from the previous question count in a follow-up
SYNONYM = 0.8


@dataclass
class Term:
    word: str
    weight: float
    forms: dict[str, float]  # indexed word -> how well it stands in for this one
    phrases: list[tuple[frozenset[str], float]] = field(default_factory=list)  # all of these words together
    name: bool = False  # written like a name, or a number
    key: bool = False  # the verb the question turns on
    type_word: bool = False  # what sort of thing the answer is: "the steps", "the types"
    implied: bool = False  # not in the question, but likely in its answer

    def credit(self, held) -> float:
        """How well a set of words covers this term, from 0 to 1."""
        best = max((value for form, value in self.forms.items() if form in held), default=0.0)
        if best < SYNONYM:
            best = max([best, *(value for phrase, value in self.phrases if phrase <= held)])
        return best


@dataclass
class Question:
    text: str
    kind: str  # fact | how | why | define | list | compare | summary
    wants: tuple[str, ...]  # what the answer should contain: money, duration, date, person...
    terms: list[Term]
    unit: str = ""  # what is being counted or listed, as in "how many credits"
    extreme: int = 0  # 1 for the highest, -1 for the lowest
    sides: list[str] = field(default_factory=list)  # the things being compared
    follows: bool = False
    topic: bool = False  # a subject rather than a question: "fees", "tell me about the diploma level"
    among: bool = False  # one of several asked at once


_MONEY = r"cost|costs|price|priced|fee|fees|charge|charges|fare|fares|salary|pay|paid|stipend|wage|wages|rent|fine|budget|deposit|refund|claim|spend|worth"
_HIGH = r"highest|most expensive|costliest|largest|biggest|maximum|greatest|longest|tallest|heaviest|fastest|farthest|top|most"
_LOW = r"lowest|cheapest|least expensive|smallest|minimum|shortest|lightest|slowest|fewest|least"
_ASKS = r"who|whom|whose|what|when|where|why|which|how|can|could|do|does|did|is|are|was|were|should|must|will|may"


_HESITATION = re.compile(r"\b(?:u+m+|u+h+|e+r+m*|hmm+|you know|i mean|basically|like i said)\b,?\s*", re.I)
_RUN_UP = re.compile(
    r"^(?:(?:hey|hi|hello|ok|okay|so|well|yeah|yes|right|now|please|rams|sorry|actually|also)\b[,.!]?\s*)*"
    r"(?:(?:i (?:just )?(?:want|wanted|need|would like|'d like) to (?:know|ask|find out|check)|i(?:'m| am| was)(?: just)? (?:wondering|asking|curious)|"
    r"(?:can|could|would|will) you (?:please |just )?(?:tell|show|help|let) me(?: know| understand| find)?(?: out)?|(?:please )?tell me|do you know|"
    r"my question is|the question is|i have a question)\b[,:]?\s*(?:about (?=(?:what|how|when|where|who|why|which)\b)|that |if )?)?", re.I)


def tidied(text: str) -> str:
    """A question as it would be typed. Spoken ones come with hesitations and a run-up: "um so can you tell me how…"."""
    text = _HESITATION.sub("", text).strip()
    text = re.sub(r"\b(?:ww|world war )(?:2|ii|two)\b|\b(?:2nd|second) world war\b", "World War II", text, flags=re.I)
    text = re.sub(r"\b(?:ww|world war )(?:1|i|one)\b|\b(?:1st|first) world war\b", "World War I", text, flags=re.I)
    # "My boss says they count, so do bank holidays…": the question starts after "so".
    lead_in = re.match(rf".{{15,}}?\bso (?=(?:{_ASKS})\b)", text, re.I)
    text = text[lead_in.end():] if lead_in else text
    # Why someone is asking isn't part of what they ask. An "if" is, so that stays.
    reason = re.search(r"\s,?(?:because|cause|cuz|since (?:i|my|we|our)|as (?:i|my|we)|while (?:i|my|we))\b", text, re.I)
    if reason and len(text[:reason.start()].split()) >= 4 and not re.match(r"\s*why\b", text, re.I):
        text = text[:reason.start()].strip(" ,")
    rest = text[_RUN_UP.match(text).end():].strip()
    return rest if len(re.findall(r"\w+", rest)) >= 2 else text


def main_clause(text: str) -> str:
    """The question without the story around it: "how long can I borrow a camera if I am away with my team"."""
    asks = re.search(rf"\b(?:{_ASKS})\b", text, re.I)
    if asks and asks.start() and re.match(r"(?:if|because|since|as|when|while|after|before|i|my|we|our)\b", text, re.I) and re.search(
            r"\b(?:who|what|when|where|why|which|how|can|could|do|does|should|must|will)\b(?!.*\b(?:who|what|where|why|which|how)\b)", text, re.I):
        last = [match.start() for match in re.finditer(r"\b(?:who|what|where|why|which|how)\b", text, re.I)]
        text = text[last[-1]:] if last else text  # the story came first
    cut = re.search(r"\s,?(?:if|because|since|cause|cuz|as i|when i|when we|while|so that|given that|considering|even though|although|but|for my|with my|and i|and we|"
                    r"and my)\b", text, re.I)
    return text[:cut.start()].strip(" ,") if cut and len(text[:cut.start()].split()) >= 4 else text


def read_question(text: str, before: Question | None = None) -> list[Question]:
    """One entry for each thing asked. `before` is the question this one may be following up."""
    made: list[Question] = []
    for part in _parts(text):
        made.append(_read(part, made[-1] if made else before, bool(made)))
    for item in made:
        item.among = len(made) > 1
    return made


def _parts(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    pieces = [piece.strip() for piece in re.split(r"(?<=\?)\s+", text) if re.search(r"\w", piece)]
    parts: list[str] = []
    for piece in pieces:
        halves = re.split(rf",?\s+(?:and|also|then)\s+(?=(?:{_ASKS})\s)", piece, flags=re.I)
        # "Who applies and how" is one question; "How long is it and who approves it" is two.
        if len(halves) > 1 and all(len(half.split()) >= 3 for half in halves):
            parts += halves
        else:
            parts.append(piece)
    return parts[:4] or [text]


def _read(text: str, before: Question | None, same_breath: bool) -> Question:
    low = " " + re.sub(r"[^\w£$€₹%/&'.+-]+", " ", text.lower().replace("’", "'")).strip(" .") + " "
    kind, wants, unit = _shape(low)
    extreme = 1 if re.search(rf"\b({_HIGH})\b", low) and not re.search(r"\bat most\b", low) else 0
    extreme = -1 if re.search(rf"\b({_LOW})\b", low) and not re.search(r"\bat least\b", low) else extreme
    if re.search(r"\b(most|top|least|maximum|minimum)\b", low) and not re.search(r"\bwhich\b", low):
        extreme = 0  # "the maximum entitlement" is a fact to look up, not a comparison
    if extreme and re.search(r"cheap|expensive|costl", low):
        wants = ("money",)

    terms = _terms(text)
    if kind == "summary":  # "summarise the key points of": the request, not its subject
        for term in terms:
            if re.fullmatch(r"summar\w+|overview|tl;?dr|tl|dr|gist|key|main|points?|ideas?|takeaways?|short|brief|briefly|quick|whole|entire|"
                            r"contents?|link|links|website|site|book|lines?|sentences?|words?|bullets?|paragraphs?|simple|terms|\d+", term.word):
                term.weight = 0.12
    if kind == "list" and unit:  # "the steps", "the types": a list may never call itself that
        for term in terms:
            if term.word == unit:
                term.type_word = True
    if extreme:  # "highest" is worked out by comparing, so it needn't appear anywhere
        terms = [term for term in terms if not re.fullmatch(rf"{_HIGH}|{_LOW}|expensive", term.word)]
    content = [term for term in terms if term.weight == 1]
    opener = re.match(r"\s*(and|or|but|what about|how about|also|then|ok(?:ay)?|so)\b", text, re.I)
    pointing = re.search(r"\b(it|its|they|them|their|that|this|those|these|he|she|him|her|his|ones?|there|same)\b", low)
    follows = before is not None and (not content or bool(opener) or (bool(pointing) and len(content) <= 4) or (
        same_breath and len(content) <= 2))
    # "How much is a child passport?" is answered by "It costs £66.50": a word the answer is likely to use.
    for want, cue in (("money", "cost"), ("date", "date"), ("place", "location")):
        if want == (wants or ("",))[0] and not any(cue in term.forms for term in terms):
            terms.append(Term(cue, 0.4, {cue: 1.0, **{next(iter(other)): SYNONYM for other in synonyms(cue) if len(other) == 1}}, implied=True))
    if kind == "fact" and not wants and re.match(r"\s*(?:do|does|did|can|could|is|are|was|were|has|have|will|should)\b", low):
        for term in terms:  # "do lions live in groups?" is about groups, more than about living
            if term.weight == 1 and re.fullmatch(r"live|have|get|go|come|work|stay|exist|like|want|need", term.word) and len(content) > 2:
                term.weight = 0.4
    if follows:
        have = {form for term in terms for form in term.forms}
        replaced = bool(opener) and any(term.name for term in content)  # "and in Oslo?" takes the place of Lisbon
        for term in before.terms:
            if replaced and term.name:
                continue
            if term.weight >= CARRIED and not any(form in have for form, value in term.forms.items() if value == 1):
                terms.append(Term(term.word, term.weight * CARRIED, term.forms, term.phrases, term.name))
        if not wants and kind == "fact" and (opener or not content):
            kind, wants, unit = before.kind, before.wants, before.unit
    sides = _sides(text) if kind == "compare" else []
    if kind == "compare" and len(sides) < 2:
        kind = "fact"
    named = re.search(r"\b(?:tell me (?:more )?about|explain|describe|details? (?:of|on|about)|info(?:rmation)? (?:on|about|regarding)|know (?:more )?about|"
                      r"know the|talk about|list (?:all|the|of)|what does it say about|what about)\b", low)
    asks = re.search(rf"\b(?:{_ASKS})\b", re.sub(r"what does it say about|what about|can you|could you|will you", "", low))
    topic = kind in ("fact", "define", "list") and not extreme and (bool(named) or not asks) and len([t for t in terms if t.weight >= 0.5 and not t.implied]) <= 4
    return Question(text, kind, wants, terms, unit, extreme, sides, follows, topic)


def _shape(low: str) -> tuple[str, tuple[str, ...], str]:
    def has(pattern: str) -> bool:
        return re.search(rf"\b(?:{pattern})\b", low) is not None

    if has(r"summar(?:y|ise|ize|ies|ised|ized)|overview|tl ?;?dr|gist|key (?:points|takeaways|ideas)|main (?:points|ideas|takeaways)|"
           r"in short|in brief|(?:document|page|paper|file|this|it|article|pdf|book|link|site|website) (?:is )?(?:all )?(?:about|say|cover|talk about|contain)") and not has(r"how|when|who|say about \w+|cover about \w+"):
        return "summary", (), ""
    if has(r"compare|comparison|differences? between|differs?|versus|vs") and not has(r"how (?:do|can|should|to|would) (?:\w+ )?compare"):
        return "compare", (), ""
    if has(r"e-?mail|phone|telephone|contact|website|url|web address|helpline|link to|link for"):
        return "fact", ("contact",), ""
    if has(r"how many"):
        counted = re.search(r"how many (?:\w+ )??(\w+)", low)
        following = re.search(r"how many (?:[\w-]+ ){0,2}?([\w-]+s)\b", low) or re.search(r"how many ([\w-]+)", low)
        noun = (following or counted).group(1) if following or counted else ""
        spans = r"minutes|hours|days|weeks|months|years|terms|semesters"
        return "fact", ("duration", "number") if re.fullmatch(spans, noun) else ("number",), noun
    if has(r"how much .*weighs?|(?:what|how much) (?:is|are|was|were) .*\bweights?"):
        return "fact", ("measure", "number"), ""
    if has(r"what(?:'s| is| was) (?:the |its |their )?(?:total |current |estimated )?population"):
        return "fact", ("number",), ""
    if has(r"how much"):
        noun = re.search(r"how much (?!(?:is|are|was|were|do|does|did|will|would|can|could|should|to|for|money|it|has|have|if)\b)([\w-]+)", low)
        if noun and not re.fullmatch(_MONEY, noun.group(1)):
            return "fact", ("duration", "measure", "number"), noun.group(1)
        return "fact", ("money", "percent"), ""
    if has(r"how often|how frequently|how regularly|frequency"):
        return "fact", ("frequency", "duration"), ""
    if has(r"how long|how soon|how quickly|duration|how late"):
        return "fact", ("duration", "number"), ""
    if has(r"how (?:far|high|tall|deep|wide|heavy|fast)"):
        return "fact", ("measure",), ""
    if has(r"how (?:big|large|hot|cold)"):
        return "fact", ("measure", "number"), ""
    if has(r"how old|what age|which age|age limit"):
        return "fact", ("age", "number"), ""
    if has(r"how (?:efficient|accurate|strong|likely|common|effective)"):
        return "fact", ("percent",), ""
    if has(r"what(?:'s| is| was| are) the (?:\w+ )?(?:mass|weight|height|length|width|depth|size|speed|distance|area|temperature|altitude|elevation)"):
        return "fact", ("measure", "number"), ""
    if has(r"what percentage|what percent|what proportion|what share"):
        return "fact", ("percent",), ""
    if has(r"time limit|time frame|timeframe|deadline"):
        return "fact", ("duration", "date"), ""
    if has(r"when|what date|which date|what day|which day|what year|which year|what time|which month|what month"):
        if has(r"when (?:do|should|can|must|will|would|may) (?:i|we|you|they|one|people|students?)"):
            return "fact", ("condition", "date"), ""  # a rule, not a day in the calendar
        return "fact", ("date", "condition"), ""
    if has(r"who (?:has to|have to|needs? to|must|should|pays?|is (?:eligible|entitled|allowed|exempt)|qualifies)"):
        return "fact", ("condition", "person"), ""
    if has(r"who|whom|whose"):
        return ("list" if has(r"who all|who are") else "fact"), ("person",), ""
    if has(r"(?:what|which) (?:\w+ )?reasons"):
        return "list", (), ""
    if has(r"(?:is|are|was) .*(?:called|named)|(?:the|their|its) names? (?:of|for)|what name|whose name"):
        return "fact", ("name",), ""
    if has(r"why|reasons? (?:for|why)|what causes?|what caused|how come"):
        return "why", ("reason",), ""
    if has(r"how (?:do|does|did|to|can|could|should|would|is|are|was|were|will|must)|steps?|process for|procedure") and not has(r"what is|what are"):
        return "how", (), ""
    if has(r"what(?:'s| is| was| are) (?:the )?(?:\w+ ){0,2}(?:maximum|minimum|max|min|limit)"):
        return "fact", ("number",), ""
    if has(r"where"):
        return "fact", ("place",), ""
    plural = re.search(r"\b(?:what|which)(?! (?:do|does|did|can|could|should|will|would|has|have|is|was|if)\b)(?: (?:are|were))?(?: (?:the|all|some|main|different|various|its|their|my|key))* (?:\w+ )??(\w+s)\b", low)
    if has(r"what(?:'s| is| are| does| do) (?:\w+ ){0,3}(?:included?|includes|contain)"):
        return "list", (), ""
    if (short := re.match(r" (?:the )?(?:main |different |various )?(types|kinds|sorts|symptoms|causes|benefits|advantages|disadvantages|examples|features|uses|stages|rules|requirements) of ", low)):
        return "list", (), short.group(1)
    if has(r"list|types? of|kinds? of|examples? of|what all") or has(
            r"what (?:do|should|must|will|would) (?:i|we|you|they|one|students?|people)(?: \w+)? (?:need|bring|submit|provide|do|have)") or (
            plural and not re.fullmatch(r"(?:happens|does|\w*ings?|needs|means|gets|takes|is|was|does|has|this|\w*ss|\w*us|\w*is|address|status|process|basis|bus)", plural.group(1))):
        return "list", (), plural.group(1) if plural else ""
    if has(rf"what (?:is|was|are|were) the (?:\w+ )*?(?:{_MONEY})") or has(rf"^ (?:\w+ )*(?:{_MONEY})\b"):
        return "fact", ("money", "percent"), ""
    if has(r"(?:what|who) (?:is|are|was|were|does)|what's|define|definition|meaning|stands? for|explain|describe|tell me about"):
        return "define", (), ""
    return "fact", (), ""


_DOERS = frozenset(("i", "you", "we", "they", "he", "she", "it", "to", "people", "one", "someone"))


def _terms(text: str) -> list[Term]:
    found: list[Term] = []
    seen: set[str] = set()
    listed = tokens(text)
    # These say what form the answer takes, and `wants` already looks for that.
    form = {word for match in re.finditer(r"\b(?:time (?:limit|frame)|timeframe|deadline|duration|frequency)\b", text.lower())
            for word in match.group().split()}
    low = " " + " ".join(stem(word) for word, _ in listed) + " "
    sayings = [(phrase, others) for phrase, others in synonym_phrases() if f" {' '.join(phrase)} " in low]
    for index, (word, position) in enumerate(listed):
        if word in STOP:
            continue
        forms = word_forms(word)
        if not forms or forms[0] in seen:
            continue
        seen.add(forms[0])
        written = text[position:position + len(word)]
        name = bool(re.search(r"\d", word)) or (written[:1].isupper() and index > 0) or (written.isupper() and len(written) > 1)
        before = listed[index - 1][0] if index else ""
        refers = word in ITSELF and re.fullmatch(r"this|the|these|that|your|my|whole|entire|each|of|in", before)
        key = False
        weight = 0.12 if (word in FILLER or refers) and not name else 0.5 if word in ("before", "after", "during") else 1.0
        if word in ("maximum", "minimum", "max", "min"):
            weight = 0.5
        elif word in form:
            weight = 0.12
        elif (word in ("take", "takes") and re.search(r"how long", low)) or (word in ("need", "needed") and re.match(r" (?:what|which) ", low)):
            weight, key = 0.7, True  # "how long does it take", "what do I need": here these are the point of the question
        elif weight == 1 and before in _DOERS:
            weight = 0.6  # "how long can I keep it": documents often use another verb
        if before == "how" and weight == 1:
            weight = 0.3  # "how old", "how tall": the answer gives the figure, often without the word
        elif index < len(listed) - 1 and re.fullmatch(r"which|what", before) and not re.fullmatch(
                r"is|are|was|were|of|for", listed[index + 1][0]) and weight == 1:
            weight = 0.5  # "which rocket launched it": the answer names one, without saying "rocket"
        term = Term(word, weight, {forms[0]: 1.0, **{part: 0.55 for part in forms[1:]}}, name=name, key=key)
        if len(forms) > 1:
            term.phrases.append((frozenset(forms[1:]), 0.95))
        for other in synonyms(forms[0]):
            if len(other) == 1:
                term.forms.setdefault(next(iter(other)), SYNONYM)
            else:
                term.phrases.append((other, SYNONYM))
        found.append(term)
    # "time off" means leave: the expression as a whole gets the other ways of saying it.
    for phrase, others in sayings:
        carrier = next((term for term in found if stem(term.word) in phrase), None)
        if carrier:
            # The other words of the expression mean little apart from it.
            for term in found:
                if term is not carrier and stem(term.word) in phrase and not term.name:
                    term.weight = min(term.weight, 0.12)
            carrier.weight = 1.0
            for other in others:
                if len(other) == 1:
                    carrier.forms.setdefault(next(iter(other)), SYNONYM)
                else:
                    carrier.phrases.append((other, SYNONYM))
    return found


def _sides(text: str) -> list[str]:
    text = text.strip(" ?.")
    for pattern in (r"\bbetween\s+(.+?)\s+and\s+(.+)$", r"^(?:.*\bcompare\s+)?(.+?)\s+(?:vs\.?|versus|compared (?:to|with))\s+(.+)$",
                    r"\bcompare\s+(?:.*?\b(?:for|of|in)\s+)?(.+?)\s+(?:and|with|to)\s+(.+)$",
                    r"\bhow (?:does|do|is|are)\s+(.+?)\s+(?:differ(?:ent)?)\s+(?:from|to)\s+(.+)$"):
        match = re.search(pattern, text, re.I)
        if match:
            first, second = (re.sub(r"^(?:the|a|an)\s+", "", side.strip(), flags=re.I) for side in match.groups())
            shared = second.split()[1:]
            if len(first.split()) == 1 and shared and first.islower() and shared[-1].lower() not in first.lower():
                first = " ".join([first, *shared])  # "supervised and unsupervised learning"
            return [first, second]
    return []

"""Shortens a sentence to what was asked, without changing what it says.

Brackets, asides and extra facts go. Conditions stay: "if", "unless", "only" and "not" can turn an answer round.
"""
import re

from server.answering.grammar import _AUX, is_verb, sentence
from server.answering.language import bare, plain, sentences, words

ENOUGH = 24  # words; past this, parts that don't bear on the question are dropped

_CONDITION = re.compile(r"\b(?:if|unless|except|only|until|provided|not|never|no|cannot|can't|don't|doesn't|isn't|aren't|won't|must|without|as long as|"
                        r"up to|at least|minimum|maximum)\b", re.I)
_ASIDE = re.compile(r"(?:which|who|whose|whom|where|including|such as|like|especially|particularly|notably|mainly|often|usually|sometimes|typically|"
                    r"also|thus|therefore|hence|although|though|while|whereas|despite|following|according to|because|since|as|with|along with|together with|"
                    r"making|leading|resulting|allowing|causing|meaning|being|having|based|known|called|named|consisting|comprising|ranging|among|"
                    r"for example|for instance|e\.g|i\.e|namely|in addition|as well as|not to mention|followed by|from|in|of)\b", re.I)
_TIE = re.compile(r"^(?:for example|for instance|however|also|in addition(?! to)|additionally|but|so|and|therefore|thus|hence|as a result|moreover|"
                  r"furthermore|in fact|indeed|in general|generally|typically|traditionally|historically|note that|note|please note(?: that)?|as such|consequently|"
                  r"similarly|likewise|meanwhile|on the other hand|in contrast|in particular|overall|instead|then|finally|first(?:ly)?|second(?:ly)?)\b[,:]?\s+", re.I)
# "a system of…" says nothing without what follows it; "a large cat" does.
_VAGUE = frozenset("""
system process type kind form method way term set group field collection concept technique measure act practice branch one part name word phrase
state condition series class category area study science procedure approach theory model framework means tool phenomenon situation problem
property ability result idea document standard rule number amount list document programme program service place person people someone something
capability ability capacity use application attempt standard cycle stage period event product substance unit structure function
""".split())  # noqa: SIM905


def _count(text: str) -> int:
    return len(re.findall(r"[^\W_]+(?:[.'’\-/][^\W_]+)*", text))


def _bears(text: str, wanted: frozenset[str]) -> bool:
    return bool(set(words(text)) & wanted)


def shorten(text: str, wanted: frozenset[str] = frozenset(), value: str = "", limit: int = ENOUGH, key: frozenset[str] = frozenset(),
            examples: bool = False) -> str:
    """`wanted` are the question's own words, `value` the figure or name that answers it. Neither is ever cut away.

    `key` is the one idea the question turns on: the part that speaks of it stays, even as an aside. So do `examples`
    ("such as…") when they are what was asked for."""
    text = plain(text)
    text = re.sub(r"\s*\((?![^()]*\))|\s*\[[^\]]*\]", "", text)
    for _ in range(2):  # brackets inside brackets
        text = re.sub(r"\s*\(([^()]*)\)", lambda match: match.group(0) if value and value in match.group(0) else "", text)
    if text.count("(") != text.count(")"):
        text = re.sub(r"[()]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if _count(text) > limit and len(each := [text[start:end] for start, end in sentences(text)]) > 1:
        # An entry of several sentences: the ones that fit, from the one with the answer in it.
        first = next((place for place, one in enumerate(each) if value and value in one), 0)
        kept = each[first]
        for one in each[first + 1:]:
            if _count(kept) + _count(one) > limit:
                break
            kept += " " + one
        text = kept
    while (tie := _TIE.match(text)) and _count(text[tie.end():]) >= 4:
        text = text[tie.end():]
    text = re.sub(r"(?<=\w)—(?=\w)", " — ", text)
    # An aside between dashes, or everything after one.
    text = re.sub(r"\s[–—-]\s[^–—]{3,120}\s[–—-]\s", lambda match: match.group(0) if value and value in match.group(0) else " ", text)
    before_cuts = text
    text = _keep_main(text, r"\s[–—]\s|\s-\s", wanted, value)
    text = _keep_main(text, r";\s*", wanted, value)
    text = _drop_asides(text, wanted, value, limit, key, examples)
    if _count(text) > limit:
        text = _drop_tail(text, wanted, value, limit)
    text = re.sub(r"[\s,]+(?:who|which|that|where|when|and|or|but|of|to|by|with|the|a|an|in|for|from|as)\W*$", "", text)
    return sentence(text if _complete(text) or not _complete(before_cuts) else before_cuts)


def has_verb(text: str) -> bool:
    low = [word.strip(",.;:'’\"()").lower() for word in text.split()]
    return any(word in _AUX or (is_verb(word) and not word.endswith("ing")) for word in low)


def _complete(text: str) -> bool:
    """Whether what is left still stands as a sentence: "completed when Hawking" doesn't."""
    last = re.split(r"\b(?:when|that|if|because|which|who|while|although|where|unless|until)\b", text)[-1]
    return has_verb(text) and (last == text or has_verb(last))


def _keep_main(text: str, divider: str, wanted: frozenset[str], value: str) -> str:
    """Of parts that could each stand alone, the first that holds the answer, plus any that limits it."""
    parts = re.split(divider, text)
    if len(parts) < 2 or _count(parts[0]) < 3:
        return text
    held = [len(set(words(part)) & wanted) for part in parts]
    main = next((part for part in parts if value and value in part), parts[0] if held[0] >= max(held) - 1 else parts[held.index(max(held))])
    kept = [part for part in parts if part is main or (part is not parts[0] and re.match(r"(?:unless|except|only|but (?:only|not))\b", part, re.I))]
    return ", ".join(kept)


_ADJECTIVE = re.compile(r"(?:ed|ing|al|ic|ous|ful|ive|able|ible|ary|ory|less|ish|ent|ant|y|large|small|long|short|big|round|dark|old|new|low|high)$")


def _segments(text: str) -> list[str]:
    """Splits at commas, but keeps a list ("plants, algae and bacteria") or a run of adjectives in one piece."""
    raw = re.split(r",\s+(?!\d{3}\b)", text)

    def ends_list(part: str) -> bool:
        """The last entry of a list: "and giraffe", or "gemsbok and giraffe"."""
        if re.match(r"(?:and|or)\s+(?!(?:it|they|he|she|this|these|is|are|was|were|has|have|can|may|will|must|so|then|thus|also|not)\b)", part, re.I):
            return _count(part) <= 7 and not is_verb(part.split()[1].lower()) if len(part.split()) > 1 else False
        return _count(part) <= 6 and bool(re.search(r"\s(?:and|or)\s", part)) and not _verbal(part)

    joined: list[str] = []
    index = 0
    while index < len(raw):
        end = index
        for later in range(index + 1, min(len(raw), index + 12)):
            if ends_list(raw[later]):
                end = later
                break
            if _count(raw[later]) > 6 or _ASIDE.match(raw[later]) or _verbal(raw[later]):
                break
        if end == index and index + 1 < len(raw):  # "roasted, ground coffee beans"
            last = raw[index].split()[-1].lower() if raw[index].split() else ""
            first = raw[index + 1].split()[0].lower() if raw[index + 1].split() else ""
            if _ADJECTIVE.search(last) and not is_verb(first) and not _ASIDE.match(raw[index + 1]) and first not in _OPENERS and _count(
                    raw[index]) < 14 and not re.match(r"\w+(?:ly|ing)$", first):
                raw[index + 1] = f"{raw[index]}, {raw[index + 1]}"
                index += 1
                continue
        joined.append(", ".join(raw[index:end + 1]))
        index = end + 1
    return joined


_NOUNS_TOO = frozenset("""type form name state place point plan group land light water book house face cost rate value range time result result cause use
work study report test mark order host guide record process program claim process answer change charge check""".split())  # noqa: SIM905
_OPENERS = frozenset(["a", "an", "the", "this", "these", "that", "those", "it", "they", "he", "she", "we", "you", "i", "there", "his", "her", "its", "their", "and", "but", "or", "so", "not", "to", "by", "one", "two"])


def _verbal(part: str) -> bool:
    """Whether a part has a verb of its own, and so isn't just an entry in a list."""
    low = part.lower().split()
    return any(word in _AUX for word in low)


def _drop_asides(text: str, wanted: frozenset[str], value: str, limit: int, key: frozenset[str] = frozenset(), examples: bool = False) -> str:
    parts = _segments(text)
    if len(parts) < 2:
        return text
    kept: list[tuple[str, bool]] = []  # part, whether something was dropped just before it
    dropped = False
    gap: list[str] = []  # what was dropped since the last part that stayed
    long = _count(text) > limit
    owed = False  # after "If you are late," the sentence still has to say what happens
    for index, part in enumerate(parts):
        holds = (bool(value) and value in part) or (examples and bool(re.match(r"(?:such as|including|like|for example|e\.g)\b", part, re.I))) or (
            bool(key) and _bears(part, key) and not any(_bears(other, key) for other, _ in kept))
        starts = part.split(" ")[0].lower().strip("'’\"“‘")
        if index == 0:
            leading = re.match(r"(?:in|at|on|during|since|as|from|by|after|before|under|within|with|for|to|when|whenever|while|although|though|because|if|"
                               r"unless|once|where|despite|according to|between|among|over|throughout|like|unlike)\b", part, re.I)
            # "For long blocks of text," limits what follows; "In 1903," or "Among felids," only sets the scene.
            if leading and not (holds or _CONDITION.search(part) or _bears(part, wanted) or re.match(r"(?:when|to|before|after|once|for|with|under)\b", part, re.I)):
                continue
            kept.append((part, False))
            owed = bool(leading)
            continue
        clause = bool(re.match(r"(?:and|but|so|yet|or)\s+", part, re.I))
        aside = bool(_ASIDE.match(part)) or bool(re.match(r"(?:an?|one|\w+ing|\w+ed)\b", part, re.I)) or starts == "not"
        if owed or not kept or not has_verb(" ".join(other for other, _ in kept)):
            if clause and owed:
                kept.append((part, False))  # a second condition
                continue
            kept.append((part, False))
            owed = False
            continue
        coming = re.split(r"\.\s", parts[index + 1])[0] if index + 1 < len(parts) else ""
        series = re.match(r"(?:and|or)\b", coming, re.I) and not has_verb(coming) and _count(part) <= 4 and not _ASIDE.match(part)
        if series and not dropped:
            kept.append((part, False))  # "not on the same rank, file, or diagonal": leaving one out changes the rule
            continue
        limits = bool(_CONDITION.search(part))
        resumes = dropped and not clause and (starts in _AUX or starts in ("to", "by", "into", "from", "for", "on", "through") or (
            is_verb(starts) and (re.search(r"(?:[^s]s|ed)$", starts) or starts not in _NOUNS_TOO) and not aside))
        if resumes or holds or (limits and not aside) or (limits and re.match(r"(?:unless|except|only|if|but|not)\b", part, re.I)) or (
                _bears(part, wanted) and not aside) or (not aside and not clause and not long):
            if dropped and not resumes and not clause and not re.match(r"(?:unless|except|only|if|but|not|when|where|which|who|of|in|on|at|by|to|for|from|with|as|after|before|during|into|because)\b", part, re.I):
                kept += [(other, False) for other in gap]  # "from Ahmedabad to Dandi, Gujarat": the end makes no sense without the middle
                dropped = False
            kept.append((part, dropped))
            dropped, gap = False, []
        else:
            dropped = True
            gap.append(part)
    if not kept:
        return text
    said = kept[0][0]
    for part, after_gap in kept[1:]:
        said += (" " if after_gap and not re.match(r"(?:and|but|so|or)\b", part, re.I) else ", ") + part
    return said if _count(said) >= 3 else text


def _drop_tail(text: str, wanted: frozenset[str], value: str, limit: int) -> str:
    """Cuts a long sentence at its last natural joint after the answer."""
    best = None
    for match in re.finditer(r",?\s(?:and|but|so|which|who|where|while|because|although|whereas|as|by|for|with|from|through|using|to|that)\s", text):
        head, tail = text[:match.start()], text[match.end():]
        if _count(head) < 7 or _count(head) > limit + 4:
            continue
        if re.match(r"(?:if|when|whenever|while|although|though|because|once|unless|after|before|since)\b", head, re.I) and "," not in head:
            continue  # only half a sentence
        if (value and value not in head) or _CONDITION.search(match.group(0) + tail) or (_bears(tail, wanted) and not _bears(head, wanted)):
            continue
        joint = match.group(0).strip(" ,").lower()
        starts = tail.split(" ")[0].lower()
        # "and becomes…", "which is…" can go. "to encode patterns" or "by adding" usually says what the thing does.
        clean = joint in ("which", "who", "while", "because", "although", "whereas", "so", "but") or (
            joint == "and" and (is_verb(starts) or starts in ("it", "they", "this", "these", "he", "she", "the")))
        if clean:
            best = head
    while best and re.search(r"\s(?:and|or|but|because|of|to|by|with|for|from|in|on|at|as|the|a|an|both|that|which|who|is|are|was|were)$", best, re.I):
        best = best.rsplit(" ", 1)[0].rstrip(" ,")
    return best or text


def definition(text: str, subject: str) -> str | None:
    """"The lion (Panthera leo) is a large cat of the genus Panthera that occurs in…" becomes "a large cat"."""
    text = bare(plain(text))
    match = re.search(r"\b(?:is|are|was|were|means|refers to|stands for|describes)\s+(?:defined as\s+|the term for\s+|simply\s+|essentially\s+|usually\s+)?(.+)$", text)
    if not match:
        return None
    said = match.group(1).strip().rstrip(".")
    # The comma between two adjectives ("roasted, ground beans") isn't a place to stop.
    said = re.sub(r"\b([\w-]+(?:ed|al|ic|ous|ful|ive|able|ary|less|ish|y|level|purpose|term|large|small|long|short|round)), (?=(?!and\b|or\b|which\b|who\b|a\b|an\b|the\b)[\w-]+ [a-z])", "\\1\u201a ", said)
    said = shorten(said, limit=22).rstrip(".")
    said = said[0].lower() + said[1:] if re.match(r"(?:An?|The|One|Any|When|Where)\b", said) else said
    several = re.match(r"(an? [^,]{3,40}(?:, [^,]{3,40}){1,4},? and [^,]{3,40}?)(?=\s(?:who|that|which|from|of|in)\b|,|$)", said)
    if several:  # "an Indian lawyer, anti-colonial nationalist, and political ethicist"
        return several.group(1).replace("\u201a", ",")
    joint = re.search(r"\sand (?=(?:an?|the|always|often|usually|also|can|is|are|has|have|may|was|were)\s)|\s(?=[a-z]+(?:ed|wn|en|de) (?:from|by|with|of|to|for|in|on|as)\b)|\s(?:of|that|which|who|where|in|for|by|with|from|to|used|when|on|at|native|found|based|between|consisting|made|designed|"
                      r"developed|created|caused|located|known|called)\b|(?<!-level)(?<!ed)(?<!-purpose)(?<!-term),(?! [\w-]+ [\w-]+$)", said)
    noun = said[:joint.start()] if joint else said
    head = noun.split()[-1].lower() if noun.split() else ""
    if joint and head and head not in _VAGUE and head.rstrip("s") not in _VAGUE and not re.match(r"(?:when|where|how|one)\b", said):
        tail = said[joint.start():]
        # What it's for, made of or part of belongs to the idea; where it lives and its family tree don't.
        keep = re.match(r"\s(?:for|used (?:to|for|as)|made (?:of|from|by)|(?:\w+(?:ed|wn|en|de)) (?:from|by|with|to|for|as)|between|caused by|designed (?:to|for)|to|that|who|by)\s[^,]{3,110}", tail) or re.match(
            r"\s(?:of|in) (?!the (?:genus|family|species|order|class|subfamily|tribe)\b)[^,]{2,60}?(?=\s(?:that|which|who|in|native|found|located)\b|,|$)", tail)
        if keep and re.match(r"\sthat (?:occurs?|lives?|is (?:native|found|located)|inhabits?|ranges?)\b", keep.group(0)):
            keep = None
        said = noun + (keep.group(0) if keep else "")
        if not keep and len(noun.split()) == 2 and (rest := re.match(r"[^,;]{8,110}", tail)) and not re.match(r"\s?(?:and|native|found|located)\b", tail):
            said = noun + rest.group(0)  # "a polymer" alone says too little
    said = said.strip(" ,;").replace("\u201a", ",")
    if re.match(r"when\b", said) and not has_verb(said.partition(" ")[2]):
        return None
    return said if said and _count(said) >= 1 else None

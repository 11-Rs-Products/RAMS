"""Words, sentences and synonyms: what the answering engine knows about language."""
import functools
import re
import unicodedata
from pathlib import Path

STOP = frozenset("""
a an and are as at be been being but by can could did do does for from had has have he her his how i if in into is it its me my
of on or our shall she should so than that the their them then there these they this those to us was we were what when where
which who whom whose why will with would you your yours mine myself yourself ones himself herself itself ourselves themselves someone's am im i'm it's don't doesn't isn't aren't
""".split())  # noqa: SIM905

# Common in questions, but says little about what the answer looks like.
FILLER = frozenset("""
about all also amount any anything ask actually answer bit describe detail details doing done each else
ever every exactly example explain file find get gets getting give given go going got happen happens help here info
information just kind know let like list long look make many maximum mean means mention mentioned minimum more most much must
need needed needs number often one only other please possible question really related say says show some
something sort specific take takes taken tell text thing things time total try type use used using want way work
able may might per very own have need someone anyone out can't cannot compare comparison between
difference versus vs if name names named called title word words stand stands people person become becomes became
""".split())  # noqa: SIM905

# These name the document itself in "what is this paper about?", and are ordinary words in "which documents do I need?".
ITSELF = frozenset(["document", "documents", "page", "pages", "paper", "article", "report", "file", "pdf", "book", "text", "guide", "website", "site", "source"])

_IRREGULAR = {
    "paid": "pay", "used": "use", "using": "use", "uses": "use", "sent": "send", "took": "take", "taken": "take", "gave": "give",
    "given": "give", "wrote": "write", "written": "write", "got": "get", "met": "meet", "kept": "keep", "held": "hold",
    "made": "make", "making": "make", "began": "begin", "begun": "begin", "bought": "buy", "sold": "sell", "built": "build",
    "found": "find", "lost": "lose", "flew": "fly", "ran": "run", "led": "lead", "spent": "spend", "taught": "teach",
    "children": "child", "people": "person", "men": "man", "women": "woman", "feet": "foot", "chose": "choose",
    "chosen": "choose", "came": "come", "went": "go", "gone": "go", "knew": "know", "known": "know", "driven": "drive",
    "drove": "drive", "grew": "grow", "grown": "grow", "broke": "break", "broken": "break", "stolen": "steal", "stole": "steal",
    "fell": "fall", "fallen": "fall", "rose": "rise", "risen": "rise", "criteria": "criterion", "analyses": "analysis",
    "dying": "die", "died": "die", "dies": "die", "lying": "lie", "tying": "tie", "taking": "take", "having": "have", "coming": "come", "wives": "wife", "won": "win", "fought": "fight", "caught": "catch", "ate": "eat", "eaten": "eat",
    "leaves": "leave", "halves": "half", "indices": "index", "matrices": "matrix", "ins": "in",
}
# Short verbs whose endings the general rule leaves alone, because so little would remain: "eating", "living".
_SHORT = frozenset(["eat", "pay", "buy", "fly", "try", "add", "ask", "act", "aim", "end", "fit", "own", "say", "see", "win", "run", "cut", "set", "sit", "let", "hit", "lay", "lie", "tie", "die", "owe"])
_SHORT_E = frozenset("""live give take make have move lose dose rate bake care cure fire hire hide ride rise save size type vote wake name note
race rule time date base bite come face hope like love mate mine use fine""".split())  # noqa: SIM905
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_WORD = re.compile(r"[^\W_]+(?:[.'’\-/&][^\W_]+)*")
_SUFFIXES = ("ations", "ation", "ments", "ment", "ings", "ing", "edly", "ies", "ied", "als", "al", "ers", "er", "ed", "es", "ly", "s")


@functools.lru_cache(maxsize=100_000)
def stem(word: str) -> str:
    """Light English stemming: enough that 'approves', 'approved' and 'approval' meet."""
    if word in _IRREGULAR:
        return _IRREGULAR[word]
    for ending in ("ing", "ed"):
        if word.endswith(ending) and 2 < len(word) - len(ending) < 4:
            base = word[:-len(ending)]
            if base in _SHORT or f"{base}e" in _SHORT_E:
                return base if base in _SHORT else f"{base}e"
    if len(word) == 4 and word.isalpha() and word.endswith("s") and word[-2] not in "sui":
        return word[:-1]
    if len(word) < 5 or not word.isascii() or not word.isalpha():
        return word
    if re.search(r"ion(?:ed|ing|er|ers)$", word):
        word = re.sub(r"(?:ed|ing|ers?)$", "", word)  # commissioned, mentioned
    if len(word) >= 8 and word.endswith(("ion", "ions")) and not word.endswith(("ation", "ations")):
        word = word.removesuffix("s")[:-3]
        return word.rstrip("e")
    if word.endswith("ies") and len(word) > 5:
        word = word[:-3] + "y"  # agencies, emergencies
    for ending, plain_form in (("ibility", "ible"), ("ability", "able"), ("ency", "ent"), ("ancy", "ant")):
        if word.endswith(ending) and len(word) > len(ending) + 2:  # eligibility, efficiency
            word = word[:-len(ending)] + plain_form
            return word.rstrip("e")
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4 and not word.endswith("ss"):
            word = word[:-len(suffix)] + ("y" if suffix in ("ies", "ied") else "")
            if suffix in ("ing", "ings", "ed", "er", "ers") and len(word) > 4 and word[-1] == word[-2] and word[-1] not in "ls":
                word = word[:-1]  # planned, planning -> plan
            break
    return word.rstrip("e") if len(word) > 4 else word


def tokens(text: str) -> list[tuple[str, int]]:
    """Lower-case words as written, each with its position."""
    text = unicodedata.normalize("NFKC", text) if not text.isascii() else text
    return [(match.group().lower().replace("’", "'"), match.start()) for match in _WORD.finditer(text)]


def word_forms(word: str) -> list[str]:
    """What one written word is indexed as. The first is the whole word; parts of a joined word follow."""
    if _CJK.search(word):  # no spaces between words, so index pairs of characters
        return [word[i:i + 2] for i in range(max(1, len(word) - 1))]
    if word.endswith("'s"):
        word = word[:-2]
    parts = [part for part in re.split(r"[.'\-/&]", word) if part]
    if len(parts) < 2:
        return [stem(word)] if word else []
    joint = word if re.search(r"\d", word) else "-".join(stem(part) for part in parts)
    return [joint, *(stem(part) for part in parts if part not in STOP)] if len(word) > 3 else [joint]


def words(text: str) -> list[str]:
    return [form for word, _ in tokens(text) if word not in STOP for form in word_forms(word)]


# ── Synonyms ────────────────────────────────────────────────────────────

@functools.cache
def _synonyms() -> dict[str, tuple[frozenset[str], ...]]:
    """word -> the ways of saying it, each the set of words that must all be there."""
    found: dict[str, set[frozenset[str]]] = {}
    for line in Path(__file__).with_name("synonyms.txt").read_text("utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        group = [frozenset(words(entry)) for entry in line.split(",")]
        group = [entry for entry in group if entry]
        for entry in group:
            if len(entry) == 1:
                (word,) = entry
                found.setdefault(word, set()).update(other for other in group if other != entry)
    return {word: tuple(sorted(others, key=sorted)) for word, others in found.items()}


def synonyms(word: str) -> tuple[frozenset[str], ...]:
    return _synonyms().get(word, ())


@functools.cache
def synonym_phrases() -> tuple[tuple[tuple[str, ...], tuple[frozenset[str], ...]], ...]:
    """Expressions of several words ("time off"), with the other ways of saying them."""
    found = []
    for line in Path(__file__).with_name("synonyms.txt").read_text("utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            entries = [entry.strip() for entry in line.split(",")]
            for entry in entries:
                if " " in entry:
                    others = [frozenset(words(other)) for other in entries if other != entry]
                    found.append((tuple(stem(word) for word in entry.split()), tuple(other for other in others if other)))
    return tuple(found)


def close_spelling(word: str, known) -> str | None:
    """The known word this is most likely a misspelling of."""
    if len(word) < 5 or not word.isalpha():
        return None
    reach, best = (2 if len(word) >= 8 else 1), None
    for other in known:
        if abs(len(other) - len(word)) <= reach and (other[:1] == word[:1] or other[1:3] == word[1:3]) and other.isalpha():
            away = _distance(word, other, reach)
            if away is not None and (best is None or away < best[0]):
                best = (away, other)
                if away == 1:
                    break
    return best[1] if best else None


def _distance(a: str, b: str, most: int) -> int | None:
    """Edits between two words, counting a swap of neighbours as one. None when it is more than `most`."""
    before, row = [], list(range(len(b) + 1))
    for i, letter in enumerate(a, 1):
        earlier, before, row = before, row, [i]
        for j, other in enumerate(b, 1):
            cost = min(before[j] + 1, row[j - 1] + 1, before[j - 1] + (letter != other))
            if i > 1 and j > 1 and letter == b[j - 2] and a[i - 2] == other:
                cost = min(cost, earlier[j - 2] + 1)
            row.append(cost)
        if min(row) > most:
            return None
    return row[-1] if row[-1] <= most else None


# ── Sentences ───────────────────────────────────────────────────────────

_ABBREVIATION = re.compile(
    r"(?:^|[\s(])(?:e\.g|i\.e|vs|dr|mr|mrs|ms|prof|st|no|nos|fig|figs|eq|sec|approx|inc|ltd|al|vol|pp|ch|dept|est|cf|lit|ca|abbr|"
    r"jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec|u\.s|u\.k|[a-z])\.$", re.I)
_END = re.compile(r"[.!?。！？]+[\"'”’)\]]*(?:\s+|(?<=[。！？]))")


def sentences(text: str) -> list[tuple[int, int]]:
    """Where each sentence starts and ends."""
    spans, start = [], 0
    for match in _END.finditer(text):
        following = text[match.end():match.end() + 2].lstrip("\"'“‘([*_`")
        if following and (following[0].islower() or _ABBREVIATION.search(text[max(0, match.start() - 8):match.start() + 1])):
            continue
        so_far = re.sub(r"\]\([^)\s]*\)", "]", text[start:match.start()])  # an address can hold a stray bracket
        if so_far.count("(") > so_far.count(")") and following and -1 < text.find(")", match.end()) < match.end() + 300:
            continue  # still inside brackets: "(… lit. 'Crown of the Palace') is"
        if text[start:match.end()].strip():
            spans.append((start, match.start() + len(match.group().rstrip())))
        start = match.end()
    if text[start:].strip():
        spans.append((start, start + len(text[start:].rstrip())))
    return spans


def bare(text: str) -> str:
    """Without anything in brackets, even brackets inside brackets."""
    for _ in range(3):
        text = re.sub(r"\s*\([^()]*\)", "", text)
    return text


def plain(text: str) -> str:
    """Without link addresses and markdown marks: what a person would read."""
    text = re.sub(r"\]\((?:https?|mailto)[^)]*\)", "]", text)
    text = re.sub(r"\s?\[\d{1,3}\](?!\()|(?<=[.,;\"”]):\s?\d{1,4}(?:[–-]\d{1,4})?(?=[\s.,;]|$)", "", text)  # footnote marks and page numbers
    text = re.sub(r"!?\[([^\]]*)\]", r"\1", text)
    return re.sub(r"\s+", " ", re.sub(r"\*\*|__|`", "", text)).strip()

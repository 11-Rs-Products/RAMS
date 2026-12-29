"""Finds passages by meaning and by wording, and merges the two rankings.

Vectors catch paraphrases; BM25 catches names, codes and exact terms that vectors blur. Each source is
loaded once and kept in memory until its text changes.
"""
import math
import re
import threading
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field

import numpy as np
from sqlalchemy import select

from server.answering import models
from server.answering.language import close_spelling, words
from server.answering.question import Term
from server.config import settings
from server.db import chunks, documents, many, transaction
from server.reading.chunk import searchable


@dataclass
class Shelf:
    """One source, ready to search."""
    rows: list[dict]
    vectors: np.ndarray | None  # aligned with `rows`; zeros where a passage has no vector
    postings: dict[str, tuple[np.ndarray, np.ndarray]]
    lengths: np.ndarray
    documents: dict[str, dict]
    chars: int
    acronyms: dict[str, frozenset[str]]  # "ccc" -> the words it stands for
    spelled: dict[str, str] = field(default_factory=dict)  # "ccc" -> "Credit Clearing Capability"
    units: dict[str, list] = field(default_factory=dict)  # passage id -> its sentences and rows, once worked out
    facts: list[tuple[frozenset[str], dict]] | None = None  # entries of fact boxes: ("launch date", its passage)
    _intro: dict[str, set[str]] = field(default_factory=dict)
    _marked: dict[str, bool] = field(default_factory=dict)
    _headings: dict[str, set[frozenset[str]]] = field(default_factory=dict)

    def path(self, document_id: str) -> list[str]:
        """Titles of the documents that led to this one, first to last."""
        titles, parent = [], self.documents[document_id].get("parent_id")
        while parent in self.documents and len(titles) < 12:
            titles.insert(0, self.documents[parent]["title"])
            parent = self.documents[parent].get("parent_id")
        return titles

    def introduction(self, document_id: str) -> set[str]:
        """The first passages of prose in a document. A long fact box can come before them."""
        if document_id not in self._intro:
            prose = [row["id"] for row in self.rows if row["document_id"] == document_id and row["ordinal"] < 30 and sum(
                len(line) for line in row["text"].split("\n") if line.strip() and not line.lstrip().startswith(("|", "#", "-", "*"))) > 200]
            self._intro[document_id] = set(prose[:3]) or {row["id"] for row in self.rows if row["document_id"] == document_id and row["ordinal"] < 2}
        return self._intro[document_id]

    def marked(self, document_id: str) -> bool:
        """Whether a document marks its headings, rather than just setting them on lines of their own."""
        if document_id not in self._marked:
            self._marked[document_id] = sum(len(re.findall(r"^#{1,6} \S", row["text"], re.M)) for row in self.rows if row["document_id"] == document_id) >= 4
        return self._marked[document_id]

    def headings(self, document_id: str) -> set[frozenset[str]]:
        """Every heading of a document, as sets of words."""
        if document_id not in self._headings:
            names = {name for row in self.rows if row["document_id"] == document_id for name in row["heading"].split(" › ")}
            names |= {name for row in self.rows if row["document_id"] == document_id for name in re.findall(r"^#+ (.+)$", row["text"], re.M)}
            self._headings[document_id] = {frozenset(words(name)) for name in names if name}
        return self._headings[document_id]


@dataclass
class Hit:
    row: dict
    document: dict
    score: float = 0.0


@dataclass
class _Cache:
    items: OrderedDict = field(default_factory=OrderedDict)
    lock: threading.Lock = field(default_factory=threading.Lock)


_cache = _Cache()


def shelf(source: dict) -> Shelf:
    key = (source["id"], source["revision"], source["generation"], models.embedding_model())
    with _cache.lock:
        if key in _cache.items:
            _cache.items.move_to_end(key)
            return _cache.items[key]
    made = _load(source)
    with _cache.lock:
        for old in [old for old in _cache.items if old[0] == source["id"]]:
            del _cache.items[old]
        _cache.items[key] = made
        while len(_cache.items) > 1 and sum(len(s.rows) for s in _cache.items.values()) > settings.max_cached_chunks:
            _cache.items.popitem(last=False)
    return made


def _load(source: dict) -> Shelf:
    mine = (chunks.c.source_id == source["id"], chunks.c.generation == source["generation"])
    with transaction() as db:
        papers = {row["id"]: row for row in many(db, select(
            documents.c.id, documents.c.title, documents.c.url, documents.c.kind, documents.c.ordinal,
            documents.c.char_count, documents.c.source_id, documents.c.parent_id).where(
            documents.c.source_id == source["id"], documents.c.generation == source["generation"],
            documents.c.status == "read"))}
        rows = [row for row in many(db, select(chunks).where(*mine)) if row["document_id"] in papers]
    rows.sort(key=lambda row: (papers[row["document_id"]]["ordinal"], row["ordinal"]))

    model, vectors = models.embedding_model(), None
    usable = [row["embedding"] if row["embedding_model"] == model else None for row in rows]
    size = next((len(item) for item in usable if item), 0)
    if model and size:
        blank = bytes(size)
        vectors = np.frombuffer(b"".join(item or blank for item in usable), dtype=np.float32).reshape(len(rows), -1)

    found: dict[str, list[tuple[int, int]]] = defaultdict(list)
    lengths = np.zeros(len(rows), dtype=np.float32)
    for index, row in enumerate(rows):
        row.pop("embedding")
        title = papers[row["document_id"]]["title"]
        counts = Counter(words(searchable(title, row["heading"], row["prefix"], row["text"])))
        lengths[index] = sum(counts.values())
        for word, count in counts.items():
            found[word].append((index, count))
    postings = {word: (np.array([i for i, _ in pairs]), np.array([c for _, c in pairs], dtype=np.float32))
                for word, pairs in found.items()}
    return Shelf(rows, vectors, postings, lengths, papers, sum(len(row["text"]) for row in rows), *_acronyms(rows))


def _acronyms(rows: list[dict]) -> tuple[dict[str, frozenset[str]], dict[str, str]]:
    """Abbreviations the documents spell out themselves: "CCC (Credit Clearing Capability)", or the other way round."""
    found: dict[str, frozenset[str]] = {}
    written: dict[str, str] = {}
    for row in rows:
        text = row["text"]
        for match in re.finditer(r"\(([^()\n]{2,80})\)", text):
            inside, before = match.group(1).strip(), re.findall(r"[\w&-]+", text[max(0, match.start() - 100):match.start()])
            if not before:
                continue
            if re.fullmatch(r"[A-Z][A-Za-z&]{1,9}", inside):
                short, names = inside.removesuffix("s"), [part for word in before[-9:] for part in word.split("-") if part]
                starts = range(len(names) - 1, -1, -1)  # the shortest run of words, ending at the bracket, that fits
            elif re.fullmatch(r"[A-Z][A-Za-z&]{1,9}", before[-1]):
                short, names, starts = before[-1], re.findall(r"\w+", inside), range(1)
            else:
                continue
            letters = [letter.lower() for letter in short if letter.isalpha()]
            for start in starts:
                left = list(letters)
                for word in names[start:]:
                    if left and word[:1].lower() == left[0]:
                        left.pop(0)
                if names[start:] and not left and names[start][:1].lower() == letters[0] and len(names) - start <= len(letters) + 2:
                    if short.lower() not in found:
                        found[short.lower()] = frozenset(words(" ".join(names[start:])))
                        written[short.lower()] = " ".join(names[start:])
                    break
            else:  # "Deoxyribonucleic acid (DNA)" opens a sentence, and starts and ends with the right letters
                opening = re.search(r"(?:^|[.\n]\s*)([A-Z][\w-]+(?: [\w-]+){0,4})\s*$", text[max(0, match.start() - 80):match.start()])
                name = opening.group(1).split() if opening and short == inside.removesuffix("s") else []
                if name and name[0][0].lower() == letters[0] and name[-1][0].lower() == letters[-1] and short.lower() not in found:
                    found[short.lower()] = frozenset(words(" ".join(name)))
                    written[short.lower()] = " ".join(name)
    kept = {short: full for short, full in found.items() if len(full) > 1}
    return kept, {short: written[short] for short in kept}


def prepare(shelves: list[Shelf], terms: list[Term]) -> None:
    """Fits a question's words to these documents: abbreviations spelled out, misspellings matched to a known word."""
    for term in terms:
        for shelf in shelves:
            full = shelf.acronyms.get(term.word)
            if full:
                term.phrases.append((full, 0.95))
            short = next((key for key, value in shelf.acronyms.items() if next(iter(term.forms)) in value), None)
            if short and all(any(form in other.forms for other in terms) for form in shelf.acronyms[short]):
                term.forms.setdefault(short, 0.95)
        if not any(form in shelf.postings for shelf in shelves for form in term.forms):
            for shelf in shelves:
                meant = close_spelling(next(iter(term.forms)), shelf.postings)
                if meant:
                    term.forms[meant] = 0.9
                    break


def rarities(shelves: list[Shelf], terms: list[Term]) -> list[float]:
    """How much each word matters. One that appears nowhere counts a little more than the rarest one that does."""
    each = [rarity(shelves, term) for term in terms]
    known = [any(form in shelf.postings for shelf in shelves for form in term.forms) for term in terms]
    most = max((value for value, there in zip(each, known, strict=True) if there), default=max(each, default=1)) * 1.25
    return [value if there else min(value, most) * (0.5 if term.type_word else 1)
            for value, there, term in zip(each, known, terms, strict=True)]


def rarity(shelves: list[Shelf], term: Term) -> float:
    """How much finding this word narrows things down."""
    total = sum(len(shelf.rows) for shelf in shelves)
    containing = max((sum(len(shelf.postings[form][0]) for shelf in shelves if form in shelf.postings)
                      for form, value in term.forms.items() if value > 0.5), default=0)
    return 0.4 + math.log(1 + (total - containing + 0.5) / (containing + 0.5))


def find(shelves: list[Shelf], terms: list[Term], limit: int = 14) -> list[Hit]:
    """The passages that best cover the question's words, counting a word and its synonyms as one."""
    total = sum(len(shelf.rows) for shelf in shelves)
    average = sum(float(shelf.lengths.sum()) for shelf in shelves) / max(1, total) or 1
    found = []
    for shelf in shelves:
        score = np.zeros(len(shelf.rows), dtype=np.float32)
        for term in terms:
            held = np.zeros(len(shelf.rows), dtype=np.float32)
            for form, value in term.forms.items():
                if form in shelf.postings:
                    where, counts = shelf.postings[form]
                    held[where] += counts * value
            for phrase, value in term.phrases:
                if all(form in shelf.postings for form in phrase):
                    together = np.ones(len(shelf.rows), dtype=np.float32) * 9
                    for form in phrase:
                        counts = np.zeros(len(shelf.rows), dtype=np.float32)
                        counts[shelf.postings[form][0]] = shelf.postings[form][1]
                        together = np.minimum(together, counts)
                    held += together * value
            if held.any():
                score += term.weight * rarity(shelves, term) * held * 2.2 / (held + 1.2 * (0.25 + 0.75 * shelf.lengths / average))
        for index in np.argsort(-score, kind="stable")[:limit]:
            if score[index] > 0:
                row = shelf.rows[index]
                found.append(Hit(row, shelf.documents[row["document_id"]], float(score[index])))
    return sorted(found, key=lambda hit: -hit.score)[:limit]


def everything(shelves: list[Shelf]) -> list[Hit]:
    return [Hit(row, shelf.documents[row["document_id"]]) for shelf in shelves for row in shelf.rows]


def search(shelves: list[Shelf], queries: list[str], limit: int = 24, per_document: int = 10) -> list[Hit]:
    """Reciprocal rank fusion over every query, by meaning and by wording."""
    scores: dict[tuple[int, int], float] = defaultdict(float)
    vectors = None
    if any(shelf.vectors is not None for shelf in shelves):
        try:
            vectors = models.embed_queries(queries)
        except models.ModelProblem:
            vectors = None  # wording alone still finds most things
    for number, query in enumerate(queries):
        weight = 1.0 if number == 0 else 0.7  # the question itself counts most
        for ranking in (_by_wording(shelves, query), _by_meaning(shelves, vectors[number]) if vectors is not None else []):
            for rank, place in enumerate(ranking):
                scores[place] += weight / (30 + rank)
    hits, used = [], Counter()
    only_one = sum(len(shelf.documents) for shelf in shelves) == 1
    for (which, index), score in sorted(scores.items(), key=lambda item: -item[1]):
        row = shelves[which].rows[index]
        if used[row["document_id"]] >= per_document and not only_one:
            continue
        used[row["document_id"]] += 1
        hits.append(Hit(row, shelves[which].documents[row["document_id"]], score))
        if len(hits) == limit:
            break
    return hits


def _by_meaning(shelves: list[Shelf], query: np.ndarray, top: int = 40) -> list[tuple[int, int]]:
    found = []
    for which, shelf in enumerate(shelves):
        if shelf.vectors is None or shelf.vectors.shape[1] != len(query):
            continue
        scores = shelf.vectors @ query
        for index in np.argsort(-scores)[:top]:
            if scores[index] > 0:
                found.append((float(scores[index]), which, int(index)))
    return [(which, index) for _, which, index in sorted(found, reverse=True)[:top]]


def _by_wording(shelves: list[Shelf], query: str, top: int = 40) -> list[tuple[int, int]]:
    total = sum(len(shelf.rows) for shelf in shelves)
    average = sum(float(shelf.lengths.sum()) for shelf in shelves) / max(1, total) or 1
    scores = [np.zeros(len(shelf.rows), dtype=np.float32) for shelf in shelves]
    for word in set(words(query)):
        containing = sum(len(shelf.postings[word][0]) for shelf in shelves if word in shelf.postings)
        if not containing:
            continue
        rarity = math.log(1 + (total - containing + 0.5) / (containing + 0.5))
        for shelf, score in zip(shelves, scores):
            if word in shelf.postings:
                where, counts = shelf.postings[word]
                score[where] += rarity * counts * 2.2 / (counts + 1.2 * (0.25 + 0.75 * shelf.lengths[where] / average))
    found = [(float(score[index]), which, int(index)) for which, score in enumerate(scores)
             for index in np.argsort(-score)[:top] if score[index] > 0]
    return [(which, index) for _, which, index in sorted(found, key=lambda item: (-item[0], item[1:]))[:top]]


def with_neighbours(shelves: list[Shelf], hits: list[Hit], strongest: int = 6) -> list[Hit]:
    """Adds the passages around the best hits: answers often run over the edge of a passage."""
    have = {(hit.row["document_id"], hit.row["ordinal"]) for hit in hits}
    places = {(row["document_id"], row["ordinal"]): (row, shelf.documents[row["document_id"]])
              for shelf in shelves for row in shelf.rows
              if row["document_id"] in {hit.row["document_id"] for hit in hits[:strongest]}}
    extra = []
    for hit in hits[:strongest]:
        for step in (-1, 1):
            key = (hit.row["document_id"], hit.row["ordinal"] + step)
            if key in places and key not in have:
                have.add(key)
                extra.append(Hit(*places[key], hit.score * 0.5))
    return hits + extra

"""Finds passages by meaning and by wording, and merges the two rankings.

Vectors catch paraphrases; BM25 catches names, codes and exact terms that vectors blur. Each source is
loaded once and kept in memory until its text changes.
"""
import math
import re
import threading
import unicodedata
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field

import numpy as np
from sqlalchemy import select

from server.answering import models
from server.config import settings
from server.db import chunks, documents, many, transaction
from server.reading.chunk import searchable

_STOP = set("""
a an and are as at be by can do does for from has have how i if in is it its me my of on or our should so that the
their then there these they this to was we were what when where which who will with would you your
""".split())  # noqa: SIM905
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower()
    found = []
    for word in re.findall(r"[^\W_]+(?:[.'’-][^\W_]+)*", text):
        if _CJK.search(word):  # no spaces between words, so index pairs of characters
            found += [word[i:i + 2] for i in range(max(1, len(word) - 1))]
            continue
        parts = re.split(r"[.'’-]", word) if len(word) > 3 else [word]
        for part in ([word, *parts] if len(parts) > 1 else parts):
            if part and part not in _STOP:
                found.append(_stem(part))
    return found


def _stem(word: str) -> str:
    """Light English stemming: enough that 'approves', 'approved' and 'approval' meet."""
    if len(word) < 5 or not word.isascii() or not word.isalpha():
        return word
    for suffix in ("ations", "ation", "ments", "ment", "ings", "ing", "edly", "ies", "ied", "als", "al", "ers", "er",
                   "ed", "es", "ly", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            word = word[:-len(suffix)] + ("y" if suffix in ("ies", "ied") else "")
            break
    return word.rstrip("e") if len(word) > 4 else word


@dataclass
class Shelf:
    """One source, ready to search."""
    rows: list[dict]
    vectors: np.ndarray | None  # aligned with `rows`; zeros where a passage has no vector
    postings: dict[str, tuple[np.ndarray, np.ndarray]]
    lengths: np.ndarray
    documents: dict[str, dict]
    chars: int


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
            documents.c.char_count, documents.c.source_id).where(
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
    return Shelf(rows, vectors, postings, lengths, papers, sum(len(row["text"]) for row in rows))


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

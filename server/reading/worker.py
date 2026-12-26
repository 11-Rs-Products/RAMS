"""Runs readings in the background and records their progress in the database.

Everything needed to show progress, or to pick a reading up again after a restart, is in the tables.
Access tokens are the exception: they live only in memory for the length of one reading.
"""
import asyncio
import logging
import threading
from dataclasses import dataclass

from sqlalchemy import delete, func, insert, select, update

from server.answering import digest, models
from server.answering.index import shelf
from server.config import settings
from server.db import chunks, documents, links, many, new_id, now, one, sources, transaction, users
from server.reading.chunk import searchable, split
from server.reading.crawl import Crawl, FoundLink, Target
from server.reading.extract import Extracted, ScannedPdf, extract
from server.reading.fetch import Fetcher, ReadProblem
from server.reading.urls import parse

log = logging.getLogger("server.reading")
PULSE = 15.0  # seconds


@dataclass
class Access:
    google_token: str = ""
    site_token: str = ""


class Worker:
    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._gate = asyncio.Semaphore(settings.concurrent_sources)
        self._tasks: dict[str, asyncio.Task] = {}
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread:
            return
        self._thread = threading.Thread(target=self._loop.run_forever, name="reading", daemon=True)
        self._thread.start()
        self._loop.call_soon_threadsafe(lambda: self._loop.create_task(_tidy_up()))
        self._loop.call_soon_threadsafe(lambda: self._loop.create_task(self._keep_going()))

    async def _keep_going(self) -> None:
        """Shows that this server's readings are alive, and picks up any whose server has gone."""
        while True:
            try:
                for source in await asyncio.to_thread(_abandoned, list(self._tasks)):
                    if source["kind"] == "link" and not source["private_access"]:
                        self.read(source["id"])
                    elif source["revision"]:  # what was read before the interruption still answers questions
                        await asyncio.to_thread(_finish, source["id"], "ready", None)
                    else:
                        await asyncio.to_thread(_finish, source["id"], "failed",
                                                "The server restarted while reading. Please add it again")
            except Exception:
                log.exception("Checking for interrupted readings failed")
            await asyncio.sleep(PULSE)

    def read(self, source_id: str, access: Access | None = None) -> None:
        """Reads a link from the beginning. Answers keep using the previous reading until this one is done."""
        self._submit(source_id, self._read_link(source_id, access or Access()))

    def read_more(self, source_id: str, access: Access | None = None) -> None:
        self._submit(source_id, self._continue(source_id, access or Access()))

    def read_file(self, source_id: str, name: str, body: bytes, content_type: str,
                  access: Access | None = None) -> None:
        self._submit(source_id, self._read_upload(source_id, name, body, content_type, access or Access()))

    def cancel(self, source_id: str) -> None:
        task = self._tasks.get(source_id)
        if task:
            self._loop.call_soon_threadsafe(task.cancel)

    # ── one reading ──

    def _submit(self, source_id: str, work) -> None:
        def begin() -> None:
            self._tasks[source_id] = self._loop.create_task(self._guard(source_id, work))
        self._loop.call_soon_threadsafe(begin)

    async def _guard(self, source_id: str, work) -> None:
        try:
            async with self._gate:
                await work
        except asyncio.CancelledError:
            work.close()
        except ReadProblem as problem:
            await asyncio.to_thread(_finish, source_id, "failed", problem.reason)
        except Exception:
            log.exception("Reading %s failed", source_id)
            await asyncio.to_thread(_finish, source_id, "failed", "Something went wrong while reading. Please try again")
        finally:
            if self._tasks.get(source_id) is asyncio.current_task():
                del self._tasks[source_id]

    async def _read_link(self, source_id: str, access: Access) -> None:
        source = await asyncio.to_thread(_begin, source_id)
        address = parse(source["url"])
        if not address:
            raise ReadProblem("failed", "That isn't a web address")
        first_time = source["revision"] == 0
        generation = source["generation"] if first_time else source["generation"] + 1
        await asyncio.to_thread(_clear, source_id, generation)
        record = _Record(source, generation, live=first_time)
        async with Fetcher(address.host, access.site_token) as fetcher:
            crawl = self._crawl(fetcher, record, address, source, access, source["page_limit"])
            await crawl.run([Target(address, source["title"], 0)])
        await self._complete(source, record, crawl, first_time)

    async def _continue(self, source_id: str, access: Access) -> None:
        source = await asyncio.to_thread(_begin, source_id)
        record = _Record(source, source["generation"], live=True)
        seen, hashes, start = await asyncio.to_thread(record.resume)
        address = parse(source["url"]) if source["url"] else start[0].address if start else None
        if not start or not address:
            return await asyncio.to_thread(_finish, source_id, "ready", None)
        async with Fetcher(address.host, access.site_token) as fetcher:
            crawl = self._crawl(fetcher, record, address, source, access, source["page_limit"], seen, hashes)
            await crawl.run(start)
        await self._complete(source, record, crawl, True)

    async def _read_upload(self, source_id: str, name: str, body: bytes, content_type: str, access: Access) -> None:
        source = await asyncio.to_thread(_begin, source_id)
        record = _Record(source, source["generation"], live=True)
        home = parse("https://uploaded.file/")
        target = Target(home, name, 0)
        target.document_id = await record.opened(target, uploaded=name)
        try:
            page = await asyncio.to_thread(extract, body, content_type, name)
        except ScannedPdf as scan:
            page = await asyncio.to_thread(_read_scan, scan, body)
        if not page.text.strip():
            raise ReadProblem("empty", "There is no text in this file to read")
        page.title = name.rsplit(".", 1)[0] if not page.title or page.kind == "sheet" else page.title
        async with Fetcher() as fetcher:
            crawl = self._crawl(fetcher, record, home, source, access, source["page_limit"] - 1)
            crawl.hashes[page.content_hash] = target.document_id
            await record.read(target, page)
            await record.links(target.document_id, crawl.sort_links(target, home, page))
            await crawl.run([])
        await self._complete(source, record, crawl, True)

    def _crawl(self, fetcher, record, address, source, access, limit, seen=None, hashes=None) -> Crawl:
        return Crawl(fetcher, record, address, source["reach"], limit, access.google_token,
                     private=bool(access.google_token or access.site_token or source["private_access"]),
                     seen=seen or {}, hashes=hashes or {})

    async def _complete(self, source: dict, record: "_Record", crawl: Crawl, live: bool) -> None:
        await record.wait_for([target.address.identity for target in crawl.waiting()])
        first = await asyncio.to_thread(record.first_problem)
        if record.read_count == 0 and not await asyncio.to_thread(record.has_text):
            outcome = "failed" if live else "ready"
            await asyncio.to_thread(_finish, source["id"], outcome, first or "There was nothing to read")
            return
        await asyncio.to_thread(record.publish)
        await asyncio.to_thread(_finish, source["id"], "ready", None)
        await asyncio.to_thread(_introduce, source["id"], record.generation)


class _Record:
    """Writes one reading into the tables, embedding each document as it arrives."""

    def __init__(self, source: dict, generation: int, live: bool):
        self.source, self.generation, self.live = source, generation, live
        self.read_count = 0
        self._ordinal: int | None = None

    async def opened(self, target: Target, uploaded: str = "") -> str:
        return await asyncio.to_thread(self._opened, target, uploaded)

    async def read(self, target: Target, page: Extracted) -> None:
        self.read_count += 1
        await asyncio.to_thread(self._read, target, page)

    async def repeated(self, target: Target, original_id: str) -> None:
        await asyncio.to_thread(self._mark, target.document_id, status="duplicate", duplicate_of=original_id,
                                reason="Same as a document already read")

    async def problem(self, target: Target, error: ReadProblem) -> None:
        await asyncio.to_thread(self._mark, target.document_id, status=error.status, reason=error.reason)

    async def links(self, document_id: str, found: list[FoundLink]) -> None:
        if found:
            await asyncio.to_thread(self._links, document_id, found)

    async def wait_for(self, identities: list[str]) -> None:
        if identities:
            await asyncio.to_thread(self._wait_for, identities)

    def _opened(self, target: Target, uploaded: str) -> str:
        document_id = new_id("doc")
        with transaction() as db:
            if self._ordinal is None:
                last = db.execute(select(func.max(documents.c.ordinal)).where(*self._mine(documents))).scalar()
                self._ordinal = -1 if last is None else last
            self._ordinal += 1
            db.execute(insert(documents).values(
                id=document_id, source_id=self.source["id"], generation=self.generation, ordinal=self._ordinal,
                parent_id=target.parent_id, depth=target.depth, status="reading",
                identity=f"file:{document_id}" if uploaded else target.address.identity,
                url=None if uploaded else target.address.url, title=target.label or target.address.url,
                kind="file" if uploaded else target.address.kind, char_count=0))
            db.execute(update(links).where(*self._mine(links), links.c.identity == target.address.identity,
                                           links.c.state == "waiting").values(state="followed"))
            db.execute(update(sources).where(sources.c.id == self.source["id"]).values(heartbeat_at=now()))
        return document_id

    def _mine(self, table):
        return table.c.source_id == self.source["id"], table.c.generation == self.generation

    def _mark(self, document_id: str, **values) -> None:
        with transaction() as db:
            db.execute(update(documents).where(documents.c.id == document_id).values(**values))

    def _read(self, target: Target, page: Extracted) -> None:
        passages = split(page.text, page.pages)
        rows = [{
            "id": new_id("chk"), "source_id": self.source["id"], "generation": self.generation,
            "document_id": target.document_id, "ordinal": index, "heading": p.heading, "prefix": p.prefix,
            "text": p.text, "start": p.start, "end": p.end, "page": p.page, "text_hash": p.text_hash,
            "embedding": None, "embedding_model": None,
        } for index, p in enumerate(passages)]
        self._embed(page.title, rows)
        with transaction() as db:
            db.execute(update(documents).where(documents.c.id == target.document_id).values(
                status="read", title=page.title or target.label, kind=page.kind, text=page.text,
                pages=page.pages or None, char_count=len(page.text), content_hash=page.content_hash))
            if rows:
                db.execute(insert(chunks), rows)
            values = {"heartbeat_at": now()}
            if self.live:
                values["revision"] = sources.c.revision + 1
            if target.depth == 0 and page.title:
                values["title"] = page.title
            db.execute(update(sources).where(sources.c.id == self.source["id"]).values(**values))

    def _embed(self, title: str, rows: list[dict]) -> None:
        """Reuses vectors for unchanged passages. Without vectors a document is still found by its words."""
        model = models.embedding_model()
        if not model or not rows:
            return
        with transaction() as db:
            known = {row["text_hash"]: row["embedding"] for row in many(db, select(
                chunks.c.text_hash, chunks.c.embedding).where(
                chunks.c.source_id == self.source["id"], chunks.c.embedding_model == model,
                chunks.c.text_hash.in_([row["text_hash"] for row in rows][:900])))}
        fresh = [row for row in rows if row["text_hash"] not in known]
        try:
            vectors = models.embed_documents(
                [(title, searchable("", row["heading"], row["prefix"], row["text"])) for row in fresh])
        except models.ModelProblem as error:
            log.warning("Embedding failed for %s: %s", self.source["id"], error)
            vectors = [None] * len(fresh)
        known.update({row["text_hash"]: vector for row, vector in zip(fresh, vectors, strict=True)})
        for row in rows:
            row["embedding"] = known[row["text_hash"]]
            row["embedding_model"] = model if row["embedding"] else None

    def _links(self, document_id: str, found: list[FoundLink]) -> None:
        with transaction() as db:
            db.execute(insert(links), [{
                "id": new_id("lnk"), "source_id": self.source["id"], "generation": self.generation,
                "document_id": document_id, "identity": link.address.identity, "url": link.address.url,
                "label": link.label, "depth": link.depth, "state": link.state, "reason": link.reason,
            } for link in found])

    def _wait_for(self, identities: list[str]) -> None:
        with transaction() as db:
            for start in range(0, len(identities), 500):
                some = links.c.identity.in_(identities[start:start + 500])
                db.execute(update(links).where(*self._mine(links), links.c.state == "followed", some)
                           .values(state="waiting"))

    def resume(self) -> tuple[dict[str, str], dict[str, str], list[Target]]:
        with transaction() as db:
            known = many(db, select(documents.c.id, documents.c.identity, documents.c.content_hash, documents.c.status)
                         .where(*self._mine(documents)))
            waiting = many(db, select(links).where(*self._mine(links), links.c.state == "waiting")
                           .order_by(links.c.depth))
        seen = {row["identity"]: row["id"] for row in known}
        hashes = {row["content_hash"]: row["id"] for row in known if row["status"] == "read"}
        start = {}
        for link in waiting:
            if link["identity"] not in seen and link["identity"] not in start:
                address = parse(link["url"])
                if address:
                    start[link["identity"]] = Target(address, link["label"], link["depth"], link["document_id"])
        return seen, hashes, list(start.values())

    def first_problem(self) -> str | None:
        with transaction() as db:
            return db.execute(select(documents.c.reason).where(*self._mine(documents))
                              .order_by(documents.c.ordinal)).scalar()

    def has_text(self) -> bool:
        with transaction() as db:
            return db.execute(select(func.count()).select_from(chunks).where(*self._mine(chunks))).scalar() > 0

    def publish(self) -> None:
        """Switches answers over to this reading and drops older ones."""
        with transaction() as db:
            db.execute(update(sources).where(sources.c.id == self.source["id"]).values(
                generation=self.generation, revision=sources.c.revision + 1, read_at=now()))
            for table in (chunks, links, documents):
                db.execute(delete(table).where(table.c.source_id == self.source["id"],
                                               table.c.generation != self.generation))


def _abandoned(running: list[str]) -> list[dict]:
    with transaction() as db:
        if running:
            db.execute(update(sources).where(sources.c.id.in_(running)).values(heartbeat_at=now()))
        return many(db, select(sources).where(
            sources.c.status.in_(("queued", "reading")), sources.c.id.not_in(running),
            func.coalesce(sources.c.heartbeat_at, 0) < now() - 4 * PULSE))


async def _tidy_up() -> None:
    """Once a day, removes guests who haven't been back for 30 days, with everything they added."""
    while True:
        def clear() -> None:
            with transaction() as db:
                db.execute(delete(users).where(users.c.role == "guest", users.c.last_seen_at < now() - 30 * 86_400))
        try:
            await asyncio.to_thread(clear)
        except Exception:
            log.exception("Tidying up failed")
        await asyncio.sleep(86_400)


def _begin(source_id: str) -> dict:
    with transaction() as db:
        db.execute(update(sources).where(sources.c.id == source_id).values(
            status="reading", error=None, heartbeat_at=now()))
        source = one(db, select(sources).where(sources.c.id == source_id))
    if not source:
        raise asyncio.CancelledError  # removed before it started
    return source


def _clear(source_id: str, generation: int) -> None:
    with transaction() as db:
        for table in (chunks, links, documents):
            db.execute(delete(table).where(table.c.source_id == source_id, table.c.generation == generation))


def _finish(source_id: str, status: str, error: str | None) -> None:
    with transaction() as db:
        db.execute(update(documents).where(documents.c.source_id == source_id, documents.c.status == "reading")
                   .values(status="failed", reason=error or "Reading stopped"))
        db.execute(update(sources).where(sources.c.id == source_id).values(status=status, error=error))


def _read_scan(scan: ScannedPdf, body: bytes) -> Extracted:
    if scan.page_count > 60 or not models.can_read_scans():
        raise scan
    try:
        pages = models.transcribe_pdf(body)
    except models.ModelProblem:
        raise scan from None
    text, offsets = "", []
    for number, content in pages:
        text += "\n\n" if text else ""
        offsets.append((len(text), number))
        text += content.strip()
    page = extract(text.encode(), "text/markdown", "scan.md")
    page.text, page.pages, page.kind = text, offsets, "pdf"
    return page


def _introduce(source_id: str, generation: int) -> None:
    """A two-line summary and some first questions, so the person knows what they have."""
    if not models.provider():
        with transaction() as db:
            source = one(db, select(sources).where(sources.c.id == source_id))
        if source:
            made = digest.introduce(shelf(source))  # also gets the source ready for its first question
            with transaction() as db:
                db.execute(update(sources).where(sources.c.id == source_id).values(
                    summary=made["summary"], questions=made["questions"]))
        return
    with transaction() as db:
        read = many(db, select(documents.c.title, documents.c.text).where(
            documents.c.source_id == source_id, documents.c.generation == generation, documents.c.status == "read")
            .order_by(documents.c.ordinal).limit(12))
    try:
        made = models.introduce([(row["title"], row["text"][:3000]) for row in read])
    except models.ModelProblem as error:
        log.info("No introduction for %s: %s", source_id, error)
        return
    with transaction() as db:
        db.execute(update(sources).where(sources.c.id == source_id).values(
            summary=made["summary"], questions=made["questions"]))


worker = Worker()

"""Follows links from document to document until there is nothing new left to read.

Loops end in three ways: the link has an identity already seen, a redirect lands on a page already
seen, or the text turns out to be the same as a document already read. The page limit is the backstop
for places, like the open web, that never run out of links.
"""
import asyncio
import heapq
import re
from dataclasses import dataclass, field
from typing import Protocol
from urllib.parse import quote, unquote, urlsplit
from urllib.robotparser import RobotFileParser

from server.config import settings
from server.reading import google
from server.reading.extract import Extracted, extract
from server.reading.fetch import Fetcher, ReadProblem, check_status
from server.reading.urls import Address, parse, same_site, why_not_followed

CONCURRENCY = 6
# How soon a link gets its turn: documents first, then pages on the starting site, then other sites.
_OTHER_SITE_DELAY = 1.5
_SAME_SITE_DELAY = 0.5


_BOT_CHECK = re.compile(r"not a bot|just a moment|attention required|verify(ing)? (that )?you are (a )?human|"
                        r"are you (a robot|human)|checking your browser|^access denied|security check", re.I)


@dataclass
class Target:
    address: Address
    label: str
    depth: int
    parent_id: str | None = None
    document_id: str = ""
    cost: float = 0  # how far away it is, counting pages that are less likely to matter as further


@dataclass
class FoundLink:
    address: Address
    label: str
    depth: int
    state: str  # followed | loop | skipped | waiting
    reason: str | None = None


class Record(Protocol):
    """Where the crawl writes what it learns. Calls come from one task at a time, in order."""

    async def opened(self, target: Target) -> str: ...
    async def read(self, target: Target, page: Extracted) -> None: ...
    async def repeated(self, target: Target, original_id: str) -> None: ...
    async def problem(self, target: Target, error: ReadProblem) -> None: ...
    async def links(self, document_id: str, found: list[FoundLink]) -> None: ...


@dataclass
class Crawl:
    fetcher: Fetcher
    record: Record
    home: Address  # where the reading started; decides what counts as the same site
    reach: str = "docs"  # page | docs | wide
    limit: int = 50
    google_token: str = ""
    private: bool = False  # private readings never use the outside page reader
    seen: dict[str, str] = field(default_factory=dict)  # identity -> document id ("" while waiting)
    hashes: dict[str, str] = field(default_factory=dict)  # content hash -> document id
    _queue: list = field(default_factory=list)
    _order: int = 0
    _robots: dict[str, RobotFileParser | None] = field(default_factory=dict)

    async def run(self, start: list[Target]) -> int:
        """Returns how many documents were read."""
        for target in start:
            self.seen.setdefault(target.address.identity, "")
            self._push(target)
        read = attempts = 0
        running: dict[asyncio.Task, Target] = {}
        try:
            while True:
                while (self._queue and len(running) < CONCURRENCY and read + len(running) < self.limit
                       and attempts < self.limit * 2):
                    target = heapq.heappop(self._queue)[2]
                    if self.seen.get(target.address.identity):  # a redirect already led here
                        continue
                    target.document_id = await self.record.opened(target)
                    self.seen[target.address.identity] = target.document_id
                    running[asyncio.create_task(self._fetch(target))] = target
                    attempts += 1
                if not running:
                    break
                done, _ = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
                for task in sorted(done, key=lambda item: running[item].document_id):
                    read += await self._settle(running.pop(task), task)
        finally:
            for task in running:
                task.cancel()
        return read

    def waiting(self) -> list[Target]:
        return [item[2] for item in sorted(self._queue, key=lambda item: item[:2])]

    def _push(self, target: Target) -> None:
        address = target.address
        delay = 0 if address.is_document else _SAME_SITE_DELAY if same_site(address, self.home) else _OTHER_SITE_DELAY
        target.cost += delay
        heapq.heappush(self._queue, (target.cost, self._order, target))
        self._order += 1

    async def _settle(self, target: Target, task: asyncio.Task) -> int:
        try:
            page, landed = task.result()
        except ReadProblem as error:
            await self.record.problem(target, error)
            return 0
        known = self.seen.get(landed.identity) if landed else None
        if known and known != target.document_id:
            await self.record.repeated(target, known)
            return 0
        if landed:
            self.seen[landed.identity] = target.document_id
        original = self.hashes.get(page.content_hash)
        if original:
            await self.record.repeated(target, original)
            return 0
        self.hashes[page.content_hash] = target.document_id
        await self.record.read(target, page)
        await self.record.links(target.document_id, self.sort_links(target, landed or target.address, page))
        return 1

    def sort_links(self, target: Target, here: Address, page: Extracted) -> list[FoundLink]:
        """Decides what happens to each link on a page, and queues the ones worth following."""
        result, listed = [], set()
        from_document = here.is_document or page.kind != "web"
        for link in page.links:
            address = parse(link.url)
            if not address or address.identity in listed or address.identity in (here.identity, target.address.identity):
                continue
            listed.add(address.identity)
            entry = FoundLink(address, link.label, target.depth + 1, "followed")
            if address.identity in self.seen:
                entry.state = "loop"
            else:
                entry.reason = why_not_followed(address) or self._out_of_reach(here, from_document, address, link.in_text)
                if entry.reason:
                    entry.state = "skipped"
                else:
                    self.seen[address.identity] = ""
                    self._push(Target(address, link.label, target.depth + 1, target.document_id, cost=target.cost + 1))
            result.append(entry)
        return result

    def _out_of_reach(self, here: Address, from_document: bool, address: Address, in_text: bool) -> str | None:
        if self.reach == "page":
            return "Only the first page was asked for"
        if self.reach == "wide" or address.is_document or same_site(address, self.home):
            return None
        if from_document:
            return None
        if same_site(here, self.home):  # one step onto another site is fine, if the page's own text points there
            return None if in_text else "Leads to another website"
        return "Leads further into another website"

    async def _fetch(self, target: Target) -> tuple[Extracted, Address | None]:
        address = target.address
        if address.kind.startswith("g"):
            return await google.read(self.fetcher, address, self.google_token), None
        if target.depth and not await self._allowed(address):
            raise ReadProblem("refused", "The site asks automated readers not to open this page")
        problem: ReadProblem | None = None
        try:
            response = await self.fetcher.get(address.url)
            landed = parse(response.url) or address
            if landed.kind.startswith("g"):  # a short link that leads to a Google file
                if landed.identity in self.seen and self.seen[landed.identity] != target.document_id:
                    return Extracted("", ""), landed
                return await google.read(self.fetcher, landed, self.google_token), landed
            check_status(response)
            _require_no_login(address, landed)
            page = await asyncio.to_thread(extract, response.body, response.content_type,
                                           urlsplit(landed.url).path, landed.url)
            if not page.title:
                page.title = _name_from(landed)
            if len(page.text) < 3000 and _BOT_CHECK.search(page.title):
                raise ReadProblem("refused", "This site only opens for people, so it can't be read")
            if len(page.text) >= 200 or page.kind != "web":
                if not page.text.strip():
                    raise ReadProblem("empty", "There is no text here to read")
                return page, landed
            short = page
        except ReadProblem as error:
            problem, short, landed = error, None, None
        rendered = await self._rendered(address, problem)
        if rendered and (short is None or len(rendered.text) > len(short.text) * 1.5):
            return rendered, landed
        if short and short.text.strip():
            return short, landed
        raise problem or ReadProblem("empty", "There is no text here to read")

    async def _rendered(self, address: Address, problem: ReadProblem | None) -> Extracted | None:
        """Pages built by scripts arrive empty. For public ones, ask a reader that runs the scripts."""
        if not settings.use_reader_fallback or self.private or address.kind != "web":
            return None
        if problem and problem.status != "empty":  # a page that refused, asked for a sign-in or is gone stays unread
            return None
        try:
            response = await self.fetcher.get(settings.reader_fallback + quote(address.url, safe=":/?&=%#"))
            check_status(response)
        except ReadProblem:
            return None
        source = response.body.decode("utf-8", "replace")
        title = re.search(r"^Title: (.+)$", source, re.M)
        body = source.split("Markdown Content:", 1)[-1]
        if len(body.strip()) < 200 or re.search(r"^Warning: Target URL returned error", source, re.M):
            return None
        if title and _BOT_CHECK.search(title.group(1)):
            return None
        page = extract(body.encode(), "text/markdown", "page.md")
        page.title, page.kind = title.group(1).strip() if title else page.title, "web"
        return page

    async def _allowed(self, address: Address) -> bool:
        """Links found along the way respect robots.txt. The link a person gives us is their request."""
        parts = urlsplit(address.url)
        if parts.netloc not in self._robots:
            self._robots[parts.netloc] = None
            try:
                response = await self.fetcher.get(f"{parts.scheme}://{parts.netloc}/robots.txt")
                if response.status == 200 and "html" not in response.content_type:
                    rules = RobotFileParser()
                    rules.parse(response.body.decode("utf-8", "replace").splitlines())
                    self._robots[parts.netloc] = rules
            except ReadProblem:
                pass
        rules = self._robots[parts.netloc]
        return rules is None or rules.can_fetch(settings.user_agent, address.url)


def _require_no_login(asked: Address, landed: Address) -> None:
    login = re.compile(r"(^|[/.])(log-?in|sign-?in|sso|auth|oauth2?|accounts?)([/.]|$)", re.I)
    if asked.identity != landed.identity:
        before, after = urlsplit(asked.url), urlsplit(landed.url)
        if login.search(f"{after.hostname}{after.path}") and not login.search(f"{before.hostname}{before.path}"):
            raise ReadProblem("needs_access", "This page asks for a sign-in")


def _name_from(address: Address) -> str:
    last = unquote(urlsplit(address.url).path.rstrip("/").split("/")[-1])
    return last or address.host

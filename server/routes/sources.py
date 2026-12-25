from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import delete, func, insert, or_, select, update

from server.auth import CurrentUser, spend
from server.config import settings
from server.db import documents, links, many, new_id, now, one, sources, transaction
from server.reading.urls import parse
from server.reading.worker import Access, worker

router = APIRouter(prefix="/api")
Reach = Literal["page", "docs", "wide"]
_PUBLIC = ("id", "kind", "url", "title", "reach", "page_limit", "status", "error", "shared", "private_access",
           "summary", "questions", "created_at", "read_at")


class Credentials(BaseModel):
    google_token: str = Field("", max_length=4000)
    site_token: str = Field("", max_length=4000)

    def access(self) -> Access:
        return Access(self.google_token.strip(), self.site_token.strip())

    @property
    def private(self) -> bool:
        return bool(self.google_token.strip() or self.site_token.strip())


class NewLink(Credentials):
    url: str = Field(min_length=4, max_length=4000)
    reach: Reach = "docs"


class Change(BaseModel):
    title: str | None = Field(None, min_length=1, max_length=200)
    shared: bool | None = None


def visible(user: dict):
    return or_(sources.c.user_id == user["id"], sources.c.shared.is_(True))


def _get(db, user: dict, source_id: str, own: bool = False) -> dict:
    allowed = sources.c.user_id == user["id"] if own else visible(user)
    source = one(db, select(sources).where(sources.c.id == source_id, allowed))
    if not source:
        raise HTTPException(404, "That source isn't here any more")
    return source


def _describe(source: dict, user: dict, counts: dict | None = None) -> dict:
    return {**{key: source[key] for key in _PUBLIC}, "mine": source["user_id"] == user["id"],
            "searchable": source["revision"] > 0, "documents_read": (counts or {}).get(source["id"], 0)}


def _new(user: dict, **values) -> str:
    source_id = new_id("src")
    with transaction() as db:
        db.execute(insert(sources).values(id=source_id, user_id=user["id"], status="queued", shared=False,
                                          page_limit=settings.allowance(user["role"]).pages_per_source,
                                          generation=1, revision=0, created_at=now(), heartbeat_at=now(), **values))
    return source_id


@router.get("/sources")
def list_sources(user: CurrentUser):
    with transaction() as db:
        found = many(db, select(sources).where(visible(user)).order_by(sources.c.created_at.desc()))
        counts = dict(db.execute(select(documents.c.source_id, func.count()).join(
            sources, sources.c.id == documents.c.source_id).where(
            visible(user), documents.c.status == "read", documents.c.generation == sources.c.generation)
            .group_by(documents.c.source_id)).all())
    return [_describe(source, user, counts) for source in found]


@router.post("/sources", status_code=201)
def add_link(body: NewLink, user: CurrentUser):
    text = body.url.strip()
    address = parse(text if "://" in text else f"https://{text}")
    if not address:
        raise HTTPException(422, "That doesn't look like a link. It should start with https://")
    with transaction() as db:
        mine = many(db, select(sources).where(sources.c.user_id == user["id"], sources.c.kind == "link",
                                              sources.c.reach == body.reach))
    same = [source for source in mine if getattr(parse(source["url"]), "identity", None) == address.identity]
    for source in same:
        if source["status"] != "failed" and not body.private:
            return get_source(source["id"], user)
    spend(user, "source")
    source_id = _new(user, kind="link", url=address.url, title=address.url.split("://", 1)[1].rstrip("/"),
                     reach=body.reach, private_access=body.private)
    with transaction() as db:  # a new attempt replaces the ones that failed
        db.execute(delete(sources).where(sources.c.id.in_([s["id"] for s in same if s["status"] == "failed"])))
    worker.read(source_id, body.access())
    return get_source(source_id, user)


@router.post("/sources/file", status_code=201)
def add_file(user: CurrentUser, file: UploadFile = File(), reach: Reach = Form("docs"), google_token: str = Form("")):
    limit = settings.max_file_mb * 1024 * 1024
    body = file.file.read(limit + 1)
    name = (file.filename or "Untitled").replace("\\", "/").split("/")[-1][:200]
    if len(body) > limit:
        raise HTTPException(413, f"{name} is larger than {settings.max_file_mb} MB")
    if not body:
        raise HTTPException(422, f"{name} is empty")
    spend(user, "source")
    source_id = _new(user, kind="file", url=None, title=name, reach=reach, private_access=bool(google_token))
    worker.read_file(source_id, name, body, (file.content_type or "").split(";")[0], Access(google_token))
    return get_source(source_id, user)


@router.get("/sources/{source_id}")
def get_source(source_id: str, user: CurrentUser):
    """The source with everything reached from it, in the order it was read."""
    with transaction() as db:
        source = _get(db, user, source_id)
        # While a source is being read again, show the new reading's progress.
        latest = db.execute(select(func.max(documents.c.generation)).where(documents.c.source_id == source_id)).scalar()
        shown = latest if latest and source["status"] == "reading" else source["generation"]
        found = many(db, select(
            documents.c.id, documents.c.parent_id, documents.c.depth, documents.c.url, documents.c.title,
            documents.c.kind, documents.c.status, documents.c.reason, documents.c.duplicate_of, documents.c.char_count)
            .where(documents.c.source_id == source_id, documents.c.generation == shown).order_by(documents.c.ordinal))
        tally = db.execute(select(links.c.document_id, links.c.state, func.count()).where(
            links.c.source_id == source_id, links.c.generation == shown).group_by(links.c.document_id, links.c.state)).all()
        waiting = db.execute(select(func.count(func.distinct(links.c.identity))).where(
            links.c.source_id == source_id, links.c.generation == shown, links.c.state == "waiting")).scalar()
    per_document: dict[str, dict[str, int]] = {}
    for document_id, state, count in tally:
        per_document.setdefault(document_id, {})[state] = count
    for document in found:
        document["links"] = per_document.get(document["id"], {})
    read = sum(document["status"] == "read" for document in found)
    return {**_describe(source, user, {source_id: read}), "documents": found, "waiting": waiting}


@router.post("/sources/{source_id}/refresh")
def read_again(source_id: str, body: Credentials, user: CurrentUser):
    with transaction() as db:
        source = _get(db, user, source_id, own=True)
    if source["kind"] == "file":
        raise HTTPException(422, "Add the file again to read a newer version")
    if source["status"] in ("queued", "reading"):
        raise HTTPException(409, "This is still being read")
    if source["private_access"] and not body.private:
        raise HTTPException(409, "This needs access again. Reconnect, then check for changes")
    spend(user, "source")
    with transaction() as db:
        db.execute(update(sources).where(sources.c.id == source_id).values(
            status="queued", heartbeat_at=now(), private_access=source["private_access"] or body.private,
            page_limit=settings.allowance(user["role"]).pages_per_source))
    worker.read(source_id, body.access())
    return get_source(source_id, user)


@router.post("/sources/{source_id}/more")
def read_more(source_id: str, body: Credentials, user: CurrentUser):
    """Carries on with links that were left when the page limit was reached."""
    with transaction() as db:
        source = _get(db, user, source_id, own=True)
    if source["status"] in ("queued", "reading"):
        raise HTTPException(409, "This is still being read")
    if user["role"] == "guest":
        raise HTTPException(403, "Sign in to read further")
    spend(user, "source")
    with transaction() as db:
        db.execute(update(sources).where(sources.c.id == source_id).values(
            status="queued", heartbeat_at=now(), page_limit=settings.allowance(user["role"]).pages_per_source))
    worker.read_more(source_id, body.access())
    return get_source(source_id, user)


@router.patch("/sources/{source_id}")
def change_source(source_id: str, body: Change, user: CurrentUser):
    with transaction() as db:
        source = _get(db, user, source_id, own=True)
        values = {}
        if body.title is not None:
            values["title"] = body.title.strip()
        if body.shared is not None:
            if user["role"] not in ("admin", "super_admin"):
                raise HTTPException(403, "Only admins can share a source with everyone")
            if body.shared and source["private_access"]:
                raise HTTPException(422, "This was read with private access, so it can't be shared with everyone")
            values["shared"] = body.shared
        if values:
            db.execute(update(sources).where(sources.c.id == source_id).values(**values))
    return get_source(source_id, user)


@router.delete("/sources/{source_id}", status_code=204)
def delete_source(source_id: str, user: CurrentUser):
    with transaction() as db:
        _get(db, user, source_id, own=True)
        db.execute(delete(sources).where(sources.c.id == source_id))
    worker.cancel(source_id)


@router.get("/documents/{document_id}")
def get_document(document_id: str, user: CurrentUser):
    with transaction() as db:
        found = one(db, select(documents).join(sources, sources.c.id == documents.c.source_id).where(
            documents.c.id == document_id, visible(user)))
    if not found:
        raise HTTPException(404, "This document has been read again or removed since then")
    return {key: found[key] for key in ("id", "source_id", "title", "url", "kind", "text", "pages")}

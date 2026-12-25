from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import delete, func, insert, select, update

from server import auth
from server.db import chunks, documents, help_entries, many, messages, new_id, now, one, sources, transaction, usage, users

router = APIRouter(prefix="/api")


class Pin(BaseModel):
    pin: str = Field(max_length=100)


class Role(BaseModel):
    role: Literal["user", "admin"]


class HelpEntry(BaseModel):
    question: str = Field(min_length=3, max_length=300)
    answer: str = Field(min_length=3, max_length=5000)


@router.get("/admin/stats")
def stats(_: auth.AdminUser):
    day, week = now() - auth.DAY, now() - 7 * auth.DAY
    with transaction() as db:
        def count(table, *where) -> int:
            return db.execute(select(func.count()).select_from(table).where(*where)).scalar()

        moments = db.execute(select(usage.c.kind, usage.c.created_at).where(usage.c.created_at > week)).all()
        joined = [row[0] for row in db.execute(select(users.c.created_at).where(users.c.created_at > week))]
        result = {
            "people": count(users, users.c.role != "guest"), "guests": count(users, users.c.role == "guest"),
            "active_now": count(users, users.c.last_seen_at > now() - 300),
            "questions_today": count(usage, usage.c.kind == "question", usage.c.created_at > day),
            "questions": count(usage, usage.c.kind == "question"),
            "sources": count(sources), "documents": count(documents, documents.c.status == "read"),
            "passages": count(chunks), "failed_sources": count(sources, sources.c.status == "failed"),
            "helpful": count(messages, messages.c.rating == 1), "not_helpful": count(messages, messages.c.rating == -1),
        }
    today = datetime.now(UTC).date()
    days = [(today - timedelta(days=back)).isoformat() for back in range(6, -1, -1)]

    def per_day(times: list[float]) -> list[dict]:
        dates = [datetime.fromtimestamp(moment, UTC).date().isoformat() for moment in times]
        return [{"date": date, "count": dates.count(date)} for date in days]

    result["questions_per_day"] = per_day([at for kind, at in moments if kind == "question"])
    result["sources_per_day"] = per_day([at for kind, at in moments if kind == "source"])
    result["joined_per_day"] = per_day(joined)
    return result


@router.post("/admin/unlock")
def unlock(body: Pin, user: auth.SuperAdminUser):
    return {"token": auth.unlock_token(user, body.pin)}


@router.get("/admin/people")
def people(user: auth.SuperAdminUser, x_unlock_token: Annotated[str | None, Header()] = None):
    open_ = auth.is_unlocked(user, x_unlock_token)
    with transaction() as db:
        found = many(db, select(users).where(users.c.role != "guest").order_by(users.c.created_at.desc()).limit(1000))
        asked = dict(db.execute(select(usage.c.user_id, func.count()).where(usage.c.kind == "question")
                                .group_by(usage.c.user_id)).all())
    return {"unlocked": open_, "people": [{
        "id": person["id"], "name": person["name"], "role": person["role"], "questions": asked.get(person["id"], 0),
        "email": person["email"] if open_ else _mask(person["email"]),
        "created_at": person["created_at"], "last_seen_at": person["last_seen_at"]} for person in found]}


def _mask(email: str | None) -> str:
    name, _, domain = (email or "").partition("@")
    return f"{name[:1]}•••@{domain}" if domain else "•••"


@router.put("/admin/people/{user_id}/role", status_code=204)
def change_role(user_id: str, body: Role, _: auth.SuperAdminUser):
    with transaction() as db:
        person = one(db, select(users).where(users.c.id == user_id))
        if not person or person["role"] == "guest":
            raise HTTPException(404, "That person isn't here any more")
        if person["role"] == "super_admin":
            raise HTTPException(403, "A super admin's role is set in the server's settings")
        db.execute(update(users).where(users.c.id == user_id).values(role=body.role))


@router.get("/help")
def list_help():
    with transaction() as db:
        return many(db, select(help_entries).order_by(help_entries.c.created_at))


@router.post("/admin/help", status_code=201)
def add_help(body: HelpEntry, _: auth.AdminUser):
    entry = {"id": new_id("hlp"), "question": body.question.strip(), "answer": body.answer.strip(), "created_at": now()}
    with transaction() as db:
        db.execute(insert(help_entries).values(entry))
    return entry


@router.delete("/admin/help/{entry_id}", status_code=204)
def delete_help(entry_id: str, _: auth.AdminUser):
    with transaction() as db:
        db.execute(delete(help_entries).where(help_entries.c.id == entry_id))

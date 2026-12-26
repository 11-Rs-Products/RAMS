import json
import logging
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import delete, insert, select, update

from server.answering import models
from server.answering.agent import answer, can_answer
from server.auth import CurrentUser, spend
from server.db import conversations, many, messages, new_id, now, one, sources, transaction
from server.routes.sources import visible

log = logging.getLogger("server.chat")
router = APIRouter(prefix="/api")


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    source_ids: list[str] = Field(min_length=1, max_length=30)
    conversation_id: str | None = None


class Rating(BaseModel):
    rating: Literal[-1, 0, 1]


def _conversation(db, user: dict, conversation_id: str) -> dict:
    found = one(db, select(conversations).where(
        conversations.c.id == conversation_id, conversations.c.user_id == user["id"]))
    if not found:
        raise HTTPException(404, "That conversation isn't here any more")
    return found


@router.get("/conversations")
def list_conversations(user: CurrentUser):
    with transaction() as db:
        return many(db, select(conversations.c.id, conversations.c.title, conversations.c.source_ids,
                               conversations.c.updated_at).where(conversations.c.user_id == user["id"])
                    .order_by(conversations.c.updated_at.desc()).limit(200))


@router.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str, user: CurrentUser):
    with transaction() as db:
        found = _conversation(db, user, conversation_id)
        found["messages"] = many(db, select(
            messages.c.id, messages.c.role, messages.c.content, messages.c.citations, messages.c.rating,
            messages.c.created_at).where(messages.c.conversation_id == conversation_id).order_by(messages.c.created_at))
    return found


@router.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: str, user: CurrentUser):
    with transaction() as db:
        _conversation(db, user, conversation_id)
        db.execute(delete(conversations).where(conversations.c.id == conversation_id))


@router.put("/messages/{message_id}/rating", status_code=204)
def rate(message_id: str, body: Rating, user: CurrentUser):
    with transaction() as db:
        db.execute(update(messages).where(messages.c.id == message_id, messages.c.user_id == user["id"],
                                          messages.c.role == "assistant").values(rating=body.rating or None))


def _asked(body: Question, user: dict) -> tuple[str, list[dict], list[dict]]:
    """The question, the sources to answer from, and what was said before."""
    question = body.question.strip()
    if not question:
        raise HTTPException(422, "Type a question first")
    with transaction() as db:
        chosen = many(db, select(sources).where(sources.c.id.in_(body.source_ids), visible(user)))
        if not chosen:
            raise HTTPException(404, "Those sources aren't here any more")
        history = []
        if body.conversation_id:
            _conversation(db, user, body.conversation_id)
            history = many(db, select(messages.c.role, messages.c.content).where(
                messages.c.conversation_id == body.conversation_id).order_by(messages.c.created_at))
    return question, chosen, history


@router.post("/ask/ready")
def ready(body: Question, user: CurrentUser):
    """For a question asked while its source is still being read: is there enough to answer it already?"""
    question, chosen, history = _asked(body, user)
    return {"ready": can_answer(question, history, chosen)}


@router.post("/ask")
def ask(body: Question, user: CurrentUser):
    question, chosen, history = _asked(body, user)
    spend(user, "question")

    conversation_id = body.conversation_id or new_id("cnv")
    with transaction() as db:
        ids = [source["id"] for source in chosen]
        if body.conversation_id:
            db.execute(update(conversations).where(conversations.c.id == conversation_id).values(
                source_ids=ids, updated_at=now()))
        else:
            title = question if len(question) <= 80 else question[:78].rsplit(" ", 1)[0] + "…"
            db.execute(insert(conversations).values(id=conversation_id, user_id=user["id"], title=title,
                                                    source_ids=ids, created_at=now(), updated_at=now()))
        db.execute(insert(messages).values(id=new_id("msg"), conversation_id=conversation_id, user_id=user["id"],
                                           role="user", content=question, created_at=now()))
    return StreamingResponse(_events(question, history, chosen, user, conversation_id), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _events(question: str, history: list[dict], chosen: list[dict], user: dict, conversation_id: str):
    def send(kind: str, data: dict) -> str:
        return f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    message_id, written, citations = new_id("msg"), "", []
    yield send("start", {"conversation_id": conversation_id, "message_id": message_id})
    try:
        for event in answer(question, history, chosen):
            if event.kind == "delta":
                written += event.data["text"]
            elif event.kind == "done":
                citations = event.data["citations"]
            yield send(event.kind, event.data)
    except models.ModelProblem as problem:
        yield send("error", {"message": f"{problem}."})
    except Exception:
        log.exception("Answering failed")
        yield send("error", {"message": "Something went wrong while answering. Please try again."})
    finally:  # also runs when the person closes the page halfway through
        if written.strip():
            with transaction() as db:
                if one(db, select(conversations.c.id).where(conversations.c.id == conversation_id)):
                    db.execute(insert(messages).values(
                        id=message_id, conversation_id=conversation_id, user_id=user["id"], role="assistant",
                        content=written.strip(), citations=citations, created_at=now()))

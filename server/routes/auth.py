from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy import delete, select

from server import auth
from server.answering import models
from server.config import settings
from server.db import many, sources, transaction, users
from server.reading.worker import worker

router = APIRouter(prefix="/api")


class GoogleSignIn(BaseModel):
    credential: str = Field(max_length=8000)


class Refresh(BaseModel):
    refresh_token: str = Field(max_length=200)


@router.get("/config")
def config():
    return {"google_client_id": settings.google_client_id, "guests": settings.allow_guests,
            "model_connected": bool(models.provider())}


@router.post("/auth/guest")
def guest(request: Request):
    if not settings.allow_guests:
        raise HTTPException(403, "Please sign in to continue")
    auth.limit_guests(request)
    return auth.begin_session(auth.create_guest())


@router.post("/auth/google")
def google(body: GoogleSignIn, visitor: Annotated[dict | None, Depends(auth.optional_user)]):
    return auth.begin_session(auth.sign_in_with_google(body.credential, visitor))


@router.post("/auth/refresh")
def refresh(body: Refresh):
    return auth.renew(body.refresh_token)


@router.post("/auth/logout", status_code=204)
def logout(body: Refresh):
    auth.end_session(body.refresh_token)


@router.get("/me")
def me(user: auth.CurrentUser):
    allowance = settings.allowance(user["role"])
    return {**auth.describe(user), "allowance": {
        "questions": allowance.questions_per_day, "questions_used": auth.used_today(user["id"], "question"),
        "sources": allowance.sources_per_day, "sources_used": auth.used_today(user["id"], "source"),
        "pages": allowance.pages_per_source}}


@router.delete("/me", status_code=204)
def delete_account(user: auth.CurrentUser):
    """Removes the account and everything it owns; the tables cascade."""
    with transaction() as db:
        for source in many(db, select(sources.c.id).where(sources.c.user_id == user["id"])):
            worker.cancel(source["id"])
        db.execute(delete(users).where(users.c.id == user["id"]))

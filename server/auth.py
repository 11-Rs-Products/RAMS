"""Accounts, sign-in tokens, and who may do what."""
import hashlib
import hmac
import secrets
import threading
import time
from collections import defaultdict, deque
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import delete, func, insert, select, update

from server.config import settings
from server.db import conversations, messages, new_id, now, one, sessions, sources, transaction, usage, users

DAY = 86_400
_bearer = HTTPBearer(auto_error=False)


# ── Tokens ──────────────────────────────────────────────────────────────

def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _access_token(user: dict) -> str:
    return jwt.encode({"sub": user["id"], "type": "access", "exp": int(now()) + settings.access_minutes * 60},
                      settings.jwt_secret, algorithm="HS256")


def begin_session(user: dict) -> dict:
    refresh = secrets.token_urlsafe(40)
    with transaction() as db:
        db.execute(delete(sessions).where(sessions.c.user_id == user["id"], sessions.c.expires_at < now()))
        db.execute(insert(sessions).values(id=new_id("ses"), user_id=user["id"], token_hash=_hash(refresh),
                                           expires_at=now() + settings.refresh_days * DAY))
    return {"access_token": _access_token(user), "refresh_token": refresh, "user": describe(user)}


def renew(refresh: str) -> dict:
    with transaction() as db:
        user = one(db, select(users).join(sessions, sessions.c.user_id == users.c.id).where(
            sessions.c.token_hash == _hash(refresh), sessions.c.expires_at > now()))
        if not user:
            raise HTTPException(401, "Your session has ended. Please sign in again")
        db.execute(update(sessions).where(sessions.c.token_hash == _hash(refresh)).values(
            expires_at=now() + settings.refresh_days * DAY))
    return {"access_token": _access_token(user), "refresh_token": refresh, "user": describe(user)}


def end_session(refresh: str) -> None:
    with transaction() as db:
        db.execute(delete(sessions).where(sessions.c.token_hash == _hash(refresh)))


def unlock_token(user: dict, pin: str) -> str:
    """Lets a super admin see full email addresses for ten minutes."""
    if len(settings.super_admin_pin) < 6:
        raise HTTPException(503, "Set SUPER_ADMIN_PIN to at least 6 characters to use this")
    allow(f"pin:{user['id']}", 5, 900, "Too many attempts. Try again in 15 minutes")
    if not hmac.compare_digest(pin.encode(), settings.super_admin_pin.encode()):
        raise HTTPException(403, "That PIN isn't right")
    return jwt.encode({"sub": user["id"], "type": "unlock", "exp": int(now()) + 600}, settings.jwt_secret, algorithm="HS256")


def is_unlocked(user: dict, token: str | None) -> bool:
    try:
        claims = jwt.decode(token or "", settings.jwt_secret, algorithms=["HS256"])
    except jwt.InvalidTokenError:
        return False
    return claims.get("type") == "unlock" and claims.get("sub") == user["id"]


# ── Accounts ────────────────────────────────────────────────────────────

def describe(user: dict) -> dict:
    return {key: user[key] for key in ("id", "name", "email", "picture", "role")}


def create_guest() -> dict:
    user = {"id": new_id("usr"), "email": None, "name": "Guest", "picture": None, "role": "guest",
            "created_at": now(), "last_seen_at": now()}
    with transaction() as db:
        db.execute(insert(users).values(user))
    return user


def sign_in_with_google(credential: str, guest: dict | None) -> dict:
    from google.auth.transport import requests as google_requests
    from google.oauth2 import id_token
    if not settings.google_client_id:
        raise HTTPException(503, "Google sign-in isn't set up on this server")
    try:
        claims = id_token.verify_oauth2_token(credential, google_requests.Request(), settings.google_client_id)
    except Exception as error:
        raise HTTPException(401, "Google couldn't confirm that sign-in. Please try again") from error
    if not claims.get("email") or not claims.get("email_verified"):
        raise HTTPException(401, "That Google account has no verified email address")
    return adopt(claims["email"], claims.get("name") or claims["email"].split("@")[0], claims.get("picture"), guest)


def adopt(email: str, name: str, picture: str | None, guest: dict | None) -> dict:
    """Finds or creates the account, and moves a guest's work into it."""
    email = email.strip().lower()
    with transaction() as db:
        user = one(db, select(users).where(users.c.email == email))
        if not user:
            user = {"id": new_id("usr"), "email": email, "role": "user", "created_at": now()}
            db.execute(insert(users).values(**user, name=name, last_seen_at=now()))
        role = "super_admin" if email in settings.super_admin_emails else user["role"]
        db.execute(update(users).where(users.c.id == user["id"]).values(
            name=name, picture=picture, role=role, last_seen_at=now()))
        if guest and guest["role"] == "guest":
            for table in (sources, conversations, messages, usage):
                db.execute(update(table).where(table.c.user_id == guest["id"]).values(user_id=user["id"]))
            db.execute(delete(users).where(users.c.id == guest["id"]))
        return one(db, select(users).where(users.c.id == user["id"]))


# ── Request checks ──────────────────────────────────────────────────────

def optional_user(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)]) -> dict | None:
    if not credentials:
        return None
    try:
        claims = jwt.decode(credentials.credentials, settings.jwt_secret, algorithms=["HS256"])
    except jwt.InvalidTokenError:
        return None
    if claims.get("type") != "access":
        return None
    with transaction() as db:
        user = one(db, select(users).where(users.c.id == claims["sub"]))
        if user and user["last_seen_at"] < now() - 60:
            db.execute(update(users).where(users.c.id == user["id"]).values(last_seen_at=now()))
    return user


def current_user(user: Annotated[dict | None, Depends(optional_user)]) -> dict:
    if not user:
        raise HTTPException(401, "Please sign in", headers={"WWW-Authenticate": "Bearer"})
    return user


def admin_user(user: Annotated[dict, Depends(current_user)]) -> dict:
    if user["role"] not in ("admin", "super_admin"):
        raise HTTPException(403, "Only admins can do this")
    return user


def super_admin_user(user: Annotated[dict, Depends(current_user)]) -> dict:
    if user["role"] != "super_admin":
        raise HTTPException(403, "Only super admins can do this")
    return user


CurrentUser = Annotated[dict, Depends(current_user)]
AdminUser = Annotated[dict, Depends(admin_user)]
SuperAdminUser = Annotated[dict, Depends(super_admin_user)]


# ── Allowances ──────────────────────────────────────────────────────────

def used_today(user_id: str, kind: str) -> int:
    with transaction() as db:
        return db.execute(select(func.count()).select_from(usage).where(
            usage.c.user_id == user_id, usage.c.kind == kind, usage.c.created_at > now() - DAY)).scalar()


def spend(user: dict, kind: str) -> None:
    allowance = settings.allowance(user["role"])
    limit = allowance.questions_per_day if kind == "question" else allowance.sources_per_day
    if user["role"] != "super_admin" and used_today(user["id"], kind) >= limit:
        noun = "questions" if kind == "question" else "new sources"
        more = " Sign in to get more." if user["role"] == "guest" and settings.google_client_id else ""
        raise HTTPException(429, f"You've used today's {limit} {noun}.{more}")
    with transaction() as db:
        db.execute(insert(usage).values(id=new_id("use"), user_id=user["id"], kind=kind, created_at=now()))


_recent: dict[str, deque] = defaultdict(deque)
_recent_lock = threading.Lock()


def allow(key: str, limit: int, seconds: int, message: str) -> None:
    """A sliding window held in memory; enough to blunt bursts on a single server."""
    with _recent_lock:
        moments = _recent[key]
        while moments and moments[0] < time.monotonic() - seconds:
            moments.popleft()
        if len(moments) >= limit:
            raise HTTPException(429, message)
        moments.append(time.monotonic())


def limit_guests(request: Request) -> None:
    message = "Too many new visitors from your network. Please try again later or sign in"
    address = request.headers.get(settings.client_ip_header) if settings.client_ip_header else (
        request.client.host if request.client and not settings.production else None)
    if address:
        allow(f"guest:{address}", 10, 3600, message)
    allow("guests", 600, 3600, message)

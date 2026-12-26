import pytest

from server import auth
from tests.conftest import wait


def headers_for(user):
    return {"Authorization": f"Bearer {auth.begin_session(user)['access_token']}"}


@pytest.fixture
def person():
    made = iter(range(1000))
    return lambda email=None: auth.adopt(email or f"p{next(made)}-{auth.secrets.token_hex(4)}@example.com", "Person", None, None)


def test_people_cannot_reach_each_others_things(client, guest, add, site, person):
    site.html("/", "Private notes", "The code is 4417.")
    source = add(guest, f"{site.url}/")
    document = source["documents"][0]["id"]
    talk = client.post("/api/ask", headers=guest, json={"question": "What code?", "source_ids": [source["id"]]})
    conversation = client.get("/api/conversations", headers=guest).json()[0]["id"]
    assert talk.status_code == 200
    other = headers_for(person())
    assert client.get("/api/sources", headers=other).json() == []
    for method, path, body in [
        ("get", f"/api/sources/{source['id']}", None), ("delete", f"/api/sources/{source['id']}", None),
        ("patch", f"/api/sources/{source['id']}", {"title": "x"}), ("post", f"/api/sources/{source['id']}/refresh", {}),
        ("get", f"/api/documents/{document}", None), ("get", f"/api/conversations/{conversation}", None),
        ("delete", f"/api/conversations/{conversation}", None),
        ("post", "/api/ask", {"question": "What code?", "source_ids": [source["id"]]}),
    ]:
        reply = client.request(method, path, headers=other, json=body)
        assert reply.status_code == 404, (method, path, reply.status_code)
    mine = client.post("/api/sources", headers=other, json={"url": f"{site.url}/"})
    assert client.post("/api/ask", headers=other, json={
        "question": "x", "source_ids": [mine.json()["id"]], "conversation_id": conversation}).status_code == 404


def test_every_route_needs_a_sign_in(client):
    open_paths = {"/api/config", "/api/auth/guest", "/api/auth/google", "/api/auth/refresh", "/api/auth/logout", "/api/help"}
    checked = 0
    for path, methods in client.get("/openapi.json").json()["paths"].items():
        for method in methods:
            if path.startswith("/api") and path not in open_paths:
                assert client.request(method, path.replace("{", "").replace("}", "")).status_code == 401, (method, path)
                checked += 1
    assert checked > 18


def test_shared_sources_are_for_everyone_but_only_admins_share(client, guest, add, site, person):
    site.html("/", "Handbook", "Term starts on 2 June.")
    source = add(guest, f"{site.url}/")
    assert client.patch(f"/api/sources/{source['id']}", headers=guest, json={"shared": True}).status_code == 403
    boss = headers_for(person("boss@example.com"))
    shared = add(boss, f"{site.url}/")
    assert client.patch(f"/api/sources/{shared['id']}", headers=boss, json={"shared": True}).status_code == 200
    seen = {item["id"]: item["mine"] for item in client.get("/api/sources", headers=guest).json()}
    assert seen == {source["id"]: True, shared["id"]: False}
    assert client.delete(f"/api/sources/{shared['id']}", headers=guest).status_code == 404
    client.delete(f"/api/sources/{shared['id']}", headers=boss)


def test_signing_in_keeps_what_a_guest_did(client, guest, add, site):
    site.html("/", "Notes", "Some notes.")
    source = add(guest, f"{site.url}/")
    visitor = client.get("/api/me", headers=guest).json()
    user = auth.adopt(f"{visitor['id']}@example.com", "Asha", None, {"id": visitor["id"], "role": "guest"})
    assert client.get("/api/me", headers=guest).status_code == 401
    assert [item["id"] for item in client.get("/api/sources", headers=headers_for(user)).json()] == [source["id"]]


def test_sessions_renew_and_end(client):
    session = client.post("/api/auth/guest").json()
    again = client.post("/api/auth/refresh", json={"refresh_token": session["refresh_token"]})
    assert again.status_code == 200
    client.post("/api/auth/logout", json={"refresh_token": session["refresh_token"]})
    assert client.post("/api/auth/refresh", json={"refresh_token": session["refresh_token"]}).status_code == 401


def test_daily_allowance_cannot_be_refunded_by_deleting(client, guest, site):
    for n in range(10):
        site.html(f"/{n}", f"Page {n}", "Text.")
        made = client.post("/api/sources", headers=guest, json={"url": f"{site.url}/{n}"}).json()
        wait(client, guest, made["id"])
        client.delete(f"/api/sources/{made['id']}", headers=guest)
    reply = client.post("/api/sources", headers=guest, json={"url": f"{site.url}/11"})
    assert reply.status_code == 429 and "today's 10 new sources" in reply.json()["detail"]


def test_admin_pages(client, guest, person):
    boss, member = person("boss@example.com"), person()
    assert boss["role"] == "super_admin" and member["role"] == "user"
    head = headers_for(boss)
    for path in ("/api/admin/stats", "/api/admin/people"):
        assert client.get(path, headers=headers_for(member)).status_code == 403
        assert client.get(path, headers=head).status_code == 200
    masked = next(p for p in client.get("/api/admin/people", headers=head).json()["people"] if p["id"] == member["id"])
    assert "•••@example.com" in masked["email"]
    auth._recent.clear()
    assert client.post("/api/admin/unlock", headers=head, json={"pin": "000000"}).status_code == 403
    token = client.post("/api/admin/unlock", headers=head, json={"pin": "246810"}).json()["token"]
    people = client.get("/api/admin/people", headers={**head, "X-Unlock-Token": token}).json()["people"]
    assert member["email"] in [p["email"] for p in people]
    assert client.put(f"/api/admin/people/{boss['id']}/role", headers=head, json={"role": "user"}).status_code == 403
    assert client.put(f"/api/admin/people/{member['id']}/role", headers=head, json={"role": "admin"}).status_code == 204
    assert client.put(f"/api/admin/people/{member['id']}/role", headers=head, json={"role": "super_admin"}).status_code == 422
    for _ in range(4):
        last = client.post("/api/admin/unlock", headers=head, json={"pin": "000000"})
    assert last.status_code == 429


def test_deleting_an_account_removes_everything(client, guest, add, site):
    from sqlalchemy import func, select

    from server.db import chunks, transaction
    site.html("/", "Notes", "Some notes.")
    source = add(guest, f"{site.url}/")
    assert client.delete("/api/me", headers=guest).status_code == 204
    with transaction() as db:
        assert db.execute(select(func.count()).select_from(chunks).where(chunks.c.source_id == source["id"])).scalar() == 0

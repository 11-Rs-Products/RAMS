import os
import tempfile

# Settings are read at import, so these come before anything from `server`.
os.environ.update({
    "ENVIRONMENT": "test", "JWT_SECRET": "test-secret-" * 4, "ALLOW_PRIVATE_ADDRESSES": "true",
    "USE_READER_FALLBACK": "false", "GEMINI_API_KEY": "", "OPENAI_API_KEY": "", "AI_PIPE_API_KEY": "",
    "SUPER_ADMIN_EMAILS": "boss@example.com", "SUPER_ADMIN_PIN": "246810",
    # For Postgres, "{worker}" in TEST_DATABASE_URL gives each parallel worker a database of its own.
    "DATABASE_URL": os.getenv("TEST_DATABASE_URL", "").replace("{worker}", os.getenv("PYTEST_XDIST_WORKER", "gw0"))
    or f"sqlite:///{tempfile.mkdtemp()}/test.db",
})

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from socketserver import TCPServer

import pytest


class Site:
    """A small website on this machine. Tests fill `pages` with path -> (content type, body) or a redirect path."""

    def __init__(self):
        self.pages: dict[str, tuple[str, bytes] | str] = {}
        self.asked: list[str] = []
        self.headers: dict[str, dict] = {}
        site = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                site.asked.append(self.path)
                site.headers[self.path] = dict(self.headers)
                page = site.pages.get(self.path)
                if isinstance(page, int):
                    self.send_response(page)
                    self.end_headers()
                elif isinstance(page, str):
                    self.send_response(302)
                    self.send_header("Location", page)
                    self.end_headers()
                elif page is None:
                    self.send_response(404)
                    self.end_headers()
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", page[0])
                    self.end_headers()
                    self.wfile.write(page[1])

            def log_message(self, *_):
                pass

        class Server(ThreadingHTTPServer):
            def server_bind(self):  # the original looks up this machine's name, which can take 30 seconds
                TCPServer.server_bind(self)
                self.server_name, self.server_port = self.server_address[:2]

        self.server = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()

    def html(self, path: str, title: str, body: str, links: dict[str, str] | None = None) -> None:
        anchors = "".join(f'<p><a href="{href}">{label}</a></p>' for label, href in (links or {}).items())
        filler = f"<p>{title} is one of the pages used in this test, and it says enough to count as a real page. </p>" * 3
        self.pages[path] = ("text/html", f"<title>{title}</title><main><h1>{title}</h1><p>{body}</p>{anchors}{filler}</main>".encode())


@pytest.fixture
def site():
    made = Site()
    yield made
    made.server.shutdown()


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from api import app
    with TestClient(app) as made:
        yield made


@pytest.fixture
def guest(client):
    """Returns request headers for a brand new visitor."""
    from server import auth
    auth._recent.clear()
    return {"Authorization": f"Bearer {client.post('/api/auth/guest').json()['access_token']}"}


@pytest.fixture
def add(client):
    def add_link(headers: dict, url: str, **extra) -> dict:
        reply = client.post("/api/sources", json={"url": url, **extra}, headers=headers)
        assert reply.status_code == 201, reply.text
        return wait(client, headers, reply.json()["id"])
    return add_link


def wait(client, headers: dict, source_id: str) -> dict:
    for _ in range(300):
        source = client.get(f"/api/sources/{source_id}", headers=headers).json()
        if source["status"] in ("ready", "failed"):
            return source
        time.sleep(0.05)
    raise AssertionError(f"still {source['status']}")

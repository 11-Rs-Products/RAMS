"""Decides what a link points at, and whether two links are the same document.

The crawler stops when it meets a document it already knows, so `identity` is what prevents loops:
every way of writing the same address must give the same identity.
"""
import re
from dataclasses import dataclass
from urllib.parse import parse_qs, parse_qsl, quote, unquote, urlencode, urljoin, urlsplit, urlunsplit

_TRACKING = re.compile(r"^(utm_.*|gclid|fbclid|msclkid|mc_cid|mc_eid|igshid|ref_src|_hsenc|_hsmi|usp)$", re.I)
_REDIRECTORS = {"google.com": ("q", "url"), "l.facebook.com": ("u",), "lnkd.in": (), "slack-redir.net": ("url",)}
_DOCUMENT_FILE = re.compile(r"\.(pdf|docx|xlsx|pptx|csv|tsv|md|markdown|txt)$", re.I)
_NOT_READABLE = re.compile(
    r"\.(png|jpe?g|gif|svg|webp|ico|bmp|tiff?|mp4|avi|mov|mkv|webm|mp3|wav|ogg|m4a|zip|tar|t?gz|rar|7z|exe|dmg|pkg|"
    r"iso|apk|css|js|json|xml|rss|woff2?|ttf|ics|doc|xls|ppt)$", re.I)
_NO_TEXT_SITES = {
    "youtube.com", "youtu.be", "vimeo.com", "facebook.com", "instagram.com", "twitter.com", "x.com", "tiktok.com",
    "linkedin.com", "pinterest.com", "whatsapp.com", "wa.me", "t.me", "discord.gg", "discord.com", "maps.google.com",
    "maps.app.goo.gl", "calendar.google.com", "meet.google.com", "zoom.us", "play.google.com", "apps.apple.com",
}
_ACTION_PATH = re.compile(
    r"(^|/)(log-?in|log-?out|sign-?in|sign-?up|sign-?out|register|share|sharer|print|cart|checkout|intent)(/|$|\.)", re.I)

_GOOGLE_ID = r"([A-Za-z0-9_-]{15,})"
_GOOGLE_PATTERNS = [
    ("gdoc-published", re.compile(rf"^/document/(?:u/\d+/)?d/e/{_GOOGLE_ID}")),
    ("gdoc", re.compile(rf"^/document/(?:u/\d+/)?d/{_GOOGLE_ID}")),
    ("gsheet-published", re.compile(rf"^/spreadsheets/(?:u/\d+/)?d/e/{_GOOGLE_ID}")),
    ("gsheet", re.compile(rf"^/spreadsheets/(?:u/\d+/)?d/{_GOOGLE_ID}")),
    ("gslides-published", re.compile(rf"^/presentation/(?:u/\d+/)?d/e/{_GOOGLE_ID}")),
    ("gslides", re.compile(rf"^/presentation/(?:u/\d+/)?d/{_GOOGLE_ID}")),
]


@dataclass(frozen=True)
class Address:
    url: str
    identity: str
    kind: str  # gdoc, gsheet, gslides, gfile, gfolder, *-published, file, web
    host: str
    google_id: str = ""

    @property
    def is_document(self) -> bool:
        return self.kind != "web"


def _bare_host(host: str) -> str:
    host = host.lower().rstrip(".")
    return host[4:] if host.startswith("www.") else host


def _unwrap(url: str) -> str:
    """Follows wrappers such as google.com/url?q=... without a request."""
    for _ in range(3):
        parts = urlsplit(url)
        names = _REDIRECTORS.get(_bare_host(parts.hostname or ""))
        if not names or (parts.path.rstrip("/") not in ("/url", "/l.php", "/link", "")):
            return url
        query = parse_qs(parts.query)
        inner = next((query[name][0] for name in names if query.get(name)), None)
        if not inner or not inner.startswith(("http://", "https://")):
            return url
        url = inner
    return url


def _google(parts) -> tuple[str, str] | None:
    host, query = parts.hostname or "", parse_qs(parts.query)
    if host == "docs.google.com":
        for kind, pattern in _GOOGLE_PATTERNS:
            found = pattern.match(parts.path)
            if found:
                return kind, found.group(1)
    if host in ("drive.google.com", "docs.google.com", "drive.usercontent.google.com"):
        found = re.match(rf"^/file/(?:u/\d+/)?d/{_GOOGLE_ID}", parts.path)
        if found:
            return "gfile", found.group(1)
        found = re.match(rf"^/drive/(?:u/\d+/)?(?:mobile/)?folders/{_GOOGLE_ID}", parts.path)
        if found:
            return "gfolder", found.group(1)
        if parts.path in ("/open", "/uc", "/download", "/embeddedfolderview") and query.get("id"):
            return ("gfolder" if "folder" in parts.path else "gfile"), query["id"][0]
    return None


def parse(url: str, base: str | None = None) -> Address | None:
    """Returns None for anything that is not a web address."""
    url = (url or "").strip()
    if base:
        url = urljoin(base, url)
    url = _unwrap(url)
    try:
        parts = urlsplit(url)
        host, port = (parts.hostname or "").lower(), parts.port
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or ("." not in host and host != "localhost"):
        return None

    google = _google(parts)
    if google:
        kind, google_id = google
        return Address(urlunsplit(parts._replace(fragment="")), f"{kind}:{google_id}", kind, host, google_id)

    if host == "github.com":
        found = re.match(r"^/([^/]+)/([^/]+)/blob/(.+)$", parts.path)
        if found and _DOCUMENT_FILE.search(parts.path):
            raw = "https://raw.githubusercontent.com/" + "/".join(found.groups())
            return parse(raw)

    query = sorted((k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if not _TRACKING.match(k))
    if _bare_host(host) == "dropbox.com":
        query = [(k, v) for k, v in query if k != "dl"] + [("dl", "1")]
    default_port = {"http": 80, "https": 443}[parts.scheme]
    netloc = host if port in (None, default_port) else f"{host}:{port}"
    path = quote(unquote(parts.path or "/"), safe="/:@!$&'()*+,;=~-._")
    clean = urlunsplit((parts.scheme, netloc, path, urlencode(query), ""))
    same = re.sub(r"/(index\.(html?|php))?$", "", path)
    identity = f"{_bare_host(host)}{'' if port in (None, default_port) else f':{port}'}{same}"
    if query:
        identity += "?" + urlencode(query)
    if _bare_host(host) == "arxiv.org":  # each paper links to all its earlier versions
        identity = re.sub(r"(/(?:abs|pdf|html)/[^?]+?)(v\d+)?(\.pdf)?(\?.*)?$", r"\1", identity)
    # Some sites, arXiv among them, serve PDFs from /pdf/... with no file extension.
    is_file = _DOCUMENT_FILE.search(path) or path.startswith("/pdf/") or _bare_host(host) == "dropbox.com"
    kind = "file" if is_file else "web"
    return Address(clean, identity, kind, netloc)


def same_site(a: Address, b: Address) -> bool:
    return _bare_host(a.host) == _bare_host(b.host)


def why_not_followed(address: Address) -> str | None:
    """A short reason when a link is not worth opening, or None when it is."""
    parts = urlsplit(address.url)
    host = _bare_host(parts.hostname or "")
    if address.is_document:
        return None
    if _NOT_READABLE.search(parts.path):
        return "Not a text document"
    if any(host == site or host.endswith("." + site) for site in _NO_TEXT_SITES):
        return "Video, social or app link"
    if _ACTION_PATH.search(parts.path):
        return "Sign-in or action link"
    if parts.query and re.search(r"(^|/)(search|find|results)(/|$|\.)", parts.path, re.I):
        return "Search results"
    return None

"""Downloads pages safely.

Anyone can hand this service a link, so every connection is checked: the host is resolved here, the
addresses must be public, and the connection goes to the address that was checked. Doing it at connect
time covers redirects and DNS answers that change between the check and the request.
"""
import asyncio
import ipaddress
import socket
import ssl
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

import httpcore
import httpx

from server.config import settings


class ReadProblem(Exception):
    """A document that could not be read, with a reason fit to show the person who asked for it."""

    def __init__(self, status: str, reason: str):
        super().__init__(reason)
        self.status = status  # needs_access | refused | failed | empty
        self.reason = reason


class _BlockedAddress(Exception):
    pass


def _is_public(text: str) -> bool:
    address = ipaddress.ip_address(text.split("%")[0])
    if isinstance(address, ipaddress.IPv6Address):
        embedded = address.ipv4_mapped or address.sixtofour
        if embedded is None and address in ipaddress.ip_network("64:ff9b::/96"):
            embedded = ipaddress.IPv4Address(int(address) & 0xFFFFFFFF)
        if embedded is not None:
            address = embedded
    return address.is_global and not address.is_multicast


class _PublicOnlyBackend(httpcore.AsyncNetworkBackend):
    def __init__(self) -> None:
        self._inner = httpcore.AnyIOBackend()

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        try:
            found = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except socket.gaierror as error:
            raise httpcore.ConnectError(f"Could not find {host}") from error
        addresses = list(dict.fromkeys(item[4][0] for item in found))
        if not settings.allow_private_addresses:
            if port not in (80, 443) or not all(_is_public(address) for address in addresses):
                raise _BlockedAddress(host)
        last: Exception | None = None
        for address in addresses:
            try:
                return await self._inner.connect_tcp(address, port, timeout, local_address, socket_options)
            except httpcore.ConnectError as error:
                last = error
        raise last or httpcore.ConnectError(f"Could not reach {host}")

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


def _transport() -> httpx.AsyncHTTPTransport:
    transport = httpx.AsyncHTTPTransport()
    transport._pool = httpcore.AsyncConnectionPool(
        ssl_context=ssl.create_default_context(), max_connections=20, max_keepalive_connections=10,
        keepalive_expiry=15, network_backend=_PublicOnlyBackend())
    return transport


@dataclass
class Response:
    url: str
    status: int
    headers: httpx.Headers
    body: bytes

    @property
    def content_type(self) -> str:
        return self.headers.get("content-type", "").split(";")[0].strip().lower()


class Fetcher:
    """One per reading. `site_token` is sent only to `site_host`, over https, and never stored."""

    def __init__(self, site_host: str = "", site_token: str = ""):
        self._site_host, self._site_token = site_host, site_token
        self._per_host: dict[str, asyncio.Semaphore] = {}
        self._client = httpx.AsyncClient(
            transport=_transport(), timeout=httpx.Timeout(15, connect=6), follow_redirects=False, trust_env=False,
            headers={"User-Agent": settings.user_agent, "Accept-Language": "en;q=0.9,*;q=0.5"})

    async def __aenter__(self) -> "Fetcher":
        return self

    async def __aexit__(self, *_exc) -> None:
        await self._client.aclose()

    async def get(self, url: str, headers: dict[str, str] | None = None) -> Response:
        """Follows redirects by hand so credentials never travel to another host."""
        first_host, extra = urlsplit(url).netloc, dict(headers or {})
        for _ in range(8):
            parts = urlsplit(url)
            send = extra if parts.netloc == first_host else {}
            if self._site_token and parts.scheme == "https" and parts.netloc == self._site_host:
                send = {**send, "Authorization": f"Bearer {self._site_token}"}
            response = await self._once(url, send)
            location = response.headers.get("location")
            if response.status in (301, 302, 303, 307, 308) and location:
                url = urljoin(url, location)
                if urlsplit(url).scheme not in ("http", "https"):
                    raise ReadProblem("failed", "The link redirects somewhere that is not a web page")
                continue
            return response
        raise ReadProblem("failed", "The link redirects too many times")

    async def _once(self, url: str, headers: dict[str, str]) -> Response:
        host = urlsplit(url).netloc
        gate = self._per_host.setdefault(host, asyncio.Semaphore(4))
        limit = settings.max_file_mb * 1024 * 1024
        async with gate:
            try:
                async with asyncio.timeout(45), self._client.stream("GET", url, headers=headers) as reply:
                    body = bytearray()
                    async for piece in reply.aiter_bytes():
                        body += piece
                        if len(body) > limit:
                            raise ReadProblem("failed", f"Larger than the {settings.max_file_mb} MB limit")
                    return Response(url, reply.status_code, reply.headers, bytes(body))
            except _BlockedAddress:
                raise ReadProblem("failed", "This address is on a private network, so it can't be opened") from None
            except (TimeoutError, httpx.TimeoutException):
                raise ReadProblem("failed", "The site took too long to respond") from None
            except (httpx.HTTPError, httpx.InvalidURL, ssl.SSLError):
                raise ReadProblem("failed", f"Couldn't connect to {urlsplit(url).hostname}") from None


def check_status(response: Response) -> None:
    if response.status in (401, 407):
        raise ReadProblem("needs_access", "This page asks for a sign-in")
    if response.status == 403:
        raise ReadProblem("refused", "This page is private, or refuses automated readers")
    if response.status in (404, 410):
        raise ReadProblem("failed", "This page doesn't exist any more")
    if response.status == 429:
        raise ReadProblem("failed", "The site is limiting requests right now")
    if response.status >= 400:
        raise ReadProblem("failed", f"The site returned an error ({response.status})")

"""Reads Google Docs, Sheets, Slides, Drive files and folders.

Public files use Google's own export links. Private ones use the Drive API with the access token the
person granted for this reading; it is held in memory and never stored.
"""
import re
from urllib.parse import quote, unquote

from bs4 import BeautifulSoup

from server.reading.extract import Extracted, Link, extract, html
from server.reading.fetch import Fetcher, ReadProblem, Response, check_status
from server.reading.urls import Address

_API = "https://www.googleapis.com/drive/v3/files"
_OFFICE = "application/vnd.openxmlformats-officedocument."
_EXPORTS = {
    "gdoc": ("https://docs.google.com/document/d/{id}/export?format=html", "text/html"),
    "gsheet": ("https://docs.google.com/spreadsheets/d/{id}/export?format=xlsx", _OFFICE + "spreadsheetml.sheet"),
    "gslides": ("https://docs.google.com/presentation/d/{id}/export/pptx", _OFFICE + "presentationml.presentation"),
}
_NATIVE = {
    "application/vnd.google-apps.document": "gdoc",
    "application/vnd.google-apps.spreadsheet": "gsheet",
    "application/vnd.google-apps.presentation": "gslides",
    "application/vnd.google-apps.folder": "gfolder",
}
_VIEW = {
    "gdoc": "https://docs.google.com/document/d/{id}/edit",
    "gsheet": "https://docs.google.com/spreadsheets/d/{id}/edit",
    "gslides": "https://docs.google.com/presentation/d/{id}/edit",
    "gfile": "https://drive.google.com/file/d/{id}/view",
    "gfolder": "https://drive.google.com/drive/folders/{id}",
}
_KIND_NAMES = {"gdoc": "gdoc", "gsheet": "gsheet", "gslides": "gslides"}
NEEDS_GOOGLE = "This file is private. Connect Google Drive to let it be read"


async def read(fetcher: Fetcher, address: Address, token: str = "") -> Extracted:
    if address.kind.endswith("-published"):
        response = await fetcher.get(address.url)
        check_status(response)
        page = html(response.body.decode("utf-8", "replace"), response.url)
        page.kind = _KIND_NAMES[address.kind.removesuffix("-published")]
        return page
    if token:
        try:
            return await _with_token(fetcher, address.google_id, token)
        except ReadProblem as problem:
            if problem.status != "needs_access":
                raise  # a missing grant may still be fine if the file is public
    return await _public(fetcher, address)


async def _public(fetcher: Fetcher, address: Address) -> Extracted:
    if address.kind == "gfolder":
        response = await fetcher.get(f"https://drive.google.com/embeddedfolderview?id={address.google_id}#list")
        _require_open(response)
        soup = BeautifulSoup(response.body, "lxml")
        entries = [(tag.get_text(" ", strip=True), tag["href"]) for tag in soup.select(".flip-entry a[href]")]
        return _folder(soup.title.get_text(strip=True) if soup.title else "Drive folder", entries)
    if address.kind == "gfile":
        response = await fetcher.get(
            f"https://drive.usercontent.google.com/download?id={address.google_id}&export=download&confirm=t")
        _require_open(response)
        name = _file_name(response)
        if "html" in response.content_type and not name:
            raise ReadProblem("needs_access", NEEDS_GOOGLE)
        return _named(extract(response.body, response.content_type, name), name)
    export, content_type = _EXPORTS[address.kind]
    response = await fetcher.get(export.format(id=address.google_id))
    _require_open(response)
    return _export(response, address.kind, content_type, _file_name(response))


async def _with_token(fetcher: Fetcher, file_id: str, token: str) -> Extracted:
    headers = {"Authorization": f"Bearer {token}"}

    async def call(path: str) -> Response:
        response = await fetcher.get(f"{_API}{path}", headers)
        if response.status in (401, 403, 404):
            raise ReadProblem("needs_access", "Your Google account doesn't have access to this file")
        check_status(response)
        return response

    import json
    about = json.loads((await call(f"/{file_id}?fields=name,mimeType&supportsAllDrives=true")).body)
    name, kind = about["name"], _NATIVE.get(about["mimeType"])
    if kind == "gfolder":
        query = quote(f"'{file_id}' in parents and trashed=false")
        listing = json.loads((await call(
            f"?q={query}&fields=files(id,name,mimeType)&pageSize=200&orderBy=name"
            "&supportsAllDrives=true&includeItemsFromAllDrives=true")).body)
        return _folder(name, [(item["name"], _VIEW[_NATIVE.get(item["mimeType"], "gfile")].format(id=item["id"]))
                              for item in listing["files"]])
    if kind:
        content_type = _EXPORTS[kind][1]
        response = await call(f"/{file_id}/export?mimeType={quote(content_type, safe='')}")
        return _export(response, kind, content_type, name)
    response = await call(f"/{file_id}?alt=media&supportsAllDrives=true")
    return _named(extract(response.body, about["mimeType"], name), name)


def _export(response: Response, kind: str, content_type: str, name: str) -> Extracted:
    page = _named(extract(response.body, content_type, name), re.sub(r"\.(html|xlsx|pptx)$", "", name))
    page.kind = _KIND_NAMES[kind]
    return page


def _named(page: Extracted, name: str) -> Extracted:
    page.title = name or page.title
    return page


def _folder(name: str, entries: list[tuple[str, str]]) -> Extracted:
    if not entries:
        raise ReadProblem("empty", "This folder is empty or private")
    text = f"# {name}\n\nFiles in this folder:\n\n" + "\n".join(f"- [{label}]({url})" for label, url in entries)
    return Extracted(name, text, [Link(url, label) for label, url in entries], kind="gfolder")


def _require_open(response: Response) -> None:
    if "accounts.google.com" in response.url or response.status in (401, 403):
        raise ReadProblem("needs_access", NEEDS_GOOGLE)
    if response.status in (400, 404, 410):
        raise ReadProblem("failed", "Google couldn't find this file")
    check_status(response)


def _file_name(response: Response) -> str:
    header = response.headers.get("content-disposition", "")
    found = re.search(r"filename\*=UTF-8''([^;]+)", header, re.I)
    if found:
        return unquote(found.group(1))
    found = re.search(r'filename="?([^";]+)"?', header, re.I)
    return found.group(1) if found else ""

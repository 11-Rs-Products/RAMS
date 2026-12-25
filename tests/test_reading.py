"""Following links, end to end, against a website on this machine."""
import asyncio
import io

import pytest

from server.reading.chunk import split
from server.reading.extract import extract
from tests.conftest import wait


def titles(source, status="read"):
    return [document["title"] for document in source["documents"] if document["status"] == status]


def test_follows_a_chain_to_its_end_and_stops_at_the_loop(client, guest, add, site):
    site.html("/a", "Handbook", "Start here.", {"Leave rules": "/b"})
    site.html("/b", "Leave rules", "Rules for leave.", {"Leave form": "/c", "Back to start": "/a?utm_source=b"})
    site.html("/c", "Leave form", "How to fill it in.", {"Approvers": "/d"})
    site.html("/d", "Approvers", "The leave approver is Meera Nair.", {"Handbook": "/a#top"})
    source = add(guest, f"{site.url}/a")
    assert source["status"] == "ready"
    assert titles(source) == ["Handbook", "Leave rules", "Leave form", "Approvers"]
    assert [document["depth"] for document in source["documents"]] == [0, 1, 2, 3]
    assert source["documents"][3]["links"] == {"loop": 1}
    assert [path for path in site.asked if path != "/robots.txt"] == ["/a", "/b", "/c", "/d"]  # each opened once


def test_same_text_or_redirect_is_not_read_twice(client, guest, add, site):
    site.html("/a", "Start", "Hello.", {"Copy": "/copy", "Moved": "/moved", "Real": "/real"})
    site.html("/real", "Real page", "The real thing.", {"Deeper": "/deeper"})
    site.pages["/copy"] = site.pages["/real"]
    site.pages["/moved"] = "/real"
    site.html("/deeper", "Deeper", "More.")
    source = add(guest, f"{site.url}/a")
    assert sorted(titles(source)) == ["Deeper", "Real page", "Start"]
    assert len(titles(source, "duplicate")) >= 1


def test_page_limit_then_read_more(client, guest, add, site, monkeypatch):
    from server.db import sources, transaction, users
    site.html("/", "Index", "All parts.", {f"Part {n}": f"/part{n}" for n in range(30)})
    for n in range(30):
        site.html(f"/part{n}", f"Part {n}", f"Content number {n}.")
    source = add(guest, f"{site.url}/")
    assert len(titles(source)) == 25 and source["waiting"] == 6  # the guest limit
    more = client.post(f"/api/sources/{source['id']}/more", json={}, headers=guest)
    assert more.status_code == 403  # guests stop here
    with transaction() as db:
        owner = db.execute(sources.select().where(sources.c.id == source["id"])).mappings().first()["user_id"]
        db.execute(users.update().where(users.c.id == owner).values(role="user", email=f"{owner}@example.com"))
    assert client.post(f"/api/sources/{source['id']}/more", json={}, headers=guest).status_code == 200
    source = wait(client, guest, source["id"])
    assert len(titles(source)) == 31 and source["waiting"] == 0
    assert len(set(titles(source))) == 31


def test_reach_page_reads_only_the_first(client, guest, add, site):
    site.html("/a", "Start", "Hello.", {"Next": "/b"})
    site.html("/b", "Next", "World.")
    assert titles(add(guest, f"{site.url}/a", reach="page")) == ["Start"]
    assert "/b" not in site.asked


def test_robots_and_private_pages_are_reported(client, guest, add, site):
    site.pages["/robots.txt"] = ("text/plain", b"User-agent: *\nDisallow: /staff")
    site.html("/a", "Start", "Hello.", {"Staff": "/staff/list", "Private": "/private", "Closed": "/closed", "Gone": "/gone"})
    site.pages["/private"], site.pages["/closed"] = 401, 403
    source = add(guest, f"{site.url}/a")
    outcome = {document["title"]: document["status"] for document in source["documents"]}
    assert outcome == {"Start": "read", "Staff": "refused", "Private": "needs_access", "Closed": "refused", "Gone": "failed"}
    assert "/staff/list" not in site.asked


def test_reading_again_keeps_answers_available_and_picks_up_changes(client, guest, add, site):
    site.html("/a", "Start", "The fee is 500.")
    source = add(guest, f"{site.url}/a")
    old = source["documents"][0]["id"]
    site.html("/a", "Start", "The fee is 900.")
    assert client.post(f"/api/sources/{source['id']}/refresh", json={}, headers=guest).status_code == 200
    source = wait(client, guest, source["id"])
    text = client.get(f"/api/documents/{source['documents'][0]['id']}", headers=guest).json()["text"]
    assert "900" in text and "500" not in text
    assert client.get(f"/api/documents/{old}", headers=guest).status_code == 404


def test_uploaded_pdf_is_read_and_its_links_followed(client, guest, site):
    from reportlab.pdfgen import canvas
    site.html("/policy", "Travel policy", "Economy class only.")
    made = io.BytesIO()
    page = canvas.Canvas(made)
    page.setTitle("Travel guide")
    page.drawString(72, 760, "Claims are paid within 14 days of the trip ending, once receipts are in.")
    page.drawString(72, 740, "Read the policy here")
    page.linkURL(f"{site.url}/policy", (72, 735, 190, 752))
    page.showPage()
    page.drawString(72, 760, "Second page: the travel desk opens at nine and closes at half past five.")
    page.save()
    upload = {"file": ("guide.pdf", made.getvalue(), "application/pdf")}
    reply = client.post("/api/sources/file", files=upload, headers=guest)
    assert reply.status_code == 201, reply.text
    source = wait(client, guest, reply.json()["id"])
    assert titles(source) == ["Travel guide", "Travel policy"]
    document = client.get(f"/api/documents/{source['documents'][0]['id']}", headers=guest).json()
    assert f"[Read the policy here]({site.url}/policy)" in document["text"]
    assert [number for _, number in document["pages"]] == [1, 2]


def test_token_goes_only_to_the_site_it_is_for():
    """Over plain http it must not be sent at all."""
    from server.reading.fetch import Fetcher
    from tests.conftest import Site
    first, second = Site(), Site()
    first.pages["/a"] = f"{second.url}/b"
    second.html("/b", "B", "b")

    async def go():
        async with Fetcher(first.url.split("//")[1], "secret") as fetcher:
            await fetcher.get(f"{first.url}/a", {"Authorization": "Bearer drive"})
    asyncio.run(go())
    assert first.headers["/a"]["Authorization"] == "Bearer drive"
    assert "Authorization" not in second.headers["/b"]


@pytest.mark.parametrize("address, public", [
    ("8.8.8.8", True), ("127.0.0.1", False), ("10.0.0.5", False), ("169.254.169.254", False), ("192.168.1.1", False),
    ("::1", False), ("::ffff:127.0.0.1", False), ("fd00::1", False), ("64:ff9b::7f00:1", False), ("2002:7f00:1::", False),
    ("100.64.0.1", False), ("0.0.0.0", False), ("2606:4700:4700::1111", True),
])
def test_only_public_addresses(address, public):
    from server.reading.fetch import _is_public
    assert _is_public(address) is public


def test_internal_addresses_are_refused(site, monkeypatch):
    from server.config import settings
    from server.reading.fetch import Fetcher, ReadProblem
    site.html("/", "Internal", "secret")
    object.__setattr__(settings, "allow_private_addresses", False)

    async def go():
        async with Fetcher() as fetcher:
            await fetcher.get(site.url)
    try:
        with pytest.raises(ReadProblem, match="private network"):
            asyncio.run(go())
    finally:
        object.__setattr__(settings, "allow_private_addresses", True)
    assert site.asked == []


def test_html_keeps_structure_and_drops_page_furniture():
    page = extract(b"""<title>Fees</title><nav><a href="/x">Menu</a></nav><main><h1>Fees</h1><p>Pay <b>before</b> 5 May.
      <a href="/pay?a=1">Pay here</a></p><ul><li>One<ul><li>Inner</li></ul></li></ul>
      <table><tr><th>Level</th><th>Fee</th></tr><tr><td>One</td><td>100</td></tr></table></main><footer>Legal</footer>""",
                   "text/html", "", "https://example.com/fees")
    assert "# Fees" in page.text and "| One | 100 |" in page.text and "- One\n  - Inner" in page.text
    assert "[Pay here](https://example.com/pay?a=1)" in page.text
    assert "Menu" not in page.text and "Legal" not in page.text


def test_office_files():
    from docx import Document
    from openpyxl import Workbook
    from pptx import Presentation

    def saved(thing):
        made = io.BytesIO()
        thing.save(made)
        return made.getvalue()

    word = Document()
    word.add_heading("Leave", 1)
    word.add_paragraph("Ask your manager.")
    page = extract(saved(word), "application/octet-stream", "leave.docx")
    assert page.kind == "word" and "# Leave" in page.text and "Ask your manager." in page.text

    book = Workbook()
    book.active.title = "Fees"
    book.active.append(["Level", "Fee"])
    book.active.append(["Diploma", 62500.0])
    book.active["A3"] = "Form"
    book.active["A3"].hyperlink = "https://example.com/form"
    page = extract(saved(book), "", "fees.xlsx")
    assert "| Diploma | 62500 |" in page.text and page.links[0].url == "https://example.com/form"

    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[1])
    slide.shapes.title.text, slide.placeholders[1].text = "Plan", "Ship in June"
    page = extract(saved(deck), "", "plan.pptx")
    assert "## Slide 1: Plan" in page.text and "- Ship in June" in page.text


def test_passages_are_exact_slices_and_tables_keep_their_header():
    rows = "\n".join(f"| Level {n} | {n * 1000} |" for n in range(1, 200))
    text = f"# Handbook\n\nIntro words.\n\n## Fees\n\n| Level | Fee |\n| --- | --- |\n{rows}\n\n## Leave\n\n"
    text += "Ask first. " * 400
    passages = split(text)
    assert all(text[p.start:p.end] == p.text for p in passages)
    assert max(len(p.text) for p in passages) < 2000
    covered = "".join(p.text for p in passages)
    assert all(f"Level {n} |" in covered for n in range(1, 200))
    tables = [p for p in passages if "Level 150 |" in p.text]
    assert tables[0].prefix.startswith("| Level | Fee |") and tables[0].heading == "Handbook › Fees"
    assert passages[-1].heading == "Handbook › Leave"
    long = split("x" * 9000)
    assert "".join(p.text for p in long) == "x" * 9000


def test_pdf_title_headings_and_table_rows():
    from reportlab.pdfgen import canvas

    from server.reading.extract import _is_heading, _is_table_row, _pdf_page
    made = io.BytesIO()
    page = canvas.Canvas(made)
    page.setFont("Helvetica", 9)
    page.drawString(72, 800, "Reproduction is allowed for teaching, provided that the source is named.")
    page.setFont("Helvetica", 24)
    page.drawString(72, 760, "Laboratory Handbook")
    page.setFont("Helvetica", 11)
    page.drawString(72, 730, "Everyone working in the laboratory should read this before their first day.")
    page.drawString(300, 40, "Page 1 of 1")
    page.save()
    read = extract(made.getvalue(), "application/pdf", "x")
    assert read.title == "Laboratory Handbook" and "Page 1" not in read.text
    assert _pdf_page(["Equipment loan form", "Loans", "Recorders and cameras can be borrowed for up to 14 days, and",
                      "Nikon lenses for seven. Ask first."]).split("\n") == [
        "Equipment loan form", "Loans",
        "Recorders and cameras can be borrowed for up to 14 days, and Nikon lenses for seven. Ask first."]
    assert _is_heading("3.2 Leave policy") and _is_heading("TERMS AND CONDITIONS")
    assert not _is_heading(", KW K") and not _is_heading("GNMT + RL [38] 24.6 39.92")
    assert _is_table_row("Diploma 8 62,500 1,000") and not _is_table_row("Fees rose by 4 percent in 2025 after a review")


def test_pdfs_can_be_opened_at_the_same_time():
    """PDFium allows one thread at a time. Without a lock this ends the whole process, not just the test."""
    from concurrent.futures import ThreadPoolExecutor

    from reportlab.pdfgen import canvas
    made = io.BytesIO()
    page = canvas.Canvas(made)
    for number in range(12):
        for line, font in enumerate(["Helvetica", "Times-Roman", "Courier", "Helvetica-Bold", "Times-Italic"]):
            page.setFont(font, 11)
            page.drawString(72, 760 - line * 20, f"Line {line} of page {number}, set in {font} for this test.")
        page.showPage()
    page.save()
    with ThreadPoolExecutor(8) as pool:
        read = list(pool.map(lambda _: extract(made.getvalue(), "application/pdf", "x").text, range(40)))
    assert len(set(read)) == 1 and "page 11" in read[0]


def test_a_reading_cut_off_by_a_restart_is_picked_up(client, guest, add, site, monkeypatch):
    import time

    from sqlalchemy import select, update

    from server.db import now, one, sources, transaction
    from server.reading import worker as module
    site.html("/cut", "Cut off", "The answer is forty two.")
    source = add(guest, site.url + "/cut")
    for kind, private, revision, expected in (("link", False, 0, "ready"), ("file", False, 0, "failed"), ("file", False, 3, "ready")):
        with transaction() as db:
            db.execute(update(sources).where(sources.c.id == source["id"]).values(
                status="reading", kind=kind, private_access=private, revision=revision, heartbeat_at=now() - 3600))
        found = module._abandoned([])
        assert source["id"] in [item["id"] for item in found]
        assert source["id"] not in [item["id"] for item in module._abandoned([source["id"]])]  # this server's own work
        with transaction() as db:
            db.execute(update(sources).where(sources.c.id == source["id"]).values(heartbeat_at=now() - 3600))
        monkeypatch.setattr(module, "PULSE", 0.05)
        helper = module.asyncio.run_coroutine_threadsafe(module.worker._keep_going(), module.worker._loop)
        for _ in range(100):
            time.sleep(0.03)
            with transaction() as db:
                state = one(db, select(sources).where(sources.c.id == source["id"]))
            if state["status"] not in ("reading", "queued"):
                break
        helper.cancel()
        assert state["status"] == expected, (kind, revision, state["error"])


def test_what_a_page_points_to_comes_before_what_its_listings_offer():
    from server.reading.crawl import Crawl, Target
    from server.reading.urls import parse
    base = "https://site.org"
    home = parse(f"{base}/start")
    crawl = Crawl(None, None, home, "docs", 25, seen={home.identity: "1"})

    def visit(path, source, cost):
        here = parse(base + path)
        return crawl.sort_links(Target(here, "", 1, document_id="1", cost=cost), here, extract(source.encode(), "text/html", "x", base + path))

    found = visit("/start", """<title>Start</title><main><h1>Start</h1><p>Read <a href="/pdf/guide">the guide</a> and
        <a href="https://other.org/note">this note</a>.</p><div><a href="/new">New</a></div>
        <div><a href="https://tool.io/">Try a tool</a> <a href="https://tool.io/manual.pdf">Manual</a></div></main>""", 0)
    assert {entry.address.url: entry.state for entry in found} == {
        f"{base}/pdf/guide": "followed", "https://other.org/note": "followed", f"{base}/new": "followed",
        "https://tool.io/": "skipped", "https://tool.io/manual.pdf": "followed"}
    costs = {target.address.url: target.cost for target in crawl.waiting()}
    visit("/new", '<title>New</title><p><a href="/pdf/unrelated">Unrelated</a></p>', costs[f"{base}/new"])
    visit("/pdf/guide", '<title>Guide</title><p><a href="/pdf/annex">Annex</a></p>', costs[f"{base}/pdf/guide"])
    order = [target.label for target in crawl.waiting()]
    assert order.index("Annex") < order.index("Unrelated")


def test_a_bot_check_is_not_mistaken_for_the_page(client, guest, add, site):
    site.html("/a", "Start", "Hello.", {"Guarded": "/guarded"})
    site.pages["/guarded"] = ("text/html", b"<title>Just a moment...</title><p>Checking that you are a person before continuing.</p>")
    assert titles(add(guest, f"{site.url}/a"), "refused") == ["Guarded"]

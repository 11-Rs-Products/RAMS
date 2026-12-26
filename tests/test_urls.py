import pytest

from server.reading.urls import parse, why_not_followed

DOC = "1AbCdEfGhIjKlMnOpQrStUvWxYz"


@pytest.mark.parametrize("a, b", [
    (f"https://docs.google.com/document/d/{DOC}/edit?usp=sharing", f"https://docs.google.com/document/u/0/d/{DOC}/view#heading=h.x1"),
    (f"https://www.google.com/url?q=https://docs.google.com/document/d/{DOC}/edit&sa=D", f"https://docs.google.com/document/d/{DOC}"),
    (f"https://drive.google.com/open?id={DOC}", f"https://drive.google.com/file/d/{DOC}/view?usp=drive_link"),
    (f"https://docs.google.com/spreadsheets/d/{DOC}/edit#gid=0", f"https://docs.google.com/spreadsheets/d/{DOC}/edit?gid=99#gid=99"),
    ("http://www.Example.com/guide/", "https://example.com/guide?utm_source=mail&fbclid=9#part-2"),
    ("https://example.com/a?b=1&a=2", "https://example.com/a?a=2&b=1"),
    ("https://example.com/index.html", "https://example.com"),
    ("https://example.com/my%20file", "https://example.com/my file"),
    ("https://arxiv.org/abs/1706.03762v5", "https://arxiv.org/abs/1706.03762"),
    ("https://arxiv.org/abs/1706.03762?context=cs.LG", "https://arxiv.org/abs/1706.03762"),
    ("https://arxiv.org/pdf/1706.03762v7.pdf", "https://arxiv.org/pdf/1706.03762"),
])
def test_different_spellings_are_one_document(a, b):
    assert parse(a).identity == parse(b).identity


@pytest.mark.parametrize("a, b", [
    ("https://example.com/a?page=1", "https://example.com/a?page=2"),
    ("https://example.com/A", "https://example.com/a"),
    (f"https://docs.google.com/document/d/{DOC}", f"https://docs.google.com/spreadsheets/d/{DOC}"),
    ("https://docs.example.com", "https://example.com"),
])
def test_different_documents_stay_different(a, b):
    assert parse(a).identity != parse(b).identity


def test_not_web_addresses():
    for url in ("mailto:a@b.com", "javascript:alert(1)", "file:///etc/passwd", "tel:123", "ftp://a.com/x", "", "http://2130706433/"):
        assert parse(url) is None


def test_which_links_are_worth_following():
    assert why_not_followed(parse("https://example.com/handbook")) is None
    assert why_not_followed(parse("https://example.com/paper.pdf")) is None
    assert parse("https://arxiv.org/pdf/1706.03762").is_document
    for url in ("https://www.youtube.com/watch?v=1", "https://example.com/a.png", "https://example.com/login",
                "https://arxiv.org/search/cs?searchtype=author&query=Vaswani"):
        assert why_not_followed(parse(url))

import json

import pytest

from server.answering import agent, models
from server.answering.index import words
from server.config import settings
from tests.fake_model import FakeModel


def setting(name, value):
    object.__setattr__(settings, name, value)


@pytest.fixture
def model():
    fake = FakeModel().start()
    setting("openai_base_url", fake.url)
    setting("openai_embedding_model", "fake")
    yield fake
    setting("openai_base_url", "")
    setting("openai_embedding_model", "")
    setting("full_context_chars", 60_000)
    fake.server.shutdown()


def ask(client, headers, source_ids, question, conversation_id=None):
    reply = client.post("/api/ask", headers=headers, json={
        "question": question, "source_ids": source_ids, "conversation_id": conversation_id})
    assert reply.status_code == 200, reply.text
    events = [(block.split("\n")[0][7:], json.loads(block.split("\n")[1][6:])) for block in reply.text.strip().split("\n\n")]
    return {
        "text": "".join(data["text"] for kind, data in events if kind == "delta"),
        "status": [data["text"] for kind, data in events if kind == "status"],
        "citations": next((data["citations"] for kind, data in events if kind == "done"), None),
        "errors": [data for kind, data in events if kind == "error"], **events[0][1]}


def library(site, count=40):
    """Many similar pages, with one fact buried three links deep."""
    site.html("/", "Index", "All departments.", {f"Department {n}": f"/d{n}" for n in range(3)})
    for n in range(3):
        site.html(f"/d{n}", f"Department {n}", f"Department {n} has several teams.", {f"Team {n}-{m}": f"/t{n}-{m}" for m in range(5)})
        for m in range(5):
            site.html(f"/t{n}-{m}", f"Team {n}-{m}", f"Team {n}-{m} meets on Tuesdays.", {f"Lead {n}-{m}": f"/l{n}-{m}"} if m == 4 else {})
    site.html("/l2-4", "Lead 2-4", "The laboratory safety officer is Meera Nair. She approves chemical purchases above 5000 rupees.")


def test_answers_from_a_page_three_links_away_and_shows_where(client, guest, add, site, model):
    library(site)
    source = add(guest, f"{site.url}/")
    result = ask(client, guest, [source["id"]], "Who is the laboratory safety officer?")
    assert "Meera Nair" in result["text"]
    citation = result["citations"][0]
    assert citation["title"] == "Lead 2-4" and citation["url"] == f"{site.url}/l2-4"
    text = client.get(f"/api/documents/{citation['document_id']}", headers=guest).json()["text"]
    assert text[citation["start"]:citation["end"]].startswith("The laboratory safety officer is Meera Nair.")


def test_large_sources_are_searched_and_follow_ups_keep_their_subject(client, guest, add, site, model):
    library(site)
    source = add(guest, f"{site.url}/")
    setting("full_context_chars", 100)
    first = ask(client, guest, [source["id"]], "Who is the laboratory safety officer?")
    assert "Meera Nair" in first["text"] and any("Searching" in text for text in first["status"])
    second = ask(client, guest, [source["id"]], "What can she approve?", first["conversation_id"])
    assert "chemical purchases" in second["text"]
    saved = client.get(f"/api/conversations/{first['conversation_id']}", headers=guest).json()
    assert [message["role"] for message in saved["messages"]] == ["user", "assistant", "user", "assistant"]
    assert saved["messages"][1]["citations"][0]["title"] == "Lead 2-4"


def test_looks_again_when_the_first_search_falls_short(client, guest, add, site, model):
    library(site)
    source = add(guest, f"{site.url}/")
    setting("full_context_chars", 100)
    model.script = ["SEARCH: laboratory safety officer | chemical purchases"]
    result = ask(client, guest, [source["id"]], "Whose signature is needed for reagents?")
    assert "SEARCH" not in result["text"] and result["text"]
    assert "Looking further: laboratory safety officer" in result["status"]
    assert "Meera Nair" in model.asked[-1]["messages"][-1]["content"]


def test_an_answer_that_starts_like_a_search_is_still_an_answer(client, guest, add, site, model):
    site.html("/", "Start", "Hello there.")
    source = add(guest, f"{site.url}/")
    setting("full_context_chars", 1)
    model.script = ["SEARCHING is described on the page [1]."]
    assert ask(client, guest, [source["id"]], "Hello?")["text"] == "SEARCHING is described on the page [1]."


def test_made_up_citation_numbers_are_ignored(client, guest, add, site, model):
    site.html("/", "Start", "The office opens at nine.")
    source = add(guest, f"{site.url}/")
    model.script = ["It opens at nine [1][99]."]
    assert [c["number"] for c in ask(client, guest, [source["id"]], "When?")["citations"]] == [1]


def test_without_a_model_the_closest_passages_are_quoted(client, guest, add, site):
    site.html("/", "Office", "The office opens at nine on weekdays.")
    source = add(guest, f"{site.url}/")
    result = ask(client, guest, [source["id"]], "When does the office open?")
    assert "No language model is connected" in result["text"] and "opens at nine" in result["text"]


def test_introduction_is_written_once_reading_ends(client, guest, add, site, model):
    import time
    site.html("/", "Office", "The office opens at nine on weekdays.")
    source = add(guest, f"{site.url}/")
    for _ in range(100):
        source = client.get(f"/api/sources/{source['id']}", headers=guest).json()
        if source["summary"]:
            break
        time.sleep(0.02)
    assert source["summary"] == "Covers Office." and source["questions"] == ["What does Office say?"]


def test_every_passage_gets_its_own_gemini_vector(monkeypatch):
    """gemini-embedding-2 merges a plain list of strings into one vector, which hides 99 of 100 passages."""
    import httpx2
    from google import genai
    from google.genai import types
    sent = []

    def reply(request):
        body = json.loads(request.content)
        sent.append(body["requests"])
        return httpx2.Response(200, json={"embeddings": [{"values": [float(i + 1), 1.0]} for i in range(len(body["requests"]))]})

    fake = genai.Client(api_key="x", http_options=types.HttpOptions(
        httpx_client=httpx2.Client(transport=httpx2.MockTransport(reply))))
    monkeypatch.setattr(models, "_gemini", lambda: fake)
    setting("gemini_api_key", "x")
    try:
        vectors = models.embed_documents([("Doc", f"passage {n}") for n in range(120)])
        models.embed_queries(["where is it"])
    finally:
        setting("gemini_api_key", "")
    assert len(vectors) == 120 and [len(batch) for batch in sent] == [50, 50, 20, 1]
    assert sent[0][3]["content"]["parts"] == [{"text": "title: Doc | text: passage 3"}]
    assert sent[3][0]["content"]["parts"] == [{"text": "task: search result | query: where is it"}]
    assert "taskType" not in sent[0][0]


def test_gemini_answers_stream_and_plans_are_structured(monkeypatch):
    import httpx2
    from google import genai
    from google.genai import types
    sent = []

    def reply(request):
        sent.append((request.url.path, json.loads(request.content)))
        text = '{"queries": ["a"], "overview": false}' if "stream" not in request.url.path else "Hello"
        part = {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}}]}
        if "stream" in request.url.path:
            return httpx2.Response(200, headers={"content-type": "text/event-stream"},
                                   content=f"data: {json.dumps(part)}\n\n".encode() * 2)
        return httpx2.Response(200, json=part)

    fake = genai.Client(api_key="x", http_options=types.HttpOptions(
        httpx_client=httpx2.Client(transport=httpx2.MockTransport(reply))))
    monkeypatch.setattr(models, "_gemini", lambda: fake)
    setting("gemini_api_key", "x")
    try:
        assert "".join(models.stream("Be kind", [{"role": "user", "content": "Hi"}])) == "HelloHello"
        assert models.ask_json("s", "p", {"type": "object"}) == {"queries": ["a"], "overview": False}
    finally:
        setting("gemini_api_key", "")
    path, body = sent[0]
    assert "gemini-helium" in path and body["systemInstruction"]["parts"][0]["text"] == "Be kind"
    assert [value.upper() for value in body["generationConfig"]["thinkingConfig"].values()] == ["LOW"]
    assert "gemini-3.5-flash-lite" in sent[1][0]


def test_words_meet_across_forms_and_scripts():
    assert set(words("approvals approved")) & set(words("approve")) or set(words("approved")) & set(words("approves"))
    assert "covid-19" in words("COVID-19") and "19" in words("COVID-19")
    assert words("東京大学") == ["東京", "京大", "大学"]


def test_highlight_is_the_sentence_that_supports_the_claim():
    text = "Fees are due in May. Late fees are 200 rupees per week. The office is on the second floor."
    start, end = agent._supporting(text, "A late payment costs 200 rupees each week.")
    assert text[start:end] == "Late fees are 200 rupees per week."

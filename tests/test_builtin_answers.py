"""The built-in engine: answers made by this code alone, from the documents' own words."""
import re

import pytest

from server.answering.language import close_spelling, sentences, stem, words
from server.answering.question import read_question
from server.config import settings
from tests.test_answering import ask, library

GUIDE = """<title>Field guide</title><main><h1>Field guide</h1>
<p>This guide covers trips made by staff and students of the institute.</p>
<h2>Claims</h2>
<p>Claims must be sent within 30 days of returning. Later claims need approval from the head of department.</p>
<p>Meals are paid at a daily rate that depends on the city:</p>
<table><tr><th>City</th><th>Daily rate</th><th>Hotel limit</th></tr>
<tr><td>Lisbon</td><td>74 euros</td><td>140 euros</td></tr><tr><td>Oslo</td><td>96 euros</td><td>190 euros</td></tr>
<tr><td>Hanoi</td><td>48 euros</td><td>85 euros</td></tr></table>
<h2>What should I pack?</h2>
<p>You will need:</p><ul><li>a first aid kit</li><li>waterproof boots</li><li>a printed map</li></ul>
<h2>Can I bring a guest?</h2><p>Only on trips shorter than two days, and at your own cost.</p>
<h2>Equipment</h2>
<p>Recorders can be borrowed for up to 14 days. A deposit isn't required, but damage must be reported within 48 hours.</p>
<p>Every trip is logged in the Travel Safety Register (TSR). A <b>risk assessment</b> is a short form that lists what could go wrong.</p>
<h2>Emergencies</h2>
<ol><li>Move to a safe place.</li><li>Call the duty officer on +44 20 7946 0999.</li><li>Fill in an incident form.</li></ol>
</main>"""


@pytest.fixture
def question(client, guest, add, site):
    site.pages["/"] = ("text/html", GUIDE.encode())
    source = add(guest, f"{site.url}/")
    earlier = {}

    def put(text: str, follow_up: bool = False) -> dict:
        reply = ask(client, guest, [source["id"]], text, earlier.get("conversation_id") if follow_up else None)
        assert not reply["errors"]
        earlier.update(reply)
        document = client.get(f"/api/documents/{reply['citations'][0]['document_id']}", headers=guest).json()["text"] if reply["citations"] else ""
        return {**reply, "said": reply["text"].replace("**", ""), "cited": [document[c["start"]:c["end"]] for c in reply["citations"]]}
    return put


def test_nothing_is_sent_to_an_outside_model_even_with_a_key(question, monkeypatch):
    from server.answering import models
    object.__setattr__(settings, "gemini_api_key", "a-key-left-in-the-environment")
    monkeypatch.setattr(models, "_gemini", lambda: pytest.fail("called an outside model"))
    try:
        assert "30 days" in question("How long do I have to send a claim?")["said"]
    finally:
        object.__setattr__(settings, "gemini_api_key", "")


@pytest.mark.parametrize(("asked", "answer"), [
    ("What is the daily rate in Lisbon?", "74 euros"),  # a cell in a table
    ("How much is a hotel in Oslo at most?", "190 euros"),
    ("Which city has the highest daily rate?", "Oslo"),  # worked out by comparing rows
    ("which is the cheapest city for hotels", "Hanoi"),
    ("Who approves late claims?", "the head of department"),
    ("How long can I keep a recorder?", "14 days"),
    ("What is the time limit for submitting an expense claim after coming back?", "30 days"),  # none of the page's own words
    ("Can I bring a guest?", "Only on trips shorter than two days"),  # the page asks the same question
    ("What is TSR?", "Travel Safety Register"),  # an abbreviation the page spells out
    ("What is a risk assessment?", "a short form that lists what could go wrong"),
    ("how long can I borow a recoder", "14 days"),  # misspelled
    ("What number do I call in an emergency?", "7946 0999"),
])
def test_finds_the_answer_and_opens_with_it(question, asked, answer):
    reply = question(asked)
    assert answer in reply["said"].split("\n\n")[0], reply["text"]
    assert reply["citations"]


@pytest.mark.parametrize(("asked", "answer"), [
    ("um so can you tell me how long can I borrow a recorder for", "14 days"),
    ("how long can I borrow a recorder for if I am going away next week with my whole team", "14 days"),
    ("okay so I am going to Lisbon with two friends in March how much is the daily rate there", "74 euros"),
    ("I just wanted to know who approves late claims", "head of department"),
    ("hey rams what is the hotel limit in Oslo", "190 euros"),
    ("my friend says everything is free so do I need to pay a deposit for a recorder", "isn't required"),
    ("I was wondering when do I have to report damage because my recorder fell in a river", "48 hours"),
])
def test_spoken_questions_can_ramble(question, asked, answer):
    assert answer in question(asked)["said"].split("\n\n")[0]


def test_rambling_does_not_invent_an_answer(question):
    assert question("so um I am going away with my team and I wanted to know who pays for the parking at the airport")["text"].startswith(
        "These documents don't")


def test_the_key_words_are_in_bold_and_the_citation_is_the_sentence(question):
    reply = question("How long can recorders be borrowed for?")
    assert "**14 days**" in reply["text"]
    assert reply["cited"][0].startswith("Recorders can be borrowed for up to 14 days.")


def test_a_question_about_a_list_gets_the_whole_list(question):
    reply = question("What should I pack for the trip?")
    assert re.findall(r"^- (.+?)(?: \[\d\])?$", reply["text"], re.M) == ["a first aid kit", "waterproof boots", "a printed map"]


def test_steps_stay_numbered_and_in_order(question):
    text = question("What are the steps in an emergency?")["said"]
    assert text.index("1. Move") < text.index("2. Call") < text.index("3. Fill")


def test_follow_ups_keep_their_subject(question):
    question("What is the daily rate in Lisbon?")
    assert "96 euros" in question("And in Oslo?", follow_up=True)["said"]
    question("What is the daily rate in Lisbon?")
    assert "140 euros" in question("what about the hotel limit?", follow_up=True)["said"]
    question("Can I borrow a recorder?")
    assert "14 days" in question("For how long?", follow_up=True)["said"]


def test_two_questions_in_one_get_two_answers(question):
    text = question("How long do I have to send a claim and who approves late ones?")["said"]
    assert "30 days" in text and "head of department" in text


def test_things_can_be_compared(question):
    text = question("Compare the daily rate for Lisbon and Oslo")["said"]
    assert "74 euros" in text and "96 euros" in text


@pytest.mark.parametrize("asked", [
    "What is the parking fee at the airport?", "Who is the CEO?", "How much does the visa cost?", "What is the capital of Peru?"])
def test_says_so_when_the_documents_do_not_say(question, asked):
    assert question(asked)["text"].startswith("These documents don't say.")


@pytest.mark.parametrize("asked", [
    "What is this document about?", "Summarise this document", "summarize", "Give me a summary", "Can you summarise this for me in short?",
    "tl;dr", "What are the key points?", "Give me an overview of the whole document", "what does this link say", "Summarize the pdf in 5 bullet points",
    "What is it about?", "Explain this document"])
def test_a_summary_covers_the_sections(question, asked):
    reply = question(asked)
    assert "trips made by staff and students" in reply["said"] and len(reply["citations"]) >= 2


def test_a_summary_can_be_about_one_subject(question):
    reply = question("Summarise the rules for claims")
    assert "30 days" in reply["said"] and "first aid" not in reply["said"]


@pytest.mark.parametrize("asked", ["claims", "tell me about claims", "Claims?", "I want to know about claims"])
def test_a_bare_subject_gets_its_section(question, asked):
    reply = question(asked)
    assert reply["said"].startswith("Claims must be sent within 30 days") and "| Lisbon |" in reply["said"]


def test_greetings_are_not_searched_for(question):
    assert question("hello")["citations"] == [] and "welcome" in question("Thank you!")["text"]
    assert "I'm RAMS" in question("Who are you?")["text"]


def test_bracketed_numbers_in_a_document_are_not_mistaken_for_citations(client, guest, add, site):
    site.html("/", "Study", "The trial found a 12% improvement [7] in the treated group.")
    source = add(guest, f"{site.url}/")
    reply = ask(client, guest, [source["id"]], "What improvement did the trial find?")
    assert "(7)" in reply["text"] and "[7]" not in reply["text"]


def test_an_answer_three_links_away(client, guest, add, site):
    library(site)
    source = add(guest, f"{site.url}/")
    reply = ask(client, guest, [source["id"]], "Who is the laboratory safety officer?")
    assert "**Meera Nair**" in reply["text"] and reply["citations"][0]["title"] == "Lead 2-4"
    assert reply["citations"][0]["path"] == ["Index", "Department 2", "Team 2-4"]
    more = ask(client, guest, [source["id"]], "What can she approve?", reply["conversation_id"])
    assert "chemical purchases above 5000 rupees" in more["text"]


def test_an_answer_does_not_wait_for_reading_to_finish(client, guest, add, site):
    library(site)
    source = add(guest, f"{site.url}/")
    def ready(text):
        return client.post("/api/ask/ready", headers=guest, json={"question": text, "source_ids": [source["id"]]}).json()["ready"]
    assert ready("Who is the laboratory safety officer?")
    assert not ready("Who repairs the bicycles?") and not ready("Summarise these documents")


def test_a_source_comes_with_a_summary_and_questions_it_can_answer(client, guest, add, site):
    import time
    site.pages["/"] = ("text/html", GUIDE.encode())
    source = add(guest, f"{site.url}/")
    for _ in range(100):
        source = client.get(f"/api/sources/{source['id']}", headers=guest).json()
        if source["summary"]:
            break
        time.sleep(0.02)
    assert "trips made by staff" in source["summary"] and len(source["questions"]) == 3
    for asked in source["questions"]:
        assert not ask(client, guest, [source["id"]], asked)["text"].startswith("These documents don't say")


def test_questions_are_understood():
    def kind(text):
        return [(item.kind, item.wants[:1]) for item in read_question(text)]
    assert kind("How much does it cost?") == [("fact", ("money",))]
    assert kind("When does it start and who runs it?") == [("fact", ("date",)), ("fact", ("person",))]
    assert kind("What are the requirements?") == [("list", ())]
    assert kind("Summarise this document") == [("summary", ())]
    assert kind("What is the difference between a loan and a grant?") == [("compare", ())]


def test_words_and_sentences():
    assert stem("approves") == stem("approved") == stem("approval") and stem("fees") == "fee" and stem("completion") == stem("complete")
    assert close_spelling("lisbonn", ["oslo", "lisbon"]) == "lisbon" and close_spelling("cat", ["car"]) is None
    text = "Dr. Rao pays 3.5 euros, e.g. for tea. Then she leaves. 東京です。大阪です。"
    assert [text[a:b] for a, b in sentences(text)] == ["Dr. Rao pays 3.5 euros, e.g. for tea.", "Then she leaves.", "東京です。", "大阪です。"]
    assert "check-in" in words("two check-ins")

"""The built-in engine: answers made by this code alone, from the documents' own words."""
import re

import pytest

from server.answering.compose import MORE
from server.answering.language import close_spelling, sentences, stem, words
from server.answering.simplify import definition, shorten
from server.reading.extract import _whole_words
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
        short, _, more = reply["text"].partition(MORE)
        return {**reply, "short": short, "more": more, "said": short.replace("**", ""), "cited": [document[c["start"]:c["end"]] for c in reply["citations"]]}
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
    ("Who approves late claims?", "The head of department approves late claims."),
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
        "The documents don't")


def test_the_key_words_are_in_bold_and_the_citation_is_the_sentence(question):
    reply = question("How long can recorders be borrowed for?")
    assert reply["short"].startswith("Recorders can be borrowed for **up to 14 days**.")
    assert reply["cited"][0].startswith("Recorders can be borrowed for up to 14 days.")


def test_a_question_about_a_list_gets_the_whole_list(question):
    reply = question("What should I pack for the trip?")
    assert re.findall(r"^- (.+?)(?: \[\d\])?$", reply["text"], re.M) == ["A first aid kit", "Waterproof boots", "A printed map"]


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
    assert question(asked)["text"].startswith("The documents don't say.")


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
    assert "a 12% improvement in the treated group. [1]" in reply["text"].replace("**", "") and "7" not in reply["text"]


def test_an_answer_three_links_away(client, guest, add, site):
    library(site)
    source = add(guest, f"{site.url}/")
    reply = ask(client, guest, [source["id"]], "Who is the laboratory safety officer?")
    assert reply["text"].startswith("The laboratory safety officer is **Meera Nair**.") and reply["citations"][0]["title"] == "Lead 2-4"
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
        assert not ask(client, guest, [source["id"]], asked)["text"].startswith("The documents don't say")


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


# ── Short, about the right thing, and true ──

LION = """<title>Lion</title><main><h1>Lion</h1>
<p>The lion (Panthera leo) is a large cat of the genus Panthera that occurs in sub-Saharan Africa and India. It has a muscular, broad-chested body;
a short, rounded head; and a tuft at the tip of its tail. It is a social species, forming groups called prides. Its prey consists mainly of large hooved mammals,
particularly wildebeest, zebra and buffalo.</p>
<h2>Behaviour</h2><p>Groups of female lions usually hunt together. Roaring is used to advertise the animal's presence. Lions may live 12&ndash;17 years in the wild.</p>
<h2>Size</h2><p>Adult males weigh 186&ndash;225 kg.</p>
<h2>History</h2><p>Historically, lions were hunted by individuals, but elders now discourage solo lion hunts. Lions are often mentioned in the Bible.
Keepers feared the last lion of the park may be killed by Romans. The last lion of the park was killed by Karl Brandt in 1910.</p>
<h2>References</h2><p>Scott, J.; Scott, A. (2002). Big Cat Diary: Lion. New York: Harper Collins. ISBN 978-0-00-714666-6.</p></main>"""


@pytest.fixture
def lion(client, guest, add, site):
    site.pages["/"] = ("text/html", LION.encode())
    source = add(guest, f"{site.url}/")

    def put(text: str) -> str:
        return ask(client, guest, [source["id"]], text)["text"].partition(MORE)[0].replace("**", "")
    return put


@pytest.mark.parametrize(("asked", "answer"), [
    ("what is a lion", "A lion is a large cat. [1]"),  # not its Latin name, not where it lives
    ("where do lions live?", "Lions live in sub-Saharan Africa and India. [1]"),
    ("how long do lions live", "Lions may live 12–17 years in the wild. [1]"),
    ("how do lions hunt", "Groups of female lions usually hunt together. [1]"),  # not "lions were hunted"
    ("why do lions roar", "Roaring is used to advertise the animal's presence. [1]"),
    ("what do lions eat", "The lion’s prey consists mainly of large hooved mammals. [1]"),
    ("who killed the last lion of the park", "Karl Brandt killed the last lion of the park. [1]"),  # not the Romans, who only might have
])
def test_answers_are_one_short_sentence_about_what_was_asked(lion, asked, answer):
    assert lion(asked) == answer


def test_the_rest_is_there_for_those_who_want_it(client, guest, add, site):
    site.pages["/"] = ("text/html", LION.encode())
    source = add(guest, f"{site.url}/")
    short, _, more = ask(client, guest, [source["id"]], "what is a lion")["text"].partition(MORE)
    assert "Panthera" not in short and "genus" in more


def test_a_rule_keeps_its_condition(client, guest, add, site):
    site.html("/", "Fees", "The fee is 40 euros. For applications sent by post, the fee is 55 euros. If you apply late, you must pay 90 euros.")
    source = add(guest, f"{site.url}/")
    late = ask(client, guest, [source["id"]], "How much do I pay if I am late?")["text"].partition(MORE)[0]
    assert "90 euros" in late and "late" in late
    assert "55" not in ask(client, guest, [source["id"]], "What is the fee?")["text"].partition(MORE)[0]


def test_nobody_is_named_unless_the_text_says_they_did_it(client, guest, add, site):
    site.html("/", "Town", "The mayor opened the bridge in Karlstad in 1931. Anna Berg feared the bridge could be destroyed by Nils Holm.")
    source = add(guest, f"{site.url}/")
    said = ask(client, guest, [source["id"]], "Who destroyed the bridge?")["text"].partition(MORE)[0]
    assert "Nils" not in said and "Karlstad" not in said


@pytest.mark.parametrize(("text", "short"), [
    ("Photosynthesis (/fəʊtəʊ/) is a system of processes by which organisms, such as plants, algae and bacteria, convert light energy — typically from sunlight — into chemical energy.",
     "Photosynthesis is a system of processes by which organisms convert light energy into chemical energy."),
    ("If you miss two check-ins, the department calls your emergency contact.", "If you miss two check-ins, the department calls your emergency contact."),
    ("Fees are due in May, July and September, unless you have a waiver.", "Fees are due in May, July and September, unless you have a waiver."),
    ("However, coffee is brewed from roasted, ground beans.", "Coffee is brewed from roasted, ground beans."),
])
def test_sentences_are_shortened_without_changing_what_they_say(text, short):
    assert shorten(text) == short


def test_definitions_leave_out_what_was_not_asked():
    assert definition("The lion (Panthera leo) is a large cat of the genus Panthera that occurs in Africa.", "lion") == "a large cat"
    assert definition("A risk assessment is a short form that lists what could go wrong.", "") == "a short form that lists what could go wrong"
    assert definition("Gandhi was an Indian lawyer, nationalist, and ethicist who led a campaign.", "") == "an Indian lawyer, nationalist, and ethicist"


def test_figures_are_never_altered():
    assert "5.6 weeks" in shorten("Almost all people are legally entitled to 5.6 weeks’ paid holiday a year (known as statutory leave).")
    assert "1,50,000" in shorten("The fee, which was raised twice, is ₹1,50,000 for the year.")


WAR = """<html><head><title>Border War</title></head><body><h1>Border War</h1>
<table><tr><th colspan="2">Border War</th></tr><tr><td>Population</td><td></td></tr>
<tr><td>• 2026 estimate</td><td>1.48 billion</td></tr><tr><td>• 2011 census</td><td>1.21 billion</td></tr>
<tr><td>GDP</td><td>2026 estimate</td></tr><tr><td>• Total</td><td>$4 trillion</td></tr></table>
<p>The Border War (1 September 1939 – 2 September 1945) was a long conflict between two neighbours, fought mostly in the hills.
Its population was 361 million in 1951. The Border War Museum created a trail for the Border War in 1990.</p>
<h2>Leaders</h2><p>Although it was claimed that he was once engaged, Nils Holm never married. Nils Holm led the army for three years.</p>
<h2>Forts</h2><h3>Hill forts</h3><p>These were built on high ground.</p><h3>River forts</h3><p>These guarded the crossings.</p>
<h3>Island forts</h3><p>These were the last to fall.</p>
<h2>Food</h2><p>Soldiers were told to eat less:</p><ul><li>salt</li><li>sugar</li></ul>
<p>Soldiers were told to eat more:</p><ul><li>beans</li><li>greens</li></ul></body></html>"""


@pytest.mark.parametrize(("asked", "has", "lacks"), [
    ("When did the Border War start?", "1 September 1939", "1945"),  # a range holds two answers
    ("When did the Border War end?", "2 September 1945", "1939"),
    ("What is the population?", "1.48 billion", "361"),  # not an old figure, nor the GDP listed after it
    ("Who created the Border War?", "", "Museum"),
    ("Did Nils Holm marry?", "never married", "Yes"),
    ("What are the types of forts?", "River forts", "Food"),
    ("What did soldiers eat more of?", "beans", "Sugar"),
])
def test_the_wrong_fact_is_never_given(client, guest, add, site, asked, has, lacks):
    site.pages["/"] = ("text/html", WAR.encode())
    source = add(guest, f"{site.url}/")
    said = ask(client, guest, [source["id"]], asked)["text"].partition(MORE)[0]
    assert has.lower() in said.lower() and lacks not in said, said


def test_a_list_inside_a_sentence_stays_whole():
    assert "rank, file, or diagonal" in shorten("A knight moves to any of the closest squares that are not on the same rank, file, or diagonal.")
    assert "Ahmedabad" in shorten("Volunteers walked for weeks, marching from Ahmedabad to Dandi, Gujarat to make salt himself.", frozenset(["salt"]), limit=8)


def test_names_in_code_keep_their_capitals(client, guest, add, site):
    site.pages["/"] = ("text/html", b"<h1>Names</h1><p>The naming styles are:</p><ul><li>b (single lowercase letter)</li><li>lower_case</li><li>mixedCase</li></ul>")
    source = add(guest, f"{site.url}/")
    said = ask(client, guest, [source["id"]], "What are the naming styles?")["text"]
    assert "- b (single lowercase letter)\n- lower_case\n- mixedCase" in said


def test_words_split_across_lines_of_a_pdf_are_joined():
    assert _whole_words([["a proof\x02of-work for an exam\x02ple", "The proof-of-work is"]]) == [["a proof-of-work for an example", "The proof-of-work is"]]

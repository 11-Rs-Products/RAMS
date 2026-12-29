# RAMS

Give it a link or a file. It reads the document, follows the links inside from document to document until they
lead back to something it has already read, and answers questions with the exact passage it used.

It answers by itself: no API key, no language model, no usage limit from anyone else.

This is the server. The website is in the RAMS-Frontend repository.

## Run it

Needs Python 3.12 or newer.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
cp .env.example .env
.venv/bin/uvicorn api:app --reload --port 8000
```

It works with an empty `.env`, and keeps its data in `rams.db`. `.env.example` explains every setting.

## Check it

```bash
.venv/bin/python -m pytest -n 3
.venv/bin/python -m ruff check .
```

Tests need no key and no network. To run them on Postgres, set
`TEST_DATABASE_URL=postgresql://user@host/name_{worker}` and create one database per worker (`name_gw0`, `name_gw1`…).

## How it works

| Part | What it does |
| --- | --- |
| `server/reading/urls.py` | Decides whether two links are the same document. This is what ends loops. |
| `server/reading/fetch.py` | Downloads pages. Refuses private networks; tokens never leave the site they were given for. |
| `server/reading/extract.py` | Web pages, PDF, Word, Excel, PowerPoint and CSV into text and links. |
| `server/reading/google.py` | Google Docs, Sheets, Slides and Drive folders, public or with the person's permission. |
| `server/reading/crawl.py` | Follows links, nearest and most relevant first. |
| `server/reading/chunk.py` | Splits text at headings and paragraphs, and keeps table headers with their rows. |
| `server/reading/worker.py` | Runs readings in the background and picks them up after a restart. |
| `server/answering/question.py` | Works out what is being asked, what the answer should look like, and what a follow-up carries over. |
| `server/answering/language.py` | Word forms, sentences, misspellings, and `synonyms.txt`. |
| `server/answering/index.py` | Finds the passages that cover the question's words and their synonyms. |
| `server/answering/grammar.py` | Takes a question apart (who, did, what) and turns it round into a statement. |
| `server/answering/units.py` | Splits a passage into sentences, list entries and table rows. |
| `server/answering/matching.py` | Scores each one: is it about the thing asked, and does it hold the kind of answer wanted? |
| `server/answering/simplify.py` | Shortens a sentence without changing what it says, and pulls out definitions. |
| `server/answering/compose.py` | Writes one short answer. Everything after `<!--more-->` is shown only on request. |
| `server/answering/digest.py` | Summaries, and the questions suggested for a new source. |
| `server/answering/agent.py`, `models.py` | The optional route through an outside language model. Off by default. |

### Making answers better

Most wrong answers are one of three things, and each has its place:

- A word it didn't connect ("price" and "fee"): add a line to `synonyms.txt`.
- The wrong kind of answer (a sentence where a date was wanted): `_shape` in `question.py`, `_SHAPES` in `compose.py`.
- Messy text from a page or PDF: `extract.py`. Look here first; no engine can answer from broken text.

Add the case to `tests/test_builtin_answers.py`, and prefer rules that would help on documents you haven't seen.

`legacy/` holds the previous version for reference; nothing uses it. `rams/` is the Sanity Studio project.

## Put it online

1. Create a Postgres database and set `DATABASE_URL`. Without it, data sits on the host's disk, which Render and
   similar hosts wipe on every deploy.
2. Set `ENVIRONMENT=production`, `JWT_SECRET`, `ALLOWED_ORIGINS`, `GOOGLE_CLIENT_ID` and `SUPER_ADMIN_EMAILS`.
3. Start with `uvicorn api:app --host 0.0.0.0 --port $PORT`. `/health` answers when it is ready.
4. Publish the website at the same time. Its calls match this version only.

Google asks to review an app before the public can grant it Drive access. Until then, only test users you list in
the Google Cloud console can connect Drive. Public Google files work for everyone without it.

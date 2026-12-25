# RAMS

Give it a link or a file. It reads the document, follows the links inside from document to document until they
lead back to something it has already read, and answers questions with the exact passage it used.

This is the server. The website is in the RAMS-Frontend repository.

## Run it

Needs Python 3.12 or newer.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
cp .env.example .env
.venv/bin/uvicorn api:app --reload --port 8000
```

It works with an empty `.env`: data goes into `rams.db`, and answers are quoted passages. Add `GEMINI_API_KEY`
for written answers and search by meaning. `.env.example` explains every setting.

To work on the website without a key, run the stand-in model with `.venv/bin/python -m tests.fake_model` and start
the server with `OPENAI_BASE_URL=http://127.0.0.1:8099/v1`.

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
| `server/answering/index.py` | Search by meaning and by words, combined. |
| `server/answering/agent.py` | Plans the search, writes the answer, and ties each claim to its passage. |

`legacy/` holds the previous version for reference; nothing uses it. `rams/` is the Sanity Studio project.

## Put it online

1. Create a Postgres database and set `DATABASE_URL`. Without it, data sits on the host's disk, which Render and
   similar hosts wipe on every deploy.
2. Set `ENVIRONMENT=production`, `JWT_SECRET`, `ALLOWED_ORIGINS`, `GEMINI_API_KEY`, `GOOGLE_CLIENT_ID` and
   `SUPER_ADMIN_EMAILS`.
3. Start with `uvicorn api:app --host 0.0.0.0 --port $PORT`. `/health` answers when it is ready.
4. Publish the website at the same time. Its calls match this version only.

Google asks to review an app before the public can grant it Drive access. Until then, only test users you list in
the Google Cloud console can connect Drive. Public Google files work for everyone without it.

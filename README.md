# RAG job application copilot

Finds job postings, ranks them against my real experience, picks and tailors the right CV, drafts a grounded cover letter, flags unsupported claims and **waits for human approval**. It never applies on its own.

Status: **week 1 of 4**. The experience bank and CV picker work. See `docs/` for the full plan.

## How the CV picker works

1. **Experience bank:** every fact about me lives in YAML files, written once. It covers roles, projects, education and skills. Each bullet carries skills and the CV versions it supports (`backend`, `ai`, `frontend`), in English and/or German.
2. **Chunking:** each fact becomes one chunk per language, with metadata (kind, role, project, dates, skills, tracks). Chunk ids are stable and a content hash is stored, so re-ingesting only re-embeds what changed.
3. **Embedding:** chunks are embedded with **bge-m3** (multilingual, so a German posting matches English facts) via Ollama and stored in **pgvector** (HNSW cosine index).
4. **Picking:** the job description is split into requirement-sized segments. For every CV track, each segment is matched to its closest chunk of that track. The track's score is the mean of those similarities, i.e. how well that CV's experience *covers* the posting. The best-covered track wins. A small margin is reported as a close call, and the best-matching requirement/fact pairs are shown as evidence.
5. **Language:** the CV is sent in the posting's language, detected with a stopword count. It can be overridden with `--lang`.

On the four anonymised sample postings in `data/samples/postings/`, bge-m3 picks the expected CV for all four (`backend-de`, `ai-en`, `ai-de`, `frontend-en`). This is a smoke test, not an evaluation. The labelled evaluation set comes in week 2.

## Quick start

Requirements: [uv](https://docs.astral.sh/uv/), Docker, [Ollama](https://ollama.com).

```sh
ollama pull bge-m3
docker compose up -d                 # Postgres + pgvector on localhost:5432
cp .env.example .env                 # defaults work for the local setup

cd backend
uv sync
uv run alembic upgrade head          # create the schema
uv run jobcopilot check-bank         # validate the bank and show chunk counts
uv run jobcopilot ingest             # embed it into pgvector
uv run jobcopilot pick-cv ../data/samples/postings/ai_en.txt
uv run jobcopilot pick-cv            # or paste a job description into stdin
uv run jobcopilot pick-cv posting.txt --json --lang de
```

The defaults use the anonymised sample bank in `data/samples/experience_bank/`. To use a real one, copy it to `data/experience_bank/` (gitignored), replace the facts, set `EXPERIENCE_BANK_PATH=data/experience_bank` in `.env` and run `ingest` again. Chunks that are no longer in the bank are removed.

For [Neon](https://neon.tech), set `DATABASE_URL` to its connection string (with `?sslmode=require`) and run the same migration.

## Experience bank format

```yaml
language: en            # language of plain-string text in this file
roles:
  - id: nordwind-backend
    title: {en: Backend Developer, de: Backend-Entwickler}
    organisation: Nordwind Logistik GmbH
    start: 2023-04       # YYYY or YYYY-MM
    end: present
    tracks: [backend]    # default for the bullets below
    bullets:
      - text:
          en: Built a REST API in FastAPI serving 2M requests/day
          de: REST-API mit FastAPI gebaut, 2 Mio. Anfragen pro Tag
        skills: [python, fastapi]
      - text: Built document search with embeddings and pgvector
        tracks: [backend, ai]   # overrides the role's tracks
projects:   # id, name, url, summary, skills, tracks, bullets, start, end
education:  # id, degree, institution, details (bullets), tracks, start, end
skills:     # name, level, evidence, tracks
```

Facts without tracks count for every CV. Unknown fields, bad dates, unknown tracks and duplicate ids are rejected with the file name.

## Development

```sh
cd backend
uv run ruff check . --fix && uv run ruff format .
uv run pytest -m "not db"   # fast suite: fake embedder, no Ollama/Docker needed
uv run pytest               # also runs the pgvector tests (skipped if the DB is down)
```

The database tests run in a throwaway schema, so they don't touch your ingested bank.

## Layout

```
backend/src/jobcopilot/
  bank/        YAML schema, loader, chunking
  embeddings.py  Embedder protocol + Ollama implementation
  store/       ChunkStore protocol, pgvector and in-memory stores
  picker/      JD segmentation, language detection, track scoring, CvPicker
  ingest.py    incremental embed + upsert
  cli.py       `jobcopilot` command
backend/migrations/  Alembic (plain SQL)
data/samples/        anonymised bank and postings (committed)
```

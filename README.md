# RAG job application copilot

Finds job postings, ranks them against my real experience, picks and tailors the right CV, drafts a grounded cover letter, flags unsupported claims and **waits for human approval**. It never applies on its own.

Status: **week 2 of 4**. The experience bank and CV picker work, and jobs can be fetched, filtered and de-duplicated. Fit scoring is next. See `docs/` for the full plan.

## How the CV picker works

1. **Experience bank:** every fact about me lives in YAML files, written once. It covers roles, projects, education and skills. Each bullet carries skills and the CV versions it supports (`backend`, `ai`, `frontend`), in English and/or German.
2. **Chunking:** each fact becomes one chunk per language, with metadata (kind, role, project, dates, skills, tracks). Chunk ids are stable and a content hash is stored, so re-ingesting only re-embeds what changed.
3. **Embedding:** chunks are embedded with **bge-m3** (multilingual, so a German posting matches English facts) via Ollama and stored in **pgvector** (HNSW cosine index).
4. **Picking:** the job description is split into requirement-sized segments. For every CV track, each segment is matched to its closest chunk of that track. The track's score is the mean of those similarities, i.e. how well that CV's experience *covers* the posting. The best-covered track wins. A small margin is reported as a close call, and the best-matching requirement/fact pairs are shown as evidence.
5. **Language:** the CV is sent in the posting's language, detected with a stopword count. It can be overridden with `--lang`.

On the four anonymised sample postings in `data/samples/postings/`, bge-m3 picks the expected CV for all four (`backend-de`, `ai-en`, `ai-de`, `frontend-en`). This is a smoke test, not an evaluation. The labelled evaluation set comes in week 2.

## How jobs are collected

1. **Sources:** only official APIs whose terms allow it, never scraping. [Arbeitnow](https://www.arbeitnow.com) (free public API, no key; postings are linked back to arbeitnow.com) and, optionally, [Adzuna](https://www.adzuna.de) (free key; Adzuna returns ~500-character snippets, not full postings). Anything else can be added by hand with `add-job`: the link is stored and the text is pasted, nothing is fetched.
2. **Hard filters:** plain code, configured in YAML (`data/samples/job_filters.yaml`): allowed locations (remote passes), posting language, maximum age, excluded title words, excluded employment types, and "mentions at least one of" keywords. Every failing rule is recorded as a reason, so `list-jobs --status filtered` shows why a job was dropped. The rules are meant to be loose: they only remove clear misses, and ranking does the rest.
3. **Duplicates:** postings that pass are embedded with bge-m3 (title, company, location and the first 1,500 characters) and compared with every stored posting and with the earlier ones in the same batch. At the same company, a posting is a duplicate only if the normalised title matches (`(m/w/d)` vs `(f/m/d)`, `GmbH` vs none) and the cosine similarity is ≥ 0.85, which catches reposts and the same job listed in several cities. Across companies it takes near-identical text (≥ 0.97), i.e. an agency re-posting the ad. The first posting seen is kept, and the similarity is stored for later calibration.

   Why the title check: on 300 real Arbeitnow postings (44,850 pairs), unrelated postings had a median similarity of 0.49 and a 99.9th percentile of 0.92, but two *different* roles at one company ("Operations Lead" vs "Business Operations Lead") reached 0.987 because they share the company's boilerplate. Similarity alone would merge them.

Only postings that pass the filters are embedded, which keeps a 300-posting fetch cheap. Re-fetching skips ids that are already stored.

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

uv run jobcopilot fetch-jobs         # Arbeitnow (+ Adzuna if its keys are set)
uv run jobcopilot list-jobs          # candidates, newest first
uv run jobcopilot list-jobs --status filtered   # or duplicate / all; --json for JSON lines
uv run jobcopilot add-job https://example.com/job --title "Backend Developer" --company "ACME" --file posting.txt
uv run jobcopilot refilter-jobs      # after editing the filter YAML
```

The defaults use the anonymised sample bank in `data/samples/experience_bank/`. To use a real one, copy it to `data/experience_bank/` (gitignored), replace the facts, set `EXPERIENCE_BANK_PATH=data/experience_bank` in `.env` and run `ingest` again. Chunks that are no longer in the bank are removed. Your own filter rules work the same way: copy `data/samples/job_filters.yaml` to `data/job_filters.yaml` and set `JOB_FILTERS_PATH`.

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
  jobs/        sources (Arbeitnow, Adzuna, manual), HTML to text, hard filters,
               embedding dedup, job store (pgvector / in-memory), collect pipeline
  ingest.py    incremental embed + upsert
  cli.py       `jobcopilot` command
backend/migrations/  Alembic (plain SQL)
data/samples/        anonymised bank, postings and job filter config (committed)
```

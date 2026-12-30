# RAG job application copilot

Finds job postings, ranks them against my real experience, picks and tailors the right CV, drafts a grounded cover letter, flags unsupported claims and **waits for human approval**. It never applies on its own.

Status: **week 2 of 4**. The experience bank and CV picker work, jobs can be fetched, filtered and de-duplicated, and candidates get a fit score with a short reason. Labelling the evaluation set is next. See `docs/` for the full plan.

## How the CV picker works

1. **Experience bank:** every fact about me lives in YAML files, written once. It covers roles, projects, education and skills. Each bullet carries skills and the CV versions it supports (`backend`, `ai`, `frontend`), in English and/or German.
2. **Chunking:** each fact becomes one chunk per language, with metadata (kind, role, project, dates, skills, tracks). Chunk ids are stable and a content hash is stored, so re-ingesting only re-embeds what changed.
3. **Embedding:** chunks are embedded with **bge-m3** (multilingual, so a German posting matches English facts) via Ollama and stored in **pgvector** (HNSW cosine index).
4. **Picking:** the job description is split into requirement-sized segments. For every CV track, each segment is matched to its closest chunk of that track. The track's score is the mean of those similarities, i.e. how well that CV's experience *covers* the posting. The best-covered track wins. A small margin is reported as a close call, and the best-matching requirement/fact pairs are shown as evidence.
5. **Language:** the CV is sent in the posting's language, detected with a stopword count. It can be overridden with `--lang`.

On the four anonymised sample postings in `data/samples/postings/`, bge-m3 picks the expected CV for all four (`backend-de`, `ai-en`, `ai-de`, `frontend-en`). This is a smoke test, not an evaluation. The labelled evaluation set comes in week 2.

## How jobs are collected

1. **Sources:** official APIs first: [Arbeitnow](https://www.arbeitnow.com) (free public API, no key; postings are linked back to arbeitnow.com) and, optionally, [Adzuna](https://www.adzuna.de) (free key; Adzuna returns ~500-character snippets, not full postings). For Austria, where the big boards have no public API, two **polite scrapers** read public pages of [karriere.at](https://www.karriere.at) and [devjobs.at](https://devjobs.at) (see below). Anything else can be added by hand with `add-job`: the link is stored and the text is pasted, nothing is fetched.
2. **Hard filters:** plain code, configured in YAML (`data/samples/job_filters.yaml`): allowed locations (remote passes; `source_locations` adds the country for sources that give only the town, such as karriere.at), posting language, maximum age, excluded title words, excluded employment types, and "mentions at least one of" keywords. Every failing rule is recorded as a reason, so `list-jobs --status filtered` shows why a job was dropped. The rules are meant to be loose: they only remove clear misses, and ranking does the rest.
3. **Duplicates:** postings that pass are embedded with bge-m3 (title, company, location and the first 1,500 characters) and compared with every stored posting and with the earlier ones in the same batch. At the same company, a posting is a duplicate only if the normalised title matches (`(m/w/d)` vs `(f/m/d)`, `GmbH` vs none) and the cosine similarity is ≥ 0.85, which catches reposts and the same job listed in several cities. Across companies it takes near-identical text (≥ 0.97), i.e. an agency re-posting the ad. The first posting seen is kept, and the similarity is stored for later calibration.

   Why the title check: on 300 real Arbeitnow postings (44,850 pairs), unrelated postings had a median similarity of 0.49 and a 99.9th percentile of 0.92, but two *different* roles at one company ("Operations Lead" vs "Business Operations Lead") reached 0.987 because they share the company's boilerplate. Similarity alone would merge them.

Only postings that pass the filters are embedded, which keeps a 300-posting fetch cheap. Re-fetching skips ids that are already stored.

### Scrapers (karriere.at, devjobs.at)

Both sites embed a schema.org `JobPosting` (the data Google for Jobs reads) in every job page, so the scrapers collect job links from a search or category page and read that structured data, not CSS classes, which change with every redesign. The rules are enforced in one place (`jobs/sources/polite.py`), not left to each scraper:

- **robots.txt on every request, including each redirect hop.** This matters in practice: on devjobs.at, page 2 of a category redirects to `/jobs/search?...`, which its robots.txt disallows, so only the first page (15 jobs) of each category is read. Matching follows RFC 9309 via [protego](https://github.com/scrapy/protego). Python's built-in `robotparser` applies the first matching rule, and with devjobs.at's `Allow: /` first it would have allowed the forbidden search pages.
- **Small and slow:** at least 2 seconds between requests (default 3), at most `SCRAPE_MAX_JOBS` (default 30) job pages per run, and ids already stored are skipped *before* their pages are requested, so repeat runs cost a few requests.
- **Honest User-Agent, no login, no redirects off the site.**
- **Job data only:** recruiter emails, phone numbers and contact or sign-off lines ("Ansprechpartnerin: …", "Auf deine Bewerbung freut sich: …") are replaced with `[removed]`. This is best effort, checked on real pages.
- **Fails loudly:** a list page without job links or job pages without `JobPosting` data mean the layout changed. That's reported as an error instead of storing garbage.

Configure them in `.env` with comma-separated searches (`KARRIERE_SEARCHES=python/wien,fastapi/wien`, `DEVJOBS_CATEGORIES=python-wien`). A live run read 5 + 5 Vienna jobs in about 50 seconds.

**Not supported, on purpose:** LinkedIn's robots.txt disallows everything for unlisted bots and states that automated access is "strictly prohibited". Indeed's robots.txt disallows its job pages (`/viewjob`), and its search answers plain requests with a bot challenge (HTTP 403). Getting around either would mean ignoring robots.txt or evading bot detection, so for both use `add-job`.

## How fit scoring works

Every candidate posting gets a score for how well the experience bank covers it, plus a one- or two-sentence reason (`score-jobs`, code in `jobs/fit.py`).

1. **Segments:** the posting is split into requirement-sized segments, as in the CV picker. Segments under headings like "Benefits", "Wir bieten" or "About us" are dropped: they describe the employer, not the job.
2. **Retrieval:** each segment is matched to its closest experience chunk for every CV track (pgvector, bge-m3).
3. **Score:** a track's score is the mean similarity of its **5 best-covered segments**, and the fit score is the best track's, which also gives the CV to use. The worst-covered segments are kept as gaps.
4. **Reason:** qwen3.5:9b (via Ollama, behind an `LLM` interface) writes the reason from the matches with similarity ≥ 0.6 and the gaps only, citing facts by number. The prompt is in `prompts/fit_reason.py`.

Why the top 5 and not the mean of all segments: on 73 real candidate postings scored against the sample bank, the plain mean put every posting between 0.44 and 0.53 (standard deviation 0.019), and ranked a "Full Stack Developer" near the bottom, below a marketing role. Postings average about 40 segments, so the few concrete requirements were buried. Dropping benefit sections widened the spread a little; the top-5 mean widened it 2.5× (standard deviation 0.052) and put the developer roles on top and the marketing, data-annotation and actuarial roles at the bottom. A third option, the share of segments above 0.6, was too coarse: many reasonable postings scored exactly 0. This was a judgement on titles, not a measurement: precision@10 against hand-labelled postings comes with the evaluation set.

Keeping the reason grounded took three fixes, each found by reading real output:

- **Only strong matches go to the LLM.** Given the top 5 facts every time, the model stretched weak ones into fits (CSS skills "matching" a data-annotation job). With only strong matches, it says plainly when the experience doesn't fit.
- **Facts are labelled, fact first.** With unlabelled `requirement -> fact` lines, the model cited the candidate's own design-system fact as a missing requirement. Each fact is now written as "Candidate has: …" with "Matches posting: …" below it, and gaps are listed separately.
- **Citations are checked.** Brackets that don't name a given fact ("[none]", or "[7]" when there are 5 facts) are removed from the reason.

A reason takes about 10–15 seconds on a laptop GPU, so `--no-reason` scores with embeddings only.

## Labelling postings for the evaluation

Precision@10 needs ground truth, so `label-jobs` shows candidate postings one at a time and you answer **y** (would apply), **m** (maybe) or **n** (no), optionally with a note (`n needs C#`). Labels are personal data and go to a gitignored JSON-lines file (`LABELS_PATH`, default `data/eval/labels.jsonl`).

- **Blind:** the fit score and reason are never shown while labelling, so the labels can't lean towards the ranker they will test.
- **Shuffled:** postings come in a seeded random order, so stopping after 40 doesn't leave you with only the newest jobs or one source.
- **Safe to stop:** every answer is appended to the file at once; `q` quits and the next run continues with the unlabelled ones. `--relabel` goes over labelled ones again (the last answer wins).
- **Three levels:** `maybe` lets the eval report a strict (yes only) and a lenient (yes + maybe) precision.

## Quick start

Requirements: [uv](https://docs.astral.sh/uv/), Docker, [Ollama](https://ollama.com).

```sh
ollama pull bge-m3
ollama pull qwen3.5:9b               # writes the fit reasons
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

uv run jobcopilot fetch-jobs         # Arbeitnow + every configured source (Adzuna, karriere, devjobs)
uv run jobcopilot fetch-jobs -s karriere -s devjobs   # only some sources
uv run jobcopilot list-jobs          # candidates, newest first
uv run jobcopilot list-jobs --status filtered   # or duplicate / all; --json for JSON lines
uv run jobcopilot add-job https://example.com/job --title "Backend Developer" --company "ACME" --file posting.txt
uv run jobcopilot refilter-jobs      # after editing the filter YAML
uv run jobcopilot score-jobs         # fit score + reason for unscored candidates
uv run jobcopilot score-jobs --rescore --no-reason   # all again, embeddings only
uv run jobcopilot list-jobs --sort fit               # best fit first
uv run jobcopilot label-jobs         # hand labels for the eval: y / m / n, q to stop
uv run jobcopilot label-jobs --stats # how many are labelled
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
  llm.py       LLM protocol + Ollama implementation
  prompts/     prompt templates (fit reason)
  store/       ChunkStore protocol, pgvector and in-memory stores
  picker/      JD segmentation, language detection, track scoring, CvPicker
  jobs/        sources (Arbeitnow, Adzuna, karriere.at, devjobs.at, manual), polite
               fetcher (robots.txt, delays), schema.org JobPosting parser, hard filters,
               embedding dedup, job store (pgvector / in-memory), collect pipeline,
               fit scoring
  ingest.py    incremental embed + upsert
  cli.py       `jobcopilot` command
backend/migrations/  Alembic (plain SQL)
data/samples/        anonymised bank, postings and job filter config (committed)
```

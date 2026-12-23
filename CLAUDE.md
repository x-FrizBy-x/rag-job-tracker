# CLAUDE.md

Guidance for Claude Code when working in this repository.

## Project

**RAG job application copilot**: a portfolio project. It finds job postings, ranks them against the user's real experience, picks and tailors the right CV (Backend / AI / Frontend, German or English), drafts a grounded cover letter, flags any claim it can't back up, and **waits for human approval**. It must show RAG, embeddings, LangGraph and evaluation, with measured results behind them.

Full plan: `docs/Job application copilot RAG portfolio project.docx`. Read it before you make design decisions.

### Non-negotiables
- **Never submit applications automatically.** The pipeline stops at a human approval step. Don't add auto-apply or form-filling.
- **Grounding is the core feature.** Every generated CV bullet and cover-letter sentence must trace back to experience-bank chunks, and the verifier flags anything unsupported. Never let generation invent experience.
- **Job sources:** prefer official APIs or RSS feeds (e.g. Adzuna, Arbeitnow). Scraping public job-listing pages (e.g. karriere.at) is allowed for personal use, within these limits:
  - public pages only: never log in, never scrape behind an account, and never scrape LinkedIn
  - respect `robots.txt`, keep volumes small, pause between requests (a few seconds) and send an honest User-Agent
  - keep job data only: drop recruiter names, emails and phone numbers
  - each scraper is its own `JobSource`, tested against saved HTML fixtures, and fails with a clear error when the page layout changes instead of storing garbage
  - manual link paste (`add-job`) stays as the fallback

## Stack

| Layer | Tool |
|---|---|
| Backend / API | Python + FastAPI |
| Pipeline | LangGraph (10 steps, 2 loops: verifier → rewrite, human → re-tailor; approval pause via interrupt) |
| Vector store | PostgreSQL + pgvector: Docker locally, Neon for deploy |
| Embeddings | bge-m3 via Ollama (multilingual DE/EN) |
| Generation | Qwen3.5 (`qwen3.5:9b`) via Ollama by default, with optional API models behind a provider interface |
| Dashboard | Next.js (week 4) |
| CV output | LaTeX → PDF |

## Repo layout (monorepo)

```
backend/   Python package (FastAPI app, LangGraph pipeline, CLI, ingestion, eval)
web/       Next.js dashboard (added in week 4)
data/      Local data. Real personal data here is gitignored (see below)
  samples/ Anonymised sample experience bank, CVs and postings, committed
docs/      Plan and design notes
```

Create things in these locations. Don't add new top-level folders without a reason.

## Python workflow (backend/)

- **uv** manages the environment and dependencies (`pyproject.toml` + `uv.lock`). Use `uv add <pkg>` / `uv add --dev <pkg>`. Never use pip directly.
- Run things with `uv run ...`:
  - `uv run ruff check . --fix` and `uv run ruff format .` for linting and formatting
  - `uv run pytest` for tests
- Before calling a task done, run **ruff check, ruff format and pytest**, and they must pass.
- Type hints everywhere. Pydantic models for structured data (postings, chunks, scores, drafts).
- Config comes from environment variables / `.env` (gitignored), loaded through a settings module. Commit a `.env.example`. Never hardcode secrets or connection strings.

## LLMs and embeddings

- Default to local Ollama models (qwen3.5:9b for generation, bge-m3 for embeddings) so everything runs offline at no cost.
- Access models only through small provider interfaces (e.g. `Embedder`, `LLM`), so an API model can be swapped in through config and tests can use fakes.
- Keep prompts in their own files or modules, not inline in graph nodes.

## Testing

- pytest for deterministic logic: hard-rule filters, dedup, chunking/metadata, fit-score aggregation, CV choice rules, LaTeX rendering and LangGraph wiring/routing.
- **Unit tests use fake or mocked LLMs and embedders.** They must not need Ollama, network or API keys.
- Tests that need Postgres/pgvector use the Docker database and are marked (e.g. `@pytest.mark.db`) so the fast suite can run without it.
- The **evaluation harness** (precision@10 for keyword vs. embeddings vs. embeddings + LLM re-rank, verifier catch rate, time saved) is a separate script/CLI that runs against real models. It is not part of `pytest`. Record results and how they were measured in the README.

## Database

- Local: `docker compose up -d` runs Postgres with the pgvector extension.
- Deploy: Neon. Code must work against both and differ only through the connection URL.
- Use migrations for schema changes (no ad-hoc DDL in app code).

## Personal data and privacy

- The real experience bank, CVs, cover letters, generated PDFs and labelled evaluation postings are **personal data and gitignored**. Never commit them, and never paste their content into issues, PRs or commit messages.
- Keep `data/samples/` working with anonymised fixtures, so the repo runs end-to-end for a reviewer.
- Don't send personal data to external APIs unless an API model is explicitly configured.

## Git workflow

- One feature branch per task, named `feat/...`, `fix/...`, `chore/...`, `docs/...` (e.g. `feat/experience-bank`). PR into `main`.
- Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `refactor:`, `chore:`).
- **Commit, push or open PRs only when asked.** Never commit to `main` directly.

## Build plan (about 10 h/week, each week ends with something that works on its own)

1. **Experience bank + CV picker:** write the bank, embed it with bge-m3 into pgvector, CLI: paste a JD → CV version + language.
2. **Jobs + ranking:** fetch from 1–2 API/RSS sources, hard filters, embedding dedup, fit score + reason, label 80–100 postings.
3. **LangGraph pipeline:** RAG tailoring + LaTeX PDF, grounded cover letter with a source per sentence, verifier loop, approval pause.
4. **Dashboard + proof:** Next.js approve/edit/track, run the eval, README with architecture diagram, metrics and demo video.

Keep work scoped to the current milestone. Don't build ahead (e.g. dashboard features in week 1).

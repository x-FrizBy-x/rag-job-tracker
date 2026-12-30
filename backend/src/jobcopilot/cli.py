"""Command-line interface: `uv run jobcopilot --help`."""

import json
import random
import sys
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from jobcopilot.bank import BankError, chunk_bank, load_bank
from jobcopilot.config import Settings, get_settings
from jobcopilot.embeddings import Embedder, EmbeddingError, OllamaEmbedder
from jobcopilot.eval import JobLabel, LabelFileError, LabelStore, Relevance
from jobcopilot.ingest import ingest_bank
from jobcopilot.jobs import (
    CollectReport,
    DedupConfig,
    FilterConfig,
    FilterConfigError,
    JobPosting,
    JobRecord,
    JobStatus,
    JobStore,
    collect_postings,
    load_filter_config,
    refilter,
)
from jobcopilot.jobs.fit import FitScorer
from jobcopilot.jobs.sources import (
    AdzunaSource,
    ArbeitnowSource,
    DevjobsSource,
    JobSource,
    JobSourceError,
    KarriereSource,
    manual_posting,
)
from jobcopilot.llm import LLM, LLMError, OllamaLLM
from jobcopilot.models import Language
from jobcopilot.picker import CvChoice, CvPicker, EmptyJobDescriptionError
from jobcopilot.store.base import ChunkStore

app = typer.Typer(help="RAG job application copilot.", no_args_is_help=True)

BankOption = Annotated[
    Path | None,
    typer.Option(
        "--bank", help="Experience bank file or directory (default: EXPERIENCE_BANK_PATH)."
    ),
]


# --- Provider factories. Tests replace these with fakes. ---------------------------


def build_embedder(settings: Settings) -> Embedder:
    return OllamaEmbedder(
        model=settings.embedding_model,
        dim=settings.embedding_dim,
        base_url=settings.ollama_base_url,
        timeout_s=settings.embedding_timeout_s,
    )


def build_llm(settings: Settings) -> LLM:
    return OllamaLLM(
        model=settings.llm_model,
        base_url=settings.ollama_base_url,
        timeout_s=settings.llm_timeout_s,
        num_ctx=settings.llm_num_ctx,
    )


@contextmanager
def _pg_store(settings: Settings) -> Iterator[ChunkStore]:
    import psycopg

    from jobcopilot.store.pgvector import PgVectorChunkStore

    try:
        store = PgVectorChunkStore(settings.database_url)
    except psycopg.OperationalError as exc:
        _fail(
            f"cannot connect to the database ({exc}).\n"
            "Start it with `docker compose up -d` and run `uv run alembic upgrade head`."
        )
    with store:
        yield store


def open_store(settings: Settings) -> AbstractContextManager[ChunkStore]:
    return _pg_store(settings)


@contextmanager
def _pg_job_store(settings: Settings) -> Iterator[JobStore]:
    import psycopg

    from jobcopilot.jobs.pgstore import PgJobStore

    try:
        store = PgJobStore(settings.database_url)
    except psycopg.OperationalError as exc:
        _fail(
            f"cannot connect to the database ({exc}).\n"
            "Start it with `docker compose up -d` and run `uv run alembic upgrade head`."
        )
    with store:
        yield store


def open_job_store(settings: Settings) -> AbstractContextManager[JobStore]:
    return _pg_job_store(settings)


SOURCE_NAMES = ("arbeitnow", "adzuna", "karriere", "devjobs")


def build_sources(settings: Settings, names: list[str]) -> list[JobSource]:
    sources: list[JobSource] = []
    for name in names:
        if name == "arbeitnow":
            sources.append(
                ArbeitnowSource(pages=settings.arbeitnow_pages, timeout_s=settings.http_timeout_s)
            )
        elif name == "adzuna":
            if not (settings.adzuna_app_id and settings.adzuna_app_key):
                _fail("Adzuna needs ADZUNA_APP_ID and ADZUNA_APP_KEY in .env")
            sources.append(
                AdzunaSource(
                    app_id=settings.adzuna_app_id,
                    app_key=settings.adzuna_app_key.get_secret_value(),
                    country=settings.adzuna_country,
                    what=settings.adzuna_what,
                    where=settings.adzuna_where,
                    pages=settings.adzuna_pages,
                    timeout_s=settings.http_timeout_s,
                )
            )
        elif name == "karriere":
            if not settings.karriere_search_list:
                _fail('karriere needs KARRIERE_SEARCHES in .env, e.g. "python/wien"')
            sources.append(
                KarriereSource(
                    settings.karriere_search_list,
                    pages=settings.karriere_pages,
                    max_jobs=settings.scrape_max_jobs,
                    delay_s=settings.scrape_delay_s,
                    timeout_s=settings.http_timeout_s,
                )
            )
        elif name == "devjobs":
            if not settings.devjobs_category_list:
                _fail('devjobs needs DEVJOBS_CATEGORIES in .env, e.g. "python-wien"')
            sources.append(
                DevjobsSource(
                    settings.devjobs_category_list,
                    max_jobs=settings.scrape_max_jobs,
                    delay_s=settings.scrape_delay_s,
                    timeout_s=settings.http_timeout_s,
                )
            )
        else:
            _fail(f"unknown source '{name}' (choose from {', '.join(SOURCE_NAMES)})")
    return sources


def now() -> datetime:
    return datetime.now(UTC)


# --- Commands ------------------------------------------------------------------------


def _fail(message: str) -> NoReturn:
    typer.secho(f"Error: {message}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code=1)


def _load(settings: Settings, bank: Path | None):
    path = bank or settings.resolved_bank_path()
    try:
        return path, load_bank(path)
    except BankError as exc:
        _fail(str(exc))


@app.command("check-bank")
def check_bank(bank: BankOption = None) -> None:
    """Validate the experience bank and show how it splits into chunks."""
    settings = get_settings()
    path, experience_bank = _load(settings, bank)
    chunks = chunk_bank(experience_bank)
    typer.echo(f"Experience bank: {path}")
    typer.echo(
        f"  {len(experience_bank.roles)} roles, {len(experience_bank.projects)} projects, "
        f"{len(experience_bank.education)} education entries, "
        f"{len(experience_bank.skills)} skills"
    )
    typer.echo(f"  {len(chunks)} chunks")
    for label, key in (("kind", "kind"), ("language", "language")):
        counts: dict[str, int] = {}
        for chunk in chunks:
            value = getattr(chunk, key).value
            counts[value] = counts.get(value, 0) + 1
        typer.echo(f"  by {label}: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    track_counts: dict[str, int] = {}
    for chunk in chunks:
        for track in chunk.tracks:
            track_counts[track.value] = track_counts.get(track.value, 0) + 1
    typer.echo("  by track: " + ", ".join(f"{k}={v}" for k, v in sorted(track_counts.items())))


@app.command()
def ingest(bank: BankOption = None) -> None:
    """Embed the experience bank and store it in pgvector (only changed chunks)."""
    settings = get_settings()
    path, experience_bank = _load(settings, bank)
    embedder = build_embedder(settings)
    with open_store(settings) as store:
        try:
            report = ingest_bank(experience_bank, embedder, store)
        except EmbeddingError as exc:
            _fail(str(exc))
            return
    typer.echo(
        f"Ingested {path.name}: {report.total} chunks "
        f"({report.embedded} embedded, {report.unchanged} unchanged, "
        f"{report.deleted} removed) with {embedder.model}"
    )


def _read_job_description(source: Path | None) -> str:
    if source is not None and str(source) != "-":
        if not source.is_file():
            _fail(f"file not found: {source}")
        return source.read_text(encoding="utf-8")
    if sys.stdin.isatty():
        eof = "Ctrl+Z then Enter" if sys.platform == "win32" else "Ctrl+D"
        typer.echo(f"Paste the job description, then press {eof}:", err=True)
    return sys.stdin.read()


def _print_choice(choice: CvChoice) -> None:
    confidence = "" if choice.confident else "  (low confidence: close call)"
    typer.secho(f"CV: {choice.cv_label}{confidence}", bold=True)
    typer.echo(
        f"  track:    {choice.track.value} (runner-up {choice.runner_up.value}, "
        f"margin {choice.margin:.3f})"
    )
    typer.echo(f"  language: {choice.language.value} - {choice.language_reason}")
    typer.echo(
        "  coverage: "
        + ", ".join(
            f"{track.value}={score:.3f}"
            for track, score in sorted(choice.scores.items(), key=lambda item: -item[1])
        )
    )
    typer.echo(f"\nBest-covered requirements ({choice.segments} segments in posting):")
    for item in choice.evidence:
        chunk = item.hit.chunk
        typer.echo(f"  [{item.hit.similarity:.3f}] {_clip(item.segment, 70)}")
        typer.echo(f"          <- {chunk.context}: {_clip(chunk.text, 80)}")


def _clip(text: str, width: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 3] + "..."


@app.command("pick-cv")
def pick_cv(
    source: Annotated[
        Path | None,
        typer.Argument(help="File with the job description. Omit or '-' to read stdin."),
    ] = None,
    language: Annotated[
        Language | None, typer.Option("--lang", help="Override the detected CV language.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the result as JSON.")] = False,
) -> None:
    """Choose the CV version (backend / ai / frontend) and language for a job posting."""
    settings = get_settings()
    text = _read_job_description(source)
    embedder = build_embedder(settings)
    with open_store(settings) as store:
        if store.count() == 0:
            _fail("the experience bank is not ingested yet. Run `jobcopilot ingest` first.")
        picker = CvPicker(embedder, store, min_margin=settings.picker_min_margin)
        try:
            choice = picker.pick(text, language=language)
        except (EmptyJobDescriptionError, EmbeddingError) as exc:
            _fail(str(exc))
            return
    if as_json:
        typer.echo(json.dumps(choice.model_dump(mode="json"), indent=2, ensure_ascii=False))
    else:
        _print_choice(choice)


# --- Jobs ------------------------------------------------------------------------------


def _filters(settings: Settings) -> FilterConfig:
    try:
        return load_filter_config(settings.resolved_filters_path())
    except FilterConfigError as exc:
        _fail(str(exc))


def _dedup(settings: Settings) -> DedupConfig:
    return DedupConfig(
        near_identical=settings.dedup_near_identical, same_role=settings.dedup_same_role
    )


def _print_report(report: CollectReport) -> None:
    if report.fetched:
        typer.echo(f"  fetched {report.fetched}: {report.new} new, {report.known} already stored")
    rules = ", ".join(f"{rule}={n}" for rule, n in report.filter_rules.items())
    typer.echo(f"  filtered out {report.filtered}" + (f" ({rules})" if rules else ""))
    typer.echo(f"  duplicates {report.duplicates}")
    typer.secho(f"  new candidates {report.candidates}", bold=True)


def _store_postings(
    postings: list[JobPosting],
    settings: Settings,
    filters: FilterConfig,
    store: JobStore | None = None,
) -> CollectReport:
    embedder = build_embedder(settings)
    with nullcontext(store) if store is not None else open_job_store(settings) as job_store:
        try:
            return collect_postings(postings, job_store, embedder, filters, _dedup(settings), now())
        except EmbeddingError as exc:
            _fail(str(exc))


@app.command("fetch-jobs")
def fetch_jobs(
    sources: Annotated[
        list[str] | None,
        typer.Option(
            "--source",
            "-s",
            help="arbeitnow, adzuna, karriere or devjobs; repeat for several. Default: "
            "arbeitnow, plus every other source that is configured in .env.",
        ),
    ] = None,
) -> None:
    """Fetch postings from job APIs and scrapers, apply the hard filters, drop duplicates."""
    settings = get_settings()
    names = sources or settings.default_sources()
    filters = _filters(settings)  # a broken config should fail before any request
    job_sources = build_sources(settings, names)
    with open_job_store(settings) as store:

        def is_known(job_id: str) -> bool:
            return bool(store.known_ids([job_id]))

        postings: list[JobPosting] = []
        failed = 0
        for source in job_sources:
            try:
                fetched = source.fetch(is_known)
            except JobSourceError as exc:
                typer.secho(f"Warning: {exc}", fg=typer.colors.YELLOW, err=True)
                failed += 1
                continue
            typer.echo(f"{source.name}: {len(fetched)} postings")
            for problem in getattr(source, "skipped", []):
                typer.secho(f"  skipped {problem}", fg=typer.colors.YELLOW, err=True)
            postings += fetched
        if failed == len(job_sources):
            _fail("no source could be fetched")
        report = _store_postings(postings, settings, filters, store)
    _print_report(report)


@app.command("add-job")
def add_job(
    url: Annotated[str, typer.Argument(help="Link to the posting (stored, not fetched).")],
    title: Annotated[str, typer.Option(help="Job title.")],
    company: Annotated[str, typer.Option(help="Company name.")],
    source: Annotated[
        Path | None,
        typer.Option("--file", help="File with the posting text. Omit or '-' to read stdin."),
    ] = None,
    location: Annotated[str, typer.Option(help="Job location.")] = "",
    remote: Annotated[bool, typer.Option(help="The job is remote.")] = False,
) -> None:
    """Add a posting by hand: paste its text, keep the link. Nothing is scraped."""
    settings = get_settings()
    text = _read_job_description(source)
    if not text.strip():
        _fail("the posting text is empty")
    posting = manual_posting(
        url=url,
        title=title,
        company=company,
        description=text,
        location=location,
        remote=remote or None,
    )
    report = _store_postings([posting], settings, _filters(settings))
    if report.known:
        typer.echo(f"Already stored: {posting.id}")
        return
    with open_job_store(settings) as store:
        record = store.records([posting.id])[0]
    typer.echo(f"Added {posting.id} as {record.status.value}")
    if record.filter_reasons:
        typer.echo("  " + "; ".join(record.filter_reasons))
    if record.duplicate_of:
        typer.echo(f"  duplicate of {record.duplicate_of} ({record.duplicate_similarity:.3f})")


@app.command("refilter-jobs")
def refilter_jobs() -> None:
    """Re-apply the hard filters to every stored posting (after editing the config)."""
    settings = get_settings()
    embedder = build_embedder(settings)
    with open_job_store(settings) as store:
        try:
            report = refilter(store, embedder, _filters(settings), _dedup(settings), now())
        except EmbeddingError as exc:
            _fail(str(exc))
            return
    typer.echo(f"Re-checked {report.known} postings")
    _print_report(report)


def _print_record(record: JobRecord) -> None:
    posting = record.posting
    posted = posting.posted_at.date().isoformat() if posting.posted_at else "no date"
    where = posting.location or "?"
    if posting.remote:
        where += ", remote"
    typer.secho(f"{posting.title} - {posting.company}", bold=True)
    typer.echo(f"  {where} | {posted} | {posting.language} | {record.id}")
    typer.echo(f"  {posting.url}")
    if record.filter_reasons:
        typer.echo("  dropped: " + "; ".join(record.filter_reasons))
    if record.duplicate_of:
        typer.echo(f"  duplicate of {record.duplicate_of} ({record.duplicate_similarity:.3f})")
    if record.fit:
        typer.echo(f"  fit {record.fit.score:.3f} ({record.fit.cv_label})")
        if record.fit.reason:
            typer.echo(f"  {record.fit.reason}")


@app.command("list-jobs")
def list_jobs(
    status: Annotated[
        str, typer.Option(help="candidate, filtered, duplicate or all.")
    ] = JobStatus.CANDIDATE.value,
    limit: Annotated[int, typer.Option(help="Show at most this many (0 = all).")] = 30,
    as_json: Annotated[bool, typer.Option("--json", help="Print as JSON lines.")] = False,
    sort: Annotated[
        str, typer.Option(help="date (newest first) or fit (best first, unscored last).")
    ] = "date",
) -> None:
    """List stored postings, newest first (or best fit first with --sort fit)."""
    choices = [s.value for s in JobStatus] + ["all"]
    if status not in choices:
        _fail(f"unknown status '{status}' (choose from {', '.join(choices)})")
    if sort not in ("date", "fit"):
        _fail(f"unknown sort '{sort}' (choose from date, fit)")
    settings = get_settings()
    with open_job_store(settings) as store:
        records = store.records()
    selected = [r for r in records if status == "all" or r.status.value == status]
    if sort == "fit":
        # Stable sort: unscored postings keep their date order at the end.
        selected.sort(key=lambda r: -r.fit.score if r.fit else float("inf"))
    shown = selected[:limit] if limit else selected
    for record in shown:
        if as_json:
            data = record.model_dump(mode="json") | {"status": record.status.value}
            typer.echo(json.dumps(data, ensure_ascii=False))
        else:
            _print_record(record)
    if not as_json:
        counts = {s.value: sum(r.status == s for r in records) for s in JobStatus}
        summary = ", ".join(f"{k}={v}" for k, v in counts.items())
        typer.echo(f"\nShowing {len(shown)} of {len(selected)} ({summary})", err=True)


@app.command("score-jobs")
def score_jobs(
    rescore: Annotated[
        bool, typer.Option(help="Score every candidate again (e.g. after editing the bank).")
    ] = False,
    reason: Annotated[
        bool, typer.Option(help="Ask the LLM for a short reason per job (slower).")
    ] = True,
    limit: Annotated[int, typer.Option(help="Score at most this many (0 = all).")] = 0,
) -> None:
    """Score candidate postings against the experience bank, with a short reason each."""
    settings = get_settings()
    embedder = build_embedder(settings)
    llm = build_llm(settings) if reason else None
    with open_store(settings) as chunks, open_job_store(settings) as jobs:
        if chunks.count() == 0:
            _fail("the experience bank is not ingested yet. Run `jobcopilot ingest` first.")
        picker = CvPicker(embedder, chunks, min_margin=settings.picker_min_margin)
        scorer = FitScorer(picker, embedder.model, llm, now=now)
        todo = [
            r
            for r in jobs.records()
            if r.status == JobStatus.CANDIDATE and (rescore or r.fit is None)
        ]
        if limit:
            todo = todo[:limit]
        if not todo:
            typer.echo("Nothing to score: every candidate has a fit score (use --rescore).")
            return
        typer.echo(f"Scoring {len(todo)} postings" + (f" with {llm.model}" if llm else ""))
        scored = skipped = 0
        for number, record in enumerate(todo, start=1):
            try:
                fit = scorer.score(record.posting)
            except EmptyJobDescriptionError:
                skipped += 1
                typer.secho(f"  skipped {record.id}: no usable text", fg=typer.colors.YELLOW)
                continue
            except (EmbeddingError, LLMError) as exc:
                _fail(f"{exc}\n{scored} postings were scored and saved before this one.")
            jobs.set_fit({record.id: fit})  # saved one by one, so an abort keeps progress
            scored += 1
            title = _clip(f"{record.posting.title} - {record.posting.company}", 60)
            typer.echo(f"  [{number}/{len(todo)}] {fit.score:.3f} {fit.cv_label:12} {title}")
    typer.secho(
        f"Scored {scored}"
        + (f", skipped {skipped}" if skipped else "")
        + ". See them with `jobcopilot list-jobs --sort fit`.",
        bold=True,
    )


# --- Eval labels -------------------------------------------------------------------------

LABEL_PREVIEW_CHARS = 1500
_LABEL_KEYS = {"y": Relevance.YES, "m": Relevance.MAYBE, "n": Relevance.NO}
_LABEL_HELP = (
    "y = would apply, m = maybe, n = no (add a note after the key: 'n needs C#'), "
    "f = full text, s = skip, q = quit"
)


def _open_labels(settings: Settings) -> LabelStore:
    try:
        return LabelStore(settings.resolved_labels_path())
    except LabelFileError as exc:
        _fail(str(exc))


def _print_label_counts(labels: LabelStore) -> None:
    counts = labels.counts()
    summary = ", ".join(f"{relevance.value}={n}" for relevance, n in counts.items())
    typer.echo(f"{len(labels)} labelled ({summary}) in {labels.path}")


def _show_for_labelling(record: JobRecord, full: bool) -> None:
    # The fit score is never shown: labels must not be biased by the ranker they test.
    posting = record.posting
    where = posting.location or "?"
    if posting.remote:
        where += ", remote"
    typer.secho(f"\n{posting.title} - {posting.company}", bold=True)
    typer.echo(f"  {where} | {posting.language} | {record.id}")
    typer.echo(f"  {posting.url}\n")
    text = posting.description.strip()
    if not full and len(text) > LABEL_PREVIEW_CHARS:
        text = text[:LABEL_PREVIEW_CHARS] + " [...] (f = full text)"
    typer.echo(text)


@app.command("label-jobs")
def label_jobs(
    limit: Annotated[int, typer.Option(help="Label at most this many now (0 = all).")] = 0,
    relabel: Annotated[
        bool, typer.Option(help="Also show postings that already have a label.")
    ] = False,
    seed: Annotated[
        int, typer.Option(help="Shuffle seed. Random order avoids labelling one source only.")
    ] = 0,
    stats: Annotated[bool, typer.Option("--stats", help="Only show label counts.")] = False,
) -> None:
    """Label candidate postings yes / maybe / no for the ranking eval. Fit scores stay hidden."""
    settings = get_settings()
    labels = _open_labels(settings)
    if stats:
        _print_label_counts(labels)
        return
    with open_job_store(settings) as store:
        records = [r for r in store.records() if r.status == JobStatus.CANDIDATE]
    todo = [r for r in records if relabel or r.id not in labels]
    random.Random(seed).shuffle(todo)
    if limit:
        todo = todo[:limit]
    if not todo:
        typer.echo("Nothing to label: every candidate has a label (use --relabel).")
        _print_label_counts(labels)
        return
    typer.echo(f"{len(todo)} postings to label. {_LABEL_HELP}")
    done = 0
    for number, record in enumerate(todo, start=1):
        _show_for_labelling(record, full=False)
        previous = labels.get(record.id)
        hint = f" (was {previous.relevance.value})" if previous else ""
        while True:
            answer = typer.prompt(
                f"[{number}/{len(todo)}]{hint} y/m/n/f/s/q", default="", show_default=False
            ).strip()
            key, _, note = answer.partition(" ")
            key = key.lower()
            if key == "f":
                _show_for_labelling(record, full=True)
                continue
            if key in ("s", "q") or key in _LABEL_KEYS:
                break
            typer.secho(_LABEL_HELP, fg=typer.colors.YELLOW)
        if key == "q":
            break
        if key == "s":
            continue
        labels.save(
            JobLabel(
                job_id=record.id,
                relevance=_LABEL_KEYS[key],
                labelled_at=now(),
                title=record.posting.title,
                company=record.posting.company,
                note=note.strip() or None,
            )
        )
        done += 1
    typer.secho(f"\nSaved {done} labels.", bold=True)
    _print_label_counts(labels)

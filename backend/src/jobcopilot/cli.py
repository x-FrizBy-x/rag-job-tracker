"""Command-line interface: `uv run jobcopilot --help`."""

import json
import sys
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Annotated

import typer

from jobcopilot.bank import BankError, chunk_bank, load_bank
from jobcopilot.config import Settings, get_settings
from jobcopilot.embeddings import Embedder, EmbeddingError, OllamaEmbedder
from jobcopilot.ingest import ingest_bank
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


# --- Commands ------------------------------------------------------------------------


def _fail(message: str) -> None:
    typer.secho(f"Error: {message}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code=1)


def _load(settings: Settings, bank: Path | None):
    path = bank or settings.resolved_bank_path()
    try:
        return path, load_bank(path)
    except BankError as exc:
        _fail(str(exc))
        raise  # unreachable, keeps type checkers happy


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

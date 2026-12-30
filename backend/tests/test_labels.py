from contextlib import nullcontext
from datetime import UTC, datetime

import pytest
from typer.testing import CliRunner

from jobcopilot import cli
from jobcopilot.eval import JobLabel, LabelFileError, LabelStore, Relevance
from jobcopilot.jobs import InMemoryJobStore
from jobcopilot.jobs.models import FitResult
from jobcopilot.models import Language, Track
from tests.fakes import make_posting

runner = CliRunner()
NOW = datetime(2026, 12, 30, tzinfo=UTC)


def _label(job_id: str, relevance: Relevance = Relevance.YES, **extra) -> JobLabel:
    return JobLabel(job_id=job_id, relevance=relevance, labelled_at=NOW, **extra)


# --- LabelStore ------------------------------------------------------------------------


def test_store_round_trips_and_last_label_wins(tmp_path):
    path = tmp_path / "eval" / "labels.jsonl"
    store = LabelStore(path)
    store.save(_label("a:1", Relevance.YES, title="Backend Dev", note="nice stack"))
    store.save(_label("a:2", Relevance.NO))
    store.save(_label("a:1", Relevance.MAYBE))

    reloaded = LabelStore(path)
    assert len(reloaded) == 2
    assert "a:1" in reloaded and "a:3" not in reloaded
    assert reloaded.get("a:1").relevance == Relevance.MAYBE
    assert reloaded.counts() == {Relevance.YES: 0, Relevance.MAYBE: 1, Relevance.NO: 1}
    assert len(path.read_text(encoding="utf-8").splitlines()) == 3  # append-only


def test_missing_file_is_empty_store(tmp_path):
    store = LabelStore(tmp_path / "nope.jsonl")
    assert len(store) == 0
    assert not (tmp_path / "nope.jsonl").exists()


def test_broken_line_names_the_line(tmp_path):
    path = tmp_path / "labels.jsonl"
    store = LabelStore(path)
    store.save(_label("a:1"))
    with path.open("a", encoding="utf-8") as file:
        file.write('{"job_id": "a:2", "relevance": "definitely"}\n')
    with pytest.raises(LabelFileError, match="line 2"):
        LabelStore(path)


# --- label-jobs CLI ------------------------------------------------------------------


def _fit(score: float) -> FitResult:
    return FitResult(
        score=score,
        track=Track.BACKEND,
        language=Language.EN,
        track_scores={Track.BACKEND: score},
        evidence=[],
        gaps=[],
        embedding_model="fake",
        scored_at=NOW,
    )


@pytest.fixture
def labelling(monkeypatch, tmp_path):
    jobs = InMemoryJobStore()
    jobs.add(
        [
            make_posting(source_id=str(i), title=f"Job {i}", url=f"https://example.com/{i}")
            for i in range(1, 4)
        ]
        + [make_posting(source_id="filtered", title="Filtered job")],
        NOW,
    )
    jobs.set_filter_reasons({"test:filtered": ["location not allowed"]})
    jobs.set_fit({"test:1": _fit(0.734)})
    path = tmp_path / "labels.jsonl"
    monkeypatch.setenv("LABELS_PATH", str(path))
    monkeypatch.setattr(cli, "open_job_store", lambda settings: nullcontext(jobs))
    monkeypatch.setattr(cli, "now", lambda: NOW)
    cli.get_settings.cache_clear()
    yield path
    cli.get_settings.cache_clear()


def test_labels_candidates_only_and_hides_fit_score(labelling):
    result = runner.invoke(cli.app, ["label-jobs"], input="y\nn needs C#\nm\n")
    assert result.exit_code == 0, result.output
    assert "3 postings to label" in result.output
    assert "Filtered job" not in result.output
    assert "0.734" not in result.output  # labelling is blind to the ranker
    assert "Saved 3 labels" in result.output

    labels = LabelStore(labelling)
    assert labels.counts() == {Relevance.YES: 1, Relevance.MAYBE: 1, Relevance.NO: 1}
    noted = next(label for label in labels.all() if label.relevance == Relevance.NO)
    assert noted.note == "needs C#"
    assert noted.title.startswith("Job ")
    assert noted.labelled_at == NOW


def test_skip_quit_and_resume(labelling):
    first = runner.invoke(cli.app, ["label-jobs"], input="s\ny\nq\n")
    assert first.exit_code == 0, first.output
    assert "Saved 1 labels" in first.output

    second = runner.invoke(cli.app, ["label-jobs"], input="n\nn\n")
    assert "2 postings to label" in second.output  # labelled one is not shown again
    assert len(LabelStore(labelling)) == 3

    done = runner.invoke(cli.app, ["label-jobs"])
    assert "Nothing to label" in done.output

    again = runner.invoke(cli.app, ["label-jobs", "--relabel", "--limit", "1"], input="y\n")
    assert "1 postings to label" in again.output
    assert "(was n" in again.output or "(was y" in again.output


def test_bad_key_reprompts_and_full_text(labelling):
    result = runner.invoke(cli.app, ["label-jobs", "--limit", "1"], input="x\nf\ny\n")
    assert result.exit_code == 0, result.output
    assert "y = would apply" in result.output.split("postings to label")[1]
    assert result.output.count("We build logistics software") == 2  # preview + full
    assert len(LabelStore(labelling)) == 1


def test_order_is_shuffled_but_reproducible(labelling):
    def first_title(seed: int) -> str:
        output = runner.invoke(
            cli.app, ["label-jobs", "--seed", str(seed), "--limit", "1"], input="s\n"
        ).output
        return output.split("\n\n")[1].splitlines()[0]

    assert first_title(7) == first_title(7)
    assert len({first_title(seed) for seed in range(10)}) > 1


def test_stats_and_broken_file(labelling):
    runner.invoke(cli.app, ["label-jobs", "--limit", "1"], input="y\n")
    stats = runner.invoke(cli.app, ["label-jobs", "--stats"])
    assert "1 labelled (yes=1, maybe=0, no=0)" in stats.output

    labelling.write_text("not json\n", encoding="utf-8")
    broken = runner.invoke(cli.app, ["label-jobs", "--stats"])
    assert broken.exit_code == 1
    assert "line 1" in broken.output

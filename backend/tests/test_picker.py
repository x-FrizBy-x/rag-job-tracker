import pytest

from jobcopilot.ingest import ingest_bank
from jobcopilot.models import Language, Track
from jobcopilot.picker import CvPicker, EmptyJobDescriptionError
from jobcopilot.store import InMemoryChunkStore


@pytest.fixture
def picker(sample_bank, embedder) -> CvPicker:
    store = InMemoryChunkStore()
    ingest_bank(sample_bank, embedder, store)
    return CvPicker(embedder, store)


@pytest.mark.parametrize(
    ("posting", "track", "language"),
    [
        ("backend_de.txt", Track.BACKEND, Language.DE),
        ("ai_en.txt", Track.AI, Language.EN),
        ("frontend_en.txt", Track.FRONTEND, Language.EN),
    ],
)
def test_sample_postings_pick_expected_cv(picker, postings_dir, posting, track, language):
    choice = picker.pick((postings_dir / posting).read_text(encoding="utf-8"))
    assert choice.track == track
    assert choice.language == language
    assert choice.cv_label == f"{track.value}-{language.value}"


def test_choice_carries_scores_and_evidence(picker, postings_dir):
    choice = picker.pick((postings_dir / "frontend_en.txt").read_text(encoding="utf-8"))
    assert set(choice.scores) == set(Track)
    assert choice.margin == pytest.approx(
        choice.scores[choice.track] - choice.scores[choice.runner_up]
    )
    assert choice.runner_up != choice.track
    assert 0 < len(choice.evidence) <= 5
    assert all(choice.track in e.hit.chunk.tracks for e in choice.evidence)
    ids = [e.hit.chunk.id for e in choice.evidence]
    assert len(ids) == len(set(ids))
    sims = [e.hit.similarity for e in choice.evidence]
    assert sims == sorted(sims, reverse=True)


def test_language_override(picker, postings_dir):
    choice = picker.pick(
        (postings_dir / "backend_de.txt").read_text(encoding="utf-8"), language=Language.EN
    )
    assert choice.language == Language.EN
    assert "explicitly" in choice.language_reason


def test_close_call_is_flagged(sample_bank, embedder):
    store = InMemoryChunkStore()
    ingest_bank(sample_bank, embedder, store)
    choice = CvPicker(embedder, store, min_margin=10.0).pick(
        "Build software products for customers"
    )
    assert not choice.confident


def test_empty_description_is_rejected(picker):
    with pytest.raises(EmptyJobDescriptionError):
        picker.pick("  \n ")

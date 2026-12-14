import pytest

from jobcopilot.models import Chunk, ChunkKind, Language, SearchHit, Track
from jobcopilot.picker.scoring import rank_tracks, track_scores


def _hit(similarity: float) -> SearchHit:
    chunk = Chunk(
        id=f"c{similarity}",
        kind=ChunkKind.SKILL,
        text="x",
        context="Skill",
        language=Language.EN,
        tracks=list(Track),
    )
    return SearchHit(chunk=chunk, similarity=similarity)


def test_score_is_mean_of_best_similarity_per_segment():
    best = [
        {Track.BACKEND: _hit(0.8), Track.AI: _hit(0.4), Track.FRONTEND: _hit(0.2)},
        {Track.BACKEND: _hit(0.6), Track.AI: _hit(0.6), Track.FRONTEND: None},
    ]
    scores = track_scores(best)
    assert scores[Track.BACKEND] == pytest.approx(0.7)
    assert scores[Track.AI] == pytest.approx(0.5)
    assert scores[Track.FRONTEND] == pytest.approx(0.1)


def test_no_segments_scores_zero():
    assert track_scores([]) == {Track.BACKEND: 0.0, Track.AI: 0.0, Track.FRONTEND: 0.0}


def test_rank_highest_first_with_stable_ties():
    ranked = rank_tracks({Track.FRONTEND: 0.5, Track.AI: 0.5, Track.BACKEND: 0.2})
    assert [t for t, _ in ranked] == [Track.AI, Track.FRONTEND, Track.BACKEND]

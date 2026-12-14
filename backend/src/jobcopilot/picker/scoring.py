"""Turn retrieval results into a score per CV track.

For each track, the score is the experience bank's *coverage* of the posting: the mean,
over job-description segments, of the best similarity between that segment and any
chunk tagged with the track. A posting full of React requirements is covered best by
frontend facts, so the frontend CV wins.
"""

from collections.abc import Mapping, Sequence

from jobcopilot.models import SearchHit, Track


def track_scores(best_hits: Sequence[Mapping[Track, SearchHit | None]]) -> dict[Track, float]:
    """`best_hits[i][track]` is the closest chunk of `track` to segment i (or None)."""
    if not best_hits:
        return {track: 0.0 for track in Track}
    scores: dict[Track, float] = {}
    for track in Track:
        total = 0.0
        for per_track in best_hits:
            hit = per_track.get(track)
            total += hit.similarity if hit else 0.0
        scores[track] = total / len(best_hits)
    return scores


def rank_tracks(scores: Mapping[Track, float]) -> list[tuple[Track, float]]:
    """Highest score first; ties keep the `Track` declaration order."""
    order = list(Track)
    return sorted(scores.items(), key=lambda item: (-item[1], order.index(item[0])))

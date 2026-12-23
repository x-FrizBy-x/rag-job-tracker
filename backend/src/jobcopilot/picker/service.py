"""Pick the CV version (track) and language for a job description."""

from pydantic import BaseModel

from jobcopilot.embeddings import Embedder
from jobcopilot.models import Language, SearchHit, Track
from jobcopilot.picker.language import LanguageGuess, detect_language
from jobcopilot.picker.scoring import rank_tracks, track_scores
from jobcopilot.picker.segment import segment_job_description
from jobcopilot.store.base import ChunkStore


class EmptyJobDescriptionError(ValueError):
    pass


class Evidence(BaseModel):
    segment: str
    hit: SearchHit


class CvChoice(BaseModel):
    track: Track
    language: Language
    language_reason: str
    scores: dict[Track, float]
    margin: float
    confident: bool
    runner_up: Track
    evidence: list[Evidence]
    segments: int

    @property
    def cv_label(self) -> str:
        return f"{self.track.value}-{self.language.value}"


class CvPicker:
    def __init__(
        self,
        embedder: Embedder,
        store: ChunkStore,
        *,
        min_margin: float = 0.01,
        evidence_count: int = 5,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._min_margin = min_margin
        self._evidence_count = evidence_count

    def pick(self, job_description: str, language: Language | None = None) -> CvChoice:
        segments = segment_job_description(job_description)
        if not segments:
            raise EmptyJobDescriptionError("job description has no usable text")

        best_hits = self.retrieve(segments)
        scores = track_scores(best_hits)
        ranked = rank_tracks(scores)
        (track, top), (runner_up, second) = ranked[0], ranked[1]
        margin = top - second

        guess = detect_language(job_description)
        if language is None:
            language, language_reason = guess.language, guess.reason
        else:
            language_reason = f"set explicitly (detector said {_short(guess)})"

        return CvChoice(
            track=track,
            language=language,
            language_reason=language_reason,
            scores=scores,
            margin=margin,
            confident=margin >= self._min_margin,
            runner_up=runner_up,
            evidence=self._evidence(segments, best_hits, track),
            segments=len(segments),
        )

    def retrieve(self, segments: list[str]) -> list[dict[Track, SearchHit | None]]:
        """For each segment, the closest chunk of every track (None if a track has none)."""
        best_hits: list[dict[Track, SearchHit | None]] = []
        for vector in self._embedder.embed(segments):
            per_track: dict[Track, SearchHit | None] = {}
            for track in Track:
                hits = self._store.search(vector, k=1, track=track)
                per_track[track] = hits[0] if hits else None
            best_hits.append(per_track)
        return best_hits

    def _evidence(
        self,
        segments: list[str],
        best_hits: list[dict[Track, SearchHit | None]],
        track: Track,
    ) -> list[Evidence]:
        """The posting segments the chosen CV covers best, one chunk each, no repeats."""
        pairs = [
            Evidence(segment=segment, hit=hits[track])
            for segment, hits in zip(segments, best_hits, strict=True)
            if hits[track] is not None
        ]
        pairs.sort(key=lambda e: -e.hit.similarity)
        seen: set[str] = set()
        evidence: list[Evidence] = []
        for item in pairs:
            if item.hit.chunk.id not in seen:
                seen.add(item.hit.chunk.id)
                evidence.append(item)
            if len(evidence) == self._evidence_count:
                break
        return evidence


def _short(guess: LanguageGuess) -> str:
    return guess.language.value.upper()

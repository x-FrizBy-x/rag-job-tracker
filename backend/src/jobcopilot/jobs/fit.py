"""Fit scoring: how well the experience bank covers a posting, plus a short reason.

1. The posting is split into requirement-sized segments (the CV picker's segmenter).
   Segments under headings like "Benefits" or "About us" are dropped: they describe
   the employer, not the job, and would pull every posting towards the same score.
2. Each remaining segment gets its closest experience chunk per CV track (pgvector).
3. A track's score is the mean similarity of its `top_k` best-covered segments, and the
   fit score is the best track's. Averaging *all* segments was tried first: on 73 real
   postings it squeezed scores into 0.44-0.53 and ranked developer jobs below a
   marketing role, because long postings bury their few concrete requirements.
4. An LLM writes one or two sentences from the strong matches and the worst-covered
   requirements only, so the reason never rests on facts retrieval didn't find.
"""

import re
from collections.abc import Callable, Mapping
from datetime import datetime

from jobcopilot.jobs.models import FitEvidence, FitGap, FitResult, JobPosting
from jobcopilot.llm import LLM
from jobcopilot.models import SearchHit, Track
from jobcopilot.picker import CvPicker, EmptyJobDescriptionError
from jobcopilot.picker.segment import segment_job_description
from jobcopilot.prompts import fit_reason

# Section headings (German and English) whose segments say nothing about the job's
# requirements. The segmenter prefixes each segment with its heading.
_NOT_REQUIREMENTS = re.compile(
    r"^(?:benefits?|perks|wir bieten|was wir (?:dir |ihnen )?bieten|das bieten wir"
    r"|unser angebot|deine vorteile|ihre vorteile|we offer|what we offer"
    r"|about us|über uns|who we are|wer wir sind|unternehmen|company"
    r"|gehalt|salary|kontakt|contact|bewerbung|how to apply)\b",
    re.IGNORECASE,
)


def posting_text(posting: JobPosting) -> str:
    """What gets scored: the title (as context for every segment) and the description."""
    return f"{posting.title}\n\n{posting.description}"


def requirement_segments(text: str) -> list[str]:
    """Segments that can be requirements. Falls back to all if every one looks like fluff."""
    segments = segment_job_description(text)
    kept = [s for s in segments if not _NOT_REQUIREMENTS.match(s)]
    return kept or segments


# A gap must be a real requirement, not a lone heading ("Unsere Erwartungen an dich")
# that matches nothing because it says nothing.
GAP_MIN_WORDS = 5


_BRACKET = re.compile(r"\s*\[([^\]]*)\]")


def clean_citations(text: str, fact_count: int) -> str:
    """Drop brackets that don't cite a given fact ("[none]", "[7]" of 5 facts)."""

    def keep(match: re.Match[str]) -> str:
        label = match.group(1).strip()
        return match.group(0) if label.isdigit() and 1 <= int(label) <= fact_count else ""

    return " ".join(_BRACKET.sub(keep, text).split())


def _similarity(hit: SearchHit | None) -> float:
    return hit.similarity if hit else 0.0


def track_scores(
    best_hits: list[Mapping[Track, SearchHit | None]], top_k: int
) -> dict[Track, float]:
    """Mean similarity of each track's `top_k` best-covered segments."""
    scores: dict[Track, float] = {}
    for track in Track:
        best = sorted((_similarity(h[track]) for h in best_hits), reverse=True)[:top_k]
        scores[track] = sum(best) / len(best) if best else 0.0
    return scores


class FitScorer:
    def __init__(
        self,
        picker: CvPicker,
        embedding_model: str,
        llm: LLM | None = None,
        *,
        now: Callable[[], datetime],
        top_k: int = 5,
        evidence_count: int = 5,
        gap_count: int = 3,
        strong_match: float = 0.6,
    ) -> None:
        self._picker = picker
        self._embedding_model = embedding_model
        self._llm = llm
        self._now = now
        self._top_k = top_k
        self._evidence_count = evidence_count
        self._gap_count = gap_count
        self._strong_match = strong_match

    def score(self, posting: JobPosting) -> FitResult:
        """Raises `EmptyJobDescriptionError` for a posting without usable text, and the
        embedder's or LLM's errors when they fail."""
        segments = requirement_segments(posting_text(posting))
        if not segments:
            raise EmptyJobDescriptionError("posting has no usable text")
        best_hits = self._picker.retrieve(segments)
        scores = track_scores(best_hits, self._top_k)
        order = list(Track)
        track = max(scores, key=lambda t: (scores[t], -order.index(t)))

        pairs = sorted(
            zip(segments, (h[track] for h in best_hits), strict=True),
            key=lambda pair: _similarity(pair[1]),
        )
        assert posting.language is not None  # JobPosting detects it on creation
        result = FitResult(
            score=scores[track],
            track=track,
            language=posting.language,
            track_scores=scores,
            evidence=self._evidence(reversed(pairs)),
            gaps=[
                FitGap(segment=segment, similarity=_similarity(hit))
                for segment, hit in pairs
                if len(segment.split()) >= GAP_MIN_WORDS
            ][: self._gap_count],
            embedding_model=self._embedding_model,
            scored_at=self._now(),
        )
        if self._llm is not None:
            result.reason = self._reason(posting, result)
            result.llm_model = self._llm.model
        return result

    def _evidence(self, pairs) -> list[FitEvidence]:
        """Best-covered segments first, one per chunk, no repeats."""
        evidence: list[FitEvidence] = []
        seen: set[str] = set()
        for segment, hit in pairs:
            if hit is None or hit.chunk.id in seen:
                continue
            seen.add(hit.chunk.id)
            evidence.append(
                FitEvidence(
                    segment=segment,
                    chunk_id=hit.chunk.id,
                    fact=hit.chunk.text,
                    similarity=hit.similarity,
                )
            )
            if len(evidence) == self._evidence_count:
                break
        return evidence

    def _reason(self, posting: JobPosting, result: FitResult) -> str:
        assert self._llm is not None
        strong = [e for e in result.evidence if e.similarity >= self._strong_match]
        prompt = fit_reason.build_user_prompt(
            title=posting.title,
            company=posting.company,
            score=result.score,
            cv_label=result.cv_label,
            facts=[(e.segment, e.fact) for e in strong],
            gaps=[g.segment for g in result.gaps],
        )
        return clean_citations(self._llm.complete(fit_reason.SYSTEM, prompt), len(strong))

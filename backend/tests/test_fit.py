from datetime import UTC, datetime

import pytest

from jobcopilot.bank import chunk_bank
from jobcopilot.ingest import ingest_bank
from jobcopilot.jobs import InMemoryJobStore
from jobcopilot.jobs.fit import (
    FitScorer,
    clean_citations,
    posting_text,
    requirement_segments,
    track_scores,
)
from jobcopilot.llm import LLMError
from jobcopilot.models import Language, SearchHit, Track
from jobcopilot.picker import CvPicker, EmptyJobDescriptionError
from jobcopilot.prompts import fit_reason
from jobcopilot.store import InMemoryChunkStore
from tests.fakes import FakeLLM, HashingEmbedder, make_posting

NOW = datetime(2026, 12, 23, tzinfo=UTC)


@pytest.fixture
def picker(sample_bank, embedder) -> CvPicker:
    store = InMemoryChunkStore()
    ingest_bank(sample_bank, embedder, store)
    return CvPicker(embedder, store)


def _posting(postings_dir, name: str, **overrides):
    text = (postings_dir / name).read_text(encoding="utf-8")
    return make_posting(title=text.splitlines()[0], description=text, language=None, **overrides)


def test_score_is_coverage_of_the_best_track(picker, postings_dir):
    fit = FitScorer(picker, "fake-hashing", now=lambda: NOW).score(
        _posting(postings_dir, "frontend_en.txt")
    )
    assert fit.track == Track.FRONTEND
    assert fit.language == Language.EN
    assert fit.score == max(fit.track_scores.values()) == fit.track_scores[Track.FRONTEND]
    assert fit.cv_label == "frontend-en"
    assert fit.reason is None and fit.llm_model is None
    assert fit.embedding_model == "fake-hashing"
    assert fit.scored_at == NOW


def test_evidence_and_gaps(picker, postings_dir):
    fit = FitScorer(picker, "fake", now=lambda: NOW).score(_posting(postings_dir, "ai_en.txt"))
    assert 0 < len(fit.evidence) <= 5
    assert len({e.chunk_id for e in fit.evidence}) == len(fit.evidence)
    sims = [e.similarity for e in fit.evidence]
    assert sims == sorted(sims, reverse=True)
    assert 0 < len(fit.gaps) <= 3
    gap_sims = [g.similarity for g in fit.gaps]
    assert gap_sims == sorted(gap_sims)
    assert max(gap_sims) <= min(sims)  # the gaps are the weakest-covered segments
    assert fit.score == pytest.approx(fit.track_scores[fit.track])


def test_a_better_matching_posting_scores_higher(sample_bank, postings_dir):
    # The fake embedder is bag-of-words, so "unrelated" means no shared words; many
    # dimensions keep hash collisions from faking a match.
    embedder = HashingEmbedder(dim=16384)
    store = InMemoryChunkStore()
    ingest_bank(sample_bank, embedder, store)
    scorer = FitScorer(CvPicker(embedder, store), "fake", now=lambda: NOW)
    relevant = scorer.score(_posting(postings_dir, "backend_de.txt"))
    unrelated = scorer.score(
        make_posting(
            title="Zqx Vrell Opprand",
            description="Blorvik quandesh trellow mirrasp. Ozzwend plimtrae gorvesh nuxtal.",
        )
    )
    assert relevant.score > unrelated.score


def test_reason_prompt_holds_only_retrieved_facts(picker, postings_dir):
    llm = FakeLLM(answer="  Strong React match [1].\n Gap: no Vue.  ")
    posting = _posting(postings_dir, "frontend_en.txt", company="Nordlicht Software GmbH")
    fit = FitScorer(picker, "fake", llm, now=lambda: NOW, strong_match=0.0).score(posting)

    assert fit.reason == "Strong React match [1]. Gap: no Vue."
    assert fit.llm_model == "fake-llm"
    ((system, user),) = llm.calls
    assert system == fit_reason.SYSTEM
    assert "Nordlicht Software GmbH" in user
    assert f"{fit.score:.2f}" in user and "frontend-en" in user
    for number, evidence in enumerate(fit.evidence, start=1):
        assert f"[{number}] " in user
        assert " ".join(evidence.fact.split())[:60] in user
    assert f"[{len(fit.evidence) + 1}]" not in user
    for gap in fit.gaps:
        assert " ".join(gap.segment.split())[:60] in user


def test_weak_matches_are_kept_from_the_llm(picker, postings_dir):
    llm = FakeLLM()
    fit = FitScorer(picker, "fake", llm, now=lambda: NOW, strong_match=1.01).score(
        _posting(postings_dir, "ai_en.txt")
    )
    assert fit.evidence  # still stored for the user to inspect
    ((_, user),) = llm.calls
    assert "[1]" not in user
    assert "(none)" in user


def test_benefit_sections_are_not_requirements():
    text = (
        "Backend Developer\n\nYour tasks:\n- Build Python services with FastAPI\n"
        "- Run PostgreSQL in production\n\nBenefits:\n- Free fruit every single day\n"
        "- Home office two days a week\n\nWir bieten:\n- Ein tolles Team und Obstkorb\n"
    )
    segments = requirement_segments(text)
    assert any("FastAPI" in s for s in segments)
    assert not any("fruit" in s or "Home office" in s or "Obstkorb" in s for s in segments)


def test_lone_headings_are_not_gaps(picker):
    posting = make_posting(
        title="Backend Developer",
        description="Unsere Erwartungen an dich\nDeine Aufgaben:\n- Du entwickelst Python "
        "Services mit FastAPI und PostgreSQL.\n- Erfahrung mit Kubernetes und Terraform.",
    )
    assert "Unsere Erwartungen an dich" in requirement_segments(posting_text(posting))
    fit = FitScorer(picker, "fake", now=lambda: NOW).score(posting)
    assert fit.gaps
    assert all(len(g.segment.split()) >= 5 for g in fit.gaps)


def test_only_fluff_falls_back_to_all_segments():
    segments = requirement_segments("Benefits:\n- Free fruit every single day\n")
    assert segments == ["Benefits Free fruit every single day"]


def test_track_score_is_mean_of_top_k(sample_bank):
    chunk = next(iter(chunk_bank(sample_bank)))
    hits = [
        {
            Track.BACKEND: SearchHit(chunk=chunk, similarity=sim),
            Track.AI: None,
            Track.FRONTEND: None,
        }
        for sim in (0.9, 0.1, 0.7, 0.2, 0.8)
    ]
    scores = track_scores(hits, top_k=3)
    assert scores[Track.BACKEND] == pytest.approx(0.8)
    assert scores[Track.AI] == 0.0
    assert track_scores(hits[:2], top_k=3)[Track.BACKEND] == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Strong Python [1][2] and Docker [3].", "Strong Python [1][2] and Docker [3]."),
        ("No facts match the NDA requirement [none].", "No facts match the NDA requirement."),
        ("Python [1], Rust [7], Go [0].", "Python [1], Rust, Go."),
        ("Fits [ 2 ] well.", "Fits [ 2 ] well."),
    ],
)
def test_clean_citations(text, expected):
    assert clean_citations(text, fact_count=3) == expected


def test_llm_errors_propagate(picker, postings_dir):
    scorer = FitScorer(picker, "fake", FakeLLM(error=LLMError("down")), now=lambda: NOW)
    with pytest.raises(LLMError):
        scorer.score(_posting(postings_dir, "ai_en.txt"))


def test_posting_without_usable_text(picker):
    scorer = FitScorer(picker, "fake", now=lambda: NOW)
    with pytest.raises(EmptyJobDescriptionError):
        scorer.score(make_posting(title="Dev", description="Hi"))


def test_prompt_without_facts_or_gaps():
    prompt = fit_reason.build_user_prompt(
        title="Dev", company="Acme", score=0.1, cv_label="ai-en", facts=[], gaps=[]
    )
    assert prompt.count("(none)") == 2


def test_prompt_clips_long_text():
    long = "word " * 200
    prompt = fit_reason.build_user_prompt(
        title="Dev", company="Acme", score=0.5, cv_label="ai-en", facts=[(long, long)], gaps=[]
    )
    assert max(len(line) for line in prompt.splitlines()) < 500
    assert "…" in prompt


def test_memory_store_keeps_fit(picker, postings_dir):
    store = InMemoryJobStore()
    posting = _posting(postings_dir, "ai_en.txt")
    store.add([posting], NOW)
    fit = FitScorer(picker, "fake", now=lambda: NOW).score(posting)
    store.set_fit({posting.id: fit})
    assert store.records()[0].fit == fit

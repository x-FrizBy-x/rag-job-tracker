from jobcopilot.bank.chunking import chunk_bank
from jobcopilot.bank.loader import merge_bank_files, parse_bank_file
from jobcopilot.models import ChunkKind, Language, Track


def _bank(data: dict):
    return merge_bank_files([parse_bank_file(data)])


ROLE = {
    "roles": [
        {
            "id": "acme",
            "title": {"en": "Backend Developer", "de": "Backend-Entwickler"},
            "organisation": "Acme",
            "start": "2022-01",
            "tracks": ["backend"],
            "bullets": [
                {
                    "text": {"en": "Built an API", "de": "API gebaut"},
                    "skills": ["Python", "FastAPI"],
                },
                {"text": "Added embeddings search", "skills": ["pgvector"], "tracks": ["ai"]},
            ],
        }
    ]
}


def test_one_chunk_per_bullet_per_language():
    chunks = chunk_bank(_bank(ROLE))
    assert [c.id for c in chunks] == [
        "role:acme:0:en",
        "role:acme:0:de",
        "role:acme:1:en",
    ]


def test_chunk_metadata_and_localised_context():
    en, de, _ = chunk_bank(_bank(ROLE))
    assert en.kind == ChunkKind.ROLE_BULLET
    assert en.context == "Backend Developer at Acme"
    assert de.context == "Backend-Entwickler bei Acme"
    assert de.language == Language.DE
    assert en.skills == ["python", "fastapi"]
    assert en.role == "Backend Developer"
    assert en.organisation == "Acme"
    assert en.start == "2022-01" and en.end is None
    assert en.embedding_text == "Backend Developer at Acme: Built an API"


def test_bullet_tracks_override_role_tracks():
    chunks = chunk_bank(_bank(ROLE))
    assert chunks[0].tracks == [Track.BACKEND]
    assert chunks[2].tracks == [Track.AI]


def test_no_tracks_means_every_track():
    chunks = chunk_bank(_bank({"skills": [{"name": "Git"}]}))
    assert chunks[0].tracks == [Track.BACKEND, Track.AI, Track.FRONTEND]
    assert chunks[0].id == "skill:git:en"


def test_project_summary_inherits_project_skills():
    bank = _bank(
        {
            "projects": [
                {
                    "id": "p",
                    "name": "Proj",
                    "summary": {"en": "Summary", "de": "Zusammenfassung"},
                    "skills": ["RAG"],
                    "tracks": ["ai"],
                    "bullets": [{"text": "Bullet", "skills": ["LangGraph"]}],
                }
            ]
        }
    )
    chunks = {c.id: c for c in chunk_bank(bank)}
    assert set(chunks) == {"project:p:summary:en", "project:p:summary:de", "project:p:0:en"}
    assert chunks["project:p:summary:de"].context == "Projekt Proj"
    assert chunks["project:p:0:en"].skills == ["rag", "langgraph"]


def test_skill_evidence_in_both_languages():
    bank = _bank(
        {"skills": [{"name": "LLMs", "level": "good", "evidence": {"en": "RAG", "de": "RAG-Apps"}}]}
    )
    texts = {c.language: c.text for c in chunk_bank(bank)}
    assert texts == {Language.EN: "LLMs (good): RAG", Language.DE: "LLMs (good): RAG-Apps"}


def test_ids_are_unique_and_stable(sample_bank):
    first = chunk_bank(sample_bank)
    second = chunk_bank(sample_bank)
    ids = [c.id for c in first]
    assert len(ids) == len(set(ids))
    assert ids == [c.id for c in second]


def test_content_hash_depends_on_text_and_model():
    chunk = chunk_bank(_bank(ROLE))[0]
    assert chunk.content_hash("m1") == chunk.content_hash("m1")
    assert chunk.content_hash("m1") != chunk.content_hash("m2")
    changed = chunk.model_copy(update={"text": "Built two APIs"})
    assert changed.content_hash("m1") != chunk.content_hash("m1")

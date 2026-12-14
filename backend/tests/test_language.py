import pytest

from jobcopilot.models import Language
from jobcopilot.picker import detect_language


@pytest.mark.parametrize(
    ("posting", "expected"),
    [
        ("backend_de.txt", Language.DE),
        ("ai_de.txt", Language.DE),
        ("ai_en.txt", Language.EN),
        ("frontend_en.txt", Language.EN),
    ],
)
def test_sample_postings(postings_dir, posting, expected):
    text = (postings_dir / posting).read_text(encoding="utf-8")
    assert detect_language(text).language == expected


def test_english_posting_asking_for_german_stays_english():
    text = "We are looking for a developer. You speak fluent German and English."
    assert detect_language(text).language == Language.EN


def test_reason_mentions_counts():
    guess = detect_language("Wir suchen dich und deine Erfahrung mit Python.")
    assert guess.language == Language.DE
    assert "German" in guess.reason


def test_empty_text_defaults_to_english():
    assert detect_language("").language == Language.EN

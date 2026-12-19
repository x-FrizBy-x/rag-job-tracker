import pytest

from jobcopilot.jobs.dedup import DedupConfig, is_duplicate, normalise_company, normalise_title
from tests.fakes import make_posting

CONFIG = DedupConfig(near_identical=0.97, same_role=0.85)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Nordlicht Software GmbH", "nordlicht software"),
        ("Nordlicht Software", "nordlicht software"),
        ("Elbwerk GmbH & Co. KG", "elbwerk"),
        ("ACME Inc.", "acme"),
    ],
)
def test_normalise_company(raw, expected):
    assert normalise_company(raw) == expected


@pytest.mark.parametrize(
    "title",
    [
        "Backend Developer (m/w/d)",
        "Backend Developer (f/m/d)",
        "Backend Developer (all genders)",
        "Backend-Developer m/w/d",
        "backend developer",
    ],
)
def test_normalise_title_strips_gender_markers(title):
    assert normalise_title(title) == "backend developer"


def test_near_identical_text_is_duplicate_across_companies():
    a = make_posting(company="Nordlicht Software GmbH")
    b = make_posting(company="Recruiting Agency XY")
    assert is_duplicate(a, b, 0.98, CONFIG)
    assert not is_duplicate(a, b, 0.90, CONFIG)


def test_same_role_needs_company_and_title():
    a = make_posting(title="Backend Developer (m/w/d)", company="Nordlicht Software GmbH")
    same = make_posting(title="Backend Developer (f/m/d)", company="Nordlicht Software")
    other_role = make_posting(title="Frontend Developer (m/w/d)", company="Nordlicht Software")
    other_company = make_posting(title="Backend Developer", company="Elbwerk AG")

    assert is_duplicate(a, same, 0.88, CONFIG)
    assert not is_duplicate(a, same, 0.80, CONFIG)
    assert not is_duplicate(a, other_role, 0.95, CONFIG)
    assert not is_duplicate(a, other_company, 0.95, CONFIG)


def test_same_company_different_role_is_never_a_duplicate():
    # Real case: shared boilerplate pushed two different roles to 0.987.
    a = make_posting(title="Operations Lead", company="Bjak")
    b = make_posting(title="Business Operations Lead", company="Bjak")
    assert not is_duplicate(a, b, 0.99, CONFIG)


def test_empty_company_needs_near_identical_text():
    a = make_posting(company="")
    b = make_posting(company="")
    assert not is_duplicate(a, b, 0.9, CONFIG)
    assert is_duplicate(a, b, 0.98, CONFIG)

from datetime import UTC, datetime, timedelta

import pytest

from jobcopilot.jobs.filters import FilterConfig, FilterConfigError, load_filter_config
from jobcopilot.models import Language
from tests.conftest import SAMPLES
from tests.fakes import make_posting

NOW = datetime(2026, 12, 19, tzinfo=UTC)


def test_empty_config_passes_everything():
    assert FilterConfig().check(make_posting(), NOW) == []


@pytest.mark.parametrize(
    ("location", "remote", "passes"),
    [
        ("Hamburg", False, True),
        ("hamburg-altona", False, True),
        ("München", False, False),
        ("München", True, True),  # remote_ok
        ("", None, False),
    ],
)
def test_location_rule(location, remote, passes):
    config = FilterConfig(locations=["Hamburg"], remote_ok=True)
    reasons = config.check(make_posting(location=location, remote=remote), NOW)
    assert (reasons == []) is passes
    if not passes:
        assert reasons[0].startswith("location:")


@pytest.mark.parametrize(
    ("allowed", "source", "location", "passes"),
    [
        (["Austria"], "karriere", "Lilienfeld", True),  # town only, source adds country
        (["Austria"], "arbeitnow", "Lilienfeld", False),  # no extra text for this source
        (["Wien"], "karriere", "Wien", True),  # a city still narrows it down
        (["Wien"], "karriere", "Graz", False),
    ],
)
def test_source_locations_add_country(allowed, source, location, passes):
    config = FilterConfig(locations=allowed, source_locations={"karriere": "Austria"})
    posting = make_posting(source=source, location=location, remote=False)
    assert (config.check(posting, NOW) == []) is passes


def test_remote_does_not_help_when_remote_not_ok():
    config = FilterConfig(locations=["Hamburg"], remote_ok=False)
    assert config.check(make_posting(location="Remote", remote=True), NOW)


def test_language_rule():
    config = FilterConfig(languages=[Language.EN])
    assert config.check(make_posting(language=Language.DE), NOW) == ["language: de"]


def test_age_rule_keeps_undated_postings():
    config = FilterConfig(max_age_days=30)
    old = make_posting(posted_at=NOW - timedelta(days=45))
    assert config.check(old, NOW) == ["age: posted 45 days ago"]
    assert config.check(make_posting(posted_at=None), NOW) == []


def test_title_exclusion_is_whole_word():
    config = FilterConfig(exclude_title=["intern", "head of"])
    assert config.check(make_posting(title="Internal Tools Engineer"), NOW) == []
    assert config.check(make_posting(title="Intern Backend (m/w/d)"), NOW) == [
        "title: contains 'intern'"
    ]
    assert config.check(make_posting(title="HEAD OF Engineering"), NOW) == [
        "title: contains 'head of'"
    ]


def test_employment_type_rule():
    config = FilterConfig(exclude_employment_types=["werkstudent"])
    posting = make_posting(employment_types=["Full Time", "Werkstudent/in"])
    assert config.check(posting, NOW) == ["employment type: Werkstudent/in"]


def test_required_keywords_search_title_tags_and_description():
    config = FilterConfig(require_any=["next.js", "c#"])
    assert config.check(make_posting(), NOW) == ["keywords: none of the required keywords"]
    assert config.check(make_posting(tags=["Next.js"]), NOW) == []
    assert config.check(make_posting(description="Our stack is C# and .NET"), NOW) == []
    # 'next.js' must not match inside other words
    assert config.check(make_posting(description="unnext.json"), NOW)


def test_all_failing_rules_are_reported():
    config = FilterConfig(locations=["Berlin"], exclude_title=["backend"])
    reasons = config.check(make_posting(), NOW)
    assert [r.split(":")[0] for r in reasons] == ["location", "title"]


def test_sample_config_loads():
    config = load_filter_config(SAMPLES / "job_filters.yaml")
    assert "Hamburg" in config.locations
    assert config.check(make_posting(), NOW) == []


def test_bad_config_is_rejected(tmp_path):
    path = tmp_path / "filters.yaml"
    path.write_text("locations: [Hamburg]\nlocaton_typo: true\n", encoding="utf-8")
    with pytest.raises(FilterConfigError, match=r"filters\.yaml"):
        load_filter_config(path)

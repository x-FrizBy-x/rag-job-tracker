"""Source clients against canned responses (httpx.MockTransport). No network."""

from datetime import UTC, datetime

import httpx
import pytest

from jobcopilot.jobs.sources import AdzunaSource, ArbeitnowSource, JobSourceError, manual_posting
from jobcopilot.models import Language


def _arbeitnow_item(slug: str, **overrides) -> dict:
    item = {
        "slug": slug,
        "company_name": "Nordlicht Software GmbH",
        "title": "Backend Developer (m/w/d)",
        "description": "<p>Du entwickelst Services mit Python.</p><ul><li>FastAPI</li></ul>",
        "remote": False,
        "url": f"https://www.arbeitnow.com/jobs/companies/nordlicht/{slug}",
        "tags": ["Software Development"],
        "job_types": ["Full Time"],
        "location": "Hamburg",
        "created_at": 1797705616,
    }
    item.update(overrides)
    return item


def _client(handler, base_url: str) -> httpx.Client:
    return httpx.Client(base_url=base_url, transport=httpx.MockTransport(handler))


def test_arbeitnow_parses_and_paginates():
    pages = {
        "1": {"data": [_arbeitnow_item("a-1")], "links": {"next": "...?page=2"}},
        "2": {"data": [_arbeitnow_item("b-2", remote=True)], "links": {"next": None}},
    }
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        page = request.url.params["page"]
        requested.append(page)
        return httpx.Response(200, json=pages[page])

    source = ArbeitnowSource(
        pages=5, pause_s=0, client=_client(handler, "https://www.arbeitnow.com")
    )
    postings = source.fetch()

    assert requested == ["1", "2"]  # stops when there is no next page
    first = postings[0]
    assert first.id == "arbeitnow:a-1"
    assert first.company == "Nordlicht Software GmbH"
    assert first.description == "Du entwickelst Services mit Python.\n\n- FastAPI"
    assert first.posted_at == datetime.fromtimestamp(1797705616, tz=UTC)
    assert first.language == Language.DE
    assert first.employment_types == ["Full Time"]
    assert postings[1].remote is True


def test_arbeitnow_skips_malformed_items():
    payload = {"data": [{"title": "no slug"}, _arbeitnow_item("ok")], "links": {}}
    client = _client(lambda r: httpx.Response(200, json=payload), "https://www.arbeitnow.com")
    postings = ArbeitnowSource(pause_s=0, client=client).fetch()
    assert [p.source_id for p in postings] == ["ok"]


def test_arbeitnow_http_error_raises_source_error():
    client = _client(lambda r: httpx.Response(503), "https://www.arbeitnow.com")
    with pytest.raises(JobSourceError, match="Arbeitnow"):
        ArbeitnowSource(client=client).fetch()


def _adzuna_item(job_id: str) -> dict:
    return {
        "id": job_id,
        "title": "<strong>Python</strong> Developer",
        "description": "You will build APIs in Python and run them on AWS&hellip;",
        "redirect_url": f"https://www.adzuna.de/land/ad/{job_id}",
        "created": "2026-12-10T08:30:00Z",
        "company": {"display_name": "Elbwerk AG"},
        "location": {"display_name": "Hamburg, Deutschland"},
        "contract_time": "full_time",
        "category": {"label": "IT-Stellen"},
    }


def test_adzuna_parses_and_sends_query():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"results": [_adzuna_item("42")]})

    source = AdzunaSource(
        app_id="id",
        app_key="secret",
        what="python",
        where="Hamburg",
        pages=3,
        results_per_page=50,
        pause_s=0,
        client=_client(handler, "https://api.adzuna.com"),
    )
    postings = source.fetch()

    assert len(seen) == 1  # a short page ends the search
    assert seen[0].url.path == "/v1/api/jobs/de/search/1"
    assert seen[0].url.params["what"] == "python"
    assert seen[0].url.params["where"] == "Hamburg"
    posting = postings[0]
    assert posting.id == "adzuna:42"
    assert posting.title == "Python Developer"
    assert posting.description.endswith("AWS\u2026")
    assert posting.company == "Elbwerk AG"
    assert posting.employment_types == ["Full Time"]
    assert posting.posted_at == datetime(2026, 12, 10, 8, 30, tzinfo=UTC)
    assert posting.remote is None


def test_adzuna_error_does_not_leak_the_key():
    client = _client(lambda r: httpx.Response(401), "https://api.adzuna.com")
    source = AdzunaSource(app_id="id", app_key="top-secret-key", client=client)
    with pytest.raises(JobSourceError) as info:
        source.fetch()
    assert "top-secret-key" not in str(info.value)
    assert "401" in str(info.value)


def test_manual_posting_id_is_stable_per_link():
    a = manual_posting(url=" https://x.example/job/1 ", title="T", company="C", description="D")
    b = manual_posting(url="https://x.example/job/1", title="T2", company="C", description="D")
    assert a.id == b.id
    assert a.id.startswith("manual:")
    assert a.url == "https://x.example/job/1"

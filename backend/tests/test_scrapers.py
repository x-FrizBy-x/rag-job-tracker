"""Scrapers against fixture pages via httpx.MockTransport. No network, no real sleeping."""

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from jobcopilot.jobs.sources import (
    DevjobsSource,
    JobSourceError,
    KarriereSource,
    PoliteFetcher,
    RobotsDisallowedError,
)
from jobcopilot.jobs.sources.jsonld import (
    REDACTED,
    JobPageError,
    find_job_posting,
    redact_contacts,
    to_posting,
)

FIXTURES = Path(__file__).parent / "fixtures" / "scraping"
ALLOW_ALL = "User-agent: *\nDisallow:\n"
DEVJOBS_ROBOTS = "User-agent: *\nAllow: /\nDisallow: /jobs/search?\nDisallow: /api/\n"


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def make_fetcher(
    base_url: str,
    routes: dict[str, httpx.Response | Callable[[], httpx.Response]],
    clock: FakeClock | None = None,
    delay_s: float = 3.0,
) -> tuple[PoliteFetcher, list[str]]:
    """`routes` maps path+query to a response. Unknown paths are 404."""
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        key = request.url.raw_path.decode()
        requested.append(key)
        assert request.headers["User-Agent"].startswith("jobcopilot/")
        route = routes.get(key)
        if route is None:
            return httpx.Response(404)
        return route() if callable(route) else route

    clock = clock or FakeClock()
    fetcher = PoliteFetcher(
        base_url,
        delay_s=delay_s,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=clock.sleep,
        clock=clock.time,
    )
    return fetcher, requested


def html(text: str) -> httpx.Response:
    return httpx.Response(200, text=text)


# --- PoliteFetcher -----------------------------------------------------------------


def test_robots_is_read_once_and_requests_are_spaced():
    clock = FakeClock()
    fetcher, requested = make_fetcher(
        "https://site.example",
        {"/robots.txt": html(ALLOW_ALL), "/a": html("A"), "/b": html("B")},
        clock=clock,
    )
    assert fetcher.get("/a") == "A"
    assert fetcher.get("/b") == "B"
    assert requested == ["/robots.txt", "/a", "/b"]
    assert clock.sleeps == [3.0, 3.0]  # before /a and before /b


def test_delay_has_a_floor():
    fetcher, _ = make_fetcher("https://site.example", {}, delay_s=0.1)
    assert fetcher.delay_s == 2.0


def test_disallowed_path_is_never_requested():
    fetcher, requested = make_fetcher("https://devjobs.at", {"/robots.txt": html(DEVJOBS_ROBOTS)})
    with pytest.raises(RobotsDisallowedError):
        fetcher.get("/jobs/search?page=2&technologies=python")
    assert requested == ["/robots.txt"]


def test_redirect_into_disallowed_path_is_refused():
    # Real devjobs.at behaviour: page 2 of a category redirects to /jobs/search?...
    redirect = httpx.Response(302, headers={"location": "/jobs/search?page=2&technologies=python"})
    fetcher, requested = make_fetcher(
        "https://devjobs.at",
        {"/robots.txt": html(DEVJOBS_ROBOTS), "/jobs/python?page=2": redirect},
    )
    with pytest.raises(RobotsDisallowedError):
        fetcher.get("/jobs/python?page=2")
    assert requested == ["/robots.txt", "/jobs/python?page=2"]


def test_allowed_redirect_is_followed():
    redirect = httpx.Response(301, headers={"location": "/jobs/python-wien-109166"})
    fetcher, _ = make_fetcher(
        "https://devjobs.at",
        {
            "/robots.txt": html(DEVJOBS_ROBOTS),
            "/jobs/python-wien": redirect,
            "/jobs/python-wien-109166": html("list"),
        },
    )
    assert fetcher.get("/jobs/python-wien") == "list"


def test_off_site_redirect_is_refused():
    redirect = httpx.Response(302, headers={"location": "https://elsewhere.example/x"})
    fetcher, _ = make_fetcher(
        "https://site.example", {"/robots.txt": html(ALLOW_ALL), "/a": redirect}
    )
    with pytest.raises(JobSourceError, match="off-site"):
        fetcher.get("/a")


def test_missing_robots_allows_everything_but_server_error_stops():
    fetcher, _ = make_fetcher("https://site.example", {"/a": html("A")})  # robots: 404
    assert fetcher.get("/a") == "A"

    broken, _ = make_fetcher(
        "https://site.example", {"/robots.txt": httpx.Response(503), "/a": html("A")}
    )
    with pytest.raises(JobSourceError, match=r"robots\.txt"):
        broken.get("/a")


def test_blocked_page_raises():
    fetcher, _ = make_fetcher(
        "https://site.example", {"/robots.txt": html(ALLOW_ALL), "/a": httpx.Response(403)}
    )
    with pytest.raises(JobSourceError, match="403"):
        fetcher.get("/a")


# --- schema.org JobPosting --------------------------------------------------------


def test_karriere_job_page_maps_to_posting():
    job = find_job_posting(fixture("karriere_job.html"))
    posting = to_posting(
        job, source="karriere", source_id="10000001", url="https://www.karriere.at/jobs/10000001"
    )
    assert posting.id == "karriere:10000001"
    assert posting.title == "Python Backend Developer (m/w/d)"
    assert posting.company == "Donau Data GmbH"
    assert posting.location == "Wien, Linz"
    assert posting.remote is None
    assert posting.employment_types == ["Full Time"]
    assert posting.posted_at == datetime(2026, 12, 14, 23, 0, tzinfo=UTC)
    assert posting.language.value == "de"
    assert "- Du entwickelst REST-APIs mit Python und FastAPI" in posting.description
    # recruiter contact details are removed, the salary stays
    assert "maria.muster" not in posting.description
    assert "Maria Muster" not in posting.description
    assert "0664" not in posting.description
    assert "EUR 4.200" in posting.description


def test_devjobs_job_page_in_graph_with_escaped_html():
    job = find_job_posting(fixture("devjobs_job.html"))
    posting = to_posting(job, source="devjobs", source_id="a" * 32, url="https://devjobs.at/job/x")
    assert posting.remote is True  # TELECOMMUTE
    assert posting.tags == ["Python", "Django", "AWS"]
    assert posting.location == "Wien"
    assert posting.description.startswith("You build our booking platform in Python.")
    assert "- Django and AWS" in posting.description
    assert "Jan Beispiel" not in posting.description and "+43" not in posting.description


def test_page_without_job_posting_raises():
    with pytest.raises(JobPageError):
        find_job_posting(fixture("devjobs_list.html"))  # only FAQ data


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Write to jobs@acme.example today", f"Write to {REDACTED} today"),
        ("Call +43 1 234 56 78.", f"Call {REDACTED}."),
        ("Telefon: 0664/1234567", f"Telefon: {REDACTED}"),
        ("Ihre Ansprechpartnerin - Eva Beispiel", f"Ihre Ansprechpartnerin: {REDACTED}"),
        (
            "Auf deine Bewerbung freut sich: Marlene Beispiel, Tel.: 01 234",
            f"Auf deine Bewerbung freut sich: {REDACTED}",
        ),
        (
            "We look forward to your application: Sam Example",
            f"We look forward to your application: {REDACTED}",
        ),
        ("Gehalt ab EUR 3.500 brutto, 38,5 Stunden", "Gehalt ab EUR 3.500 brutto, 38,5 Stunden"),
        ("Wir freuen uns auf dich!", "Wir freuen uns auf dich!"),
        ("Python 3.12 and 2+ years", "Python 3.12 and 2+ years"),
    ],
)
def test_redact_contacts(text, expected):
    assert redact_contacts(text) == expected


# --- Site scrapers -------------------------------------------------------------------


def karriere_routes(**extra) -> dict:
    job = fixture("karriere_job.html")
    routes = {
        "/robots.txt": html(ALLOW_ALL),
        "/jobs/python/wien": html(fixture("karriere_list.html")),
        "/jobs/10000001": html(job),
        "/jobs/10000002": html(job),
        "/jobs/10000003": html(job),
    }
    routes.update(extra)
    return routes


def test_karriere_reads_list_then_job_pages():
    fetcher, requested = make_fetcher("https://www.karriere.at", karriere_routes())
    postings = KarriereSource(["python/wien"], fetcher=fetcher).fetch()
    assert [p.source_id for p in postings] == ["10000001", "10000002", "10000003"]
    assert postings[0].url == "https://www.karriere.at/jobs/10000001"
    assert requested == [
        "/robots.txt",
        "/jobs/python/wien",
        "/jobs/10000001",
        "/jobs/10000002",
        "/jobs/10000003",
    ]


def test_known_jobs_are_not_requested_and_max_jobs_caps():
    fetcher, requested = make_fetcher("https://www.karriere.at", karriere_routes())
    source = KarriereSource(["python/wien"], fetcher=fetcher, max_jobs=1)
    postings = source.fetch(is_known=lambda job_id: job_id == "karriere:10000001")
    assert [p.source_id for p in postings] == ["10000002"]
    assert "/jobs/10000001" not in requested and "/jobs/10000003" not in requested


def test_pagination_stops_when_a_page_repeats():
    listing = fixture("karriere_list.html")
    fetcher, requested = make_fetcher(
        "https://www.karriere.at",
        karriere_routes(**{"/jobs/python/wien?page=2": html(listing)}),
    )
    KarriereSource(["python/wien"], pages=3, fetcher=fetcher).fetch()
    assert "/jobs/python/wien?page=3" not in requested


def test_list_page_without_links_means_layout_change():
    fetcher, _ = make_fetcher(
        "https://www.karriere.at", karriere_routes(**{"/jobs/python/wien": html("<html/>")})
    )
    with pytest.raises(JobSourceError, match="layout may have changed"):
        KarriereSource(["python/wien"], fetcher=fetcher).fetch()


def test_one_bad_job_page_is_skipped_but_all_bad_is_an_error():
    fetcher, _ = make_fetcher(
        "https://www.karriere.at", karriere_routes(**{"/jobs/10000002": html("<html/>")})
    )
    source = KarriereSource(["python/wien"], fetcher=fetcher)
    assert len(source.fetch()) == 2
    assert len(source.skipped) == 1 and "10000002" in source.skipped[0]

    broken = {f"/jobs/1000000{i}": html("<html/>") for i in (1, 2, 3)}
    fetcher, _ = make_fetcher("https://www.karriere.at", karriere_routes(**broken))
    with pytest.raises(JobSourceError, match="none of 3 job pages"):
        KarriereSource(["python/wien"], fetcher=fetcher).fetch()


def test_devjobs_reads_categories_and_ignores_the_search_link():
    job = fixture("devjobs_job.html")
    fetcher, requested = make_fetcher(
        "https://devjobs.at",
        {
            "/robots.txt": html(DEVJOBS_ROBOTS),
            "/jobs/python-wien": html(fixture("devjobs_list.html")),
            "/job/" + "a" * 32: html(job),
            "/job/" + "b" * 32: html(job),
        },
    )
    postings = DevjobsSource(["python-wien"], fetcher=fetcher).fetch()
    assert [p.id for p in postings] == ["devjobs:" + "a" * 32, "devjobs:" + "b" * 32]
    assert not any("search" in path for path in requested)

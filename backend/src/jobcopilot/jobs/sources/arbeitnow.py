"""Arbeitnow job board API: free and public, no key, 300 postings per page.

Terms (from the API's `meta.terms`): don't abuse it, link back to arbeitnow.com, and
ask before commercial use. So: few pages, a pause between them, credit in the README.
"""

import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import httpx

from jobcopilot.jobs.html import html_to_text
from jobcopilot.jobs.models import JobPosting
from jobcopilot.jobs.sources.base import USER_AGENT, JobSourceError

BASE_URL = "https://www.arbeitnow.com"
PATH = "/api/job-board-api"


def parse_job(item: dict[str, Any]) -> JobPosting:
    created = item.get("created_at")
    return JobPosting(
        source="arbeitnow",
        source_id=str(item["slug"]),
        title=html_to_text(str(item["title"])),
        company=str(item.get("company_name") or ""),
        location=str(item.get("location") or ""),
        remote=bool(item["remote"]) if item.get("remote") is not None else None,
        url=str(item["url"]),
        description=html_to_text(str(item.get("description") or "")),
        tags=[str(t) for t in item.get("tags") or []],
        employment_types=[str(t) for t in item.get("job_types") or []],
        posted_at=datetime.fromtimestamp(created, tz=UTC) if created else None,
    )


class ArbeitnowSource:
    name = "arbeitnow"

    def __init__(
        self,
        *,
        pages: int = 1,
        pause_s: float = 1.0,
        timeout_s: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.pages = pages
        self.pause_s = pause_s
        self._client = client or httpx.Client(
            base_url=BASE_URL, timeout=timeout_s, headers={"User-Agent": USER_AGENT}
        )

    def fetch(self, is_known: Callable[[str], bool] | None = None) -> list[JobPosting]:
        postings: list[JobPosting] = []
        for page in range(1, self.pages + 1):
            if page > 1 and self.pause_s:
                time.sleep(self.pause_s)
            payload = self._get(page)
            items = payload.get("data")
            if not isinstance(items, list):
                raise JobSourceError("Arbeitnow returned an unexpected payload (no 'data' list)")
            for item in items:
                try:
                    postings.append(parse_job(item))
                except (KeyError, TypeError, ValueError):
                    continue  # one malformed posting shouldn't sink the page
            if not (payload.get("links") or {}).get("next"):
                break
        return postings

    def _get(self, page: int) -> dict[str, Any]:
        try:
            response = self._client.get(PATH, params={"page": page})
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise JobSourceError(f"Arbeitnow request failed (page {page}): {exc}") from exc

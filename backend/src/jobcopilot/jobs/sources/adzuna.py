"""Adzuna search API (https://developer.adzuna.com). Needs a free app id and key.

Terms: results must credit Adzuna ("Jobs by Adzuna"). Descriptions are ~500-character
snippets, not the full posting, so fit scores on Adzuna jobs rest on less text.
"""

import time
from collections.abc import Callable
from datetime import datetime
from typing import Any

import httpx

from jobcopilot.jobs.html import html_to_text
from jobcopilot.jobs.models import JobPosting
from jobcopilot.jobs.sources.base import USER_AGENT, JobSourceError

BASE_URL = "https://api.adzuna.com"

_CONTRACT_LABELS = {
    "full_time": "Full Time",
    "part_time": "Part Time",
    "permanent": "Permanent",
    "contract": "Contract",
}


def _parse_datetime(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def parse_job(item: dict[str, Any]) -> JobPosting:
    company = (item.get("company") or {}).get("display_name") or ""
    location = (item.get("location") or {}).get("display_name") or ""
    types = [
        _CONTRACT_LABELS.get(str(value), str(value))
        for value in (item.get("contract_time"), item.get("contract_type"))
        if value
    ]
    category = (item.get("category") or {}).get("label")
    return JobPosting(
        source="adzuna",
        source_id=str(item["id"]),
        title=html_to_text(str(item["title"])),
        company=str(company),
        location=str(location),
        remote=None,
        url=str(item["redirect_url"]),
        description=html_to_text(str(item.get("description") or "")),
        tags=[str(category)] if category else [],
        employment_types=types,
        posted_at=_parse_datetime(item.get("created")),
    )


class AdzunaSource:
    name = "adzuna"

    def __init__(
        self,
        *,
        app_id: str,
        app_key: str,
        country: str = "de",
        what: str = "",
        where: str = "",
        pages: int = 1,
        results_per_page: int = 50,
        pause_s: float = 1.0,
        timeout_s: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.app_id = app_id
        self.app_key = app_key
        self.country = country
        self.what = what
        self.where = where
        self.pages = pages
        self.results_per_page = results_per_page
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
            items = payload.get("results")
            if not isinstance(items, list):
                raise JobSourceError("Adzuna returned an unexpected payload (no 'results' list)")
            for item in items:
                try:
                    postings.append(parse_job(item))
                except (KeyError, TypeError, ValueError):
                    continue
            if len(items) < self.results_per_page:
                break
        return postings

    def _get(self, page: int) -> dict[str, Any]:
        params: dict[str, str | int] = {
            "app_id": self.app_id,
            "app_key": self.app_key,
            "results_per_page": self.results_per_page,
            "content-type": "application/json",
        }
        if self.what:
            params["what"] = self.what
        if self.where:
            params["where"] = self.where
        path = f"/v1/api/jobs/{self.country}/search/{page}"
        try:
            response = self._client.get(path, params=params)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            # Never echo the URL: it carries the API key.
            raise JobSourceError(
                f"Adzuna request failed (page {page}): HTTP {exc.response.status_code}"
            ) from None
        except (httpx.HTTPError, ValueError) as exc:
            raise JobSourceError(
                f"Adzuna request failed (page {page}): {type(exc).__name__}"
            ) from None

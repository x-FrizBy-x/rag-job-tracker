"""devjobs.at: Austrian developer job board. Scraped politely (no public API).

robots.txt (checked 2026-12-19) allows category pages like /jobs/python-wien and job
pages /job/<id>, but disallows /jobs/search? and /api/. Page 2 of a category redirects
to /jobs/search?..., so only the first page (15 jobs) of each category is read; use
several categories for more. The fetcher refuses the redirect anyway.
"""

import re

from jobcopilot.jobs.sources.polite import PoliteFetcher
from jobcopilot.jobs.sources.scraper import ScraperSource

BASE_URL = "https://devjobs.at"


class DevjobsSource(ScraperSource):
    name = "devjobs"
    link_pattern = re.compile(r"href=\"(?:https://devjobs\.at)?/job/([0-9a-f]{20,})\"")

    def __init__(
        self,
        categories: list[str],
        *,
        max_jobs: int = 30,
        fetcher: PoliteFetcher | None = None,
        delay_s: float = 3.0,
        timeout_s: float = 30.0,
    ) -> None:
        super().__init__(
            fetcher or PoliteFetcher(BASE_URL, delay_s=delay_s, timeout_s=timeout_s),
            max_jobs=max_jobs,
        )
        self.categories = [c.strip("/ ") for c in categories if c.strip("/ ")]

    def list_paths(self) -> list[str]:
        return [f"/jobs/{category}" for category in self.categories]

    def job_url(self, job_id: str) -> str:
        return f"{BASE_URL}/job/{job_id}"

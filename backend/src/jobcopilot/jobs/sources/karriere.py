"""karriere.at: Austria's largest job board. Scraped politely (no public API).

robots.txt allows all paths for generic clients (checked 2026-12-19). Search pages look
like /jobs/<keyword>/<location>?page=N with 15 jobs each; every job page carries a
schema.org JobPosting.
"""

import re

from jobcopilot.jobs.sources.polite import PoliteFetcher
from jobcopilot.jobs.sources.scraper import ScraperSource

BASE_URL = "https://www.karriere.at"


class KarriereSource(ScraperSource):
    name = "karriere"
    link_pattern = re.compile(r"https://www\.karriere\.at/jobs/(\d{6,})\b")

    def __init__(
        self,
        searches: list[str],
        *,
        pages: int = 1,
        max_jobs: int = 30,
        fetcher: PoliteFetcher | None = None,
        delay_s: float = 3.0,
        timeout_s: float = 30.0,
    ) -> None:
        super().__init__(
            fetcher or PoliteFetcher(BASE_URL, delay_s=delay_s, timeout_s=timeout_s),
            max_jobs=max_jobs,
        )
        self.searches = [s.strip("/ ") for s in searches if s.strip("/ ")]
        self.pages = pages

    def list_paths(self) -> list[str]:
        return [
            f"/jobs/{search}" + (f"?page={page}" if page > 1 else "")
            for search in self.searches
            for page in range(1, self.pages + 1)
        ]

    def job_url(self, job_id: str) -> str:
        return f"{BASE_URL}/jobs/{job_id}"

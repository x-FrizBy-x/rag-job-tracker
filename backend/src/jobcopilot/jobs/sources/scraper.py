"""Shared flow for scrapers of public job-listing pages.

list pages -> job ids -> skip ids already stored -> cap at `max_jobs` -> job pages ->
schema.org JobPosting -> JobPosting. Skipping stored ids before requesting their pages
keeps repeat runs to a few requests.
"""

import re
from collections.abc import Callable

from jobcopilot.jobs.models import JobPosting
from jobcopilot.jobs.sources.base import JobSourceError
from jobcopilot.jobs.sources.jsonld import JobPageError, find_job_posting, to_posting
from jobcopilot.jobs.sources.polite import PoliteFetcher, RobotsDisallowedError

IsKnown = Callable[[str], bool]


class ScraperSource:
    """Subclasses set `name` and `link_pattern` and implement `list_paths` / `job_url`."""

    name: str
    link_pattern: re.Pattern[str]  # group 1 is the job id

    def __init__(self, fetcher: PoliteFetcher, *, max_jobs: int = 30) -> None:
        self.fetcher = fetcher
        self.max_jobs = max_jobs
        self.skipped: list[str] = []  # why individual job pages were skipped, for the CLI

    def list_paths(self) -> list[str]:
        raise NotImplementedError

    def job_url(self, job_id: str) -> str:
        raise NotImplementedError

    def fetch(self, is_known: IsKnown | None = None) -> list[JobPosting]:
        is_known = is_known or (lambda _id: False)
        self.skipped = []
        ids = self._collect_ids()
        new_ids = [i for i in ids if not is_known(f"{self.name}:{i}")][: self.max_jobs]

        postings: list[JobPosting] = []
        for job_id in new_ids:
            url = self.job_url(job_id)
            try:
                job = find_job_posting(self.fetcher.get(url))
                postings.append(to_posting(job, source=self.name, source_id=job_id, url=url))
            except RobotsDisallowedError:
                raise
            except (JobSourceError, JobPageError) as exc:
                self.skipped.append(f"{url}: {exc}")
        if new_ids and not postings:
            raise JobSourceError(
                f"{self.name}: none of {len(new_ids)} job pages could be read; the site "
                f"layout may have changed (first error: {self.skipped[0]})"
            )
        return postings

    def _collect_ids(self) -> list[str]:
        ids: list[str] = []
        for path in self.list_paths():
            page_ids = self.link_pattern.findall(self.fetcher.get(path))
            if not page_ids:
                raise JobSourceError(
                    f"{self.name}: no job links on {path}; the site layout may have changed "
                    "or the search has no results"
                )
            fresh = [i for i in dict.fromkeys(page_ids) if i not in ids]
            if not fresh:
                break  # past the last page: the site repeats the final page
            ids += fresh
        return ids

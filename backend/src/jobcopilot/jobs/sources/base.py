"""Job source interface: official APIs first, polite scrapers of public pages second."""

from collections.abc import Callable
from typing import Protocol

from jobcopilot.jobs.models import JobPosting

# Generic client name: no personal details go to job sources.
USER_AGENT = "jobcopilot/0.1 (personal job search tool)"


class JobSourceError(RuntimeError):
    pass


class JobSource(Protocol):
    name: str

    def fetch(self, is_known: Callable[[str], bool] | None = None) -> list[JobPosting]:
        """Fetch postings. `is_known(posting_id)` lets a source skip requests for
        postings already stored; API sources that get whole pages may ignore it."""
        ...

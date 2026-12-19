"""Job source interface. Only official APIs or RSS feeds whose terms allow it."""

from typing import Protocol

from jobcopilot.jobs.models import JobPosting

# Generic client name: no personal details go to job sources.
USER_AGENT = "jobcopilot/0.1 (personal job search tool)"


class JobSourceError(RuntimeError):
    pass


class JobSource(Protocol):
    name: str

    def fetch(self) -> list[JobPosting]: ...

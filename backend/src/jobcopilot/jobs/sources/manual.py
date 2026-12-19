"""Manual fallback: a link plus the posting text pasted by hand. Nothing is fetched."""

import hashlib
from datetime import UTC, datetime

from jobcopilot.jobs.models import JobPosting


def manual_posting(
    *,
    url: str,
    title: str,
    company: str,
    description: str,
    location: str = "",
    remote: bool | None = None,
    posted_at: datetime | None = None,
) -> JobPosting:
    """The same link always gets the same id, so pasting it twice is caught."""
    source_id = hashlib.sha256(url.strip().encode("utf-8")).hexdigest()[:16]
    return JobPosting(
        source="manual",
        source_id=source_id,
        title=title.strip(),
        company=company.strip(),
        location=location.strip(),
        remote=remote,
        url=url.strip(),
        description=description.strip(),
        posted_at=posted_at or datetime.now(UTC),
    )

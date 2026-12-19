"""Read schema.org `JobPosting` data from a job page.

Job boards embed it (as JSON-LD) for Google for Jobs, so it is the most stable thing to
parse: CSS classes change with every redesign, the schema doesn't.
"""

import html as html_lib
import json
import re
from datetime import UTC, datetime
from typing import Any

from jobcopilot.jobs.html import html_to_text
from jobcopilot.jobs.models import JobPosting

_JSONLD = re.compile(
    r"<script[^>]*type=[\"']application/ld\+json[\"'][^>]*>(.*?)</script>", re.S | re.I
)
_EMPLOYMENT = {
    "FULL_TIME": "Full Time",
    "PART_TIME": "Part Time",
    "CONTRACTOR": "Contract",
    "TEMPORARY": "Temporary",
    "INTERN": "Internship",
    "VOLUNTEER": "Volunteer",
    "PER_DIEM": "Per Diem",
}

# Recruiter contact details are personal data and not needed for ranking.
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE_INTL = re.compile(r"(?<![\w+])(?:\+|00)\d{2}[\d \t/().-]{6,}\d")
_PHONE_LABELLED = re.compile(
    r"(?i)\b(tel\.?|telefon|phone|mobil|mobile)(\s*:?\s*)[\d+(][\d \t/().-]{5,}\d"
)
_CONTACT_LINE = re.compile(
    r"(?im)^((?:ihr(?:e)?\s+)?ansprechpartner\w*(?::in)?|kontakt(?:person)?|"
    r"(?:your\s+)?contact(?:\s+person)?|recruiter(?:in)?)\s*[:\-\u2013]\s*\S.*$"
)
# "Auf deine Bewerbung freut sich: Eva Beispiel" / "We look forward to ...: Eva Beispiel"
_SIGN_OFF_LINE = re.compile(
    r"(?im)^(.*?\b(?:freu(?:t|en) sich|look(?:s)? forward to)\b[^:\n]*):\s*\S.*$"
)
REDACTED = "[removed]"


class JobPageError(ValueError):
    """The page has no usable JobPosting data (layout change or not a job page)."""


def redact_contacts(text: str) -> str:
    text = _EMAIL.sub(REDACTED, text)
    text = _PHONE_LABELLED.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", text)
    text = _PHONE_INTL.sub(REDACTED, text)
    text = _CONTACT_LINE.sub(lambda m: f"{m.group(1)}: {REDACTED}", text)
    return _SIGN_OFF_LINE.sub(lambda m: f"{m.group(1)}: {REDACTED}", text)


def find_job_posting(page: str) -> dict[str, Any]:
    for match in _JSONLD.finditer(page):
        try:
            data = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        for item in _items(data):
            if _is_job_posting(item):
                return item
    raise JobPageError("no schema.org JobPosting on the page")


def _items(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, list):
        return [d for d in data if isinstance(d, dict)]
    if isinstance(data, dict):
        graph = data.get("@graph")
        return [d for d in graph if isinstance(d, dict)] if isinstance(graph, list) else [data]
    return []


def _is_job_posting(item: dict[str, Any]) -> bool:
    kind = item.get("@type")
    return kind == "JobPosting" or (isinstance(kind, list) and "JobPosting" in kind)


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _name(value: Any) -> str:
    if isinstance(value, dict):
        return str(value.get("name") or "")
    return str(value or "")


def _location(job: dict[str, Any]) -> str:
    places: list[str] = []
    for place in _as_list(job.get("jobLocation")):
        address = place.get("address") if isinstance(place, dict) else None
        if isinstance(address, dict):
            locality = address.get("addressLocality") or address.get("addressRegion")
        else:
            locality = address
        if locality and str(locality) not in places:
            places.append(str(locality))
    return ", ".join(places)


def _posted_at(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _description(value: Any) -> str:
    raw = str(value or "")
    if "&lt;" in raw and "<" not in raw:  # HTML that was entity-escaped once more
        raw = html_lib.unescape(raw)
    return redact_contacts(html_to_text(raw))


def to_posting(job: dict[str, Any], *, source: str, source_id: str, url: str) -> JobPosting:
    title = html_to_text(str(job.get("title") or ""))
    if not title:
        raise JobPageError("JobPosting has no title")
    remote = True if job.get("jobLocationType") == "TELECOMMUTE" else None
    employment = [
        _EMPLOYMENT.get(str(t).upper(), str(t).replace("_", " ").title())
        for t in _as_list(job.get("employmentType"))
    ]
    skills = [str(s) for s in _as_list(job.get("skills")) if isinstance(s, str | int)]
    return JobPosting(
        source=source,
        source_id=source_id,
        title=title,
        company=_name(job.get("hiringOrganization")),
        location=_location(job),
        remote=remote,
        url=url,
        description=_description(job.get("description")),
        tags=skills,
        employment_types=employment,
        posted_at=_posted_at(job.get("datePosted")),
    )

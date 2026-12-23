"""Hard-rule filters: plain, deterministic code, configured in YAML.

A posting that breaks any rule is dropped before ranking. Every rule that fails adds a
reason ("rule: detail"), so you can see why a job was dropped and tune the config.
"""

import re
from collections.abc import Iterable
from datetime import datetime, timedelta
from functools import cached_property
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from jobcopilot.jobs.models import JobPosting
from jobcopilot.models import Language


class FilterConfigError(ValueError):
    pass


def _phrase_pattern(phrases: Iterable[str]) -> re.Pattern[str] | None:
    """Case-insensitive whole-word match for any phrase. Works for 'next.js' and 'c#'."""
    alternatives = [re.escape(p.strip()) for p in phrases if p.strip()]
    if not alternatives:
        return None
    return re.compile(rf"(?<!\w)(?:{'|'.join(alternatives)})(?!\w)", re.IGNORECASE)


class FilterConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    locations: list[str] = Field(
        default_factory=list,
        description="Allowed locations (substring, case-insensitive). Empty allows any.",
    )
    remote_ok: bool = Field(
        default=True, description="Remote postings pass the location rule wherever they are."
    )
    source_locations: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Extra location text per source, for sources that give only the town "
            "(e.g. karriere: Austria). The location rule matches against both."
        ),
    )
    languages: list[Language] = Field(default_factory=lambda: list(Language))
    max_age_days: int | None = Field(default=None, ge=1)
    exclude_title: list[str] = Field(
        default_factory=list, description="Drop postings whose title contains any phrase."
    )
    exclude_employment_types: list[str] = Field(
        default_factory=list, description="Drop postings with any of these types (substring)."
    )
    require_any: list[str] = Field(
        default_factory=list,
        description="Keep only postings mentioning one of these in title, tags or text.",
    )

    @cached_property
    def _exclude_title_re(self) -> re.Pattern[str] | None:
        return _phrase_pattern(self.exclude_title)

    @cached_property
    def _require_re(self) -> re.Pattern[str] | None:
        return _phrase_pattern(self.require_any)

    def check(self, posting: JobPosting, now: datetime) -> list[str]:
        """Reasons the posting fails. An empty list means it passes."""
        reasons: list[str] = []

        if self.locations and not (self.remote_ok and posting.remote):
            extra = self.source_locations.get(posting.source, "")
            location = f"{posting.location} {extra}".lower()
            if not any(allowed.lower() in location for allowed in self.locations):
                reasons.append(f"location: '{posting.location or 'unknown'}' not allowed")

        if posting.language not in self.languages:
            reasons.append(f"language: {posting.language}")

        if self.max_age_days and posting.posted_at:
            age = now - posting.posted_at
            if age > timedelta(days=self.max_age_days):
                reasons.append(f"age: posted {age.days} days ago")

        if self._exclude_title_re and (match := self._exclude_title_re.search(posting.title)):
            reasons.append(f"title: contains '{match.group(0).lower()}'")

        excluded_types = [t.lower() for t in self.exclude_employment_types]
        for job_type in posting.employment_types:
            if any(excluded in job_type.lower() for excluded in excluded_types):
                reasons.append(f"employment type: {job_type}")
                break

        if self._require_re:
            text = "\n".join([posting.title, " ".join(posting.tags), posting.description])
            if not self._require_re.search(text):
                reasons.append("keywords: none of the required keywords")

        return reasons


def load_filter_config(path: Path) -> FilterConfig:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except OSError as exc:
        raise FilterConfigError(f"cannot read job filters {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise FilterConfigError(f"{path}: invalid YAML: {exc}") from exc
    try:
        return FilterConfig.model_validate(data)
    except ValidationError as exc:
        raise FilterConfigError(f"{path}: {exc}") from exc


def reason_rule(reason: str) -> str:
    """'location: ...' -> 'location', for counting why postings were dropped."""
    return reason.split(":", 1)[0]

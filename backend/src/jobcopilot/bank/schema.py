"""Schema of the experience bank YAML files.

A bank is a directory of `*.yaml` files. Each file may contain any of the top-level
sections below; sections from all files are merged. Text fields accept either a
plain string (in the file's `language`) or a mapping of language to text:

    text: Built the order API in FastAPI
    text: {en: Built the order API in FastAPI, de: Bestell-API mit FastAPI entwickelt}

Leaving `tracks` empty means the fact applies to every CV version.
"""

import re

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from jobcopilot.models import Language, Track

LocalizedText = str | dict[Language, str]

_YEAR_MONTH = re.compile(r"^\d{4}(-(0[1-9]|1[0-2]))?$")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _check_period(value: str | int | None) -> str | None:
    if value is None:
        return None
    value = str(value)
    if value.lower() == "present":
        return None
    if not _YEAR_MONTH.match(value):
        raise ValueError(f"expected YYYY or YYYY-MM, got {value!r}")
    return value


class Bullet(_Strict):
    text: LocalizedText
    skills: list[str] = Field(default_factory=list)
    tracks: list[Track] | None = Field(
        default=None, description="Overrides the tracks of the enclosing role or project."
    )


class _Dated(_Strict):
    start: str | None = None
    end: str | None = None

    @field_validator("start", "end", mode="before")
    @classmethod
    def _period(cls, value: str | int | None) -> str | None:
        return _check_period(value)


class Role(_Dated):
    id: str
    title: LocalizedText
    organisation: str
    location: str | None = None
    tracks: list[Track] = Field(default_factory=list)
    bullets: list[Bullet] = Field(default_factory=list)


class Project(_Dated):
    id: str
    name: str
    url: str | None = None
    summary: LocalizedText | None = None
    skills: list[str] = Field(default_factory=list)
    tracks: list[Track] = Field(default_factory=list)
    bullets: list[Bullet] = Field(default_factory=list)


class Education(_Dated):
    id: str
    degree: LocalizedText
    institution: str
    details: list[Bullet] = Field(default_factory=list)
    tracks: list[Track] = Field(default_factory=list)


class Skill(_Strict):
    name: str
    level: str | None = None
    evidence: LocalizedText | None = Field(
        default=None, description="Short note on where the skill was used."
    )
    tracks: list[Track] = Field(default_factory=list)


class BankFile(_Strict):
    """One YAML file of the experience bank."""

    language: Language = Field(
        default=Language.EN, description="Language of plain-string text fields in this file."
    )
    roles: list[Role] = Field(default_factory=list)
    projects: list[Project] = Field(default_factory=list)
    education: list[Education] = Field(default_factory=list)
    skills: list[Skill] = Field(default_factory=list)


class ExperienceBank(BaseModel):
    """All bank files merged. Plain strings are already resolved to `{language: text}`."""

    roles: list[Role] = Field(default_factory=list)
    projects: list[Project] = Field(default_factory=list)
    education: list[Education] = Field(default_factory=list)
    skills: list[Skill] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_ids(self) -> "ExperienceBank":
        seen: set[str] = set()
        ids = [r.id for r in self.roles] + [p.id for p in self.projects]
        ids += [e.id for e in self.education] + [f"skill:{s.name.lower()}" for s in self.skills]
        for item_id in ids:
            if item_id in seen:
                raise ValueError(f"duplicate id in experience bank: {item_id!r}")
            seen.add(item_id)
        return self

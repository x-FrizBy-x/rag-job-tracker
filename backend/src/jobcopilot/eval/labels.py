"""Hand labels for the ranking evaluation (precision@10).

Labels are personal data, so they live in a gitignored JSON-lines file
(`LABELS_PATH`, default `data/eval/labels.jsonl`). Every save appends one line; when a
posting is labelled twice, the last line wins. The file is append-only, so a crash or
Ctrl+C mid-session never loses earlier labels.
"""

import json
from datetime import datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError


class Relevance(StrEnum):
    """Would I apply? `maybe` lets the eval try a strict and a lenient cut."""

    YES = "yes"
    MAYBE = "maybe"
    NO = "no"


class JobLabel(BaseModel):
    job_id: str
    relevance: Relevance
    labelled_at: datetime
    # Title and company make the file readable on its own; the eval joins on job_id.
    title: str = ""
    company: str = ""
    note: str | None = Field(default=None, description="Optional reason, e.g. 'needs C#'.")


class LabelFileError(ValueError):
    """The labels file exists but cannot be read."""


class LabelStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._labels: dict[str, JobLabel] = {}
        if path.exists():
            self._load()

    def _load(self) -> None:
        for number, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                label = JobLabel.model_validate_json(line)
            except ValidationError as exc:
                raise LabelFileError(f"{self.path}, line {number}: {exc}") from exc
            self._labels[label.job_id] = label

    def get(self, job_id: str) -> JobLabel | None:
        return self._labels.get(job_id)

    def all(self) -> list[JobLabel]:
        return list(self._labels.values())

    def __len__(self) -> int:
        return len(self._labels)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._labels

    def save(self, label: JobLabel) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(label.model_dump(mode="json"), ensure_ascii=False) + "\n")
        self._labels[label.job_id] = label

    def counts(self) -> dict[Relevance, int]:
        counts = dict.fromkeys(Relevance, 0)
        for label in self._labels.values():
            counts[label.relevance] += 1
        return counts

"""Load and merge experience bank YAML files."""

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from jobcopilot.bank.schema import BankFile, ExperienceBank
from jobcopilot.models import Language

# Fields typed as LocalizedText in the schema.
_LOCALIZED_FIELDS = {"text", "title", "summary", "degree", "evidence"}


class BankError(ValueError):
    """The experience bank is missing or invalid."""


def _localize(node: Any, language: Language) -> Any:
    """Turn every plain-string localized field into `{language: text}`."""
    if isinstance(node, list):
        return [_localize(item, language) for item in node]
    if isinstance(node, dict):
        out: dict[Any, Any] = {}
        for key, value in node.items():
            if key in _LOCALIZED_FIELDS and isinstance(value, str):
                out[key] = {language: value}
            else:
                out[key] = _localize(value, language)
        return out
    return node


def parse_bank_file(raw: Any, source: str = "<string>") -> BankFile:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise BankError(f"{source}: top level must be a mapping")
    try:
        return BankFile.model_validate(raw)
    except ValidationError as exc:
        raise BankError(f"{source}: {exc}") from exc


def merge_bank_files(files: list[BankFile]) -> ExperienceBank:
    merged: dict[str, list[Any]] = {"roles": [], "projects": [], "education": [], "skills": []}
    for bank_file in files:
        data = _localize(bank_file.model_dump(exclude={"language"}), bank_file.language)
        for section in merged:
            merged[section].extend(data[section])
    try:
        return ExperienceBank.model_validate(merged)
    except ValidationError as exc:
        raise BankError(str(exc)) from exc


def load_bank(path: Path) -> ExperienceBank:
    """Load a single YAML file or every `*.yaml` / `*.yml` file in a directory."""
    if path.is_dir():
        files = sorted([*path.glob("*.yaml"), *path.glob("*.yml")])
    elif path.is_file():
        files = [path]
    else:
        raise BankError(f"experience bank not found: {path}")
    if not files:
        raise BankError(f"no YAML files in experience bank directory: {path}")

    parsed = []
    for file in files:
        try:
            raw = yaml.safe_load(file.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise BankError(f"{file.name}: invalid YAML: {exc}") from exc
        parsed.append(parse_bank_file(raw, source=file.name))
    return merge_bank_files(parsed)

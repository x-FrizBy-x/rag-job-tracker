from pathlib import Path

import pytest

from jobcopilot.bank import BankError, load_bank
from jobcopilot.bank.loader import merge_bank_files, parse_bank_file
from jobcopilot.models import Language


def test_sample_bank_loads(sample_bank):
    assert {r.id for r in sample_bank.roles} == {"nordwind-backend", "pixelhaus-frontend"}
    assert len(sample_bank.projects) == 3
    assert sample_bank.skills


def test_plain_strings_take_the_file_language():
    bank = merge_bank_files(
        [
            parse_bank_file(
                {
                    "language": "de",
                    "roles": [
                        {
                            "id": "r1",
                            "title": "Entwickler",
                            "organisation": "Firma",
                            "bullets": [{"text": "API gebaut"}],
                        }
                    ],
                }
            )
        ]
    )
    role = bank.roles[0]
    assert role.title == {Language.DE: "Entwickler"}
    assert role.bullets[0].text == {Language.DE: "API gebaut"}


def test_sections_merge_across_files(tmp_path: Path):
    (tmp_path / "a.yaml").write_text("skills: [{name: Python}]", encoding="utf-8")
    (tmp_path / "b.yml").write_text("skills: [{name: React}]", encoding="utf-8")
    bank = load_bank(tmp_path)
    assert [s.name for s in bank.skills] == ["Python", "React"]


def test_duplicate_ids_are_rejected(tmp_path: Path):
    role = "{id: same, title: Dev, organisation: X}"
    (tmp_path / "a.yaml").write_text(f"roles: [{role}]", encoding="utf-8")
    (tmp_path / "b.yaml").write_text(f"roles: [{role}]", encoding="utf-8")
    with pytest.raises(BankError, match="duplicate id"):
        load_bank(tmp_path)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("roles: [{id: r, title: T, organisation: O, colour: red}]", "colour"),
        ("roles: [{id: r, title: T, organisation: O, start: 2023-13}]", "YYYY"),
        ("roles: [{id: r, title: T, organisation: O, tracks: [devops]}]", "tracks"),
        ("- just a list", "mapping"),
        ("roles: [unclosed", "invalid YAML"),
    ],
)
def test_invalid_files_name_the_problem(tmp_path: Path, content: str, message: str):
    (tmp_path / "bank.yaml").write_text(content, encoding="utf-8")
    with pytest.raises(BankError, match=message):
        load_bank(tmp_path)


def test_missing_or_empty_bank(tmp_path: Path):
    with pytest.raises(BankError, match="not found"):
        load_bank(tmp_path / "nope")
    with pytest.raises(BankError, match="no YAML files"):
        load_bank(tmp_path)


def test_present_end_date_means_ongoing():
    bank_file = parse_bank_file(
        {"roles": [{"id": "r", "title": "T", "organisation": "O", "start": 2020, "end": "present"}]}
    )
    assert bank_file.roles[0].start == "2020"
    assert bank_file.roles[0].end is None

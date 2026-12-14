from pathlib import Path

import pytest

from jobcopilot.bank import load_bank
from jobcopilot.bank.schema import ExperienceBank
from tests.fakes import HashingEmbedder

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLES = REPO_ROOT / "data" / "samples"


@pytest.fixture
def sample_bank() -> ExperienceBank:
    return load_bank(SAMPLES / "experience_bank")


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder()


@pytest.fixture
def postings_dir() -> Path:
    return SAMPLES / "postings"

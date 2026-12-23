import uuid
from pathlib import Path
from urllib.parse import quote

import psycopg
import pytest
from alembic import command
from alembic.config import Config

from jobcopilot.bank import load_bank
from jobcopilot.bank.schema import ExperienceBank
from jobcopilot.config import Settings, get_settings, psycopg_url
from tests.fakes import HashingEmbedder

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLES = REPO_ROOT / "data" / "samples"


@pytest.fixture(autouse=True)
def _ignore_dotenv(monkeypatch):
    """Tests see code defaults and their own env vars, never the developer's .env."""
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def sample_bank() -> ExperienceBank:
    return load_bank(SAMPLES / "experience_bank")


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder()


@pytest.fixture
def postings_dir() -> Path:
    return SAMPLES / "postings"


@pytest.fixture
def database_url(monkeypatch):
    base_url = psycopg_url(get_settings().database_url)
    try:
        admin = psycopg.connect(base_url, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("Postgres is not reachable (docker compose up -d)")

    schema = f"test_{uuid.uuid4().hex[:12]}"
    admin.execute(f'CREATE SCHEMA "{schema}"')
    separator = "&" if "?" in base_url else "?"
    url = f"{base_url}{separator}options={quote(f'-csearch_path={schema},public')}"

    monkeypatch.setenv("DATABASE_URL", url)
    get_settings.cache_clear()
    command.upgrade(Config(str(REPO_ROOT / "backend" / "alembic.ini")), "head")
    yield url

    get_settings.cache_clear()
    admin.execute(f'DROP SCHEMA "{schema}" CASCADE')
    admin.close()

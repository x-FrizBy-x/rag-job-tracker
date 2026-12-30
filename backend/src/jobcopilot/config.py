"""Settings loaded from environment variables / `.env`."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(REPO_ROOT / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "postgresql://copilot:copilot@localhost:5432/copilot"

    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "bge-m3"
    embedding_dim: int = 1024
    embedding_timeout_s: float = 120.0

    # Text generation (fit reasons now, the tailoring pipeline later). num_ctx is the
    # context window Ollama allocates; a small one keeps more of the model on the GPU.
    llm_model: str = "qwen3.5:9b"
    llm_timeout_s: float = 300.0
    llm_num_ctx: int = Field(default=8192, ge=2048)

    # Relative paths are resolved against the repository root.
    experience_bank_path: Path = Path("data/samples/experience_bank")

    # CV picker: below this score margin between the top two tracks the choice is
    # reported as low-confidence.
    picker_min_margin: float = 0.01

    # Job sources. Arbeitnow needs no key; Adzuna runs only when both keys are set.
    http_timeout_s: float = 30.0
    arbeitnow_pages: int = Field(default=1, ge=1, le=10)
    adzuna_app_id: str | None = None
    adzuna_app_key: SecretStr | None = None
    adzuna_country: str = "de"
    adzuna_what: str = ""
    adzuna_where: str = ""
    adzuna_pages: int = Field(default=1, ge=1, le=10)

    # Scrapers of public pages (see CLAUDE.md for the rules). Comma-separated searches;
    # a source runs only when it has at least one. karriere.at: "<keyword>/<location>",
    # e.g. "python/wien". devjobs.at: category slugs, e.g. "python-wien".
    karriere_searches: str = ""
    karriere_pages: int = Field(default=1, ge=1, le=5)
    devjobs_categories: str = ""
    scrape_delay_s: float = Field(default=3.0, ge=2.0)
    scrape_max_jobs: int = Field(default=30, ge=1, le=100)

    # Hard-rule filters (YAML) and duplicate thresholds (cosine similarity).
    job_filters_path: Path = Path("data/samples/job_filters.yaml")
    dedup_near_identical: float = 0.97
    dedup_same_role: float = 0.85

    # Hand labels for the ranking eval (personal data: keep it under data/, gitignored).
    labels_path: Path = Path("data/eval/labels.jsonl")

    @property
    def adzuna_enabled(self) -> bool:
        return bool(self.adzuna_app_id and self.adzuna_app_key)

    @property
    def karriere_search_list(self) -> list[str]:
        return _split(self.karriere_searches)

    @property
    def devjobs_category_list(self) -> list[str]:
        return _split(self.devjobs_categories)

    def default_sources(self) -> list[str]:
        names = ["arbeitnow"]
        if self.adzuna_enabled:
            names.append("adzuna")
        if self.karriere_search_list:
            names.append("karriere")
        if self.devjobs_category_list:
            names.append("devjobs")
        return names

    def resolved_bank_path(self) -> Path:
        return _resolve(self.experience_bank_path)

    def resolved_filters_path(self) -> Path:
        return _resolve(self.job_filters_path)

    def resolved_labels_path(self) -> Path:
        return _resolve(self.labels_path)


def _split(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


@lru_cache
def get_settings() -> Settings:
    return Settings()


def psycopg_url(url: str) -> str:
    """Strip a SQLAlchemy driver suffix so psycopg accepts the URL."""
    return url.replace("postgresql+psycopg://", "postgresql://", 1)


def sqlalchemy_url(url: str) -> str:
    """Make sure SQLAlchemy uses the psycopg 3 driver."""
    url = psycopg_url(url)
    if url.startswith("postgres://"):
        url = "postgresql://" + url.removeprefix("postgres://")
    return url.replace("postgresql://", "postgresql+psycopg://", 1)

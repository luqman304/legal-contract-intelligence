from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: SecretStr | None = None
    model: str = "claude-haiku-5-5"
    effort: str = "low"
    judge_model: str = "claude-sonnet-5-6"

    qdrant_url: str | None = None  # unset: Qdrant runs in-process, in memory
    # Off by default: dense vectors did not improve clause retrieval on the test set and need 300 MB more memory.
    use_dense: bool = False
    dense_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    data_dir: Path = Path("data")

    max_upload_mb: int = 8
    max_contract_chars: int = 300_000
    daily_budget_usd: float = 1.0
    requests_per_ip_per_hour: int = 30
    retention_hours: int = 24


@lru_cache
def get_settings() -> Settings:
    return Settings()

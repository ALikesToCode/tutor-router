"""Settings read from the environment (prefix ``TUTOR_``) or a local ``.env`` file."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_DOCS_DIR = PACKAGE_DIR / "data" / "docs"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TUTOR_", env_file=".env", extra="ignore")

    # Any OpenAI-compatible Chat Completions endpoint.
    llm_base_url: str | None = None
    llm_api_key: SecretStr | None = None
    llm_model: str | None = None
    llm_timeout_s: float = Field(default=120.0, gt=0)
    llm_temperature: float = Field(default=0.0, ge=0, le=2)
    llm_max_tokens: int = Field(default=1500, ge=64)

    # Router: below this rule confidence the LLM classifier decides.
    router_threshold: float = Field(default=0.8, ge=0, le=1)
    router_mode: str = Field(default="hybrid", pattern="^(rules|hybrid|llm)$")

    # Retry budget per question.
    max_attempts: int = Field(default=3, ge=1, le=6)

    # Code sandbox and math checker limits.
    sandbox_timeout_s: float = Field(default=5.0, gt=0, le=60)
    sandbox_memory_mb: int = Field(default=256, ge=64, le=4096)
    math_timeout_s: float = Field(default=20.0, gt=0, le=120)
    math_memory_mb: int = Field(default=1024, ge=256, le=8192)

    # Retrieval for the reading agent.
    docs_dir: Path = DEFAULT_DOCS_DIR
    retrieval_top_k: int = Field(default=4, ge=1, le=10)
    retrieval_min_score: float = Field(default=2.0, ge=0)

    log_level: str = "INFO"
    log_json: bool = True

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_base_url and self.llm_model and self.llm_api_key)

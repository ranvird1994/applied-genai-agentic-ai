"""Application configuration loaded from YAML and environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.exceptions import ConfigurationError


def _load_search_config() -> dict[str, Any]:
    config_path = (
        Path(__file__).resolve().parents[2] / "config" / "config.yaml"
    )
    try:
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError(
            "Unable to load search configuration"
        ) from exc

    if not isinstance(loaded, dict):
        raise ConfigurationError("Search configuration must be a mapping")
    search = loaded.get("search")
    if not isinstance(search, dict):
        raise ConfigurationError("Search configuration is missing")
    return search


class Settings(BaseSettings):
    """Environment-backed application settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = Field(default="Autonomous AI Research Agent", min_length=1)
    app_env: str = Field(
        default="development",
        pattern=r"^(development|test|staging|production)$",
    )
    app_host: str = Field(default="127.0.0.1", min_length=1)
    app_port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = Field(
        default="INFO",
        pattern=r"^(DEBUG|INFO|WARNING|ERROR|CRITICAL)$",
    )

    gemini_api_key: str | None = Field(default=None, repr=False)
    gemini_model: str = Field(default="gemini-3.5-flash-lite", min_length=1)
    gemini_model_options: str = Field(
        default=(
            "gemini-3.5-flash-lite,"
            "gemini-3.6-flash,"
            "gemini-3.8-flash"
        )
    )
    gemini_temperature: float = Field(default=0.2, ge=0.0, le=2.0)

    serper_api_key: str | None = Field(default=None, repr=False)
    search_provider: str = Field(
        default_factory=lambda: str(
            _load_search_config()["provider"]
        ),
        pattern=r"^serper$",
    )
    search_max_results: int = Field(
        default_factory=lambda: int(
            _load_search_config()["max_results"]
        ),
        ge=1,
        le=20,
    )
    search_timeout_seconds: float = Field(
        default_factory=lambda: float(
            _load_search_config()["timeout_seconds"]
        ),
        gt=0.0,
    )

    max_research_iterations: int = Field(default=5, ge=1, le=20)
    max_research_subquestions: int = Field(default=5, ge=1, le=20)
    max_sources_per_query: int = Field(default=5, ge=1, le=20)
    max_content_length: int = Field(default=100_000, ge=1)
    research_timeout_seconds: float = Field(default=120.0, gt=0.0)
    task_ttl_seconds: float = Field(default=3600.0, gt=0.0)
    task_cleanup_interval_seconds: float = Field(default=300.0, gt=0.0)
    gemini_input_cost_per_million: float = Field(default=0.0, ge=0.0)
    gemini_output_cost_per_million: float = Field(default=0.0, ge=0.0)
    langfuse_enabled: bool = Field(default=False)
    langfuse_public_key: str | None = Field(default=None, repr=False)
    langfuse_secret_key: str | None = Field(default=None, repr=False)
    langfuse_host: str = Field(default="https://cloud.langfuse.com")

    @field_validator(
        "gemini_api_key",
        "serper_api_key",
        "langfuse_public_key",
        "langfuse_secret_key",
    )
    @classmethod
    def normalize_optional_secrets(cls, value: str | None) -> str | None:
        """Treat whitespace-only secrets as unset."""
        if value is None or not value.strip():
            return None
        return value

    @property
    def available_gemini_models(self) -> list[str]:
        """Return configured model choices with the default first."""
        configured = [
            model.strip()
            for model in self.gemini_model_options.split(",")
            if model.strip()
        ]
        if self.gemini_model not in configured:
            configured.insert(0, self.gemini_model)
        return list(dict.fromkeys(configured))


@lru_cache
def get_settings() -> Settings:
    """Return cached settings loaded from environment variables."""
    return Settings()


def validate_research_configuration(settings: Settings) -> Settings:
    """Validate secrets required before starting a research task."""
    missing: list[str] = []
    if settings.gemini_api_key is None:
        missing.append("GEMINI_API_KEY")
    if settings.serper_api_key is None:
        missing.append("SERPER_API_KEY")

    if missing:
        raise ConfigurationError(
            "Missing required research configuration: " + ", ".join(missing)
        )

    return settings

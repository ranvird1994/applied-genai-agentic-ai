"""Tests for environment-backed configuration."""

import pytest
from pydantic import ValidationError

from app.core.config import Settings, validate_research_configuration
from app.core.exceptions import ConfigurationError


def test_settings_load_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_NAME", "Test Research Agent")
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("APP_PORT", "9000")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("GEMINI_MODEL", "test-model")
    monkeypatch.setenv("SERPER_API_KEY", "test-serper-key")
    monkeypatch.setenv("SEARCH_MAX_RESULTS", "8")

    settings = Settings(_env_file=None)

    assert settings.app_name == "Test Research Agent"
    assert settings.app_env == "test"
    assert settings.app_port == 9000
    assert settings.gemini_api_key == "test-gemini-key"
    assert settings.gemini_model == "test-model"
    assert settings.serper_api_key == "test-serper-key"
    assert settings.search_max_results == 8


def test_validate_research_configuration_requires_api_keys() -> None:
    settings = Settings(
        _env_file=None,
        gemini_api_key=None,
        serper_api_key=None,
    )

    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY.*SERPER_API_KEY"):
        validate_research_configuration(settings)


def test_validate_research_configuration_accepts_keys() -> None:
    settings = Settings(
        _env_file=None,
        gemini_api_key="gemini-key",
        serper_api_key="serper-key",
    )

    assert validate_research_configuration(settings) is settings


def test_invalid_numeric_configuration_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, search_max_results=0)


def test_search_defaults_load_from_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SEARCH_PROVIDER", raising=False)
    monkeypatch.delenv("SEARCH_MAX_RESULTS", raising=False)
    monkeypatch.delenv("SEARCH_TIMEOUT_SECONDS", raising=False)

    settings = Settings(_env_file=None)

    assert settings.search_provider == "serper"
    assert settings.search_max_results == 5
    assert settings.search_timeout_seconds == 30.0


def test_available_gemini_models_include_default() -> None:
    settings = Settings(
        _env_file=None,
        gemini_model="gemini-3.5-flash-lite",
        gemini_model_options="gemini-3.6-flash,gemini-3.8-flash",
    )

    assert settings.available_gemini_models == [
        "gemini-3.5-flash-lite",
        "gemini-3.6-flash",
        "gemini-3.8-flash",
    ]

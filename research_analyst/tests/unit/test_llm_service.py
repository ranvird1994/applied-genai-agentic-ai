"""Tests for the Gemini LLM service using mocked SDK responses."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from google.genai import errors
from pydantic import BaseModel

from app.core.config import Settings
from app.core.exceptions import (
    ConfigurationError,
    LLMResponseError,
    LLMServiceError,
    LLMTimeoutError,
)
from app.models.agent_outputs import ReportOutput
from app.services import llm_service
from app.services.llm_service import GeminiLLMService


class Result(BaseModel):
    answer: str


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        gemini_api_key="test-gemini-key",
        gemini_model="test-model",
        gemini_temperature=0.25,
    )


def _client_with(models: object) -> SimpleNamespace:
    return SimpleNamespace(aio=SimpleNamespace(models=models))


def test_initializes_client_with_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    client_factory = Mock(return_value=SimpleNamespace())
    monkeypatch.setattr(llm_service.genai, "Client", client_factory)

    GeminiLLMService(_settings())

    call_kwargs = client_factory.call_args.kwargs
    assert call_kwargs["api_key"] == "test-gemini-key"
    assert call_kwargs["http_options"].timeout == 120_000
    assert call_kwargs["http_options"].retry_options.attempts == 1


def test_missing_api_key_is_rejected() -> None:
    settings = Settings(
        _env_file=None,
        gemini_api_key=None,
    )

    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
        GeminiLLMService(settings)


def test_generate_text_uses_configured_model_and_temperature() -> None:
    response = SimpleNamespace(
        text="A mocked response",
        usage_metadata=SimpleNamespace(
            prompt_token_count=10,
            candidates_token_count=5,
            total_token_count=15,
        ),
    )
    generate_content = AsyncMock(return_value=response)
    client = _client_with(SimpleNamespace(generate_content=generate_content))
    service = GeminiLLMService(_settings(), client=client, max_retries=0)

    result = asyncio.run(
        service.generate_text(
            "Test prompt",
            temperature=0.7,
            timeout_seconds=2,
        )
    )

    assert result == "A mocked response"
    call_kwargs = generate_content.await_args.kwargs
    assert call_kwargs["model"] == "test-model"
    assert call_kwargs["contents"] == "Test prompt"
    assert call_kwargs["config"].temperature == 0.7
    assert call_kwargs["config"].http_options.timeout == 2_000
    usage = service.consume_usage_metadata()
    assert usage is not None
    assert usage.prompt_tokens == 10
    assert usage.completion_tokens == 5
    assert usage.total_tokens == 15


def test_generate_structured_validates_pydantic_response() -> None:
    response = SimpleNamespace(
        parsed={"answer": "validated"},
        text="",
        usage_metadata=None,
    )
    generate_content = AsyncMock(return_value=response)
    client = _client_with(SimpleNamespace(generate_content=generate_content))
    service = GeminiLLMService(_settings(), client=client, max_retries=0)

    result = asyncio.run(
        service.generate_structured("Test prompt", Result)
    )

    assert result == Result(answer="validated")
    config = generate_content.await_args.kwargs["config"]
    assert config.response_mime_type == "application/json"
    assert isinstance(config.response_schema, dict)
    assert config.response_schema["type"] == "object"
    assert "additionalProperties" not in config.response_schema
    assert "answer" in config.response_schema["properties"]


def test_gemini_schema_preserves_title_property() -> None:
    schema = GeminiLLMService._gemini_schema(ReportOutput)

    assert "title" in schema["properties"]
    assert "title" in schema["required"]
    assert "additionalProperties" not in schema


def test_generate_structured_falls_back_to_json_text() -> None:
    response = SimpleNamespace(
        parsed=None,
        text='{"answer": "from text"}',
        usage_metadata=None,
    )
    generate_content = AsyncMock(return_value=response)
    client = _client_with(SimpleNamespace(generate_content=generate_content))
    service = GeminiLLMService(_settings(), client=client, max_retries=0)

    result = asyncio.run(
        service.generate_structured("Test prompt", Result)
    )

    assert result == Result(answer="from text")


def test_retries_transient_server_error_with_bounded_backoff() -> None:
    response = SimpleNamespace(text="Recovered", usage_metadata=None)
    generate_content = AsyncMock(
        side_effect=[
            errors.ServerError(503, {"error": "temporary"}),
            response,
        ]
    )
    sleep = AsyncMock()
    client = _client_with(SimpleNamespace(generate_content=generate_content))
    service = GeminiLLMService(
        _settings(),
        client=client,
        max_retries=1,
        retry_base_seconds=0.25,
        max_backoff_seconds=1,
        sleep=sleep,
    )

    result = asyncio.run(service.generate_text("Test prompt"))

    assert result == "Recovered"
    assert generate_content.await_count == 2
    sleep.assert_awaited_once_with(0.25)


def test_authentication_error_is_not_retried() -> None:
    generate_content = AsyncMock(
        side_effect=errors.ClientError(401, {"error": "invalid key"})
    )
    client = _client_with(SimpleNamespace(generate_content=generate_content))
    service = GeminiLLMService(_settings(), client=client, max_retries=3)

    with pytest.raises(LLMServiceError, match="HTTP 401"):
        asyncio.run(service.generate_text("Test prompt"))

    assert generate_content.await_count == 1


def test_api_error_response_body_is_preserved() -> None:
    response_json = {
        "error": {
            "code": 400,
            "message": "Invalid request",
            "status": "INVALID_ARGUMENT",
        }
    }
    generate_content = AsyncMock(
        side_effect=errors.ClientError(400, response_json)
    )
    client = _client_with(SimpleNamespace(generate_content=generate_content))
    service = GeminiLLMService(_settings(), client=client, max_retries=0)

    with pytest.raises(LLMServiceError) as exc_info:
        asyncio.run(service.generate_text("Test prompt"))

    assert exc_info.value.response_json == response_json


def test_timeout_is_wrapped_without_retry() -> None:
    generate_content = AsyncMock(side_effect=TimeoutError)
    client = _client_with(SimpleNamespace(generate_content=generate_content))
    service = GeminiLLMService(_settings(), client=client, max_retries=0)

    with pytest.raises(LLMTimeoutError):
        asyncio.run(service.generate_text("Test prompt"))


def test_empty_response_is_rejected() -> None:
    response = SimpleNamespace(text=" ", usage_metadata=None)
    generate_content = AsyncMock(return_value=response)
    client = _client_with(SimpleNamespace(generate_content=generate_content))
    service = GeminiLLMService(_settings(), client=client, max_retries=0)

    with pytest.raises(LLMResponseError):
        asyncio.run(service.generate_text("Test prompt"))


def test_malformed_structured_response_is_rejected() -> None:
    response = SimpleNamespace(
        parsed=None,
        text='{"answer": ',
        usage_metadata=None,
    )
    generate_content = AsyncMock(return_value=response)
    client = _client_with(SimpleNamespace(generate_content=generate_content))
    service = GeminiLLMService(_settings(), client=client, max_retries=0)

    with pytest.raises(LLMResponseError):
        asyncio.run(
            service.generate_structured("Test prompt", Result)
        )

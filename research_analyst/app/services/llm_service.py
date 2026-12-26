"""Reusable asynchronous LLM service interface and Gemini implementation."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any, Protocol, TypeVar

import httpx
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ValidationError

from app.core.config import Settings
from app.core.exceptions import (
    ConfigurationError,
    LLMResponseError,
    LLMServiceError,
    LLMTimeoutError,
)
from app.evaluation.metrics import LLMUsageMetadata

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMService(Protocol):
    """LLM operations used by agents."""

    async def generate_text(
        self,
        prompt: str,
        *,
        temperature: float | None = None,
        timeout_seconds: float | None = None,
    ) -> str:
        """Generate a text response."""
        ...

    async def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        temperature: float | None = None,
        timeout_seconds: float | None = None,
    ) -> T:
        """Generate and validate a structured response."""
        ...

    def consume_usage_metadata(self) -> LLMUsageMetadata | None:
        """Consume accumulated provider usage metadata."""
        ...


class _AsyncModels(Protocol):
    async def generate_content(
        self,
        *,
        model: str,
        contents: str,
        config: types.GenerateContentConfig,
    ) -> types.GenerateContentResponse:
        """Generate a response."""
        ...


class _AsyncClient(Protocol):
    models: _AsyncModels


class GeminiClient(Protocol):
    """Minimal Google GenAI client interface used by the service."""

    aio: _AsyncClient


class GeminiLLMService:
    """Official Google GenAI SDK-backed asynchronous LLM service."""

    def __init__(
        self,
        settings: Settings,
        client: GeminiClient | None = None,
        *,
        timeout_seconds: float | None = None,
        max_retries: int = 3,
        retry_base_seconds: float = 1.0,
        max_backoff_seconds: float = 30.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if settings.gemini_api_key is None:
            raise ConfigurationError("GEMINI_API_KEY is required for Gemini LLM calls")
        if max_retries < 0 or max_retries > 5:
            raise ValueError("max_retries must be between 0 and 5")
        if retry_base_seconds < 0 or max_backoff_seconds < 0:
            raise ValueError("retry backoff values must be non-negative")

        self._settings = settings
        self._model = settings.gemini_model
        self._timeout_seconds = (
            settings.research_timeout_seconds
            if timeout_seconds is None
            else timeout_seconds
        )
        self._max_retries = max_retries
        self._retry_base_seconds = retry_base_seconds
        self._max_backoff_seconds = max_backoff_seconds
        self._sleep = sleep
        self._usage_metadata = LLMUsageMetadata()

        if client is not None:
            self._client = client
        else:
            timeout_ms = max(1, int(self._timeout_seconds * 1000))
            self._client = genai.Client(
                api_key=settings.gemini_api_key,
                http_options=types.HttpOptions(
                    timeout=timeout_ms,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )

    async def generate_text(
        self,
        prompt: str,
        *,
        temperature: float | None = None,
        timeout_seconds: float | None = None,
    ) -> str:
        """Generate a text response from Gemini."""
        timeout = self._resolve_timeout(timeout_seconds)
        config = self._build_config(temperature, timeout)
        response = await self._generate_with_retry(prompt, config, timeout)
        self._log_usage_metadata(response)

        try:
            text = response.text
        except (AttributeError, ValueError) as exc:
            raise LLMResponseError("Gemini returned no text response") from exc

        if not text or not text.strip():
            raise LLMResponseError("Gemini returned an empty text response")
        return text

    async def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        temperature: float | None = None,
        timeout_seconds: float | None = None,
    ) -> T:
        """Generate and validate a Pydantic-structured response."""
        timeout = self._resolve_timeout(timeout_seconds)
        config = self._build_config(
            temperature,
            timeout,
            response_mime_type="application/json",
            response_schema=schema,
        )
        response = await self._generate_with_retry(prompt, config, timeout)
        self._log_usage_metadata(response)

        parsed = getattr(response, "parsed", None)
        if parsed is not None:
            try:
                return schema.model_validate(parsed)
            except ValidationError as exc:
                raise LLMResponseError(
                    "Gemini structured response failed validation"
                ) from exc

        try:
            text = response.text
        except (AttributeError, ValueError) as exc:
            raise LLMResponseError(
                "Gemini returned no structured response"
            ) from exc

        if not text or not text.strip():
            raise LLMResponseError(
                "Gemini returned an empty structured response"
            )

        try:
            return schema.model_validate_json(text)
        except (ValidationError, TypeError, ValueError) as exc:
            raise LLMResponseError(
                "Gemini structured response failed validation"
            ) from exc

    async def _generate_with_retry(
        self,
        prompt: str,
        config: types.GenerateContentConfig,
        timeout: float,
    ) -> types.GenerateContentResponse:
        for attempt in range(self._max_retries + 1):
            try:
                return await asyncio.wait_for(
                    self._client.aio.models.generate_content(
                        model=self._model,
                        contents=prompt,
                        config=config,
                    ),
                    timeout=timeout,
                )
            except (TimeoutError, httpx.TimeoutException) as exc:
                if attempt >= self._max_retries:
                    raise LLMTimeoutError(
                        f"Gemini request timed out after {timeout:g} seconds"
                    ) from exc
                await self._wait_before_retry(attempt, "timeout")
            except errors.ServerError as exc:
                if attempt >= self._max_retries:
                    raise LLMServiceError(
                        f"Gemini server error (HTTP {exc.code})",
                        response_json=getattr(exc, "details", None),
                    ) from exc
                await self._wait_before_retry(attempt, f"HTTP {exc.code}")
            except errors.APIError as exc:
                if exc.code not in (408, 429):
                    raise LLMServiceError(
                        f"Gemini request failed (HTTP {exc.code})",
                        response_json=getattr(exc, "details", None),
                    ) from exc
                if attempt >= self._max_retries:
                    raise LLMServiceError(
                        f"Gemini request failed after retries (HTTP {exc.code})",
                        response_json=getattr(exc, "details", None),
                    ) from exc
                await self._wait_before_retry(attempt, f"HTTP {exc.code}")
            except Exception as exc:
                raise LLMServiceError(
                    f"Unexpected Gemini error: {type(exc).__name__}"
                ) from exc

        raise LLMServiceError("Gemini request failed")

    async def _wait_before_retry(self, attempt: int, reason: str) -> None:
        delay = min(
            self._retry_base_seconds * (2**attempt),
            self._max_backoff_seconds,
        )
        logger.warning(
            "Transient Gemini failure; retrying",
            extra={
                "attempt": attempt + 1,
                "delay_seconds": delay,
                "reason": reason,
            },
        )
        await self._sleep(delay)

    def _build_config(
        self,
        temperature: float | None,
        timeout: float,
        *,
        response_mime_type: str | None = None,
        response_schema: type[BaseModel] | None = None,
    ) -> types.GenerateContentConfig:
        selected_temperature = (
            self._settings.gemini_temperature
            if temperature is None
            else temperature
        )
        if not 0 <= selected_temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")

        config = types.GenerateContentConfig(
            temperature=selected_temperature,
            http_options=types.HttpOptions(
                timeout=max(1, int(timeout * 1000))
            ),
        )
        if response_mime_type is not None:
            config.response_mime_type = response_mime_type
        if response_schema is not None:
            config.response_schema = self._gemini_schema(response_schema)
        return config

    @staticmethod
    def _gemini_schema(schema: type[BaseModel]) -> dict[str, Any]:
        """Remove JSON Schema keywords unsupported by Gemini."""
        raw_schema = schema.model_json_schema()
        definitions = raw_schema.get("$defs", {})
        if not isinstance(definitions, dict):
            definitions = {}

        def resolve(value: Any) -> Any:
            if isinstance(value, list):
                return [resolve(item) for item in value]
            if not isinstance(value, dict):
                return value

            ref = value.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                definition_name = ref.removeprefix("#/$defs/")
                definition = definitions.get(definition_name)
                if isinstance(definition, dict):
                    merged = {
                        **resolve(definition),
                        **{
                            key: resolve(item)
                            for key, item in value.items()
                            if key != "$ref"
                        },
                    }
                    return merged

            resolved: dict[str, Any] = {}
            for key, item in value.items():
                if key == "properties" and isinstance(item, dict):
                    resolved[key] = {
                        property_name: resolve(property_schema)
                        for property_name, property_schema in item.items()
                    }
                    continue
                if key in {
                    "$defs",
                    "$schema",
                    "additionalProperties",
                    "default",
                    "examples",
                    "title",
                }:
                    continue
                resolved[key] = resolve(item)

            any_of = resolved.get("anyOf")
            if isinstance(any_of, list):
                non_null = [
                    item
                    for item in any_of
                    if not (
                        isinstance(item, dict)
                        and item.get("type") == "null"
                    )
                ]
                if len(non_null) != len(any_of):
                    resolved["nullable"] = True
                if len(non_null) == 1:
                    resolved.pop("anyOf")
                    resolved.update(non_null[0])

            return resolved

        return resolve(raw_schema)

    def _resolve_timeout(self, timeout_seconds: float | None) -> float:
        timeout = (
            self._timeout_seconds
            if timeout_seconds is None
            else timeout_seconds
        )
        if timeout <= 0:
            raise ValueError("timeout_seconds must be greater than zero")
        return timeout

    def _log_usage_metadata(
        self,
        response: types.GenerateContentResponse,
    ) -> None:
        metadata = getattr(response, "usage_metadata", None)
        if metadata is None:
            return

        usage = LLMUsageMetadata(
            prompt_tokens=getattr(metadata, "prompt_token_count", 0) or 0,
            completion_tokens=getattr(
                metadata,
                "candidates_token_count",
                0,
            )
            or 0,
            total_tokens=getattr(metadata, "total_token_count", 0) or 0,
            cached_tokens=getattr(
                metadata,
                "cached_content_token_count",
                0,
            )
            or 0,
        )
        self._usage_metadata.add(usage)
        logger.info(
            "Gemini usage metadata",
            extra={
                "prompt_tokens": getattr(metadata, "prompt_token_count", None),
                "candidate_tokens": getattr(
                    metadata, "candidates_token_count", None
                ),
                "total_tokens": getattr(metadata, "total_token_count", None),
                "thought_tokens": getattr(metadata, "thoughts_token_count", None),
                "cached_tokens": getattr(
                    metadata, "cached_content_token_count", None
                ),
            },
        )

    def consume_usage_metadata(self) -> LLMUsageMetadata | None:
        """Consume accumulated usage metadata."""
        if (
            self._usage_metadata.prompt_tokens == 0
            and self._usage_metadata.completion_tokens == 0
            and self._usage_metadata.total_tokens == 0
        ):
            return None
        usage = self._usage_metadata.model_copy(deep=True)
        self._usage_metadata = LLMUsageMetadata()
        return usage

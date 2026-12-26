"""Serper-backed web search tool."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import date
from typing import Protocol
from urllib.parse import urlsplit, urlunsplit

import httpx

from app.core.config import Settings
from app.core.exceptions import (
    ConfigurationError,
    SearchAuthenticationError,
    SearchInvalidResponseError,
    SearchRateLimitError,
    SearchTimeoutError,
    SearchToolError,
)
from app.models.research import SearchResult

logger = logging.getLogger(__name__)
SERPER_SEARCH_URL = "https://google.serper.dev/search"


class SearchProvider(Protocol):
    """Reusable interface for web search providers."""

    async def search(
        self,
        query: str,
        *,
        max_results: int | None = None,
        timeout_seconds: float | None = None,
    ) -> list[SearchResult]:
        """Search the web and return structured results."""
        ...


class SerperSearchProvider:
    """Asynchronous Serper search provider using HTTPX."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: httpx.AsyncClient | None = None,
        max_retries: int = 3,
        retry_base_seconds: float = 0.25,
        max_backoff_seconds: float = 5.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if settings.serper_api_key is None:
            raise ConfigurationError(
                "SERPER_API_KEY is required for web search"
            )
        if max_retries < 0 or max_retries > 5:
            raise ValueError("max_retries must be between 0 and 5")
        if retry_base_seconds < 0 or max_backoff_seconds < 0:
            raise ValueError("retry backoff values must be non-negative")

        self._settings = settings
        self._client = client
        self._max_retries = max_retries
        self._retry_base_seconds = retry_base_seconds
        self._max_backoff_seconds = max_backoff_seconds
        self._sleep = sleep

    async def search(
        self,
        query: str,
        *,
        max_results: int | None = None,
        timeout_seconds: float | None = None,
    ) -> list[SearchResult]:
        """Execute Serper search and normalize organic results."""
        if not query.strip():
            raise ValueError("query must not be empty")

        limit = (
            self._settings.search_max_results
            if max_results is None
            else max_results
        )
        timeout = (
            self._settings.search_timeout_seconds
            if timeout_seconds is None
            else timeout_seconds
        )
        if limit < 1 or limit > 20:
            raise ValueError("max_results must be between 1 and 20")
        if timeout <= 0:
            raise ValueError("timeout_seconds must be greater than zero")

        client = self._client or httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=False,
        )
        owns_client = self._client is None

        try:
            response = await self._post_with_retry(
                client,
                query=query,
                limit=limit,
                timeout=timeout,
            )
        finally:
            if owns_client:
                await client.aclose()

        return self._normalize_results(response)

    async def _post_with_retry(
        self,
        client: httpx.AsyncClient,
        *,
        query: str,
        limit: int,
        timeout: float,
    ) -> httpx.Response:
        headers = {
            "X-API-KEY": self._settings.serper_api_key or "",
            "Content-Type": "application/json",
        }
        payload = {"q": query, "num": limit}

        for attempt in range(self._max_retries + 1):
            try:
                response = await client.post(
                    SERPER_SEARCH_URL,
                    headers=headers,
                    json=payload,
                    timeout=timeout,
                )
            except httpx.TimeoutException as exc:
                if attempt >= self._max_retries:
                    raise SearchTimeoutError(
                        "Serper request timed out"
                    ) from exc
                await self._wait_before_retry(attempt)
                continue
            except httpx.NetworkError as exc:
                if attempt >= self._max_retries:
                    raise SearchToolError(
                        "Serper network request failed"
                    ) from exc
                await self._wait_before_retry(attempt)
                continue

            if response.status_code in (401, 403):
                raise SearchAuthenticationError(
                    "Serper authentication failed"
                )
            if response.status_code == 429:
                if attempt >= self._max_retries:
                    raise SearchRateLimitError(
                        "Serper request limit exceeded"
                    )
                await self._wait_before_retry(attempt)
                continue
            if 500 <= response.status_code <= 599:
                if attempt >= self._max_retries:
                    raise SearchToolError(
                        f"Serper server error (HTTP {response.status_code})"
                    )
                await self._wait_before_retry(attempt)
                continue
            if 400 <= response.status_code <= 499:
                raise SearchToolError(
                    f"Serper request failed (HTTP {response.status_code})"
                )
            if not 200 <= response.status_code <= 299:
                raise SearchToolError(
                    f"Unexpected Serper HTTP status {response.status_code}"
                )
            return response

        raise SearchToolError("Serper request failed")

    async def _wait_before_retry(self, attempt: int) -> None:
        delay = min(
            self._retry_base_seconds * (2**attempt),
            self._max_backoff_seconds,
        )
        logger.warning(
            "Transient Serper failure; retrying",
            extra={
                "attempt": attempt + 1,
                "delay_seconds": delay,
            },
        )
        await self._sleep(delay)

    def _normalize_results(
        self,
        response: httpx.Response,
    ) -> list[SearchResult]:
        try:
            payload = response.json()
        except (TypeError, ValueError) as exc:
            raise SearchInvalidResponseError(
                "Serper returned invalid JSON"
            ) from exc

        if not isinstance(payload, dict):
            raise SearchInvalidResponseError(
                "Serper response must be a JSON object"
            )
        organic = payload.get("organic", [])
        if organic is None:
            organic = []
        if not isinstance(organic, list):
            raise SearchInvalidResponseError(
                "Serper organic results must be a list"
            )

        normalized: list[SearchResult] = []
        seen_urls: set[str] = set()
        for item in organic:
            if not isinstance(item, dict):
                continue
            title = item.get("title")
            url = item.get("link")
            if not isinstance(title, str) or not isinstance(url, str):
                continue
            snippet = item.get("snippet")
            if not isinstance(snippet, str):
                snippet = ""

            try:
                canonical_url = self._canonical_url(url)
                result = SearchResult(
                    title=title,
                    url=url,
                    snippet=snippet,
                    source_domain=self._source_domain(url),
                    publication_date=self._parse_publication_date(
                        item.get("date")
                    ),
                    position=self._parse_position(item.get("position")),
                )
            except (TypeError, ValueError):
                continue

            if canonical_url in seen_urls:
                continue
            seen_urls.add(canonical_url)
            normalized.append(result)

        return normalized

    @staticmethod
    def _canonical_url(url: str) -> str:
        parsed = urlsplit(url)
        hostname = (parsed.hostname or "").lower()
        port = f":{parsed.port}" if parsed.port else ""
        path = parsed.path.rstrip("/") or "/"
        return urlunsplit(
            (
                parsed.scheme.lower(),
                f"{hostname}{port}",
                path,
                parsed.query,
                "",
            )
        )

    @staticmethod
    def _source_domain(url: str) -> str:
        from urllib.parse import urlparse

        hostname = urlparse(url).hostname
        if hostname is None:
            raise ValueError("URL has no hostname")
        return hostname

    @staticmethod
    def _parse_publication_date(value: object) -> date | None:
        if not isinstance(value, str) or not value:
            return None
        try:
            return date.fromisoformat(value[:10])
        except ValueError:
            return None

    @staticmethod
    def _parse_position(value: object) -> int | None:
        if isinstance(value, bool):
            return None
        try:
            position = int(value)
        except (TypeError, ValueError):
            return None
        return position if position > 0 else None

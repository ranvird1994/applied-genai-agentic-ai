"""Tests for the Serper-backed web search provider."""

import asyncio
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from app.core.config import Settings
from app.core.exceptions import (
    ConfigurationError,
    SearchAuthenticationError,
    SearchInvalidResponseError,
    SearchRateLimitError,
    SearchTimeoutError,
    SearchToolError,
)
from app.tools.web_search import SerperSearchProvider


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        serper_api_key="test-serper-key",
        search_max_results=5,
        search_timeout_seconds=30,
    )


def _client(handler: object) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_successful_search_normalizes_multiple_results() -> None:
    handler = Mock(
        return_value=httpx.Response(
            200,
            json={
                "organic": [
                    {
                        "title": "First",
                        "link": "https://example.com/a",
                        "snippet": "Snippet A",
                        "position": 1,
                        "date": "2025-01-15",
                    },
                    {
                        "title": "Second",
                        "link": "https://example.org/b",
                        "snippet": "Snippet B",
                        "position": 2,
                    },
                ]
            },
        )
    )
    client = _client(handler)
    provider = SerperSearchProvider(_settings(), client=client)

    results = asyncio.run(provider.search("test query"))

    assert len(results) == 2
    assert results[0].title == "First"
    assert str(results[0].url) == "https://example.com/a"
    assert results[0].source_domain == "example.com"
    assert results[0].position == 1
    assert results[0].publication_date.isoformat() == "2025-01-15"
    assert str(results[1].url) == "https://example.org/b"
    request = handler.call_args.args[0]
    assert request.headers["x-api-key"] == "test-serper-key"
    assert request.headers["content-type"] == "application/json"
    assert request.content == b'{"q":"test query","num":5}'
    asyncio.run(client.aclose())


def test_empty_results_are_returned() -> None:
    client = _client(
        lambda request: httpx.Response(
            200,
            json={"organic": []},
            request=request,
        )
    )
    provider = SerperSearchProvider(_settings(), client=client)

    assert asyncio.run(provider.search("test query")) == []
    asyncio.run(client.aclose())


def test_missing_api_key_is_rejected() -> None:
    settings = Settings(
        _env_file=None,
        serper_api_key=None,
    )

    with pytest.raises(ConfigurationError, match="SERPER_API_KEY"):
        SerperSearchProvider(settings)


@pytest.mark.parametrize("status", [401, 403])
def test_authentication_failure_is_not_retried(status: int) -> None:
    handler = Mock(
        return_value=httpx.Response(status, json={"error": "invalid"})
    )
    client = _client(handler)
    provider = SerperSearchProvider(
        _settings(),
        client=client,
        max_retries=3,
    )

    with pytest.raises(SearchAuthenticationError):
        asyncio.run(provider.search("test query"))

    assert handler.call_count == 1
    asyncio.run(client.aclose())


def test_rate_limit_retries_with_bounded_backoff() -> None:
    handler = Mock(
        side_effect=[
            httpx.Response(429, json={"error": "limited"}),
            httpx.Response(200, json={"organic": []}),
        ]
    )
    client = _client(handler)
    sleep = AsyncMock()
    provider = SerperSearchProvider(
        _settings(),
        client=client,
        max_retries=1,
        retry_base_seconds=0.25,
        sleep=sleep,
    )

    assert asyncio.run(provider.search("test query")) == []
    assert handler.call_count == 2
    sleep.assert_awaited_once_with(0.25)
    asyncio.run(client.aclose())


def test_rate_limit_raises_after_bounded_retries() -> None:
    handler = Mock(
        return_value=httpx.Response(429, json={"error": "limited"})
    )
    client = _client(handler)
    sleep = AsyncMock()
    provider = SerperSearchProvider(
        _settings(),
        client=client,
        max_retries=1,
        sleep=sleep,
    )

    with pytest.raises(SearchRateLimitError):
        asyncio.run(provider.search("test query"))

    assert handler.call_count == 2
    assert sleep.await_count == 1
    asyncio.run(client.aclose())


def test_server_error_retries_and_raises_after_bound() -> None:
    handler = Mock(
        return_value=httpx.Response(503, json={"error": "temporary"})
    )
    client = _client(handler)
    sleep = AsyncMock()
    provider = SerperSearchProvider(
        _settings(),
        client=client,
        max_retries=1,
        sleep=sleep,
    )

    with pytest.raises(SearchToolError, match="HTTP 503"):
        asyncio.run(provider.search("test query"))

    assert handler.call_count == 2
    assert sleep.await_count == 1
    asyncio.run(client.aclose())


def test_timeout_is_wrapped() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout", request=request)

    client = _client(timeout_handler)
    provider = SerperSearchProvider(
        _settings(),
        client=client,
        max_retries=0,
    )

    with pytest.raises(SearchTimeoutError):
        asyncio.run(provider.search("test query"))
    asyncio.run(client.aclose())


def test_network_error_is_wrapped() -> None:
    def network_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("network unavailable", request=request)

    client = _client(network_handler)
    provider = SerperSearchProvider(
        _settings(),
        client=client,
        max_retries=0,
    )

    with pytest.raises(SearchToolError, match="network"):
        asyncio.run(provider.search("test query"))
    asyncio.run(client.aclose())


@pytest.mark.parametrize(
    "payload",
    [
        ["not", "an", "object"],
        {"organic": "not a list"},
    ],
)
def test_malformed_response_is_rejected(payload: object) -> None:
    client = _client(
        lambda request: httpx.Response(200, json=payload, request=request)
    )
    provider = SerperSearchProvider(_settings(), client=client)

    with pytest.raises(SearchInvalidResponseError):
        asyncio.run(provider.search("test query"))
    asyncio.run(client.aclose())


def test_malformed_json_is_rejected() -> None:
    client = _client(
        lambda request: httpx.Response(
            200,
            content=b"{bad-json",
            request=request,
        )
    )
    provider = SerperSearchProvider(_settings(), client=client)

    with pytest.raises(SearchInvalidResponseError):
        asyncio.run(provider.search("test query"))
    asyncio.run(client.aclose())


def test_duplicate_urls_are_removed() -> None:
    client = _client(
        lambda request: httpx.Response(
            200,
            json={
                "organic": [
                    {
                        "title": "First",
                        "link": "https://example.com/a",
                        "snippet": "First",
                        "position": 1,
                    },
                    {
                        "title": "Duplicate",
                        "link": "https://example.com/a/",
                        "snippet": "Duplicate",
                        "position": 2,
                    },
                ]
            },
            request=request,
        )
    )
    provider = SerperSearchProvider(_settings(), client=client)

    results = asyncio.run(provider.search("test query"))

    assert len(results) == 1
    assert results[0].position == 1
    asyncio.run(client.aclose())


def test_invalid_request_is_not_retried() -> None:
    handler = Mock(
        return_value=httpx.Response(400, json={"error": "bad request"})
    )
    client = _client(handler)
    provider = SerperSearchProvider(
        _settings(),
        client=client,
        max_retries=3,
    )

    with pytest.raises(SearchToolError, match="HTTP 400"):
        asyncio.run(provider.search("test query"))

    assert handler.call_count == 1
    asyncio.run(client.aclose())

"""Tests for safe source content extraction."""

import asyncio
import socket

import httpx
import pytest

from app.core.config import Settings
from app.core.exceptions import ContentExtractionError, UnsafeURLError
from app.models.research import ExtractionStatus
from app.tools.content_extractor import SafeContentExtractor


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        max_content_length=500,
        research_timeout_seconds=10,
    )


def _resolver(hostname: str) -> list[tuple[object, ...]]:
    assert hostname == "example.com"
    return [
        (
            socket.AF_INET,
            socket.SOCK_STREAM,
            6,
            "",
            ("93.184.216.34", 0),
        )
    ]


def test_extracts_meaningful_content_and_limits_length() -> None:
    html = """
    <html><head><title>Example article</title>
    <script>ignored()</script></head>
    <body><nav>Navigation</nav><article>
    <h1>Article title</h1><p>Useful article text.</p>
    <div class="advertisement">Ad text</div>
    </article></body></html>
    """
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            text=html,
            request=request,
        )
    )
    client = httpx.AsyncClient(transport=transport)
    extractor = SafeContentExtractor(
        _settings(),
        client=client,
        resolver=_resolver,
    )

    content = asyncio.run(
        extractor.extract("https://example.com/article")
    )

    assert content.title == "Example article"
    assert content.extraction_status is ExtractionStatus.SUCCESS
    assert "Useful article text." in content.extracted_text
    assert "Navigation" not in content.extracted_text
    assert "Ad text" not in content.extracted_text
    assert len(content.extracted_text) <= 500


def test_blocks_private_and_loopback_destinations() -> None:
    extractor = SafeContentExtractor(
        _settings(),
        resolver=lambda _: [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                6,
                "",
                ("127.0.0.1", 0),
            )
        ],
    )

    with pytest.raises(UnsafeURLError):
        asyncio.run(extractor.extract("https://example.com/private"))


def test_blocks_unsupported_url_scheme() -> None:
    extractor = SafeContentExtractor(_settings(), resolver=_resolver)

    with pytest.raises(UnsafeURLError, match="HTTP and HTTPS"):
        asyncio.run(extractor.extract("ftp://example.com/file"))


def test_blocks_redirect_to_private_destination() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "example.com":
            return httpx.Response(
                302,
                headers={"location": "http://127.0.0.1/admin"},
                request=request,
            )
        raise AssertionError("Unsafe redirect should not be fetched")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    def redirect_resolver(hostname: str) -> list[tuple[object, ...]]:
        address = "93.184.216.34" if hostname == "example.com" else "127.0.0.1"
        return [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                6,
                "",
                (address, 0),
            )
        ]

    extractor = SafeContentExtractor(
        _settings(),
        client=client,
        resolver=redirect_resolver,
    )

    with pytest.raises(UnsafeURLError):
        asyncio.run(extractor.extract("https://example.com/article"))


def test_handles_inaccessible_page() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(403, request=request)
    )
    client = httpx.AsyncClient(transport=transport)
    extractor = SafeContentExtractor(
        _settings(),
        client=client,
        resolver=_resolver,
    )

    with pytest.raises(ContentExtractionError, match="HTTP 403"):
        asyncio.run(extractor.extract("https://example.com/forbidden"))


def test_handles_network_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("network unavailable", request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    extractor = SafeContentExtractor(
        _settings(),
        client=client,
        resolver=_resolver,
    )

    with pytest.raises(ContentExtractionError, match="ConnectError"):
        asyncio.run(extractor.extract("https://example.com/network"))

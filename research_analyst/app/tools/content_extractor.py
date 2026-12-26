"""Safe HTTP content extraction using httpx and BeautifulSoup."""

import ipaddress
import logging
import socket
from collections.abc import Callable
from typing import Protocol
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup
from pydantic import HttpUrl

from app.core.config import Settings
from app.core.exceptions import ContentExtractionError, UnsafeURLError
from app.models.research import ExtractedContent, ExtractionStatus

logger = logging.getLogger(__name__)


class ContentExtractor(Protocol):
    """Reusable interface for source content extraction."""

    async def extract(self, url: HttpUrl | str) -> ExtractedContent:
        """Extract meaningful content from a URL."""
        ...


class SafeContentExtractor:
    """Extract article text from validated HTTP(S) URLs."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: httpx.AsyncClient | None = None,
        user_agent: str | None = None,
        resolver: Callable[[str], list[tuple[object, ...]]] = socket.getaddrinfo,
    ) -> None:
        self._settings = settings
        self._client = client
        self._user_agent = user_agent or (
            "AutonomousAIResearchAgent/0.1 (+respectful-research)"
        )
        self._resolver = resolver

    async def extract(self, url: HttpUrl | str) -> ExtractedContent:
        """Validate, fetch, and extract source content."""
        url_string = str(url)
        try:
            await self._validate_url(url_string)
        except UnsafeURLError:
            raise
        except Exception as exc:
            raise UnsafeURLError("URL validation failed") from exc

        headers = {"User-Agent": self._user_agent}
        client = self._client or httpx.AsyncClient(
            follow_redirects=False,
            timeout=self._settings.research_timeout_seconds,
        )
        owns_client = self._client is None

        try:
            response = await client.get(url_string, headers=headers)
            response = await self._follow_safe_redirects(
                client,
                response,
                headers,
            )
            response.raise_for_status()
        except UnsafeURLError:
            raise
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            logger.warning(
                "Source fetch failed",
                extra={"error_type": type(exc).__name__},
            )
            raise ContentExtractionError(
                f"Unable to fetch source: {type(exc).__name__}"
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise ContentExtractionError(
                f"Source returned HTTP {exc.response.status_code}"
            ) from exc
        except Exception as exc:
            logger.warning(
                "Unexpected source fetch failure",
                extra={"error_type": type(exc).__name__},
            )
            raise ContentExtractionError(
                f"Unexpected fetch error: {type(exc).__name__}"
            ) from exc
        finally:
            if owns_client:
                await client.aclose()

        try:
            return self._extract_response(response, url_string)
        except Exception as exc:
            raise ContentExtractionError(
                "Unable to parse source content"
            ) from exc

    async def _follow_safe_redirects(
        self,
        client: httpx.AsyncClient,
        response: httpx.Response,
        headers: dict[str, str],
    ) -> httpx.Response:
        for _ in range(5):
            if response.status_code not in (301, 302, 303, 307, 308):
                return response

            location = response.headers.get("location")
            if not location:
                raise ContentExtractionError("Redirect response has no location")
            target = urljoin(str(response.url), location)
            await self._validate_url(target)
            response = await client.get(target, headers=headers)

        raise ContentExtractionError("Too many redirects")

    async def _validate_url(self, url: str) -> None:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            raise UnsafeURLError("Only HTTP and HTTPS URLs are allowed")
        if parsed.username or parsed.password:
            raise UnsafeURLError("URLs containing credentials are not allowed")
        if parsed.hostname is None:
            raise UnsafeURLError("URL has no hostname")

        hostname = parsed.hostname.lower()
        if hostname == "localhost" or hostname.endswith(".localhost"):
            raise UnsafeURLError("Localhost destinations are blocked")

        try:
            addresses = self._resolver(hostname)
        except socket.gaierror as exc:
            raise UnsafeURLError("URL hostname could not be resolved") from exc

        for address_info in addresses:
            address = address_info[4][0]
            try:
                ip = ipaddress.ip_address(address)
            except ValueError:
                continue
            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_multicast
                or ip.is_unspecified
                or ip.is_reserved
            ):
                raise UnsafeURLError("Private or special-use IPs are blocked")

    def _extract_response(
        self,
        response: httpx.Response,
        original_url: str,
    ) -> ExtractedContent:
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(
            ["script", "style", "nav", "header", "footer", "aside", "form"]
        ):
            tag.decompose()
        for selector in (
            "[role='navigation']",
            "[role='banner']",
            "[role='contentinfo']",
            ".advertisement",
            ".ads",
            ".cookie-banner",
            ".popup",
        ):
            for element in soup.select(selector):
                element.decompose()

        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        article = soup.find("article") or soup.find("main") or soup.body or soup
        text = article.get_text("\n", strip=True)
        normalized = "\n".join(
            line.strip() for line in text.splitlines() if line.strip()
        )
        limited = normalized[: self._settings.max_content_length]

        status = (
            ExtractionStatus.SUCCESS
            if limited
            else ExtractionStatus.FAILED
        )
        return ExtractedContent(
            title=title or "Untitled",
            url=original_url,
            extracted_text=limited,
            extraction_status=status,
        )

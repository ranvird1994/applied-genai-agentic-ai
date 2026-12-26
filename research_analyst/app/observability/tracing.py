"""Optional Langfuse tracing with safe no-op behavior."""

import logging
from typing import Any, Protocol

from app.core.config import Settings

logger = logging.getLogger(__name__)


class TraceHandle(Protocol):
    """A trace handle used by the workflow."""

    def update(self, metadata: dict[str, Any]) -> None:
        """Update trace metadata."""
        ...

    def end(
        self,
        *,
        status: str,
        metadata: dict[str, Any],
    ) -> None:
        """Finish a trace."""
        ...


class _NoopTrace:
    def update(self, metadata: dict[str, Any]) -> None:
        del metadata

    def end(
        self,
        *,
        status: str,
        metadata: dict[str, Any],
    ) -> None:
        del status, metadata


class _LangfuseTrace:
    def __init__(self, client: Any, trace: Any) -> None:
        self._client = client
        self._trace = trace

    def update(self, metadata: dict[str, Any]) -> None:
        update = getattr(self._trace, "update", None)
        if callable(update):
            update(metadata=metadata)

    def end(
        self,
        *,
        status: str,
        metadata: dict[str, Any],
    ) -> None:
        update = getattr(self._trace, "update", None)
        if callable(update):
            update(
                output={"status": status},
                metadata=metadata,
            )
        end = getattr(self._trace, "end", None)
        if callable(end):
            end()
        flush = getattr(self._client, "flush", None)
        if callable(flush):
            flush()


class TracingManager:
    """Create optional Langfuse traces without logging credentials."""

    def __init__(self, settings: Settings) -> None:
        self._enabled = (
            settings.langfuse_enabled
            and settings.langfuse_public_key is not None
            and settings.langfuse_secret_key is not None
        )
        self._client: Any = None
        if not self._enabled:
            return

        try:
            from langfuse import Langfuse

            self._client = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host,
            )
        except Exception as exc:
            logger.warning(
                "Langfuse tracing is unavailable",
                extra={"error_type": type(exc).__name__},
            )
            self._enabled = False

    @property
    def enabled(self) -> bool:
        """Whether Langfuse tracing is active."""
        return self._enabled

    def start_trace(
        self,
        name: str,
        metadata: dict[str, Any],
    ) -> TraceHandle:
        """Start a trace or return a safe no-op handle."""
        if not self._enabled:
            return _NoopTrace()
        try:
            trace_factory = getattr(self._client, "trace", None)
            if callable(trace_factory):
                trace = trace_factory(name=name, metadata=metadata)
            else:
                observation = getattr(
                    self._client,
                    "start_as_current_observation",
                    None,
                )
                if not callable(observation):
                    raise RuntimeError("Langfuse trace API unavailable")
                trace = observation(
                    as_type="span",
                    name=name,
                    metadata=metadata,
                )
            return _LangfuseTrace(self._client, trace)
        except Exception as exc:
            logger.warning(
                "Unable to start Langfuse trace",
                extra={"error_type": type(exc).__name__},
            )
            return _NoopTrace()

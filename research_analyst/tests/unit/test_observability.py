"""Tests for optional observability behavior."""

from app.core.config import Settings
from app.observability.tracing import TracingManager


def test_tracing_is_noop_without_credentials() -> None:
    settings = Settings(
        _env_file=None,
        langfuse_enabled=True,
        langfuse_public_key=None,
        langfuse_secret_key=None,
    )
    manager = TracingManager(settings)
    trace = manager.start_trace(
        "test",
        {"research_depth": "quick"},
    )

    assert manager.enabled is False
    trace.update({"stage": "planning"})
    trace.end(status="completed", metadata={})


def test_tracing_is_disabled_when_flag_is_false() -> None:
    settings = Settings(
        _env_file=None,
        langfuse_enabled=False,
        langfuse_public_key="public",
        langfuse_secret_key="secret",
    )

    assert TracingManager(settings).enabled is False

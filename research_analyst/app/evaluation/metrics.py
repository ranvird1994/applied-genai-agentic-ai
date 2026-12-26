"""Execution metrics and cost estimation for research workflows."""

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.core.config import Settings


class LLMUsageMetadata(BaseModel):
    """Provider token usage metadata."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    cached_tokens: int = Field(default=0, ge=0)

    def add(self, usage: "LLMUsageMetadata") -> None:
        """Accumulate provider usage."""
        self.prompt_tokens += usage.prompt_tokens
        self.completion_tokens += usage.completion_tokens
        self.total_tokens += usage.total_tokens
        self.cached_tokens += usage.cached_tokens


class ExecutionMetrics(BaseModel):
    """Serializable execution metrics for one research run."""

    model_config = ConfigDict(extra="forbid")

    started_at: datetime
    finished_at: datetime | None = None
    duration_seconds: float = Field(default=0.0, ge=0.0)
    search_query_count: int = Field(default=0, ge=0)
    sources_retrieved: int = Field(default=0, ge=0)
    sources_extracted: int = Field(default=0, ge=0)
    research_iterations: int = Field(default=0, ge=0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    tool_failures: int = Field(default=0, ge=0)
    report_generation_duration_seconds: float = Field(default=0.0, ge=0.0)


class MetricsCollector:
    """Collect and serialize metrics for a research run."""

    def __init__(
        self,
        settings: Settings,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        metadata = metadata or {}
        started_at = self._parse_datetime(metadata.get("started_at"))
        self._settings = settings
        self._metrics = ExecutionMetrics(
            started_at=started_at or datetime.now(UTC),
            finished_at=self._parse_datetime(metadata.get("finished_at")),
            duration_seconds=float(metadata.get("duration_seconds", 0.0)),
            search_query_count=int(metadata.get("search_query_count", 0)),
            sources_retrieved=int(metadata.get("sources_retrieved", 0)),
            sources_extracted=int(metadata.get("sources_extracted", 0)),
            research_iterations=int(metadata.get("research_iterations", 0)),
            prompt_tokens=int(metadata.get("prompt_tokens", 0)),
            completion_tokens=int(metadata.get("completion_tokens", 0)),
            total_tokens=int(metadata.get("total_tokens", 0)),
            cached_tokens=int(metadata.get("cached_tokens", 0)),
            estimated_cost_usd=float(
                metadata.get("estimated_cost_usd", 0.0)
            ),
            tool_failures=int(metadata.get("tool_failures", 0)),
            report_generation_duration_seconds=float(
                metadata.get("report_generation_duration_seconds", 0.0)
            ),
        )

    def record_search_query(self) -> None:
        """Record one unique search query."""
        self._metrics.search_query_count += 1

    def record_sources(
        self,
        *,
        retrieved: int = 0,
        extracted: int = 0,
    ) -> None:
        """Record retrieved and successfully extracted source counts."""
        self._metrics.sources_retrieved += retrieved
        self._metrics.sources_extracted += extracted

    def record_iteration(self) -> None:
        """Record one research iteration."""
        self._metrics.research_iterations += 1

    def record_llm_usage(self, usage: LLMUsageMetadata) -> None:
        """Accumulate token usage and estimated cost."""
        self._metrics.prompt_tokens += usage.prompt_tokens
        self._metrics.completion_tokens += usage.completion_tokens
        self._metrics.total_tokens += usage.total_tokens
        self._metrics.cached_tokens += usage.cached_tokens
        input_cost = (
            usage.prompt_tokens
            / 1_000_000
            * self._settings.gemini_input_cost_per_million
        )
        output_cost = (
            usage.completion_tokens
            / 1_000_000
            * self._settings.gemini_output_cost_per_million
        )
        self._metrics.estimated_cost_usd += input_cost + output_cost

    def record_tool_failure(self) -> None:
        """Record one tool failure."""
        self._metrics.tool_failures += 1

    def record_report_duration(self, seconds: float) -> None:
        """Record report generation duration."""
        self._metrics.report_generation_duration_seconds += seconds

    def finish(self) -> None:
        """Finish the run and calculate duration."""
        finished_at = datetime.now(UTC)
        self._metrics.finished_at = finished_at
        self._metrics.duration_seconds = max(
            0.0,
            (finished_at - self._metrics.started_at).total_seconds(),
        )

    def snapshot(self) -> dict[str, Any]:
        """Return JSON-compatible execution metrics."""
        return self._metrics.model_dump(mode="json")

    @staticmethod
    def _parse_datetime(value: object) -> datetime | None:
        if not isinstance(value, str):
            return None
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed

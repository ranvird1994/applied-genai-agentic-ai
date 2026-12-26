"""Typed LangGraph state for the autonomous research workflow."""

from typing import NotRequired, TypedDict, cast

from pydantic import JsonValue, TypeAdapter

from app.models.agent_outputs import (
    AnalysisResult,
    SourceMetadata,
)
from app.models.research import (
    ExtractedContent,
    ResearchDepth,
    ResearchFinding,
    ResearchPlan,
    ResearchReport,
    ResearchStage,
    SearchResult,
    SufficiencyAssessment,
)


class ExecutionMetadata(TypedDict, total=False):
    """JSON-compatible execution details accumulated by the workflow."""

    started_at: str
    updated_at: str
    duration_seconds: float
    model_name: str
    total_tokens: int
    source_count: int
    finished_at: str
    search_query_count: int
    sources_retrieved: int
    sources_extracted: int
    research_iterations: int
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    estimated_cost_usd: float
    tool_failures: int
    report_generation_duration_seconds: float
    custom: JsonValue


class ProgressUpdate(TypedDict):
    """A stage update exposed through workflow streaming."""

    stage: ResearchStage
    message: str


class ResearchState(TypedDict):
    """State passed between LangGraph research nodes."""

    original_query: str
    research_depth: ResearchDepth
    research_plan: NotRequired[ResearchPlan | None]
    current_iteration: int
    search_queries: list[str]
    search_results: list[SearchResult]
    extracted_content: list[ExtractedContent]
    research_findings: list[ResearchFinding]
    missing_information: list[str]
    additional_queries: list[str]
    source_metadata: list[SourceMetadata]
    analysis_result: NotRequired[AnalysisResult | None]
    sufficiency_assessment: NotRequired[SufficiencyAssessment | None]
    final_report: NotRequired[ResearchReport | None]
    error: NotRequired[str | None]
    execution_metadata: ExecutionMetadata
    progress_stage: ResearchStage
    progress_message: str
    progress_updates: list[ProgressUpdate]


_STATE_ADAPTER = TypeAdapter(ResearchState)


def serialize_research_state(state: ResearchState) -> dict[str, JsonValue]:
    """Convert a research state to JSON-compatible values."""
    return cast(
        dict[str, JsonValue],
        _STATE_ADAPTER.dump_python(state, mode="json"),
    )

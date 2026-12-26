"""Integration tests for the LangGraph research workflow."""

import asyncio
from collections import defaultdict
from typing import Any

from pydantic import BaseModel

from app.agents.source_metadata import source_id_for_url
from app.core.config import Settings
from app.core.exceptions import LLMServiceError, SearchToolError
from app.graph.workflow import create_research_workflow
from app.models.agent_outputs import (
    AnalysisResult,
    EvidenceAssessment,
    ReportOutput,
    ReportSectionOutput,
    ResearcherOutput,
    SearchQueryOutput,
)
from app.models.research import (
    ExtractedContent,
    ExtractionStatus,
    ResearchFinding,
    ResearchPlan,
    ResearchRequest,
    SearchResult,
)


class ScriptedLLM:
    """Mock LLM that returns schema-specific scripted responses."""

    def __init__(self, responses: dict[type[BaseModel], list[Any]]) -> None:
        self._responses = defaultdict(list)
        for schema, values in responses.items():
            self._responses[schema].extend(values)

    async def generate_text(
        self,
        prompt: str,
        *,
        temperature: float | None = None,
        timeout_seconds: float | None = None,
    ) -> str:
        return "unused"

    async def generate_structured(
        self,
        prompt: str,
        schema: type[BaseModel],
        *,
        temperature: float | None = None,
        timeout_seconds: float | None = None,
    ) -> BaseModel:
        values = self._responses[schema]
        if not values:
            raise AssertionError(f"No scripted response for {schema.__name__}")
        value = values.pop(0)
        if isinstance(value, Exception):
            raise value
        return value


def _settings(*, max_iterations: int = 5) -> Settings:
    return Settings(
        _env_file=None,
        gemini_api_key="test-gemini-key",
        serper_api_key="test-serper-key",
        gemini_model="test-model",
        max_research_iterations=max_iterations,
        max_research_subquestions=5,
        max_sources_per_query=5,
    )


def _plan() -> ResearchPlan:
    return ResearchPlan(
        research_topic="Renewable energy",
        sub_questions=["What are the effects?"],
        expected_output="A report",
    )


def _finding() -> ResearchFinding:
    return ResearchFinding(
        sub_question="What are the effects?",
        finding="A supported finding",
        supporting_source_urls=["https://example.com/source"],
        confidence=0.9,
    )


def _analysis(
    *,
    sufficient: bool,
    additional_queries: list[str] | None = None,
) -> AnalysisResult:
    return AnalysisResult(
        is_sufficient=sufficient,
        missing_topics=[] if sufficient else ["Costs"],
        additional_queries=additional_queries or [],
        evidence_assessment=EvidenceAssessment(
            coverage="Complete" if sufficient else "Partial",
            conflicts=[],
            confidence=0.9 if sufficient else 0.5,
            limitations=[] if sufficient else ["Limited evidence"],
        ),
    )


def _report_output() -> ReportOutput:
    source_id = source_id_for_url("https://example.com/source")
    return ReportOutput(
        title="Renewable energy",
        executive_summary="A supported summary.",
        executive_summary_source_ids=[source_id],
        sections=[
            ReportSectionOutput(
                heading="Effects",
                content="A supported claim.",
                source_ids=[source_id],
            )
        ],
        conclusion="A supported conclusion.",
        conclusion_source_ids=[source_id],
        limitations=["Limited evidence"],
    )


def _llm_responses(
    *,
    analysis: list[AnalysisResult],
    findings: list[ResearcherOutput] | None = None,
    query_count: int = 1,
) -> ScriptedLLM:
    return ScriptedLLM(
        {
            ResearchPlan: [_plan()],
            SearchQueryOutput: [
                SearchQueryOutput(search_query=f"query-{index}")
                for index in range(query_count)
            ],
            ResearcherOutput: findings or [
                ResearcherOutput(findings=[_finding()])
            ],
            AnalysisResult: analysis,
            ReportOutput: [_report_output()],
        }
    )


class MockSearchProvider:
    def __init__(self, *, error: Exception | None = None) -> None:
        self.error = error
        self.calls = 0

    async def search(
        self,
        query: str,
        *,
        max_results: int | None = None,
        timeout_seconds: float | None = None,
    ) -> list[SearchResult]:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return [
            SearchResult(
                title="Source",
                url="https://example.com/source",
                snippet="Snippet",
                source_domain="example.com",
            )
        ]


class MockExtractor:
    async def extract(self, url: object) -> ExtractedContent:
        return ExtractedContent(
            title="Source",
            url=str(url),
            extracted_text="Extracted content",
            extraction_status=ExtractionStatus.SUCCESS,
        )


def _workflow(
    llm: ScriptedLLM,
    *,
    search_provider: MockSearchProvider | None = None,
    max_iterations: int = 5,
) -> Any:
    return create_research_workflow(
        _settings(max_iterations=max_iterations),
        llm,
        search_provider or MockSearchProvider(),
        MockExtractor(),
    )


def test_successful_research_workflow() -> None:
    workflow = _workflow(
        _llm_responses(analysis=[_analysis(sufficient=True)])
    )

    state = asyncio.run(
        workflow.run(
            ResearchRequest(
                query="Renewable energy",
                research_depth="quick",
            )
        )
    )

    assert state["error"] is None
    assert state["final_report"] is not None
    assert state["current_iteration"] == 1
    assert state["progress_stage"].value == "completed"
    metrics = state["execution_metadata"]
    assert metrics["search_query_count"] == 1
    assert metrics["sources_retrieved"] == 1
    assert metrics["sources_extracted"] == 1
    assert metrics["research_iterations"] == 1
    assert metrics["duration_seconds"] >= 0
    assert metrics["report_generation_duration_seconds"] >= 0


def test_insufficient_evidence_routes_to_partial_report() -> None:
    workflow = _workflow(
        _llm_responses(
            analysis=[_analysis(sufficient=False, additional_queries=[])]
        )
    )

    state = asyncio.run(
        workflow.run(
            ResearchRequest(
                query="Renewable energy",
                research_depth="quick",
            )
        )
    )

    assert state["final_report"] is not None
    assert state["final_report"].limitations == ["Limited evidence"]
    assert state["analysis_result"] is not None
    assert state["analysis_result"].is_sufficient is False


def test_additional_research_iteration_is_accumulated() -> None:
    llm = _llm_responses(
        analysis=[
            _analysis(
                sufficient=False,
                additional_queries=["renewable energy costs"],
            ),
            _analysis(sufficient=True),
        ],
        findings=[
            ResearcherOutput(findings=[_finding()]),
            ResearcherOutput(findings=[_finding()]),
        ],
    )
    workflow = _workflow(llm)

    state = asyncio.run(
        workflow.run(
            ResearchRequest(
                query="Renewable energy",
                research_depth="standard",
            )
        )
    )

    assert state["current_iteration"] == 2
    assert len(state["research_findings"]) == 2
    assert state["final_report"] is not None


def test_maximum_iteration_limit_takes_precedence() -> None:
    llm = _llm_responses(
        analysis=[
            _analysis(
                sufficient=False,
                additional_queries=["renewable energy costs"],
            ),
            _analysis(sufficient=True),
        ],
        findings=[
            ResearcherOutput(findings=[_finding()]),
            ResearcherOutput(findings=[_finding()]),
        ],
    )
    workflow = _workflow(llm, max_iterations=1)

    state = asyncio.run(
        workflow.run(
            ResearchRequest(
                query="Renewable energy",
                research_depth="deep",
            )
        )
    )

    assert state["current_iteration"] == 1
    assert state["final_report"] is not None


def test_search_failure_returns_clear_failure() -> None:
    llm = _llm_responses(analysis=[_analysis(sufficient=True)])
    workflow = _workflow(
        llm,
        search_provider=MockSearchProvider(
            error=SearchToolError("search unavailable")
        ),
    )

    state = asyncio.run(
        workflow.run(
            ResearchRequest(
                query="Renewable energy",
                research_depth="quick",
            )
        )
    )

    assert state["error"] is not None
    assert "SearchToolError" in state["error"]
    assert state["final_report"] is None


def test_llm_failure_returns_clear_failure() -> None:
    llm = ScriptedLLM(
        {
            ResearchPlan: [_plan()],
            SearchQueryOutput: [LLMServiceError("llm unavailable")],
        }
    )
    workflow = _workflow(llm)

    state = asyncio.run(
        workflow.run(
            ResearchRequest(
                query="Renewable energy",
                research_depth="quick",
            )
        )
    )

    assert state["error"] is not None
    assert "LLMServiceError" in state["error"]
    assert state["final_report"] is None


def test_partial_report_is_generated_with_useful_findings() -> None:
    llm = _llm_responses(
        analysis=[_analysis(sufficient=False, additional_queries=[])]
    )
    workflow = _workflow(llm)

    state = asyncio.run(
        workflow.run(
            ResearchRequest(
                query="Renewable energy",
                research_depth="quick",
            )
        )
    )

    assert state["final_report"] is not None
    assert state["final_report"].executive_summary == "A supported summary."
    assert state["final_report"].source_registry


def test_report_failure_exposes_safe_exact_reason() -> None:
    llm = _llm_responses(analysis=[_analysis(sufficient=True)])
    llm._responses[ReportOutput].clear()
    llm._responses[ReportOutput].append(
        ReportOutput(
            title="Renewable energy",
            executive_summary="Summary",
            executive_summary_source_ids=["invented-id"],
            sections=[
                ReportSectionOutput(
                    heading="Effects",
                    content="A claim.",
                    source_ids=["invented-id"],
                )
            ],
            conclusion="Conclusion",
            conclusion_source_ids=["invented-id"],
        )
    )
    workflow = _workflow(llm)

    state = asyncio.run(
        workflow.run(
            ResearchRequest(
                query="Renewable energy",
                research_depth="quick",
            )
        )
    )

    assert state["error"] is None
    assert state["final_report"] is not None
    assert state["final_report"].references == []


def test_stream_exposes_progress_stage_updates() -> None:
    workflow = _workflow(
        _llm_responses(analysis=[_analysis(sufficient=True)])
    )

    async def collect() -> list[dict[str, Any]]:
        updates: list[dict[str, Any]] = []
        async for update in workflow.stream(
            ResearchRequest(
                query="Renewable energy",
                research_depth="quick",
            )
        ):
            updates.append(update)
        return updates

    updates = asyncio.run(collect())

    assert any("planner" in update for update in updates)
    assert any("analysis" in update for update in updates)
    assert any("completed" in update for update in updates)

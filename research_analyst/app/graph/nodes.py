"""LangGraph node implementations for the research workflow."""

import logging
from datetime import UTC, datetime
from time import perf_counter
from typing import Any

from app.agents.analyst import ResearchAnalyst
from app.agents.planner import ResearchPlanner
from app.agents.report_generator import ReportGenerator
from app.agents.researcher import Researcher
from app.core.config import Settings
from app.evaluation.metrics import LLMUsageMetadata, MetricsCollector
from app.graph.state import ProgressUpdate, ResearchState
from app.models.agent_outputs import SourceMetadata
from app.models.research import (
    ExtractedContent,
    ResearchDepth,
    ResearchFinding,
    ResearchRequest,
    ResearchStage,
    SearchResult,
    SufficiencyAssessment,
)

logger = logging.getLogger(__name__)


class ResearchNodes:
    """Dependency-injected nodes for a research workflow."""

    def __init__(
        self,
        planner: ResearchPlanner,
        researcher: Researcher,
        analyst: ResearchAnalyst,
        report_generator: ReportGenerator,
        settings: Settings,
        llm: Any = None,
    ) -> None:
        self._planner = planner
        self._researcher = researcher
        self._analyst = analyst
        self._report_generator = report_generator
        self._settings = settings
        self._llm = llm

    async def planner_node(self, state: ResearchState) -> dict[str, Any]:
        """Create a validated research plan."""
        try:
            request = ResearchRequest(
                query=state["original_query"],
                research_depth=state["research_depth"],
            )
            plan = await self._planner.plan(request)
            metrics = self._metrics(state)
            self._consume_llm_usage(metrics)
            return {
                "research_plan": plan,
                "error": None,
                **self._progress(
                    state,
                    ResearchStage.PLANNING,
                    "Research plan created",
                    metrics,
                ),
            }
        except Exception as exc:
            self._log_failure("planner", exc)
            return self._failure(
                state,
                f"Planning failed: {type(exc).__name__}",
            )

    async def research_node(self, state: ResearchState) -> dict[str, Any]:
        """Research all pending subquestions or additional queries."""
        plan = state.get("research_plan")
        if plan is None:
            return self._failure(state, "Research plan is unavailable")

        current_iteration = state["current_iteration"]
        if current_iteration >= self._iteration_limit(state):
            return self._failure(state, "Maximum research iterations reached")

        is_additional = current_iteration > 0
        pending = (
            state["additional_queries"]
            if is_additional
            else plan.sub_questions
        )
        if not pending:
            return {
                "error": "No pending research queries",
                **self._progress(
                    state,
                    ResearchStage.ADDITIONAL_RESEARCH,
                    "No additional queries were available",
                ),
            }

        seen_queries = {
            query.strip().casefold()
            for query in state["search_queries"]
        }
        findings: list[ResearchFinding] = list(state["research_findings"])
        search_results: list[SearchResult] = list(state["search_results"])
        extracted_content: list[ExtractedContent] = list(
            state["extracted_content"]
        )
        source_metadata: list[SourceMetadata] = list(
            state["source_metadata"]
        )
        search_queries: list[str] = list(state["search_queries"])
        errors: list[str] = []
        new_findings = 0
        metrics = self._metrics(state)

        for item in pending:
            try:
                if is_additional:
                    query = item
                else:
                    query = await self._researcher.generate_search_query(
                        plan.research_topic,
                        item,
                    )

                normalized = query.strip().casefold()
                if normalized in seen_queries:
                    continue

                metrics.record_search_query()
                result = await self._researcher.research(
                    plan.research_topic,
                    item,
                    search_query=query,
                    max_results=self._settings.max_sources_per_query,
                )
                self._consume_llm_usage(metrics)
                seen_queries.add(normalized)
                search_queries.append(query)
                findings.extend(result.findings)
                new_findings += len(result.findings)
                search_results.extend(result.search_results)
                extracted_content.extend(result.extracted_content)
                source_metadata.extend(result.source_metadata)
                metrics.record_sources(
                    retrieved=len(result.search_results),
                    extracted=len(result.extracted_content),
                )
            except Exception as exc:
                errors.append(type(exc).__name__)
                metrics.record_tool_failure()
                self._log_failure(
                    "research",
                    exc,
                    additional_research=is_additional,
                )

        if errors and not new_findings and not state["research_findings"]:
            return self._failure(
                state,
                "Research failed: " + ", ".join(sorted(set(errors))),
            )
        metrics.record_iteration()

        error = (
            "Some research items failed: " + ", ".join(sorted(set(errors)))
            if errors
            else None
        )
        stage = (
            ResearchStage.ADDITIONAL_RESEARCH
            if is_additional
            else ResearchStage.EXTRACTING
        )
        progress = self._progress(
            state,
            stage,
            (
                "Additional research completed"
                if is_additional
                else "Source extraction completed"
            ),
            metrics,
        )
        progress["progress_updates"] = [
            *state["progress_updates"],
            {
                "stage": (
                    ResearchStage.ADDITIONAL_RESEARCH
                    if is_additional
                    else ResearchStage.SEARCHING
                ),
                "message": (
                    "Additional research started"
                    if is_additional
                    else "Searching sources"
                ),
            },
            {
                "stage": stage,
                "message": progress["progress_message"],
            },
        ]
        deduplicated_metadata = self._deduplicate_source_metadata(
            source_metadata
        )
        progress["execution_metadata"]["source_count"] = len(
            deduplicated_metadata
        )
        return {
            "current_iteration": current_iteration + 1,
            "search_queries": search_queries,
            "search_results": self._deduplicate_search_results(search_results),
            "extracted_content": extracted_content,
            "research_findings": findings,
            "source_metadata": deduplicated_metadata,
            "error": error,
            **progress,
        }

    async def analysis_node(self, state: ResearchState) -> dict[str, Any]:
        """Evaluate coverage and evidence sufficiency."""
        plan = state.get("research_plan")
        if plan is None:
            return self._failure(state, "Research plan is unavailable")

        try:
            analysis = await self._analyst.analyze(
                plan,
                state["research_findings"],
            )
            metrics = self._metrics(state)
            self._consume_llm_usage(metrics)
            assessment = SufficiencyAssessment(
                is_sufficient=analysis.is_sufficient,
                confidence=analysis.evidence_assessment.confidence,
                reasoning=analysis.evidence_assessment.coverage,
            )
            return {
                "analysis_result": analysis,
                "sufficiency_assessment": assessment,
                "missing_information": analysis.missing_topics,
                "additional_queries": analysis.additional_queries,
                "error": None,
                **self._progress(
                    state,
                    ResearchStage.ANALYZING,
                    "Evidence analysis completed",
                    metrics,
                ),
            }
        except Exception as exc:
            self._log_failure("analysis", exc)
            return self._failure(
                state,
                f"Analysis failed: {type(exc).__name__}",
            )

    async def report_node(self, state: ResearchState) -> dict[str, Any]:
        """Generate a report for sufficient evidence."""
        return await self._generate_report(state, partial=False)

    async def partial_report_node(
        self,
        state: ResearchState,
    ) -> dict[str, Any]:
        """Generate a partial report when research is incomplete."""
        return await self._generate_report(state, partial=True)

    async def _generate_report(
        self,
        state: ResearchState,
        *,
        partial: bool,
    ) -> dict[str, Any]:
        plan = state.get("research_plan")
        if plan is None:
            return self._failure(state, "Research plan is unavailable")
        if not state["research_findings"]:
            return self._failure(
                state,
                "No useful findings are available for a report",
            )

        try:
            started_at = perf_counter()
            report = await self._report_generator.generate(
                plan,
                state["research_findings"],
                state["source_metadata"],
                analysis=state.get("analysis_result"),
            )
            metrics = self._metrics(state)
            self._consume_llm_usage(metrics)
            metrics.record_report_duration(perf_counter() - started_at)
            return {
                "final_report": report,
                "error": None,
                **self._progress(
                    state,
                    ResearchStage.GENERATING_REPORT,
                    (
                        "Partial report generated"
                        if partial
                        else "Report generated"
                    ),
                    metrics,
                ),
            }
        except Exception as exc:
            self._log_failure("report", exc)
            return self._failure(
                state,
                (
                    "Report generation failed: "
                    f"{type(exc).__name__}: {exc}"
                ),
            )

    async def completed_node(self, state: ResearchState) -> dict[str, Any]:
        """Mark a successful workflow as completed."""
        metrics = self._metrics(state)
        metrics.finish()
        return {
            "error": None,
            **self._progress(
                state,
                ResearchStage.COMPLETED,
                "Research workflow completed",
                metrics,
            ),
        }

    async def failed_node(self, state: ResearchState) -> dict[str, Any]:
        """Mark a failed workflow with a clear error."""
        error = state.get("error") or "Research workflow failed"
        metrics = self._metrics(state)
        metrics.finish()
        return {
            "error": error,
            **self._progress(
                state,
                ResearchStage.FAILED,
                error,
                metrics,
            ),
        }

    def route_after_planner(self, state: ResearchState) -> str:
        """Route to research or failure after planning."""
        return "failed" if state.get("error") else "research"

    def route_after_research(self, state: ResearchState) -> str:
        """Route to analysis or failure after research."""
        if state.get("error") and not state["research_findings"]:
            return "failed"
        return "analysis"

    def route_after_analysis(self, state: ResearchState) -> str:
        """Route based on sufficiency and iteration limits."""
        analysis = state.get("analysis_result")
        if analysis is None or state.get("error"):
            return "failed"
        if analysis.is_sufficient:
            return "report"
        if (
            state["current_iteration"] >= self._iteration_limit(state)
            or not state["additional_queries"]
        ):
            return "partial_report"
        return "research"

    def route_after_report(self, state: ResearchState) -> str:
        """Route to completion or failure after report generation."""
        return "failed" if state.get("error") else "completed"

    def _iteration_limit(self, state: ResearchState) -> int:
        depth_limits = {
            ResearchDepth.QUICK: 1,
            ResearchDepth.STANDARD: 2,
            ResearchDepth.DEEP: 3,
        }
        depth = ResearchDepth(state["research_depth"])
        return min(
            depth_limits[depth],
            self._settings.max_research_iterations,
        )

    def _failure(
        self,
        state: ResearchState,
        message: str,
    ) -> dict[str, Any]:
        metrics = self._metrics(state)
        metrics.finish()
        return {
            "error": message,
            **self._progress(
                state,
                ResearchStage.FAILED,
                message,
                metrics,
            ),
        }

    def _progress(
        self,
        state: ResearchState,
        stage: ResearchStage,
        message: str,
        metrics: MetricsCollector | None = None,
    ) -> dict[str, Any]:
        update: ProgressUpdate = {"stage": stage, "message": message}
        metadata = (
            metrics.snapshot()
            if metrics is not None
            else state["execution_metadata"]
        )
        return {
            "progress_stage": stage,
            "progress_message": message,
            "progress_updates": [
                *state["progress_updates"],
                update,
            ],
            "execution_metadata": {
                **metadata,
                "updated_at": datetime.now(UTC).isoformat(),
                "source_count": len(state["source_metadata"]),
                "model_name": self._settings.gemini_model,
            },
        }

    def _metrics(self, state: ResearchState) -> MetricsCollector:
        return MetricsCollector(
            self._settings,
            state["execution_metadata"],
        )

    def _consume_llm_usage(self, metrics: MetricsCollector) -> None:
        if self._llm is None:
            return
        consume = getattr(self._llm, "consume_usage_metadata", None)
        if not callable(consume):
            return
        usage = consume()
        if isinstance(usage, LLMUsageMetadata):
            metrics.record_llm_usage(usage)

    @staticmethod
    def _log_failure(
        stage: str,
        exc: Exception,
        **context: object,
    ) -> None:
        cause = exc.__cause__
        response_json = getattr(exc, "response_json", None)
        logger.error(
            "Research workflow node failed: stage=%s type=%s "
            "exception=%s cause=%s response_json=%s",
            stage,
            type(exc).__name__,
            repr(exc),
            repr(cause) if cause is not None else None,
            response_json,
            extra={
                "stage": stage,
                "error_type": type(exc).__name__,
                "exception_repr": repr(exc),
                "cause_repr": repr(cause) if cause is not None else None,
                "response_json": response_json,
                **context,
            },
        )

    @staticmethod
    def _deduplicate_search_results(
        results: list[SearchResult],
    ) -> list[SearchResult]:
        unique: dict[str, SearchResult] = {}
        for result in results:
            unique.setdefault(str(result.url), result)
        return list(unique.values())

    @staticmethod
    def _deduplicate_source_metadata(
        metadata: list[SourceMetadata],
    ) -> list[SourceMetadata]:
        unique: dict[str, SourceMetadata] = {}
        for source in metadata:
            unique.setdefault(source.source_id, source)
        return list(unique.values())

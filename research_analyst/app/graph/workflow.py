"""LangGraph construction and execution for research."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.agents.analyst import ResearchAnalyst
from app.agents.planner import ResearchPlanner
from app.agents.report_generator import ReportGenerator
from app.agents.researcher import Researcher
from app.core.config import Settings
from app.graph.nodes import ResearchNodes
from app.graph.state import ResearchState
from app.models.research import ResearchRequest, ResearchStage
from app.observability.tracing import TracingManager
from app.services.llm_service import LLMService
from app.tools.content_extractor import ContentExtractor
from app.tools.web_search import SearchProvider
from app.utils.prompt_loader import PromptLoader


class ResearchWorkflow:
    """Independent, streamable LangGraph research workflow."""

    def __init__(
        self,
        settings: Settings,
        nodes: ResearchNodes,
        tracing: TracingManager | None = None,
    ) -> None:
        self._settings = settings
        self._nodes = nodes
        self._tracing = tracing or TracingManager(settings)
        self._graph = self._build_graph()

    @property
    def graph(self) -> Any:
        """Return the compiled LangGraph object."""
        return self._graph

    async def run(self, request: ResearchRequest) -> ResearchState:
        """Execute the workflow and return its final state."""
        trace = self._tracing.start_trace(
            "research_workflow",
            {"research_depth": request.research_depth.value},
        )
        try:
            state = await self._graph.ainvoke(self._initial_state(request))
            trace.end(
                status="completed" if state.get("error") is None else "failed",
                metadata=state["execution_metadata"],
            )
            return state
        except Exception as exc:
            trace.end(
                status="failed",
                metadata={"error_type": type(exc).__name__},
            )
            raise

    async def stream(
        self,
        request: ResearchRequest,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream node updates, including progress-stage changes."""
        trace = self._tracing.start_trace(
            "research_workflow_stream",
            {"research_depth": request.research_depth.value},
        )
        last_metadata: dict[str, Any] = {}
        try:
            async for update in self._graph.astream(
                self._initial_state(request),
                stream_mode="updates",
            ):
                for node_update in update.values():
                    if isinstance(node_update, dict):
                        metadata = node_update.get("execution_metadata")
                        if isinstance(metadata, dict):
                            last_metadata = metadata
                        stage = node_update.get("progress_stage")
                        if stage is not None:
                            trace.update(
                                {"progress_stage": str(stage)}
                            )
                yield update
            trace.end(status="completed", metadata=last_metadata)
        except Exception as exc:
            trace.end(
                status="failed",
                metadata={"error_type": type(exc).__name__},
            )
            raise

    def _build_graph(self) -> Any:
        graph = StateGraph(ResearchState)
        graph.add_node("planner", self._nodes.planner_node)
        graph.add_node("research", self._nodes.research_node)
        graph.add_node("analysis", self._nodes.analysis_node)
        graph.add_node("report", self._nodes.report_node)
        graph.add_node(
            "partial_report",
            self._nodes.partial_report_node,
        )
        graph.add_node("completed", self._nodes.completed_node)
        graph.add_node("failed", self._nodes.failed_node)

        graph.add_edge(START, "planner")
        graph.add_conditional_edges(
            "planner",
            self._nodes.route_after_planner,
            {"research": "research", "failed": "failed"},
        )
        graph.add_conditional_edges(
            "research",
            self._nodes.route_after_research,
            {
                "analysis": "analysis",
                "failed": "failed",
            },
        )
        graph.add_conditional_edges(
            "analysis",
            self._nodes.route_after_analysis,
            {
                "research": "research",
                "report": "report",
                "partial_report": "partial_report",
                "failed": "failed",
            },
        )
        graph.add_conditional_edges(
            "report",
            self._nodes.route_after_report,
            {"completed": "completed", "failed": "failed"},
        )
        graph.add_conditional_edges(
            "partial_report",
            self._nodes.route_after_report,
            {"completed": "completed", "failed": "failed"},
        )
        graph.add_edge("completed", END)
        graph.add_edge("failed", END)
        return graph.compile()

    def _initial_state(self, request: ResearchRequest) -> ResearchState:
        now = datetime.now(UTC).isoformat()
        return {
            "original_query": request.query,
            "research_depth": request.research_depth,
            "research_plan": None,
            "current_iteration": 0,
            "search_queries": [],
            "search_results": [],
            "extracted_content": [],
            "research_findings": [],
            "missing_information": [],
            "additional_queries": [],
            "source_metadata": [],
            "analysis_result": None,
            "sufficiency_assessment": None,
            "final_report": None,
            "error": None,
            "execution_metadata": {
                "started_at": now,
                "updated_at": now,
                "model_name": self._settings.gemini_model,
                "source_count": 0,
            },
            "progress_stage": ResearchStage.PLANNING,
            "progress_message": "Planning research",
            "progress_updates": [],
        }


def create_research_workflow(
    settings: Settings,
    llm: LLMService,
    search_provider: SearchProvider,
    extractor: ContentExtractor,
    *,
    prompt_loader: PromptLoader | None = None,
    tracing: TracingManager | None = None,
) -> ResearchWorkflow:
    """Create a workflow with all agents and tools injected."""
    loader = prompt_loader or PromptLoader()
    planner = ResearchPlanner(llm, loader, settings)
    researcher = Researcher(
        llm,
        search_provider,
        extractor,
        loader,
    )
    analyst = ResearchAnalyst(llm, loader, settings)
    report_generator = ReportGenerator(llm, loader)
    nodes = ResearchNodes(
        planner,
        researcher,
        analyst,
        report_generator,
        settings,
        llm,
    )
    return ResearchWorkflow(settings, nodes, tracing)

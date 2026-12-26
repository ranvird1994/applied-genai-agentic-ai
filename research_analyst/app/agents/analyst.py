"""Research analyst agent."""

import json

from app.core.config import Settings
from app.models.agent_outputs import AnalysisResult
from app.models.research import ResearchFinding, ResearchPlan
from app.services.llm_service import LLMService
from app.utils.prompt_loader import PromptLoader


class ResearchAnalyst:
    """Evaluate research coverage and decide whether to continue."""

    def __init__(
        self,
        llm: LLMService,
        prompt_loader: PromptLoader,
        settings: Settings,
    ) -> None:
        self._llm = llm
        self._prompt_loader = prompt_loader
        self._settings = settings

    async def analyze(
        self,
        plan: ResearchPlan,
        findings: list[ResearchFinding],
    ) -> AnalysisResult:
        """Generate a validated coverage and sufficiency assessment."""
        prompt = self._prompt_loader.load(
            "analyst",
            {
                "research_topic": plan.research_topic,
                "research_findings": json.dumps(
                    [
                        finding.model_dump(mode="json")
                        for finding in findings
                    ],
                    ensure_ascii=True,
                ),
            },
        )
        result = await self._llm.generate_structured(
            prompt,
            AnalysisResult,
        )
        additional_queries = list(
            dict.fromkeys(result.additional_queries)
        )
        return AnalysisResult(
            is_sufficient=result.is_sufficient,
            missing_topics=result.missing_topics,
            additional_queries=additional_queries[
                : self._settings.max_research_subquestions
            ],
            evidence_assessment=result.evidence_assessment,
        )

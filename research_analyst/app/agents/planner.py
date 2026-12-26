"""Research planner agent."""

from app.core.config import Settings
from app.core.exceptions import AgentOutputError
from app.models.research import ResearchDepth, ResearchPlan, ResearchRequest
from app.services.llm_service import LLMService
from app.utils.prompt_loader import PromptLoader


class ResearchPlanner:
    """Create a focused, validated research plan."""

    def __init__(
        self,
        llm: LLMService,
        prompt_loader: PromptLoader,
        settings: Settings,
    ) -> None:
        self._llm = llm
        self._prompt_loader = prompt_loader
        self._settings = settings

    async def plan(self, request: ResearchRequest) -> ResearchPlan:
        """Generate and normalize a research plan."""
        depth_targets = {
            ResearchDepth.QUICK: 3,
            ResearchDepth.STANDARD: 5,
            ResearchDepth.DEEP: 5,
        }
        max_subquestions = min(
            depth_targets[request.research_depth],
            self._settings.max_research_subquestions,
        )
        prompt = self._prompt_loader.load(
            "planner",
            {
                "research_topic": request.query,
                "research_depth": request.research_depth.value,
                "max_subquestions": max_subquestions,
            },
        )
        generated = await self._llm.generate_structured(prompt, ResearchPlan)

        unique_questions: list[str] = []
        seen: set[str] = set()
        for question in generated.sub_questions:
            normalized = question.strip().casefold()
            if normalized not in seen:
                seen.add(normalized)
                unique_questions.append(question)

        if not unique_questions:
            raise AgentOutputError("Planner generated no unique sub-questions")

        return ResearchPlan(
            research_topic=request.query,
            sub_questions=unique_questions[:max_subquestions],
            expected_output=generated.expected_output,
        )

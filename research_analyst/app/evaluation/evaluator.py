"""Deterministic evaluation with optional LLM-as-a-judge support."""

from pydantic import BaseModel, ConfigDict, Field

from app.evaluation.evaluation_dataset import EvaluationCase
from app.evaluation.metrics import ExecutionMetrics
from app.models.research import (
    ResearchReport,
    SearchResult,
)
from app.services.llm_service import LLMService
from app.utils.prompt_loader import PromptLoader


class CriterionScore(BaseModel):
    """A score for one evaluation criterion."""

    model_config = ConfigDict(extra="forbid")

    criterion: str
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    rationale: str
    deterministic: bool


class EvaluationReport(BaseModel):
    """Evaluation output for one curated case."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    scores: dict[str, CriterionScore]
    overall_score: float | None = Field(default=None, ge=0.0, le=1.0)
    judge_used: bool
    ground_truth: bool = False
    limitations: list[str] = Field(default_factory=list)
    execution_metrics: ExecutionMetrics | None = None


class JudgeOutput(BaseModel):
    """Optional structured LLM-as-a-judge output."""

    model_config = ConfigDict(extra="forbid")

    research_relevance: float = Field(ge=0.0, le=1.0)
    research_coverage: float = Field(ge=0.0, le=1.0)
    source_quality: float = Field(ge=0.0, le=1.0)
    citation_correctness: float = Field(ge=0.0, le=1.0)
    factual_consistency: float = Field(ge=0.0, le=1.0)
    report_completeness: float = Field(ge=0.0, le=1.0)
    rationale: str


class ResearchEvaluator:
    """Evaluate reports with deterministic checks and optional judge scores."""

    def __init__(
        self,
        *,
        llm: LLMService | None = None,
        prompt_loader: PromptLoader | None = None,
    ) -> None:
        self._llm = llm
        self._prompt_loader = prompt_loader or PromptLoader()

    async def evaluate(
        self,
        case: EvaluationCase,
        report: ResearchReport,
        collected_sources: list[SearchResult],
        *,
        metrics: ExecutionMetrics | None = None,
    ) -> EvaluationReport:
        """Evaluate one report without treating judge scores as ground truth."""
        report_text = self._report_text(report).casefold()
        collected_urls = {
            str(source.url).rstrip("/")
            for source in collected_sources
        }
        relevance = self._topic_score(
            report_text,
            [case.query, *case.expected_topics],
        )
        coverage = self._topic_score(
            report_text,
            case.expected_topics,
        )
        source_quality = self._source_quality(
            case,
            collected_sources,
        )
        citation_correctness = self._citation_correctness(
            report,
            collected_urls,
        )
        completeness = self._completeness(
            report,
            case,
        )

        scores = {
            "research_relevance": CriterionScore(
                criterion="research_relevance",
                score=relevance,
                rationale="Deterministic query/topic overlap.",
                deterministic=True,
            ),
            "research_coverage": CriterionScore(
                criterion="research_coverage",
                score=coverage,
                rationale="Deterministic expected-topic coverage.",
                deterministic=True,
            ),
            "source_quality": CriterionScore(
                criterion="source_quality",
                score=source_quality,
                rationale="Collected source-domain overlap.",
                deterministic=True,
            ),
            "citation_correctness": CriterionScore(
                criterion="citation_correctness",
                score=citation_correctness,
                rationale="Citation IDs and URLs mapped to collected sources.",
                deterministic=True,
            ),
            "factual_consistency": CriterionScore(
                criterion="factual_consistency",
                score=None,
                rationale="Not assessed without an optional judge.",
                deterministic=False,
            ),
            "report_completeness": CriterionScore(
                criterion="report_completeness",
                score=completeness,
                rationale="Required report sections and facts.",
                deterministic=True,
            ),
        }

        judge_used = False
        if self._llm is not None:
            judge_used = True
            prompt = self._prompt_loader.load(
                "evaluation_judge",
                {
                    "query": case.query,
                    "report": report.model_dump_json(),
                    "collected_sources": [
                        source.model_dump(mode="json")
                        for source in collected_sources
                    ],
                },
            )
            judge = await self._llm.generate_structured(
                prompt,
                JudgeOutput,
            )
            for name, value in (
                ("research_relevance", judge.research_relevance),
                ("research_coverage", judge.research_coverage),
                ("source_quality", judge.source_quality),
                ("citation_correctness", judge.citation_correctness),
                ("factual_consistency", judge.factual_consistency),
                ("report_completeness", judge.report_completeness),
            ):
                scores[name] = CriterionScore(
                    criterion=name,
                    score=value,
                    rationale=judge.rationale,
                    deterministic=False,
                )

        numeric_scores = [
            score.score
            for score in scores.values()
            if score.score is not None
        ]
        overall = (
            sum(numeric_scores) / len(numeric_scores)
            if numeric_scores
            else None
        )
        return EvaluationReport(
            case_id=case.case_id,
            scores=scores,
            overall_score=overall,
            judge_used=judge_used,
            limitations=[
                "LLM-as-a-judge scores are advisory, not ground truth.",
                "Deterministic checks cannot prove semantic factual accuracy.",
            ],
            execution_metrics=metrics,
        )

    @staticmethod
    def _report_text(report: ResearchReport) -> str:
        parts = [
            report.title,
            report.executive_summary,
            report.conclusion,
        ]
        parts.extend(
            section.content
            for section in report.sections
        )
        parts.extend(
            section.heading
            for section in report.sections
        )
        parts.extend(report.limitations)
        return "\n".join(parts)

    @staticmethod
    def _topic_score(text: str, topics: list[str]) -> float:
        if not topics:
            return 1.0
        matches = sum(
            1
            for topic in topics
            if topic.casefold() in text
        )
        return matches / len(topics)

    @staticmethod
    def _source_quality(
        case: EvaluationCase,
        sources: list[SearchResult],
    ) -> float:
        if not case.expected_source_domains:
            return 1.0
        domains = {source.source_domain.casefold() for source in sources}
        matches = sum(
            1
            for domain in case.expected_source_domains
            if domain.casefold() in domains
        )
        return matches / len(case.expected_source_domains)

    @staticmethod
    def _citation_correctness(
        report: ResearchReport,
        collected_urls: set[str],
    ) -> float:
        citations = set(report.executive_summary_source_ids)
        citations.update(report.conclusion_source_ids)
        for section in report.sections:
            citations.update(section.source_ids)
        if not citations:
            return 0.0

        valid = 0
        for source_id in citations:
            entry = report.source_registry.get(source_id)
            if entry is None:
                continue
            if str(entry.url).rstrip("/") in collected_urls:
                valid += 1
        return valid / len(citations)

    @staticmethod
    def _completeness(
        report: ResearchReport,
        case: EvaluationCase,
    ) -> float:
        report_text = ResearchEvaluator._report_text(report).casefold()
        checks = [
            bool(report.executive_summary),
            bool(report.conclusion),
            bool(report.sections),
            all(
                section.casefold() in report_text
                for section in case.required_sections
            ),
            all(
                fact.casefold() in report_text
                for fact in case.required_facts
            ),
        ]
        return sum(checks) / len(checks)

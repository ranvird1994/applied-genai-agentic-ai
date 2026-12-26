"""Tests for deterministic evaluation and optional judge support."""

import asyncio
from unittest.mock import Mock

from app.evaluation.evaluation_dataset import EVALUATION_DATASET
from app.evaluation.evaluator import JudgeOutput, ResearchEvaluator
from app.evaluation.metrics import ExecutionMetrics, MetricsCollector
from app.models.research import (
    ResearchReport,
    SearchResult,
)


def _settings() -> object:
    from app.core.config import Settings

    return Settings(
        _env_file=None,
        gemini_input_cost_per_million=1.0,
        gemini_output_cost_per_million=2.0,
    )


def _report() -> ResearchReport:
    return ResearchReport(
        title="Agentic AI in banking",
        executive_summary="Agentic AI adoption in banking is expanding.",
        executive_summary_source_ids=["source-a"],
        sections=[
            {
                "heading": "Adoption",
                "content": "Banking adoption includes risk controls.",
                "source_ids": ["source-a"],
            }
        ],
        conclusion="Banking should manage adoption risk.",
        conclusion_source_ids=["source-a"],
        source_registry={
            "source-a": {
                "title": "Banking source",
                "url": "https://bankofamerica.com/source",
            }
        },
        limitations=["Limited evidence"],
    )


def _sources() -> list[SearchResult]:
    return [
        SearchResult(
            title="Banking source",
            url="https://bankofamerica.com/source",
            snippet="Banking adoption",
            source_domain="bankofamerica.com",
        )
    ]


def test_metrics_collector_tracks_usage_and_cost() -> None:
    settings = _settings()
    collector = MetricsCollector(settings)
    collector.record_search_query()
    collector.record_sources(retrieved=2, extracted=1)
    collector.record_iteration()
    collector.record_tool_failure()
    collector.record_report_duration(0.25)
    from app.evaluation.metrics import LLMUsageMetadata

    collector.record_llm_usage(
        LLMUsageMetadata(
            prompt_tokens=1_000,
            completion_tokens=500,
            total_tokens=1_500,
        )
    )
    collector.finish()

    metrics = collector.snapshot()
    assert metrics["search_query_count"] == 1
    assert metrics["sources_retrieved"] == 2
    assert metrics["sources_extracted"] == 1
    assert metrics["research_iterations"] == 1
    assert metrics["tool_failures"] == 1
    assert metrics["estimated_cost_usd"] == 0.002
    assert metrics["report_generation_duration_seconds"] == 0.25


def test_deterministic_evaluation_uses_collected_sources() -> None:
    case = EVALUATION_DATASET[0]
    evaluator = ResearchEvaluator()

    result = asyncio.run(
        evaluator.evaluate(
            case,
            _report(),
            _sources(),
            metrics=ExecutionMetrics(
                started_at="2025-01-01T00:00:00Z"
            ),
        )
    )

    assert result.ground_truth is False
    assert result.judge_used is False
    assert result.scores["citation_correctness"].score == 1.0
    assert result.scores["factual_consistency"].score is None


def test_optional_judge_scores_are_marked_advisory() -> None:
    judge_output = JudgeOutput(
        research_relevance=0.8,
        research_coverage=0.7,
        source_quality=0.9,
        citation_correctness=1.0,
        factual_consistency=0.6,
        report_completeness=0.8,
        rationale="Advisory mock judgment.",
    )
    llm = Mock()

    async def generate_structured(
        prompt: str,
        schema: type[JudgeOutput],
    ) -> JudgeOutput:
        del prompt, schema
        return judge_output

    llm.generate_structured = generate_structured
    evaluator = ResearchEvaluator(llm=llm)

    result = asyncio.run(
        evaluator.evaluate(
            EVALUATION_DATASET[0],
            _report(),
            _sources(),
        )
    )

    assert result.judge_used is True
    assert result.ground_truth is False
    assert result.scores["factual_consistency"].score == 0.6

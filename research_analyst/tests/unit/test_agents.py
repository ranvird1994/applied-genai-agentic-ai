"""Unit tests for research agents using mocked dependencies."""

import asyncio
from unittest.mock import AsyncMock, Mock

from app.agents.analyst import ResearchAnalyst
from app.agents.planner import ResearchPlanner
from app.agents.report_generator import ReportGenerator
from app.agents.researcher import Researcher
from app.core.config import Settings
from app.core.exceptions import ContentExtractionError
from app.models.agent_outputs import (
    AnalysisResult,
    EvidenceAssessment,
    ReportOutput,
    ReportSectionOutput,
    ResearcherOutput,
    SearchQueryOutput,
    SourceMetadata,
)
from app.models.research import (
    ExtractedContent,
    ExtractionStatus,
    ResearchFinding,
    ResearchPlan,
    ResearchRequest,
    SearchResult,
)
from app.utils.prompt_loader import PromptLoader


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        gemini_api_key="test-gemini-key",
        max_research_subquestions=5,
    )


def test_planner_adapts_depth_and_deduplicates_questions() -> None:
    llm = Mock()
    llm.generate_structured = AsyncMock(
        return_value=ResearchPlan(
            research_topic="Generated topic",
            sub_questions=[
                "What are the effects?",
                "what are the effects?",
                "What are the causes?",
            ],
            expected_output="A report",
        )
    )
    planner = ResearchPlanner(llm, PromptLoader(), _settings())

    plan = asyncio.run(
        planner.plan(
            ResearchRequest(
                query="Original topic",
                research_depth="deep",
            )
        )
    )

    assert plan.research_topic == "Original topic"
    assert plan.sub_questions == [
        "What are the effects?",
        "What are the causes?",
    ]
    assert llm.generate_structured.await_count == 1


def test_researcher_searches_extracts_and_filters_urls() -> None:
    llm = Mock()
    llm.generate_structured = AsyncMock(
        side_effect=[
            SearchQueryOutput(search_query="effective query"),
            ResearcherOutput(
                findings=[
                    ResearchFinding(
                        sub_question="ignored",
                        finding="A supported finding",
                        supporting_source_urls=[
                            "https://example.com/a",
                            "https://invented.example/source",
                        ],
                        confidence=0.9,
                    )
                ]
            ),
        ]
    )
    search_provider = Mock()
    search_provider.search = AsyncMock(
        return_value=[
            SearchResult(
                title="Source A",
                url="https://example.com/a",
                snippet="Snippet A",
                source_domain="example.com",
            )
        ]
    )
    extractor = Mock()
    extractor.extract = AsyncMock(
        return_value=ExtractedContent(
            title="Source A",
            url="https://example.com/a",
            extracted_text="Extracted text",
            extraction_status=ExtractionStatus.SUCCESS,
        )
    )
    researcher = Researcher(
        llm,
        search_provider,
        extractor,
        PromptLoader(),
    )

    result = asyncio.run(
        researcher.research(
            "Research topic",
            "What are the effects?",
        )
    )

    assert result.findings[0].sub_question == "What are the effects?"
    assert [str(url) for url in result.findings[0].supporting_source_urls] == [
        "https://example.com/a"
    ]
    assert result.source_metadata[0].title == "Source A"
    search_provider.search.assert_awaited_once_with(
        "effective query",
        max_results=None,
    )


def test_researcher_continues_when_one_source_extraction_fails() -> None:
    llm = Mock()
    llm.generate_structured = AsyncMock(
        return_value=ResearcherOutput(findings=[]),
    )
    search_provider = Mock()
    search_provider.search = AsyncMock(
        return_value=[
            SearchResult(
                title="Bad source",
                url="https://example.com/bad",
                snippet="Bad snippet",
                source_domain="example.com",
            ),
            SearchResult(
                title="Good source",
                url="https://example.com/good",
                snippet="Good snippet",
                source_domain="example.com",
            ),
        ]
    )
    extractor = Mock()
    extractor.extract = AsyncMock(
        side_effect=[
            ContentExtractionError("failed"),
            ExtractedContent(
                title="Good source",
                url="https://example.com/good",
                extracted_text="Good text",
                extraction_status=ExtractionStatus.SUCCESS,
            ),
        ]
    )
    researcher = Researcher(
        llm,
        search_provider,
        extractor,
        PromptLoader(),
    )

    result = asyncio.run(
        researcher.research(
            "Research topic",
            "Sub-question",
            search_query="query",
        )
    )

    assert result.source_metadata[0].source_id
    assert result.source_metadata[1].source_id
    assert extractor.extract.await_count == 2


def test_analyst_returns_validated_analysis() -> None:
    llm = Mock()
    llm.generate_structured = AsyncMock(
        return_value=AnalysisResult(
            is_sufficient=False,
            missing_topics=["Costs"],
            additional_queries=["renewable energy costs"],
            evidence_assessment=EvidenceAssessment(
                coverage="Partial",
                conflicts=[],
                confidence=0.7,
                limitations=["Few sources"],
            ),
        )
    )
    analyst = ResearchAnalyst(llm, PromptLoader(), _settings())
    plan = ResearchPlan(
        research_topic="Renewable energy",
        sub_questions=["What are the costs?"],
        expected_output="A report",
    )

    result = asyncio.run(analyst.analyze(plan, []))

    assert result.is_sufficient is False
    assert result.missing_topics == ["Costs"]
    assert result.additional_queries == ["renewable energy costs"]


def test_report_generator_attaches_known_source_ids() -> None:
    llm = Mock()
    llm.generate_structured = AsyncMock(
        return_value=ReportOutput(
            title="Renewable energy",
            executive_summary="Summary",
            sections=[
                ReportSectionOutput(
                    heading="Effects",
                    content="A supported claim.",
                    source_ids=["source-abc"],
                )
            ],
            conclusion="Conclusion",
            limitations=["Limited evidence"],
        )
    )
    generator = ReportGenerator(llm, PromptLoader())
    plan = ResearchPlan(
        research_topic="Renewable energy",
        sub_questions=["What are the effects?"],
        expected_output="A report",
    )
    metadata = [
        SourceMetadata(
            source_id="source-abc",
            title="A source",
            url="https://example.com/source",
        )
    ]

    report = asyncio.run(
        generator.generate(plan, [], metadata)
    )

    assert report.sections[0].source_ids == ["source-abc"]
    assert str(report.sections[0].source_urls[0]) == (
        "https://example.com/source"
    )
    assert report.source_registry["source-abc"].title == "A source"
    assert report.limitations == ["Limited evidence"]


def test_report_generator_drops_unknown_citation() -> None:
    llm = Mock()
    llm.generate_structured = AsyncMock(
        return_value=ReportOutput(
            title="Renewable energy",
            executive_summary="Summary",
            sections=[
                ReportSectionOutput(
                    heading="Effects",
                    content="A claim.",
                    source_ids=["invented-source"],
                )
            ],
            conclusion="Conclusion",
        )
    )
    generator = ReportGenerator(llm, PromptLoader())
    plan = ResearchPlan(
        research_topic="Renewable energy",
        sub_questions=["What are the effects?"],
        expected_output="A report",
    )

    report = asyncio.run(generator.generate(plan, [], []))

    assert report.sections[0].source_ids == []
    assert report.references == []


def test_report_generator_drops_url_shaped_source_ids() -> None:
    llm = Mock()
    llm.generate_structured = AsyncMock(
        return_value=ReportOutput(
            title="Renewable energy",
            executive_summary="Summary",
            executive_summary_source_ids=[
                "https://example.com/invalid"
            ],
            sections=[
                ReportSectionOutput(
                    heading="Effects",
                    content="A claim.",
                    source_ids=["https://example.com/invalid"],
                )
            ],
            conclusion="Conclusion",
            conclusion_source_ids=["https://example.com/invalid"],
        )
    )
    generator = ReportGenerator(llm, PromptLoader())
    plan = ResearchPlan(
        research_topic="Renewable energy",
        sub_questions=["What are the effects?"],
        expected_output="A report",
    )

    report = asyncio.run(
        generator.generate(
            plan,
            [],
            [
                SourceMetadata(
                    source_id="source-1234567890ab",
                    title="A source",
                    url="https://example.com/source",
                )
            ],
        )
    )

    assert report.executive_summary_source_ids == []
    assert report.sections[0].source_ids == []
    assert report.conclusion_source_ids == []

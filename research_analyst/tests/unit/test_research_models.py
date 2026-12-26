"""Validation tests for research domain models."""

from datetime import UTC, date, datetime
from uuid import UUID

import pytest
from pydantic import ValidationError

from app.models.research import (
    ExtractedContent,
    ExtractionStatus,
    ReportSection,
    ResearchDepth,
    ResearchFinding,
    ResearchPlan,
    ResearchReport,
    ResearchRequest,
    ResearchStage,
    ResearchTask,
    ResearchTaskStatus,
    SearchResult,
    SufficiencyAssessment,
)


def test_research_request_validates_query_and_depth() -> None:
    request = ResearchRequest(
        query="  Impact of renewable energy  ",
        research_depth="deep",
        user_preferences={"format": "brief"},
    )

    assert request.query == "Impact of renewable energy"
    assert request.research_depth is ResearchDepth.DEEP

    with pytest.raises(ValidationError):
        ResearchRequest(query=" ")


def test_research_plan_requires_sub_questions() -> None:
    plan = ResearchPlan(
        research_topic="Renewable energy",
        sub_questions=["What are the benefits?"],
        expected_output="A concise report",
    )

    assert plan.sub_questions == ["What are the benefits?"]

    with pytest.raises(ValidationError):
        ResearchPlan(
            research_topic="Renewable energy",
            sub_questions=[],
            expected_output="A concise report",
        )


def test_search_result_validates_url_and_publication_date() -> None:
    result = SearchResult(
        title="A source",
        url="https://example.com/article",
        snippet="A useful snippet",
        source_domain="example.com",
        publication_date="2025-01-15",
    )

    assert str(result.url) == "https://example.com/article"
    assert result.publication_date == date(2025, 1, 15)

    with pytest.raises(ValidationError):
        SearchResult(
            title="A source",
            url="not-a-url",
            snippet="A useful snippet",
            source_domain="example.com",
        )


def test_extracted_content_validates_status() -> None:
    content = ExtractedContent(
        title="A source",
        url="https://example.com/article",
        extracted_text="Extracted text",
        extraction_status="success",
    )

    assert content.extraction_status is ExtractionStatus.SUCCESS


def test_research_finding_preserves_source_urls() -> None:
    finding = ResearchFinding(
        sub_question="What changed?",
        finding="A verified finding",
        supporting_source_urls=[
            "https://example.com/a",
            "https://example.com/b",
        ],
        confidence=0.85,
    )

    assert [str(url) for url in finding.supporting_source_urls] == [
        "https://example.com/a",
        "https://example.com/b",
    ]

    with pytest.raises(ValidationError):
        ResearchFinding(
            sub_question="What changed?",
            finding="A finding",
            confidence=1.2,
        )


def test_research_report_serializes_dates_and_urls() -> None:
    report = ResearchReport(
        title="Renewable energy",
        executive_summary="Summary",
        sections=[
            ReportSection(
                heading="Overview",
                content="Content",
                source_urls=["https://example.com/source"],
            )
        ],
        conclusion="Conclusion",
        references=["https://example.com/source"],
        generated_at=datetime(2025, 1, 15, tzinfo=UTC),
        research_metadata={"iterations": 2, "sufficient": True},
    )

    dumped = report.model_dump(mode="json")

    assert dumped["generated_at"] == "2025-01-15T00:00:00Z"
    assert dumped["references"] == ["https://example.com/source"]
    assert dumped["research_metadata"]["iterations"] == 2


def test_research_task_validates_status_and_stage() -> None:
    task = ResearchTask(
        task_id="12345678-1234-5678-1234-567812345678",
        status="in_progress",
        current_stage="searching",
        progress_message="Searching sources",
    )

    assert task.task_id == UUID("12345678-1234-5678-1234-567812345678")
    assert task.status is ResearchTaskStatus.IN_PROGRESS
    assert task.current_stage is ResearchStage.SEARCHING


def test_sufficiency_assessment_validates_confidence() -> None:
    assessment = SufficiencyAssessment(
        is_sufficient=True,
        confidence=0.9,
        reasoning="Enough independent sources were found.",
    )

    assert assessment.is_sufficient is True

    with pytest.raises(ValidationError):
        SufficiencyAssessment(
            is_sufficient=True,
            confidence=-0.1,
            reasoning="Invalid confidence",
        )

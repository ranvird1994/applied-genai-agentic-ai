"""Pydantic models for the research domain."""

from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Annotated
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    JsonValue,
    StringConstraints,
)

NonEmptyString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ResearchDepth(StrEnum):
    """Supported levels of research depth."""

    QUICK = "quick"
    STANDARD = "standard"
    DEEP = "deep"


class ExtractionStatus(StrEnum):
    """Outcome of extracting content from a source."""

    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"


class ResearchTaskStatus(StrEnum):
    """Lifecycle status for an asynchronous research task."""

    PENDING = "pending"
    QUEUED = "queued"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


class ResearchStage(StrEnum):
    """Stages that a research task can currently execute."""

    PLANNING = "planning"
    SEARCHING = "searching"
    EXTRACTING = "extracting"
    ANALYZING = "analyzing"
    REPORTING = "reporting"
    GENERATING_REPORT = "generating_report"
    ADDITIONAL_RESEARCH = "additional_research"
    COMPLETED = "completed"
    FAILED = "failed"


class DomainModel(BaseModel):
    """Base configuration shared by research domain models."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )


class ResearchRequest(DomainModel):
    """A request to perform autonomous research."""

    query: NonEmptyString
    research_depth: ResearchDepth = ResearchDepth.STANDARD
    model: NonEmptyString | None = None
    user_preferences: dict[str, str] | None = None


class ResearchPlan(DomainModel):
    """A plan for investigating a research topic."""

    research_topic: NonEmptyString
    sub_questions: list[NonEmptyString] = Field(min_length=1)
    expected_output: NonEmptyString


class SearchResult(DomainModel):
    """A search result returned by a web-search provider."""

    title: NonEmptyString
    url: HttpUrl
    snippet: str
    source_domain: NonEmptyString
    publication_date: date | None = None
    position: int | None = Field(default=None, ge=1)


class ExtractedContent(DomainModel):
    """Text extracted from a source URL."""

    title: NonEmptyString
    url: HttpUrl
    extracted_text: str
    extraction_status: ExtractionStatus


class ResearchFinding(DomainModel):
    """A finding tied to a sub-question and supporting URLs."""

    sub_question: NonEmptyString
    finding: NonEmptyString
    supporting_source_urls: list[HttpUrl] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_assessment: NonEmptyString | None = None


class ReportSection(DomainModel):
    """A section in a generated research report."""

    heading: NonEmptyString
    content: NonEmptyString
    source_urls: list[HttpUrl] = Field(default_factory=list)
    source_ids: list[NonEmptyString] = Field(default_factory=list)


class SourceRegistryEntry(DomainModel):
    """A source title and URL mapped by a report citation ID."""

    title: NonEmptyString
    url: HttpUrl


class ResearchReport(DomainModel):
    """A completed research report."""

    title: NonEmptyString
    executive_summary: NonEmptyString
    executive_summary_source_ids: list[NonEmptyString] = Field(
        default_factory=list
    )
    sections: list[ReportSection] = Field(min_length=1)
    conclusion: NonEmptyString
    conclusion_source_ids: list[NonEmptyString] = Field(default_factory=list)
    references: list[HttpUrl] = Field(default_factory=list)
    source_registry: dict[NonEmptyString, SourceRegistryEntry] = Field(
        default_factory=dict
    )
    limitations: list[NonEmptyString] = Field(default_factory=list)
    generated_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC)
    )
    research_metadata: dict[str, JsonValue] = Field(default_factory=dict)


class ResearchTask(DomainModel):
    """Current status information for an asynchronous research task."""

    task_id: UUID
    status: ResearchTaskStatus
    current_stage: ResearchStage
    progress_message: NonEmptyString
    error: NonEmptyString | None = None


class SufficiencyAssessment(DomainModel):
    """Assessment of whether gathered evidence is sufficient."""

    is_sufficient: bool
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: NonEmptyString

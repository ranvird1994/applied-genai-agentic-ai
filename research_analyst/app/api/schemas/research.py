"""Structured request and response schemas for the research API."""

from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, StringConstraints

from app.models.research import (
    ResearchDepth,
    ResearchStage,
    ResearchTaskStatus,
)


class ResearchRequestSchema(BaseModel):
    """API request for starting a research task."""

    model_config = ConfigDict(extra="forbid")

    query: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            min_length=1,
            max_length=4000,
        ),
    ]
    research_depth: ResearchDepth = ResearchDepth.STANDARD
    model: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            min_length=1,
            max_length=128,
        ),
    ] | None = None


class ResearchAcceptedResponse(BaseModel):
    """Response returned after accepting a research task."""

    task_id: UUID
    status: ResearchTaskStatus
    message: str
    model: str


class ResearchTaskResponse(BaseModel):
    """Current status and progress for a research task."""

    task_id: UUID
    status: ResearchTaskStatus
    current_stage: ResearchStage
    progress_message: str
    error: str | None = None


class HealthResponse(BaseModel):
    """Application health response."""

    status: str
    app_name: str
    app_env: str
    default_model: str
    available_models: list[str]


class ErrorResponse(BaseModel):
    """A safe API error response."""

    error: str
    detail: str

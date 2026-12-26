"""Research task endpoints."""

from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Request, Response

from app.api.schemas.research import (
    ResearchAcceptedResponse,
    ResearchRequestSchema,
    ResearchTaskResponse,
)
from app.models.research import ResearchReport, ResearchRequest
from app.services.research_service import ResearchService

router = APIRouter(prefix="/api/research", tags=["research"])


def _service(request: Request) -> ResearchService:
    return request.app.state.research_service


@router.post(
    "",
    response_model=ResearchAcceptedResponse,
    status_code=202,
)
async def submit_research(
    request_schema: ResearchRequestSchema,
    background_tasks: BackgroundTasks,
    request: Request,
) -> ResearchAcceptedResponse:
    """Accept a research task for asynchronous execution."""
    service = _service(request)
    research_request = ResearchRequest(
        query=request_schema.query,
        research_depth=request_schema.research_depth,
        model=request_schema.model,
    )
    task = await service.submit(research_request)
    background_tasks.add_task(
        service.execute,
        task.task_id,
        research_request,
    )
    return ResearchAcceptedResponse(
        task_id=task.task_id,
        status=task.status,
        message="Research task accepted",
        model=request_schema.model or request.app.state.settings.gemini_model,
    )


@router.get("/{task_id}", response_model=ResearchTaskResponse)
async def get_research_task(
    task_id: UUID,
    request: Request,
) -> ResearchTaskResponse:
    """Get current status and progress for a task."""
    task = await _service(request).get_task(task_id)
    return ResearchTaskResponse(
        task_id=task.task_id,
        status=task.status,
        current_stage=task.current_stage,
        progress_message=task.progress_message,
        error=task.error,
    )


@router.get("/{task_id}/result", response_model=ResearchReport)
async def get_research_result(
    task_id: UUID,
    request: Request,
) -> ResearchReport:
    """Get the completed report."""
    return await _service(request).get_result(task_id)


@router.get("/{task_id}/download")
async def download_research_report(
    task_id: UUID,
    request: Request,
) -> Response:
    """Download a completed report as Markdown."""
    markdown = await _service(request).get_markdown(task_id)
    return Response(
        content=markdown,
        media_type="text/markdown",
        headers={
            "Content-Disposition": (
                f'attachment; filename="research-{task_id}.md"'
            )
        },
    )

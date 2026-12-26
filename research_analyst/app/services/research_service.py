"""Asynchronous research task management and execution."""

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Protocol
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict

from app.core.config import Settings, validate_research_configuration
from app.core.exceptions import (
    InvalidResearchRequestError,
    ResearchTaskFailedError,
    TaskNotFoundError,
    TaskNotReadyError,
)
from app.graph.state import ResearchState
from app.models.research import (
    ResearchReport,
    ResearchRequest,
    ResearchStage,
    ResearchTask,
    ResearchTaskStatus,
)

logger = logging.getLogger(__name__)


class ResearchWorkflowProtocol(Protocol):
    """Workflow operations required by the research service."""

    def stream(
        self,
        request: ResearchRequest,
    ) -> AsyncIterator[dict[str, object]]:
        """Stream workflow node updates."""
        ...


WorkflowFactory = Callable[[str | None], ResearchWorkflowProtocol]


class TaskRecord(BaseModel):
    """Internal state for an asynchronous research task."""

    model_config = ConfigDict(validate_assignment=True)

    task_id: UUID
    status: ResearchTaskStatus
    current_stage: ResearchStage
    progress_message: str
    error: str | None = None
    result: ResearchReport | None = None
    created_at: datetime
    updated_at: datetime
    expires_at: datetime


class TaskManager(Protocol):
    """Replaceable task store interface."""

    async def start(self) -> None:
        """Start task manager lifecycle work."""
        ...

    async def stop(self) -> None:
        """Stop task manager lifecycle work."""
        ...

    async def create(self, task_id: UUID) -> TaskRecord:
        """Create a queued task."""
        ...

    async def get(self, task_id: UUID) -> TaskRecord:
        """Get a task by ID."""
        ...

    async def update(
        self,
        task_id: UUID,
        *,
        status: ResearchTaskStatus | None = None,
        current_stage: ResearchStage | None = None,
        progress_message: str | None = None,
        error: str | None = None,
        result: ResearchReport | None = None,
    ) -> TaskRecord:
        """Update task fields."""
        ...

    async def cleanup_expired(self) -> int:
        """Delete expired tasks."""
        ...


class InMemoryTaskManager:
    """Single-process task store suitable only for one local instance."""

    def __init__(
        self,
        settings: Settings,
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._settings = settings
        self._sleep = sleep
        self._tasks: dict[UUID, TaskRecord] = {}
        self._lock = asyncio.Lock()
        self._cleanup_task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        """Start periodic expired-task cleanup."""
        if self._cleanup_task is None:
            self._cleanup_task = asyncio.create_task(self._cleanup_loop())

    async def stop(self) -> None:
        """Stop periodic cleanup."""
        if self._cleanup_task is not None:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
            self._cleanup_task = None

    async def create(self, task_id: UUID) -> TaskRecord:
        """Create a queued task."""
        now = datetime.now(UTC)
        record = TaskRecord(
            task_id=task_id,
            status=ResearchTaskStatus.QUEUED,
            current_stage=ResearchStage.PLANNING,
            progress_message="Research task queued",
            created_at=now,
            updated_at=now,
            expires_at=now
            + timedelta(seconds=self._settings.task_ttl_seconds),
        )
        async with self._lock:
            self._tasks[task_id] = record
        return record.model_copy(deep=True)

    async def get(self, task_id: UUID) -> TaskRecord:
        """Get a task by ID."""
        async with self._lock:
            record = self._tasks.get(task_id)
            if record is None:
                raise TaskNotFoundError("Research task was not found")
            return record.model_copy(deep=True)

    async def update(
        self,
        task_id: UUID,
        *,
        status: ResearchTaskStatus | None = None,
        current_stage: ResearchStage | None = None,
        progress_message: str | None = None,
        error: str | None = None,
        result: ResearchReport | None = None,
    ) -> TaskRecord:
        """Update task fields under the store lock."""
        async with self._lock:
            record = self._tasks.get(task_id)
            if record is None:
                raise TaskNotFoundError("Research task was not found")

            values = record.model_dump()
            if status is not None:
                values["status"] = status
            if current_stage is not None:
                values["current_stage"] = current_stage
            if progress_message is not None:
                values["progress_message"] = progress_message
            if error is not None:
                values["error"] = error
            if result is not None:
                values["result"] = result
            values["updated_at"] = datetime.now(UTC)
            values["expires_at"] = values["updated_at"] + timedelta(
                seconds=self._settings.task_ttl_seconds
            )
            updated = TaskRecord.model_validate(values)
            self._tasks[task_id] = updated
            return updated.model_copy(deep=True)

    async def cleanup_expired(self) -> int:
        """Delete expired tasks."""
        now = datetime.now(UTC)
        async with self._lock:
            expired = [
                task_id
                for task_id, record in self._tasks.items()
                if record.expires_at <= now
            ]
            for task_id in expired:
                del self._tasks[task_id]
        return len(expired)

    async def _cleanup_loop(self) -> None:
        while True:
            await self._sleep(
                self._settings.task_cleanup_interval_seconds
            )
            await self.cleanup_expired()


class ResearchService:
    """Submit and execute asynchronous research tasks."""

    def __init__(
        self,
        settings: Settings,
        task_manager: TaskManager,
        workflow_factory: WorkflowFactory,
    ) -> None:
        self._settings = settings
        self._task_manager = task_manager
        self._workflow_factory = workflow_factory

    @property
    def task_manager(self) -> TaskManager:
        """Return the configured task manager."""
        return self._task_manager

    async def submit(self, request: ResearchRequest) -> ResearchTask:
        """Validate configuration and accept a research task."""
        validate_research_configuration(self._settings)
        if request.model is not None:
            available = self._settings.available_gemini_models
            if request.model not in available:
                raise InvalidResearchRequestError(
                    "Unsupported Gemini model. Select one of: "
                    + ", ".join(available)
                )
        task_id = uuid4()
        await self._task_manager.create(task_id)
        return ResearchTask(
            task_id=task_id,
            status=ResearchTaskStatus.QUEUED,
            current_stage=ResearchStage.PLANNING,
            progress_message="Research task queued",
        )

    async def execute(
        self,
        task_id: UUID,
        request: ResearchRequest,
    ) -> None:
        """Execute a research task and persist its final state."""
        try:
            await self._task_manager.update(
                task_id,
                status=ResearchTaskStatus.IN_PROGRESS,
                current_stage=ResearchStage.PLANNING,
                progress_message="Planning research",
            )
            workflow = self._workflow_factory(request.model)
            state: ResearchState = {
                "original_query": request.query,
                "research_depth": request.research_depth,
                "current_iteration": 0,
                "search_queries": [],
                "search_results": [],
                "extracted_content": [],
                "research_findings": [],
                "missing_information": [],
                "additional_queries": [],
                "source_metadata": [],
                "execution_metadata": {},
                "progress_stage": ResearchStage.PLANNING,
                "progress_message": "Planning research",
                "progress_updates": [],
            }

            async for chunk in workflow.stream(request):
                for node_update in chunk.values():
                    if isinstance(node_update, dict):
                        state.update(node_update)
                        stage = node_update.get("progress_stage")
                        message = node_update.get("progress_message")
                        if isinstance(stage, ResearchStage) and isinstance(
                            message,
                            str,
                        ):
                            await self._task_manager.update(
                                task_id,
                                current_stage=stage,
                                progress_message=message,
                            )

            error = state.get("error")
            report = state.get("final_report")
            if error:
                await self._task_manager.update(
                    task_id,
                    status=ResearchTaskStatus.FAILED,
                    current_stage=ResearchStage.FAILED,
                    progress_message="Research task failed",
                    error=error,
                )
            elif report is None:
                await self._task_manager.update(
                    task_id,
                    status=ResearchTaskStatus.FAILED,
                    current_stage=ResearchStage.FAILED,
                    progress_message="Research task failed",
                    error="Workflow completed without a report",
                )
            else:
                await self._task_manager.update(
                    task_id,
                    status=ResearchTaskStatus.COMPLETED,
                    current_stage=ResearchStage.COMPLETED,
                    progress_message="Research task completed",
                    result=report,
                )
        except Exception as exc:
            logger.warning(
                "Research task execution failed",
                extra={"error_type": type(exc).__name__},
            )
            await self._task_manager.update(
                task_id,
                status=ResearchTaskStatus.FAILED,
                current_stage=ResearchStage.FAILED,
                progress_message="Research task failed",
                error=f"Research execution failed: {type(exc).__name__}",
            )

    async def get_task(self, task_id: UUID) -> ResearchTask:
        """Get current task status."""
        record = await self._task_manager.get(task_id)
        return ResearchTask(
            task_id=record.task_id,
            status=record.status,
            current_stage=record.current_stage,
            progress_message=record.progress_message,
            error=record.error,
        )

    async def get_result(self, task_id: UUID) -> ResearchReport:
        """Get a completed report."""
        record = await self._task_manager.get(task_id)
        if record.status in (
            ResearchTaskStatus.QUEUED,
            ResearchTaskStatus.IN_PROGRESS,
        ):
            raise TaskNotReadyError("Research task is still running")
        if record.status is ResearchTaskStatus.FAILED:
            raise ResearchTaskFailedError(
                record.error or "Research task failed"
            )
        if record.result is None:
            raise TaskNotReadyError("Research result is unavailable")
        return record.result

    async def get_markdown(self, task_id: UUID) -> str:
        """Render a completed report as Markdown."""
        report = await self.get_result(task_id)
        lines = [
            f"# {report.title}",
            "",
            "## Executive Summary",
            "",
            report.executive_summary,
            "",
        ]
        for section in report.sections:
            lines.extend(
                [
                    f"## {section.heading}",
                    "",
                    section.content,
                    "",
                ]
            )
        lines.extend(["## Conclusion", "", report.conclusion, ""])
        if report.limitations:
            lines.extend(["## Limitations", ""])
            lines.extend(
                [f"- {limitation}" for limitation in report.limitations]
            )
            lines.append("")
        if report.source_registry:
            lines.extend(["## References", ""])
            for source_id, source in sorted(report.source_registry.items()):
                lines.append(
                    f"- `{source_id}` [{source.title}]({source.url})"
                )
            lines.append("")
        return "\n".join(lines)

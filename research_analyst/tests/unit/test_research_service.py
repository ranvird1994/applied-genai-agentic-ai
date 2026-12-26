"""Unit tests for the in-memory task manager."""

import asyncio
from uuid import UUID

from app.core.config import Settings
from app.models.research import (
    ResearchStage,
    ResearchTaskStatus,
)
from app.services.research_service import InMemoryTaskManager


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        task_ttl_seconds=0.01,
    )


def test_concurrent_updates_preserve_separate_tasks() -> None:
    manager = InMemoryTaskManager(_settings())

    async def run() -> None:
        first = UUID("12345678-1234-5678-1234-567812345678")
        second = UUID("87654321-4321-8765-4321-876543218765")
        await manager.create(first)
        await manager.create(second)
        await asyncio.gather(
            manager.update(
                first,
                status=ResearchTaskStatus.IN_PROGRESS,
                current_stage=ResearchStage.SEARCHING,
                progress_message="First task",
            ),
            manager.update(
                second,
                status=ResearchTaskStatus.IN_PROGRESS,
                current_stage=ResearchStage.ANALYZING,
                progress_message="Second task",
            ),
        )

        first_record = await manager.get(first)
        second_record = await manager.get(second)
        assert first_record.progress_message == "First task"
        assert first_record.current_stage is ResearchStage.SEARCHING
        assert second_record.progress_message == "Second task"
        assert second_record.current_stage is ResearchStage.ANALYZING

    asyncio.run(run())


def test_expired_tasks_are_cleaned_up() -> None:
    manager = InMemoryTaskManager(_settings())

    async def run() -> None:
        task_id = UUID("12345678-1234-5678-1234-567812345678")
        await manager.create(task_id)
        await asyncio.sleep(0.02)

        assert await manager.cleanup_expired() == 1

    asyncio.run(run())

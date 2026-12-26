"""FastAPI integration tests using a fake workflow."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.core.config import Settings
from app.main import create_app
from app.models.research import (
    ResearchReport,
    ResearchRequest,
    ResearchStage,
)
from app.services.research_service import (
    InMemoryTaskManager,
    ResearchService,
)


class FakeWorkflow:
    """Fake workflow that exposes progress and a final report."""

    def __init__(
        self,
        report: ResearchReport,
        *,
        started: asyncio.Event | None = None,
        release: asyncio.Event | None = None,
    ) -> None:
        self._report = report
        self._started = started
        self._release = release

    async def stream(
        self,
        request: ResearchRequest,
    ) -> AsyncIterator[dict[str, object]]:
        if self._started is not None:
            self._started.set()
        if self._release is not None:
            await self._release.wait()
        yield {
            "planner": {
                "progress_stage": ResearchStage.PLANNING,
                "progress_message": "Planning research",
            }
        }
        yield {
            "report": {
                "progress_stage": ResearchStage.REPORTING,
                "progress_message": "Generating report",
                "final_report": self._report,
                "error": None,
            }
        }
        yield {
            "completed": {
                "progress_stage": ResearchStage.COMPLETED,
                "progress_message": "Research task completed",
            }
        }


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        app_name="Test Research Agent",
        app_env="test",
        gemini_api_key="test-gemini-key",
        serper_api_key="test-serper-key",
    )


def _report() -> ResearchReport:
    return ResearchReport(
        title="Test report",
        executive_summary="Summary",
        sections=[
            {
                "heading": "Overview",
                "content": "Content",
            }
        ],
        conclusion="Conclusion",
    )


def _service(
    workflow: FakeWorkflow,
) -> tuple[ResearchService, InMemoryTaskManager]:
    settings = _settings()
    manager = InMemoryTaskManager(settings)
    service = ResearchService(
        settings,
        manager,
        workflow_factory=lambda model=None: workflow,
    )
    return service, manager


async def _request(
    app: Any,
    method: str,
    url: str,
    **kwargs: object,
) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        return await client.request(method, url, **kwargs)


def test_health_and_research_lifecycle() -> None:
    service, _ = _service(FakeWorkflow(_report()))
    app = create_app(_settings(), research_service=service)

    async def run() -> None:
        async with app.router.lifespan_context(app):
            response = await _request(app, "GET", "/api/health")
            assert response.status_code == 200
            assert response.json()["status"] == "healthy"
            assert response.json()["default_model"] == "gemini-3.5-flash-lite"
            assert (
                "gemini-3.5-flash-lite"
                in response.json()["available_models"]
            )

            frontend = await _request(app, "GET", "/")
            assert frontend.status_code == 200
            assert "Autonomous Research Agent" in frontend.text
            assert 'id="gemini-model"' in frontend.text

            css = await _request(app, "GET", "/static/css/style.css")
            assert css.status_code == 200
            assert "text/css" in css.headers["content-type"]

            script = await _request(app, "GET", "/static/js/app.js")
            assert script.status_code == 200
            assert "javascript" in script.headers["content-type"]

            accepted = await _request(
                app,
                "POST",
                "/api/research",
                json={
                    "query": "Research topic",
                    "research_depth": "standard",
                },
            )
            assert accepted.status_code == 202
            task_id = accepted.json()["task_id"]

            status = await _request(
                app,
                "GET",
                f"/api/research/{task_id}",
            )
            assert status.status_code == 200
            assert status.json()["status"] == "completed"

            result = await _request(
                app,
                "GET",
                f"/api/research/{task_id}/result",
            )
            assert result.status_code == 200
            assert result.json()["title"] == "Test report"

            download = await _request(
                app,
                "GET",
                f"/api/research/{task_id}/download",
            )
            assert download.status_code == 200
            assert download.headers["content-type"].startswith("text/markdown")
            assert "# Test report" in download.text

    asyncio.run(run())


def test_pending_result_returns_conflict() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    service, _ = _service(
        FakeWorkflow(
            _report(),
            started=started,
            release=release,
        )
    )
    app = create_app(_settings(), research_service=service)

    async def run() -> None:
        async with app.router.lifespan_context(app):
            post_task = asyncio.create_task(
                _request(
                    app,
                    "POST",
                    "/api/research",
                    json={"query": "Research topic"},
                )
            )
            await started.wait()
            task_id = (
                await service.submit(
                    ResearchRequest(query="Second task")
                )
            ).task_id
            pending = await _request(
                app,
                "GET",
                f"/api/research/{task_id}/result",
            )
            assert pending.status_code == 409
            release.set()
            await post_task

    asyncio.run(run())


def test_validation_and_not_found_responses() -> None:
    service, _ = _service(FakeWorkflow(_report()))
    app = create_app(_settings(), research_service=service)

    async def run() -> None:
        async with app.router.lifespan_context(app):
            invalid = await _request(
                app,
                "POST",
                "/api/research",
                json={"query": ""},
            )
            assert invalid.status_code == 422

            missing = await _request(
                app,
                "GET",
                "/api/research/12345678-1234-5678-1234-567812345678",
            )
            assert missing.status_code == 404

    asyncio.run(run())


def test_unsupported_model_returns_validation_error() -> None:
    service, _ = _service(FakeWorkflow(_report()))
    app = create_app(_settings(), research_service=service)

    async def run() -> None:
        async with app.router.lifespan_context(app):
            response = await _request(
                app,
                "POST",
                "/api/research",
                json={
                    "query": "Research topic",
                    "model": "unsupported-model",
                },
            )
            assert response.status_code == 422
            assert "Unsupported Gemini model" in response.json()["detail"]

    asyncio.run(run())


def test_selected_model_is_passed_to_workflow_factory() -> None:
    captured_models: list[str | None] = []
    settings = _settings()
    manager = InMemoryTaskManager(settings)
    service = ResearchService(
        settings,
        manager,
        workflow_factory=lambda model=None: (
            captured_models.append(model)
            or FakeWorkflow(_report())
        ),
    )
    app = create_app(settings, research_service=service)

    async def run() -> None:
        async with app.router.lifespan_context(app):
            response = await _request(
                app,
                "POST",
                "/api/research",
                json={
                    "query": "Research topic",
                    "model": "gemini-3.6-flash",
                },
            )
            assert response.status_code == 202
            assert response.json()["model"] == "gemini-3.6-flash"
            assert captured_models == ["gemini-3.6-flash"]

    asyncio.run(run())


def test_concurrent_research_requests_get_distinct_tasks() -> None:
    service, _ = _service(FakeWorkflow(_report()))
    app = create_app(_settings(), research_service=service)

    async def run() -> None:
        async with app.router.lifespan_context(app):
            responses = await asyncio.gather(
                _request(
                    app,
                    "POST",
                    "/api/research",
                    json={"query": "First research request"},
                ),
                _request(
                    app,
                    "POST",
                    "/api/research",
                    json={"query": "Second research request"},
                ),
            )

            assert [response.status_code for response in responses] == [
                202,
                202,
            ]
            task_ids = [
                response.json()["task_id"]
                for response in responses
            ]
            assert task_ids[0] != task_ids[1]

    asyncio.run(run())

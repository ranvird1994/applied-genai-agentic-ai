"""FastAPI application factory and lifecycle management."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import health, research
from app.api.schemas.research import ErrorResponse
from app.core.config import Settings, get_settings
from app.core.exceptions import (
    ConfigurationError,
    InvalidResearchRequestError,
    ResearchAgentError,
    ResearchTaskFailedError,
    TaskNotFoundError,
    TaskNotReadyError,
)
from app.core.logging import configure_logging
from app.graph.workflow import create_research_workflow
from app.services.llm_service import GeminiLLMService
from app.services.research_service import (
    InMemoryTaskManager,
    ResearchService,
)
from app.tools.content_extractor import SafeContentExtractor
from app.tools.web_search import SerperSearchProvider

logger = logging.getLogger(__name__)
UI_DIRECTORY = Path(__file__).resolve().parent / "ui"


def create_app(
    settings: Settings | None = None,
    *,
    research_service: ResearchService | None = None,
) -> FastAPI:
    """Create a configured FastAPI application."""
    app_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        configure_logging(app_settings)
        task_manager = application.state.task_manager
        await task_manager.start()
        try:
            yield
        finally:
            await task_manager.stop()

    app = FastAPI(
        title=app_settings.app_name,
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = app_settings

    if research_service is None:
        task_manager = InMemoryTaskManager(app_settings)

        def workflow_factory(model: str | None = None) -> Any:
            effective_settings = app_settings
            if model is not None:
                effective_settings = app_settings.model_copy(
                    update={"gemini_model": model}
                )
            llm = GeminiLLMService(effective_settings)
            search = SerperSearchProvider(effective_settings)
            extractor = SafeContentExtractor(effective_settings)
            return create_research_workflow(
                effective_settings,
                llm,
                search,
                extractor,
            )

        research_service = ResearchService(
            app_settings,
            task_manager,
            workflow_factory,
        )
    else:
        task_manager = research_service.task_manager

    app.state.task_manager = task_manager
    app.state.research_service = research_service

    app.include_router(health.router)
    app.include_router(research.router)
    app.add_api_route(
        "/",
        lambda: FileResponse(UI_DIRECTORY / "index.html"),
        methods=["GET"],
        include_in_schema=False,
    )
    app.mount(
        "/static",
        StaticFiles(directory=UI_DIRECTORY),
        name="static",
    )

    _register_exception_handlers(app)
    return app


def _register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def validation_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        del request
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(
                error="validation_error",
                detail="Request validation failed",
            ).model_dump(),
        )

    @app.exception_handler(ConfigurationError)
    async def configuration_handler(
        request: Request,
        exc: ConfigurationError,
    ) -> JSONResponse:
        del request, exc
        return JSONResponse(
            status_code=503,
            content=ErrorResponse(
                error="configuration_error",
                detail="Research configuration is unavailable",
            ).model_dump(),
        )

    @app.exception_handler(TaskNotFoundError)
    async def task_not_found_handler(
        request: Request,
        exc: TaskNotFoundError,
    ) -> JSONResponse:
        del request, exc
        return JSONResponse(
            status_code=404,
            content=ErrorResponse(
                error="task_not_found",
                detail="Research task was not found",
            ).model_dump(),
        )

    @app.exception_handler(InvalidResearchRequestError)
    async def invalid_request_handler(
        request: Request,
        exc: InvalidResearchRequestError,
    ) -> JSONResponse:
        del request
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(
                error="invalid_request",
                detail=str(exc),
            ).model_dump(),
        )

    @app.exception_handler(TaskNotReadyError)
    async def task_not_ready_handler(
        request: Request,
        exc: TaskNotReadyError,
    ) -> JSONResponse:
        del request, exc
        return JSONResponse(
            status_code=409,
            content=ErrorResponse(
                error="task_not_ready",
                detail="Research task is still running",
            ).model_dump(),
        )

    @app.exception_handler(ResearchTaskFailedError)
    async def task_failed_handler(
        request: Request,
        exc: ResearchTaskFailedError,
    ) -> JSONResponse:
        del request
        return JSONResponse(
            status_code=409,
            content=ErrorResponse(
                error="task_failed",
                detail=str(exc),
            ).model_dump(),
        )

    @app.exception_handler(ResearchAgentError)
    async def research_error_handler(
        request: Request,
        exc: ResearchAgentError,
    ) -> JSONResponse:
        del request
        logger.warning(
            "Research API error",
            extra={"error_type": type(exc).__name__},
        )
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error="research_error",
                detail="Research operation failed",
            ).model_dump(),
        )

    @app.exception_handler(Exception)
    async def generic_error_handler(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        del request
        logger.exception(
            "Unhandled API error",
            extra={"error_type": type(exc).__name__},
        )
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error="internal_error",
                detail="An unexpected error occurred",
            ).model_dump(),
        )


app = create_app()

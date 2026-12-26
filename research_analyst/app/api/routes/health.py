"""Health endpoint."""

from fastapi import APIRouter, Request

from app.api.schemas.research import HealthResponse

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """Return application health without exposing secrets."""
    settings = request.app.state.settings
    return HealthResponse(
        status="healthy",
        app_name=settings.app_name,
        app_env=settings.app_env,
        default_model=settings.gemini_model,
        available_models=settings.available_gemini_models,
    )

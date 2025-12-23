"""
Health Router - Service health check endpoints
"""
from fastapi import APIRouter
from pydantic import BaseModel

from app.services.tts import TTSService


router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    device: dict


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Check service health.
    
    Returns device information and model status.
    """
    tts = TTSService.get_instance()
    
    return HealthResponse(
        status="healthy",
        model_loaded=tts.is_model_loaded(),
        device=tts.get_device_info(),
    )


@router.get("/")
async def root():
    """Root endpoint - service info."""
    return {
        "service": "TTS API",
        "version": "1.0.0",
        "model": "Chatterbox TTS",
        "docs": "/docs",
    }

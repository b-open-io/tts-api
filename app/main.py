"""
TTS API - Main Application Entry Point
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings, setup_model_cache
from app.routers import synthesize, voices, health
from app.services.tts import TTSService


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan - startup and shutdown."""
    settings = get_settings()
    
    # Setup model cache directories
    setup_model_cache()
    
    print(f"[TTS API] Starting on port {settings.port}")
    print(f"[TTS API] Device: {settings.device}")
    print(f"[TTS API] Data directory: {settings.data_dir}")
    print(f"[TTS API] Voices directory: {settings.voices_dir}")
    
    # Optionally preload model on startup
    if settings.preload_model:
        print("[TTS API] Preloading model...")
        try:
            tts = TTSService.get_instance()
            tts.load_model()
            print("[TTS API] Model preloaded successfully")
        except Exception as e:
            print(f"[TTS API] Warning: Failed to preload model: {e}")
    
    yield
    
    print("[TTS API] Shutting down")


app = FastAPI(
    title="TTS API",
    description="Text-to-Speech API powered by Chatterbox TTS",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(health.router)
app.include_router(synthesize.router)
app.include_router(voices.router)


if __name__ == "__main__":
    import uvicorn
    
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=True,
    )

"""
TTS API - Main Application Entry Point
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.routers import synthesize, voices, health


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan - startup and shutdown."""
    settings = get_settings()
    print(f"[TTS API] Starting on port {settings.port}")
    print(f"[TTS API] Device: {settings.device}")
    print(f"[TTS API] Data directory: {settings.data_dir}")
    
    # Model will be loaded on first request (lazy loading)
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

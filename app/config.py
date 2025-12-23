"""
TTS API Configuration
"""
import os
from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Server
    port: int = 8000
    host: str = "0.0.0.0"
    
    # Device (cuda, cpu, mps)
    device: str = "cuda"
    
    # Paths - support Railway volume mount
    data_dir: str = os.environ.get("RAILWAY_VOLUME_MOUNT_PATH", "./data")
    
    # TTS Settings
    default_voice: str = "default"
    max_text_length: int = 5000
    
    # Optional API key authentication
    api_key: str | None = None
    
    # Model caching
    preload_model: bool = False  # Set to True to load model on startup
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
    
    @property
    def voices_dir(self) -> Path:
        """Get the voices directory path."""
        path = Path(self.data_dir) / "voices"
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    @property
    def models_dir(self) -> Path:
        """Get the models cache directory path."""
        path = Path(self.data_dir) / "models"
        path.mkdir(parents=True, exist_ok=True)
        return path


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


def setup_model_cache():
    """Configure HuggingFace and PyTorch to use persistent storage."""
    settings = get_settings()
    
    # Set cache directories to persistent volume
    cache_dir = Path(settings.data_dir) / "huggingface"
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    os.environ.setdefault("HF_HOME", str(cache_dir))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(cache_dir))
    os.environ.setdefault("HF_DATASETS_CACHE", str(cache_dir / "datasets"))
    
    torch_dir = Path(settings.data_dir) / "torch"
    torch_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_HOME", str(torch_dir))
    
    print(f"[Config] Model cache: {cache_dir}")
    print(f"[Config] Torch cache: {torch_dir}")

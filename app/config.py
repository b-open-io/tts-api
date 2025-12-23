"""
TTS API Configuration
"""
from functools import lru_cache
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Server
    port: int = 8000
    host: str = "0.0.0.0"
    
    # Device (cuda, cpu, mps)
    device: str = "cuda"
    
    # Paths
    data_dir: str = "./data"
    
    # TTS Settings
    default_voice: str = "default"
    max_text_length: int = 5000
    
    # Optional API key authentication
    api_key: str | None = None
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()

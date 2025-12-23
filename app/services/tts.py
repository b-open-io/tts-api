"""
Chatterbox TTS Service Wrapper
"""
import io
import os
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import torch
from chatterbox.tts import ChatterboxTTS

from app.config import get_settings



class TTSService:
    """Wrapper for Chatterbox TTS model."""
    
    _instance: Optional["TTSService"] = None
    _model: Optional[ChatterboxTTS] = None
    
    def __init__(self):
        self.settings = get_settings()
        self.voices_dir = Path(self.settings.data_dir) / "voices"
        self.voices_dir.mkdir(parents=True, exist_ok=True)
        
    @classmethod
    def get_instance(cls) -> "TTSService":
        """Get singleton instance."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    def _get_device(self) -> str:
        """Determine the best available device."""
        device = self.settings.device.lower()
        
        if device == "cuda" and torch.cuda.is_available():
            return "cuda"
        elif device == "mps" and torch.backends.mps.is_available():
            return "mps"
        else:
            if device not in ("cpu",):
                print(f"[TTS] {device} not available, falling back to CPU")
            return "cpu"
    
    def load_model(self) -> ChatterboxTTS:
        """Load the TTS model (lazy loading)."""
        if self._model is None:
            device = self._get_device()
            print(f"[TTS] Loading Chatterbox model on {device}...")
            self._model = ChatterboxTTS.from_pretrained(device=device)
            print(f"[TTS] Model loaded successfully")
        return self._model
    
    def get_voice_path(self, voice_id: str) -> Optional[Path]:
        """Get the path to a voice reference file."""
        if voice_id == "default":
            # Use built-in default (no audio prompt)
            return None
        
        voice_path = self.voices_dir / f"{voice_id}.wav"
        if voice_path.exists():
            return voice_path
        
        return None
    
    def synthesize(
        self,
        text: str,
        voice_id: str = "default",
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
    ) -> bytes:
        """
        Synthesize speech from text.
        
        Args:
            text: Text to synthesize
            voice_id: Voice ID to use
            exaggeration: Emotion exaggeration (0-1)
            cfg_weight: Classifier-free guidance weight
            
        Returns:
            WAV audio bytes
        """
        model = self.load_model()
        
        # Get voice reference if specified
        voice_path = self.get_voice_path(voice_id)
        
        # Generate audio
        if voice_path:
            wav = model.generate(
                text,
                audio_prompt_path=str(voice_path),
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
            )
        else:
            wav = model.generate(
                text,
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
            )
        
        # Convert to bytes using soundfile
        buffer = io.BytesIO()
        # Convert from torch tensor to numpy, ensure correct shape (samples,) or (samples, channels)
        wav_np = wav.squeeze().cpu().numpy()
        sf.write(buffer, wav_np, model.sr, format="WAV")
        buffer.seek(0)
        
        return buffer.read()
    
    def list_voices(self) -> list[dict]:
        """List all available voices."""
        voices = [{"id": "default", "name": "Default", "custom": False}]
        
        for voice_file in self.voices_dir.glob("*.wav"):
            voice_id = voice_file.stem
            voices.append({
                "id": voice_id,
                "name": voice_id,
                "custom": True,
            })
        
        return voices
    
    def add_voice(self, voice_id: str, audio_data: bytes) -> dict:
        """Add a new custom voice."""
        voice_path = self.voices_dir / f"{voice_id}.wav"
        voice_path.write_bytes(audio_data)
        
        return {
            "id": voice_id,
            "name": voice_id,
            "custom": True,
        }
    
    def delete_voice(self, voice_id: str) -> bool:
        """Delete a custom voice."""
        if voice_id == "default":
            return False
        
        voice_path = self.voices_dir / f"{voice_id}.wav"
        if voice_path.exists():
            voice_path.unlink()
            return True
        
        return False
    
    def is_model_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._model is not None
    
    def get_device_info(self) -> dict:
        """Get device information."""
        return {
            "configured": self.settings.device,
            "active": self._get_device(),
            "cuda_available": torch.cuda.is_available(),
            "mps_available": torch.backends.mps.is_available(),
        }

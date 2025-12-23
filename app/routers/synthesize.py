"""
Synthesize Router - Text-to-Speech generation endpoint
"""
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app.config import get_settings
from app.services.tts import TTSService


router = APIRouter()


class SynthesizeRequest(BaseModel):
    """Request body for speech synthesis."""
    
    text: str = Field(..., description="Text to synthesize", min_length=1)
    voice_id: str = Field(default="default", description="Voice ID to use")
    exaggeration: float = Field(
        default=0.5, 
        ge=0.0, 
        le=1.0,
        description="Emotion exaggeration (0-1)"
    )
    cfg_weight: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Classifier-free guidance weight"
    )


@router.post(
    "/synthesize",
    response_class=Response,
    responses={
        200: {
            "content": {"audio/wav": {}},
            "description": "Generated audio in WAV format"
        }
    }
)
async def synthesize(request: SynthesizeRequest):
    """
    Generate speech from text.
    
    Returns audio in WAV format.
    """
    settings = get_settings()
    
    # Validate text length
    if len(request.text) > settings.max_text_length:
        raise HTTPException(
            status_code=400,
            detail=f"Text too long. Maximum {settings.max_text_length} characters."
        )
    
    try:
        tts = TTSService.get_instance()
        audio_bytes = tts.synthesize(
            text=request.text,
            voice_id=request.voice_id,
            exaggeration=request.exaggeration,
            cfg_weight=request.cfg_weight,
        )
        
        return Response(
            content=audio_bytes,
            media_type="audio/wav",
            headers={
                "Content-Disposition": "attachment; filename=speech.wav"
            }
        )
    
    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail=f"Voice '{request.voice_id}' not found"
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Synthesis failed: {str(e)}"
        )

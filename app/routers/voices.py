"""
Voices Router - Voice management endpoints
"""
from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from pydantic import BaseModel

from app.services.tts import TTSService


router = APIRouter(prefix="/voices", tags=["voices"])


class VoiceInfo(BaseModel):
    """Voice information."""
    id: str
    name: str
    custom: bool


class VoiceListResponse(BaseModel):
    """Response for listing voices."""
    voices: list[VoiceInfo]


@router.get("", response_model=VoiceListResponse)
async def list_voices():
    """List all available voices."""
    tts = TTSService.get_instance()
    voices = tts.list_voices()
    return VoiceListResponse(voices=voices)


@router.get("/{voice_id}", response_model=VoiceInfo)
async def get_voice(voice_id: str):
    """Get information about a specific voice."""
    tts = TTSService.get_instance()
    voices = tts.list_voices()
    
    for voice in voices:
        if voice["id"] == voice_id:
            return VoiceInfo(**voice)
    
    raise HTTPException(status_code=404, detail=f"Voice '{voice_id}' not found")


@router.post("", response_model=VoiceInfo)
async def create_voice(
    name: str = Form(..., description="Voice name/ID"),
    audio: UploadFile = File(..., description="Audio reference file (WAV)")
):
    """
    Create a new voice from an audio sample.
    
    The audio should be a clear ~10 second clip of the target voice.
    """
    # Validate file type
    if not audio.filename or not audio.filename.lower().endswith(('.wav', '.mp3', '.flac')):
        raise HTTPException(
            status_code=400,
            detail="Audio file must be WAV, MP3, or FLAC format"
        )
    
    # Sanitize voice name
    voice_id = name.lower().replace(" ", "-").replace("_", "-")
    
    # Read audio data
    audio_data = await audio.read()
    
    # Add voice
    tts = TTSService.get_instance()
    voice = tts.add_voice(voice_id, audio_data)
    
    return VoiceInfo(**voice)


@router.delete("/{voice_id}")
async def delete_voice(voice_id: str):
    """Delete a custom voice."""
    if voice_id == "default":
        raise HTTPException(
            status_code=400,
            detail="Cannot delete the default voice"
        )
    
    tts = TTSService.get_instance()
    deleted = tts.delete_voice(voice_id)
    
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail=f"Voice '{voice_id}' not found"
        )
    
    return {"message": f"Voice '{voice_id}' deleted"}

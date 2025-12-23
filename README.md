# TTS API Service

A standalone Text-to-Speech API service powered by [Chatterbox TTS](https://github.com/resemble-ai/chatterbox), designed for use by multiple AI agents and applications.

## Overview

- **Repository**: github.com/b-open-io/tts-api
- **Runtime**: Python 3.11 + FastAPI
- **Model**: Chatterbox Turbo (~4GB)
- **Deployment**: Railway with GPU

## Quick Start

### Local Development

```bash
# Create virtual environment
python3.11 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the server (CPU mode for testing)
python -m app.main

# Or with uvicorn
uvicorn app.main:app --reload --port 8000
```

### With GPU (Railway/CUDA)

```bash
# The model will be downloaded automatically on first run
# Requires NVIDIA GPU with CUDA support
DEVICE=cuda uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/synthesize` | Generate speech from text |
| `POST` | `/voices` | Create a new voice from audio sample |
| `GET` | `/voices` | List available voices |
| `GET` | `/voices/{id}` | Get voice details + sample |
| `DELETE` | `/voices/{id}` | Delete a custom voice |
| `GET` | `/health` | Service health check |

## Usage Examples

### Generate Speech

```bash
curl -X POST http://localhost:8000/synthesize \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello, I am Flow!", "voice_id": "default"}' \
  --output speech.wav
```

### Clone a Voice

```bash
curl -X POST http://localhost:8000/voices \
  -F "name=my-voice" \
  -F "audio=@reference.wav"
```

### From TypeScript/Node.js

```typescript
const response = await fetch("http://localhost:8000/synthesize", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    text: "Hello! I'm Flow, your AI assistant.",
    voice_id: "default"
  })
});
const audioBuffer = await response.arrayBuffer();
fs.writeFileSync("output.wav", Buffer.from(audioBuffer));
```

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `PORT` | Server port | `8000` |
| `DEVICE` | PyTorch device (cuda/cpu/mps) | `cuda` |
| `DATA_DIR` | Path for models and voices | `./data` |
| `DEFAULT_VOICE` | Default voice ID | `default` |
| `API_KEY` | Optional API key for auth | (none) |
| `MAX_TEXT_LENGTH` | Maximum text length | `5000` |

## Project Structure

```
tts-api/
├── app/
│   ├── __init__.py
│   ├── main.py           # FastAPI app entry
│   ├── config.py         # Configuration
│   ├── routers/
│   │   ├── synthesize.py # TTS generation endpoint
│   │   ├── voices.py     # Voice management
│   │   └── health.py     # Health checks
│   └── services/
│       ├── tts.py        # Chatterbox wrapper
│       └── voices.py     # Voice storage
├── data/
│   └── voices/           # Voice reference files
├── Dockerfile
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Deployment

### Railway

1. Connect this repo to Railway
2. Enable GPU (NVIDIA H100 recommended)
3. Set environment variables
4. Deploy

Railway GPU pricing: ~$0.000463/sec for H100

## License

MIT

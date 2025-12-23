FROM python:3.12-slim

WORKDIR /app

# Install system dependencies for audio processing
RUN apt-get update && apt-get install -y \
    libsndfile1 \
    ffmpeg \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install dependencies
COPY requirements.txt .

# Install PyTorch first (CPU version for smaller image, GPU will be used at runtime)
RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# Install other dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Install chatterbox without deps to avoid version conflicts
RUN pip install --no-cache-dir chatterbox-tts --no-deps

# Copy application code
COPY . .

# Create data directory (will be overridden by volume mount)
RUN mkdir -p /app/data/voices /app/data/models

# Set environment variables
ENV PORT=8000
ENV HOST=0.0.0.0
ENV DEVICE=cuda
ENV DATA_DIR=/data
# HuggingFace cache - store models on persistent volume
ENV HF_HOME=/data/huggingface
ENV TRANSFORMERS_CACHE=/data/huggingface
ENV TORCH_HOME=/data/torch

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run the application
CMD ["python", "-m", "app.main"]

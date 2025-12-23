FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for audio processing
RUN apt-get update && apt-get install -y \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create data directory
RUN mkdir -p /app/data/voices

# Set environment variables
ENV PORT=8000
ENV HOST=0.0.0.0
ENV DEVICE=cuda
ENV DATA_DIR=/app/data

# Expose port
EXPOSE 8000

# Run the application
CMD ["python", "-m", "app.main"]

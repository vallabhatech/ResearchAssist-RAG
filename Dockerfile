FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency files
COPY pyproject.toml requirements.txt* ./

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    (pip install --no-cache-dir -r requirements.txt 2>/dev/null || pip install --no-cache-dir -e .)

# Copy application code
COPY . .

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

# Hugging Face Spaces uses PORT env var, default to 7860
ENV PORT=7860

# Expose port (Hugging Face Spaces will use PORT env var)
EXPOSE 7860

# Run the API server on the port specified by Hugging Face
CMD uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-7860}


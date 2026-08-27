# ---------------------------------------------------
# Python Hybrid Search API Daemon
# ---------------------------------------------------
FROM python:3.11-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy Python application source code
COPY src/ /app/src/

# Set Python path to easily run scripts from anywhere
ENV PYTHONPATH=/app/src

# Download the embedding model into the image and verify it can run offline.
RUN python -c "from fastembed import TextEmbedding; from emb_config import MODEL_CACHE_DIR, MODEL_NAME; model = TextEmbedding(MODEL_NAME, cache_dir=MODEL_CACHE_DIR); assert len(next(model.embed(['image build verification']))) == 384"

ENV HF_HUB_OFFLINE=1

# Default command to run the daemon
CMD ["python", "src/daemon.py"]

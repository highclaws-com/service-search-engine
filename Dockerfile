# ---------------------------------------------------
# Python Hybrid Search API Daemon
# ---------------------------------------------------
FROM python:3.12.15-slim-trixie

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.lock /app/requirements.lock
RUN pip install --no-cache-dir --require-hashes -r /app/requirements.lock

# Copy Python application source code
COPY src/ /app/src/

# Set Python path to easily run scripts from anywhere
ENV PYTHONPATH=/app/src

# Download the embedding model into the image and verify it can run offline.
ADD https://huggingface.co/ibm-granite/granite-embedding-97m-multilingual-r2/resolve/835ad14087e140460703cf0fae09f97d469d65c2/onnx/model.onnx \
    https://huggingface.co/ibm-granite/granite-embedding-97m-multilingual-r2/resolve/835ad14087e140460703cf0fae09f97d469d65c2/tokenizer.json \
    /opt/embedding_model/
RUN python -c "from emb_provider import emb_provider_api; assert len(emb_provider_api(None, 'test')[0]) == 384"

# Default command to run the daemon
CMD ["python", "src/daemon.py"]

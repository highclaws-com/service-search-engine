# ---------------------------------------------------
# Python Hybrid Search API Daemon
# ---------------------------------------------------
FROM python:3.11-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy Python application source code
COPY src/ /app/src/

# Set Python path to easily run scripts from anywhere
ENV PYTHONPATH=/app/src

# When you add your Python search API (e.g., FastAPI), uncomment and modify below:
# EXPOSE 8000
# CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]

# Default command placeholder
CMD ["python"]

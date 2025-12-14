FROM python:3.11-slim

# Prevent Python from writing pyc files / buffering stdout
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# System deps (pycocotools + pillow için genelde yeterli)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy application code + models
COPY app /app/app
COPY src /app/src
COPY models /app/models

# Expose FastAPI port
EXPOSE 8000

# Required entrypoint (as requested)
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

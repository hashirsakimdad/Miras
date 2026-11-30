FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libraqm0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY ml_pipeline/requirements.txt ml_pipeline/requirements-train.txt ml_pipeline/
COPY backend/requirements.txt backend/
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r backend/requirements.txt
COPY pyproject.toml ./
COPY ml_pipeline ml_pipeline
COPY backend backend

EXPOSE 8000
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]

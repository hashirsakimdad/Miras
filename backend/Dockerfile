FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libraqm0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY ml_pipeline/requirements.txt ml_pipeline/requirements-train.txt ml_pipeline/
COPY backend/requirements.txt backend/
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r backend/requirements.txt
# Runtime for the fine-tuned GGUF model (prebuilt CPU wheel). Build with --build-arg WITH_LLM=0 to leave it out;
# the API then audits with the arithmetic checks only.
ARG WITH_LLM=1
RUN if [ "$WITH_LLM" = "1" ]; then \
      pip install --no-cache-dir "llama-cpp-python>=0.3" \
        --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu \
      && python -c "import llama_cpp"; \
    fi
COPY pyproject.toml ./
COPY ml_pipeline ml_pipeline
COPY backend backend

EXPOSE 8000
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]

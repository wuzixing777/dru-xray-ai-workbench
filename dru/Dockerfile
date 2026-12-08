FROM pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DRU_BACKEND=pytorch \
    DRU_PRECISION=fp32 \
    DRU_DEVICE=cuda:0 \
    DRU_MAX_CONCURRENCY=1 \
    DRU_DYNAMIC_BATCHING=true \
    DRU_BATCH_MAX_SIZE=4 \
    DRU_BATCH_MAX_WAIT_MS=20 \
    DRU_BATCH_MAX_QUEUE_SIZE=32

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
COPY code/service/requirements_service.txt /app/code/service/requirements_service.txt

RUN pip install --no-cache-dir -r /app/requirements.txt

COPY code /app/code

WORKDIR /app/code

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]

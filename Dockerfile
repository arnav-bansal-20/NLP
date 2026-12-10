FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    CIVICLENS_HOST=0.0.0.0 \
    CIVICLENS_PORT=8888 \
    CIVICLENS_DB_PATH=/app/db/civiclens_operator.db \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config.yaml .
COPY configs ./configs
COPY dashboard ./dashboard
COPY src ./src
COPY scripts ./scripts
COPY models ./models
COPY results ./results
COPY data/annotations ./data/annotations
COPY data/supervised ./data/supervised

RUN mkdir -p /app/db /app/data/metadata /app/results/logs

EXPOSE 8888

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8888/api/health || exit 1

CMD ["python", "dashboard/server.py"]

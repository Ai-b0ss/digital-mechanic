FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt \
    && groupadd --gid 10001 dm \
    && useradd --uid 10001 --gid 10001 --create-home --home-dir /home/dm --shell /usr/sbin/nologin dm \
    && mkdir -p /data/state /data/index /data/manuals /data/backups

COPY . .

RUN chmod -R a+rX /app \
    && sed -i 's/\r$//' /app/deploy/backup-cron.sh \
    && chmod a+rx /app/deploy/backup-cron.sh \
    && chown -R dm:dm /data/state /data/index /data/backups

EXPOSE 8000

USER dm

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-X", "utf8", "-B", "-c", "import sys, urllib.request\nwith urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=3) as resp:\n    sys.exit(0 if resp.status == 200 else 1)"]

CMD ["python", "-X", "utf8", "-B", "scripts/serve.py"]

FROM runtime AS ingest

USER root

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        tesseract-ocr-rus \
        tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-ingest.in ./
RUN python -m pip install --no-cache-dir -r requirements-ingest.in

USER dm

HEALTHCHECK NONE

ENTRYPOINT ["python", "-X", "utf8", "-B", "scripts/ingest_manuals.py"]

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt requirements-serve.txt setup.py ./
RUN pip install -r requirements-serve.txt
COPY shieldcall ./shieldcall
COPY scripts ./scripts
COPY configs ./configs
RUN pip install -e . --no-deps
# The platform sets PORT; the sidecar reads SHIELDCALL_SIDECAR_PORT.
CMD ["sh", "-c", "SHIELDCALL_SIDECAR_PORT=${PORT:-8765} python scripts/run_sidecar.py"]

# syntax=docker/dockerfile:1.7
# CarePulse AI - one image, one public port.
#   nginx :$PORT  ->  /           Streamlit UI      (127.0.0.1:8501)
#                 ->  /api, /docs FastAPI + Swagger (127.0.0.1:8000)
# The model is trained inside the build so the pickles always match the
# scikit-learn version they are loaded with.

# ---------------------------------------------------------------- builder
FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
WORKDIR /src
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY ml/ ml/
RUN cd ml && python train_model.py > /tmp/train.log 2>&1 \
    || (tail -50 /tmp/train.log && exit 1); tail -5 /tmp/train.log

# ---------------------------------------------------------------- runtime
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" PORT=7860 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    MALLOC_ARENA_MAX=2
RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr nginx-light curl \
 && rm -rf /var/lib/apt/lists/* \
 && useradd -m -u 1000 app
COPY --from=builder /opt/venv /opt/venv
WORKDIR /home/app/carepulse
COPY --chown=app:app . .
COPY --from=builder --chown=app:app /src/ml/models/ ml/models/
RUN chmod +x deploy/start.sh
USER app
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD curl -fsS "http://127.0.0.1:${PORT}/api/health" || exit 1
CMD ["deploy/start.sh"]

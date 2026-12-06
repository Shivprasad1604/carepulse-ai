#!/usr/bin/env bash
# Starts the API, the UI and the proxy. If any of them dies the container
# exits, so the platform restarts it instead of serving a half-dead app.
set -euo pipefail
PORT="${PORT:-7860}"
sed "s/__PORT__/${PORT}/" deploy/nginx.conf > /tmp/nginx.conf

uvicorn app.main:app --host 127.0.0.1 --port 8000 --proxy-headers &

# The UI is a thin client of the API (CAREPULSE_API_URL), so the model is
# loaded once, in the API process only.
# XSRF is off because hosted platforms (e.g. Hugging Face Spaces) embed the
# app in a cross-site iframe, where Streamlit's XSRF cookie breaks uploads.
CAREPULSE_API_URL="http://127.0.0.1:8000" streamlit run ui/app.py \
  --server.address 127.0.0.1 --server.port 8501 --server.headless true \
  --server.maxUploadSize 10 --server.enableXsrfProtection false \
  --server.enableCORS false &

nginx -c /tmp/nginx.conf -g 'daemon off;' &
echo "[start] CarePulse on :${PORT}  (UI /  ·  API /api  ·  docs /docs)"
wait -n
echo "[start] a process exited - stopping container" >&2
exit 1

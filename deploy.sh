#!/usr/bin/env bash
# One-line deploy: download weights -> build -> start -> health check.
#   git clone https://github.com/andkhalov/SciLibMath_v2p.git && cd SciLibMath_v2p && ./deploy.sh
set -euo pipefail
cd "$(dirname "$0")"

PORT="${SCILIBMATH_PORT:-8102}"

echo "[1/3] Downloading weights (~470 MB, skipped if already present)..."
python3 scripts/download_weights.py

echo "[2/3] Building and starting the worker..."
docker compose up -d --build

echo "[3/3] Waiting for the worker on port ${PORT}..."
for _ in $(seq 1 90); do
    if curl -fsS "http://localhost:${PORT}/health" >/dev/null 2>&1; then
        echo "Worker is up: $(curl -fsS "http://localhost:${PORT}/health")"
        echo
        echo "Try it:"
        echo "  curl -X POST http://localhost:${PORT}/embed -H 'Content-Type: application/json' \\"
        echo "       -d '{\"content\": \"n^2 is even implies n is even\", \"modality\": \"en\"}'"
        exit 0
    fi
    sleep 2
done

echo "ERROR: worker did not become healthy in 180 s. Check: docker compose logs scilibmath" >&2
exit 1

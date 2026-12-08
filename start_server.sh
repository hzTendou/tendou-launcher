#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

TENDOU_VERSION="0.19.0-stable"
if [ -f "$ROOT_DIR/VERSION.txt" ]; then
    TENDOU_VERSION="$(tr -d '\r\n' < "$ROOT_DIR/VERSION.txt")"
fi

export LD_LIBRARY_PATH="$ROOT_DIR/releases/tendou-v${TENDOU_VERSION}/bin:$ROOT_DIR/releases/tendou-v0.18.0-stable/bin:$ROOT_DIR/releases/tendou-v0.17.1-stable/bin:$ROOT_DIR/llama.cpp/build-linux/bin:$ROOT_DIR/releases/tendou-v0.17.0-stable/bin:$ROOT_DIR/releases/tendou-v0.16.3-stable/bin:$ROOT_DIR/releases/tendou-v0.16.2-stable/bin:$ROOT_DIR/releases/tendou-v0.16.1-stable/bin:$ROOT_DIR/releases/tendou-v0.16.0-stable/bin:$ROOT_DIR/releases/tendou-v0.15.0-stable/bin:/usr/local/cuda-13.2/lib64:${LD_LIBRARY_PATH:-}"
export GGML_CUDA_REGISTER_HOST="${GGML_CUDA_REGISTER_HOST:-1}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
export OMP_PLACES="${OMP_PLACES:-cores}"

if [ -n "${TENDOU_PYTHON:-}" ] && [ -x "${TENDOU_PYTHON}" ]; then
    PYTHON_BIN="${TENDOU_PYTHON}"
elif [ -x "$ROOT_DIR/.venv-audit/bin/python" ]; then
    PYTHON_BIN="$ROOT_DIR/.venv-audit/bin/python"
elif [ -x "$ROOT_DIR/.venv/bin/python" ]; then
    PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
else
    PYTHON_BIN="python3"
fi

exec "$PYTHON_BIN" "$ROOT_DIR/atlas_server.py" "$@"

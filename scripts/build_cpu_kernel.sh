#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TENDOU_VERSION="0.18.0-stable"
if [ -f VERSION.txt ]; then
    TENDOU_VERSION="$(tr -d '\r\n' < VERSION.txt)"
fi
REL_BIN="releases/tendou-v${TENDOU_VERSION}/bin"

cmake --build llama.cpp/build-linux --target ggml-cpu ggml-base -j "$(nproc)"
mkdir -p llama.cpp/build/bin/Release "${REL_BIN}"
cp -af llama.cpp/build-linux/bin/libggml-cpu.so* llama.cpp/build/bin/Release/
cp -af llama.cpp/build-linux/bin/libggml-cpu.so* "${REL_BIN}/"
cp -af llama.cpp/build-linux/bin/libggml-base.so* llama.cpp/build/bin/Release/
cp -af llama.cpp/build-linux/bin/libggml-base.so* "${REL_BIN}/"
echo "[BUILD_CPU_KERNEL] Success: libggml-cpu.so and libggml-base.so rebuilt and synced (-march=native -> ${REL_BIN})."

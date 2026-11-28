#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

cmake --build llama.cpp/build-linux --target ggml-cpu ggml-base -j "$(nproc)"
mkdir -p llama.cpp/build/bin/Release releases/tendou-v0.17.1-stable/bin
cp -af llama.cpp/build-linux/bin/libggml-cpu.so* llama.cpp/build/bin/Release/
cp -af llama.cpp/build-linux/bin/libggml-cpu.so* releases/tendou-v0.17.1-stable/bin/
cp -af llama.cpp/build-linux/bin/libggml-base.so* llama.cpp/build/bin/Release/
cp -af llama.cpp/build-linux/bin/libggml-base.so* releases/tendou-v0.17.1-stable/bin/
echo "[BUILD_CPU_KERNEL] Success: libggml-cpu.so and libggml-base.so rebuilt and synced (-march=native)."

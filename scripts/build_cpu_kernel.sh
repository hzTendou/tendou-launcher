#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TENDOU_VERSION="0.19.0-stable"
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
python3 - "${REL_BIN}" llama.cpp/build-linux/bin llama.cpp/build/bin/Release << 'PY'
import os, sys
for d in sys.argv[1:]:
    if not os.path.isdir(d): continue
    for fn in os.listdir(d):
        p = os.path.join(d, fn)
        if not os.path.islink(p) and os.path.isfile(p) and os.path.getsize(p) < 256:
            raw = open(p, "rb").read()
            if raw.startswith(b"IntxLNK\x01"):
                tgt = raw[8:].decode("utf-16-le", errors="ignore").rstrip("\x00")
                if tgt:
                    os.unlink(p)
                    os.symlink(tgt, p)
PY
echo "[BUILD_CPU_KERNEL] Success: libggml-cpu.so and libggml-base.so rebuilt and synced (-march=native -> ${REL_BIN})."

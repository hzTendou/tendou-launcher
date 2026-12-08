#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TENDOU_VERSION="0.19.0-stable"
if [ -f VERSION.txt ]; then
    TENDOU_VERSION="$(tr -d '\r\n' < VERSION.txt)"
fi
REL_DIR="releases/tendou-v${TENDOU_VERSION}"

cp -f src/atlas/atlas-engine.cpp llama.cpp/examples/atlas-engine/atlas-engine.cpp
cp -f src/atlas/atlas-engine.h   llama.cpp/examples/atlas-engine/atlas-engine.h
cp -f src/atlas/atlas-moe-cache.h llama.cpp/examples/atlas-engine/atlas-moe-cache.h
cp -f src/atlas/atlas-iouring-dma.h llama.cpp/examples/atlas-engine/atlas-iouring-dma.h
cp -f src/atlas/atlas-ple-cache.h    llama.cpp/examples/atlas-engine/atlas-ple-cache.h
cp -f src/atlas/atlas-direct-arena.h llama.cpp/examples/atlas-engine/atlas-direct-arena.h
cp -f src/atlas/atlas-expert-atlas.h llama.cpp/examples/atlas-engine/atlas-expert-atlas.h
cp -f src/atlas/CMakeLists.txt   llama.cpp/examples/atlas-engine/CMakeLists.txt

mkdir -p \
    "${REL_DIR}/source/src/atlas" \
    "${REL_DIR}/source/llama.cpp/src" \
    "${REL_DIR}/source/llama.cpp/src/models" \
    "${REL_DIR}/source/llama.cpp/common" \
    "${REL_DIR}/source/llama.cpp/ggml/include" \
    "${REL_DIR}/source/llama.cpp/ggml/src" \
    "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cpu/arch/x86" \
    "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cuda"
rm -f \
    "${REL_DIR}/source"/atlas-*.h \
    "${REL_DIR}/source"/atlas-*.cpp \
    "${REL_DIR}/source/autotune.py" \
    "${REL_DIR}/source/server.py" \
    "${REL_DIR}/source"/ui_*.py
cp -f src/atlas/atlas-engine.cpp "${REL_DIR}/source/src/atlas/atlas-engine.cpp"
cp -f src/atlas/atlas-engine.h   "${REL_DIR}/source/src/atlas/atlas-engine.h"
cp -f src/atlas/atlas-moe-cache.h "${REL_DIR}/source/src/atlas/atlas-moe-cache.h"
cp -f src/atlas/atlas-iouring-dma.h "${REL_DIR}/source/src/atlas/atlas-iouring-dma.h"
cp -f src/atlas/atlas-ple-cache.h "${REL_DIR}/source/src/atlas/atlas-ple-cache.h"
cp -f src/atlas/atlas-direct-arena.h "${REL_DIR}/source/src/atlas/atlas-direct-arena.h"
cp -f src/atlas/atlas-expert-atlas.h "${REL_DIR}/source/src/atlas/atlas-expert-atlas.h"
cp -f src/atlas/CMakeLists.txt   "${REL_DIR}/source/src/atlas/CMakeLists.txt"
cp -f src/atlas/__init__.py      "${REL_DIR}/source/src/atlas/__init__.py"
cp -f src/atlas/native_server.py "${REL_DIR}/source/src/atlas/native_server.py"
cp -f src/atlas/autotune.py      "${REL_DIR}/source/src/atlas/autotune.py"
cp -f src/atlas/server.py        "${REL_DIR}/source/src/atlas/server.py"
cp -f src/atlas/ui_config.py     "${REL_DIR}/source/src/atlas/ui_config.py"
cp -f src/atlas/ui_telemetry.py  "${REL_DIR}/source/src/atlas/ui_telemetry.py"
cp -f src/atlas/ui_chats.py      "${REL_DIR}/source/src/atlas/ui_chats.py"
cp -f src/atlas/ui_api.py        "${REL_DIR}/source/src/atlas/ui_api.py"
cp -f llama.cpp/src/llama-model.cpp "${REL_DIR}/source/llama.cpp/src/llama-model.cpp"
cp -f llama.cpp/src/llama-model.h   "${REL_DIR}/source/llama.cpp/src/llama-model.h"
cp -f llama.cpp/src/llama-model-loader.cpp "${REL_DIR}/source/llama.cpp/src/llama-model-loader.cpp"
cp -f llama.cpp/src/llama-mmap.h    "${REL_DIR}/source/llama.cpp/src/llama-mmap.h"
cp -f llama.cpp/src/llama-mmap.cpp  "${REL_DIR}/source/llama.cpp/src/llama-mmap.cpp"
cp -f llama.cpp/src/llama-graph.h   "${REL_DIR}/source/llama.cpp/src/llama-graph.h"
cp -f llama.cpp/src/llama-graph.cpp "${REL_DIR}/source/llama.cpp/src/llama-graph.cpp"
cp -f llama.cpp/src/llama-context.cpp "${REL_DIR}/source/llama.cpp/src/llama-context.cpp"
cp -f llama.cpp/src/llama-cparams.h "${REL_DIR}/source/llama.cpp/src/llama-cparams.h"
cp -f llama.cpp/src/llama-ext.h     "${REL_DIR}/source/llama.cpp/src/llama-ext.h"
cp -f llama.cpp/src/llama-kv-cache.cpp "${REL_DIR}/source/llama.cpp/src/llama-kv-cache.cpp"
cp -f llama.cpp/src/llama-memory-hybrid-idx.cpp "${REL_DIR}/source/llama.cpp/src/llama-memory-hybrid-idx.cpp"
cp -f llama.cpp/src/llama-sampler.cpp "${REL_DIR}/source/llama.cpp/src/llama-sampler.cpp"
cp -f llama.cpp/src/models/qwen3next.cpp "${REL_DIR}/source/llama.cpp/src/models/qwen3next.cpp"
cp -f llama.cpp/src/models/qwen4exp.cpp "${REL_DIR}/source/llama.cpp/src/models/qwen4exp.cpp"
cp -f llama.cpp/src/models/delta-net-base.cpp "${REL_DIR}/source/llama.cpp/src/models/delta-net-base.cpp"
cp -f llama.cpp/common/arg.cpp      "${REL_DIR}/source/llama.cpp/common/arg.cpp"
cp -f llama.cpp/common/common.cpp   "${REL_DIR}/source/llama.cpp/common/common.cpp"
cp -f llama.cpp/common/fit.cpp      "${REL_DIR}/source/llama.cpp/common/fit.cpp"
cp -f llama.cpp/common/sampling.cpp "${REL_DIR}/source/llama.cpp/common/sampling.cpp"
cp -f llama.cpp/common/speculative.cpp "${REL_DIR}/source/llama.cpp/common/speculative.cpp"
cp -f llama.cpp/ggml/include/ggml.h "${REL_DIR}/source/llama.cpp/ggml/include/ggml.h"
cp -f llama.cpp/ggml/include/ggml-atlas.h "${REL_DIR}/source/llama.cpp/ggml/include/ggml-atlas.h"
cp -f llama.cpp/ggml/include/ggml-cpu.h "${REL_DIR}/source/llama.cpp/ggml/include/ggml-cpu.h"
cp -f llama.cpp/ggml/include/ggml-cuda.h "${REL_DIR}/source/llama.cpp/ggml/include/ggml-cuda.h"
cp -f llama.cpp/ggml/src/ggml.c     "${REL_DIR}/source/llama.cpp/ggml/src/ggml.c"
cp -f llama.cpp/ggml/src/ggml-backend.cpp "${REL_DIR}/source/llama.cpp/ggml/src/ggml-backend.cpp"
cp -f llama.cpp/ggml/src/ggml-quants.c "${REL_DIR}/source/llama.cpp/ggml/src/ggml-quants.c"
cp -f llama.cpp/ggml/src/ggml-quants.h "${REL_DIR}/source/llama.cpp/ggml/src/ggml-quants.h"
cp -f llama.cpp/ggml/src/ggml-cpu/arch-fallback.h "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cpu/arch-fallback.h"
cp -f llama.cpp/ggml/src/ggml-cpu/quants.h "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cpu/quants.h"
cp -f llama.cpp/ggml/src/ggml-cpu/ggml-cpu.c "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cpu/ggml-cpu.c"
cp -f llama.cpp/ggml/src/ggml-cpu/ggml-cpu.cpp "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cpu/ggml-cpu.cpp"
cp -f llama.cpp/ggml/src/ggml-cpu/ops.cpp "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cpu/ops.cpp"
cp -f llama.cpp/ggml/src/ggml-cpu/arch/x86/quants.c "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cpu/arch/x86/quants.c"
cp -f llama.cpp/ggml/src/ggml-cuda/atlas-hc.cu "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cuda/atlas-hc.cu"
cp -f llama.cpp/ggml/src/ggml-cuda/atlas-hc.cuh "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cuda/atlas-hc.cuh"
cp -f llama.cpp/ggml/src/ggml-cuda/atlas-moe-cache.cu "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cuda/atlas-moe-cache.cu"
cp -f llama.cpp/ggml/src/ggml-cuda/atlas-moe-cache.cuh "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cuda/atlas-moe-cache.cuh"
cp -f llama.cpp/ggml/src/ggml-cuda/convert.cu "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cuda/convert.cu"
cp -f llama.cpp/ggml/src/ggml-cuda/convert.cuh "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cuda/convert.cuh"
cp -f llama.cpp/ggml/src/ggml-cuda/cpy.cu "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cuda/cpy.cu"
cp -f llama.cpp/ggml/src/ggml-cuda/fattn-common.cuh "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cuda/fattn-common.cuh"
cp -f llama.cpp/ggml/src/ggml-cuda/fattn-vec.cuh "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cuda/fattn-vec.cuh"
cp -f llama.cpp/ggml/src/ggml-cuda/fattn.cu "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cuda/fattn.cu"
cp -f llama.cpp/ggml/src/ggml-cuda/getrows.cu "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cuda/getrows.cu"
cp -f llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu"
cp -f llama.cpp/ggml/src/ggml-cuda/mmf.cu "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cuda/mmf.cu"
cp -f llama.cpp/ggml/src/ggml-cuda/mmf.cuh "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cuda/mmf.cuh"
cp -f llama.cpp/ggml/src/ggml-cuda/mmq-config-blackwell.cuh "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cuda/mmq-config-blackwell.cuh"
cp -f llama.cpp/ggml/src/ggml-cuda/mmq.cu "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cuda/mmq.cu"
cp -f llama.cpp/ggml/src/ggml-cuda/mmq.cuh "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cuda/mmq.cuh"
cp -f llama.cpp/ggml/src/ggml-cuda/mmvf.cu "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cuda/mmvf.cu"
cp -f llama.cpp/ggml/src/ggml-cuda/mmvf.cuh "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cuda/mmvf.cuh"
cp -f llama.cpp/ggml/src/ggml-cuda/mmvq.cu "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cuda/mmvq.cu"
cp -f llama.cpp/ggml/src/ggml-cuda/rope.cu "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cuda/rope.cu"
cp -f llama.cpp/ggml/src/ggml-cuda/set-rows.cu "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cuda/set-rows.cu"
cp -f llama.cpp/ggml/src/ggml-cuda/top-k.cu "${REL_DIR}/source/llama.cpp/ggml/src/ggml-cuda/top-k.cu"

export PATH="/usr/local/cuda-13.2/bin:/usr/local/cuda/bin:$PATH"

GGML_LTO_OPT="${TENDOU_GGML_LTO:-ON}"
GGML_FA_ALL_QUANTS_OPT="${TENDOU_CUDA_FA_ALL_QUANTS:-ON}"

NEED_CONFIGURE=0
if [ ! -f llama.cpp/build-linux/CMakeCache.txt ]; then
    NEED_CONFIGURE=1
elif ! grep -q "^GGML_LTO:BOOL=${GGML_LTO_OPT}$" llama.cpp/build-linux/CMakeCache.txt || \
     ! grep -q "^GGML_CUDA_FA_ALL_QUANTS:BOOL=${GGML_FA_ALL_QUANTS_OPT}$" llama.cpp/build-linux/CMakeCache.txt; then
    NEED_CONFIGURE=1
fi

if [ "$NEED_CONFIGURE" -eq 1 ]; then
    cmake -S llama.cpp -B llama.cpp/build-linux -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER=gcc-14 \
        -DCMAKE_CXX_COMPILER=g++-14 \
        -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.2/bin/nvcc \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="120a" \
        -DGGML_CUDA_FA_ALL_QUANTS="${GGML_FA_ALL_QUANTS_OPT}" \
        -DGGML_LTO="${GGML_LTO_OPT}" \
        -DGGML_NATIVE=ON \
        -DGGML_OPENMP=ON \
        -DBUILD_SHARED_LIBS=ON
fi

cmake --build llama.cpp/build-linux --target llama-atlas-engine llama-server -j "$(nproc)"

mkdir -p llama.cpp/build/bin/Release "${REL_DIR}/bin"
cp -f llama.cpp/build-linux/bin/llama-atlas-engine llama.cpp/build-linux/bin/tendou-engine
cp -f llama.cpp/build-linux/bin/llama-atlas-engine llama.cpp/build/bin/Release/llama-atlas-engine
cp -f llama.cpp/build-linux/bin/llama-atlas-engine llama.cpp/build/bin/Release/tendou-engine
cp -f llama.cpp/build-linux/bin/llama-atlas-engine "${REL_DIR}/bin/tendou-engine"
cp -f llama.cpp/build-linux/bin/llama-atlas-engine "${REL_DIR}/bin/llama-atlas-engine"
if [ -f llama.cpp/build-linux/bin/llama-server ]; then
    cp -f llama.cpp/build-linux/bin/llama-server llama.cpp/build/bin/Release/llama-server
    cp -f llama.cpp/build-linux/bin/llama-server "${REL_DIR}/bin/llama-server"
fi
cp -af llama.cpp/build-linux/bin/lib*.so* llama.cpp/build/bin/Release/
cp -af llama.cpp/build-linux/bin/lib*.so* "${REL_DIR}/bin/"
python3 - "${REL_DIR}/bin" llama.cpp/build-linux/bin llama.cpp/build/bin/Release << 'PY'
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
echo "[BUILD_RUNTIME] Success: Linux tendou-engine v${TENDOU_VERSION}, llama-server, and shared libraries synced."

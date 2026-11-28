#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

cp -f src/atlas/atlas-engine.cpp llama.cpp/examples/atlas-engine/atlas-engine.cpp
cp -f src/atlas/atlas-engine.h   llama.cpp/examples/atlas-engine/atlas-engine.h
cp -f src/atlas/atlas-moe-cache.h llama.cpp/examples/atlas-engine/atlas-moe-cache.h
cp -f src/atlas/atlas-iouring-dma.h llama.cpp/examples/atlas-engine/atlas-iouring-dma.h
cp -f src/atlas/atlas-ple-cache.h    llama.cpp/examples/atlas-engine/atlas-ple-cache.h
cp -f src/atlas/atlas-direct-arena.h llama.cpp/examples/atlas-engine/atlas-direct-arena.h
cp -f src/atlas/CMakeLists.txt   llama.cpp/examples/atlas-engine/CMakeLists.txt

mkdir -p \
    releases/tendou-v0.17.1-stable/source/src/atlas \
    releases/tendou-v0.17.1-stable/source/llama.cpp/src \
    releases/tendou-v0.17.1-stable/source/llama.cpp/src/models \
    releases/tendou-v0.17.1-stable/source/llama.cpp/common \
    releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/include \
    releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src \
    releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cpu/arch/x86 \
    releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cuda
rm -f \
    releases/tendou-v0.17.1-stable/source/atlas-*.h \
    releases/tendou-v0.17.1-stable/source/atlas-*.cpp \
    releases/tendou-v0.17.1-stable/source/autotune.py \
    releases/tendou-v0.17.1-stable/source/server.py \
    releases/tendou-v0.17.1-stable/source/ui_*.py
cp -f src/atlas/atlas-engine.cpp releases/tendou-v0.17.1-stable/source/src/atlas/atlas-engine.cpp
cp -f src/atlas/atlas-engine.h   releases/tendou-v0.17.1-stable/source/src/atlas/atlas-engine.h
cp -f src/atlas/atlas-moe-cache.h releases/tendou-v0.17.1-stable/source/src/atlas/atlas-moe-cache.h
cp -f src/atlas/atlas-iouring-dma.h releases/tendou-v0.17.1-stable/source/src/atlas/atlas-iouring-dma.h
cp -f src/atlas/atlas-ple-cache.h releases/tendou-v0.17.1-stable/source/src/atlas/atlas-ple-cache.h
cp -f src/atlas/atlas-direct-arena.h releases/tendou-v0.17.1-stable/source/src/atlas/atlas-direct-arena.h
cp -f src/atlas/CMakeLists.txt   releases/tendou-v0.17.1-stable/source/src/atlas/CMakeLists.txt
cp -f src/atlas/__init__.py      releases/tendou-v0.17.1-stable/source/src/atlas/__init__.py
cp -f src/atlas/native_server.py releases/tendou-v0.17.1-stable/source/src/atlas/native_server.py
cp -f src/atlas/autotune.py      releases/tendou-v0.17.1-stable/source/src/atlas/autotune.py
cp -f src/atlas/server.py        releases/tendou-v0.17.1-stable/source/src/atlas/server.py
cp -f src/atlas/ui_config.py     releases/tendou-v0.17.1-stable/source/src/atlas/ui_config.py
cp -f src/atlas/ui_telemetry.py  releases/tendou-v0.17.1-stable/source/src/atlas/ui_telemetry.py
cp -f src/atlas/ui_chats.py      releases/tendou-v0.17.1-stable/source/src/atlas/ui_chats.py
cp -f src/atlas/ui_api.py        releases/tendou-v0.17.1-stable/source/src/atlas/ui_api.py
cp -f llama.cpp/src/llama-model.cpp releases/tendou-v0.17.1-stable/source/llama.cpp/src/llama-model.cpp
cp -f llama.cpp/src/llama-model.h   releases/tendou-v0.17.1-stable/source/llama.cpp/src/llama-model.h
cp -f llama.cpp/src/llama-model-loader.cpp releases/tendou-v0.17.1-stable/source/llama.cpp/src/llama-model-loader.cpp
cp -f llama.cpp/src/llama-mmap.h    releases/tendou-v0.17.1-stable/source/llama.cpp/src/llama-mmap.h
cp -f llama.cpp/src/llama-mmap.cpp  releases/tendou-v0.17.1-stable/source/llama.cpp/src/llama-mmap.cpp
cp -f llama.cpp/src/llama-graph.h   releases/tendou-v0.17.1-stable/source/llama.cpp/src/llama-graph.h
cp -f llama.cpp/src/llama-graph.cpp releases/tendou-v0.17.1-stable/source/llama.cpp/src/llama-graph.cpp
cp -f llama.cpp/src/llama-context.cpp releases/tendou-v0.17.1-stable/source/llama.cpp/src/llama-context.cpp
cp -f llama.cpp/src/llama-cparams.h releases/tendou-v0.17.1-stable/source/llama.cpp/src/llama-cparams.h
cp -f llama.cpp/src/llama-ext.h     releases/tendou-v0.17.1-stable/source/llama.cpp/src/llama-ext.h
cp -f llama.cpp/src/llama-kv-cache.cpp releases/tendou-v0.17.1-stable/source/llama.cpp/src/llama-kv-cache.cpp
cp -f llama.cpp/src/llama-memory-hybrid-idx.cpp releases/tendou-v0.17.1-stable/source/llama.cpp/src/llama-memory-hybrid-idx.cpp
cp -f llama.cpp/src/llama-sampler.cpp releases/tendou-v0.17.1-stable/source/llama.cpp/src/llama-sampler.cpp
cp -f llama.cpp/src/models/qwen3next.cpp releases/tendou-v0.17.1-stable/source/llama.cpp/src/models/qwen3next.cpp
cp -f llama.cpp/src/models/qwen4exp.cpp releases/tendou-v0.17.1-stable/source/llama.cpp/src/models/qwen4exp.cpp
cp -f llama.cpp/src/models/delta-net-base.cpp releases/tendou-v0.17.1-stable/source/llama.cpp/src/models/delta-net-base.cpp
cp -f llama.cpp/common/arg.cpp      releases/tendou-v0.17.1-stable/source/llama.cpp/common/arg.cpp
cp -f llama.cpp/common/common.cpp   releases/tendou-v0.17.1-stable/source/llama.cpp/common/common.cpp
cp -f llama.cpp/common/fit.cpp      releases/tendou-v0.17.1-stable/source/llama.cpp/common/fit.cpp
cp -f llama.cpp/common/sampling.cpp releases/tendou-v0.17.1-stable/source/llama.cpp/common/sampling.cpp
cp -f llama.cpp/common/speculative.cpp releases/tendou-v0.17.1-stable/source/llama.cpp/common/speculative.cpp
cp -f llama.cpp/ggml/include/ggml.h releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/include/ggml.h
cp -f llama.cpp/ggml/include/ggml-atlas.h releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/include/ggml-atlas.h
cp -f llama.cpp/ggml/include/ggml-cpu.h releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/include/ggml-cpu.h
cp -f llama.cpp/ggml/include/ggml-cuda.h releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/include/ggml-cuda.h
cp -f llama.cpp/ggml/src/ggml.c     releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml.c
cp -f llama.cpp/ggml/src/ggml-backend.cpp releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-backend.cpp
cp -f llama.cpp/ggml/src/ggml-quants.c releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-quants.c
cp -f llama.cpp/ggml/src/ggml-quants.h releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-quants.h
cp -f llama.cpp/ggml/src/ggml-cpu/arch-fallback.h releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cpu/arch-fallback.h
cp -f llama.cpp/ggml/src/ggml-cpu/quants.h releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cpu/quants.h
cp -f llama.cpp/ggml/src/ggml-cpu/ggml-cpu.c releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cpu/ggml-cpu.c
cp -f llama.cpp/ggml/src/ggml-cpu/ggml-cpu.cpp releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cpu/ggml-cpu.cpp
cp -f llama.cpp/ggml/src/ggml-cpu/ops.cpp releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cpu/ops.cpp
cp -f llama.cpp/ggml/src/ggml-cpu/arch/x86/quants.c releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cpu/arch/x86/quants.c
cp -f llama.cpp/ggml/src/ggml-cuda/atlas-hc.cu releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cuda/atlas-hc.cu
cp -f llama.cpp/ggml/src/ggml-cuda/atlas-hc.cuh releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cuda/atlas-hc.cuh
cp -f llama.cpp/ggml/src/ggml-cuda/atlas-moe-cache.cu releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cuda/atlas-moe-cache.cu
cp -f llama.cpp/ggml/src/ggml-cuda/atlas-moe-cache.cuh releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cuda/atlas-moe-cache.cuh
cp -f llama.cpp/ggml/src/ggml-cuda/convert.cu releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cuda/convert.cu
cp -f llama.cpp/ggml/src/ggml-cuda/convert.cuh releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cuda/convert.cuh
cp -f llama.cpp/ggml/src/ggml-cuda/cpy.cu releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cuda/cpy.cu
cp -f llama.cpp/ggml/src/ggml-cuda/fattn-common.cuh releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cuda/fattn-common.cuh
cp -f llama.cpp/ggml/src/ggml-cuda/fattn-vec.cuh releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cuda/fattn-vec.cuh
cp -f llama.cpp/ggml/src/ggml-cuda/fattn.cu releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cuda/fattn.cu
cp -f llama.cpp/ggml/src/ggml-cuda/getrows.cu releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cuda/getrows.cu
cp -f llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu
cp -f llama.cpp/ggml/src/ggml-cuda/mmf.cu releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cuda/mmf.cu
cp -f llama.cpp/ggml/src/ggml-cuda/mmf.cuh releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cuda/mmf.cuh
cp -f llama.cpp/ggml/src/ggml-cuda/mmq-config-blackwell.cuh releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cuda/mmq-config-blackwell.cuh
cp -f llama.cpp/ggml/src/ggml-cuda/mmq.cu releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cuda/mmq.cu
cp -f llama.cpp/ggml/src/ggml-cuda/mmq.cuh releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cuda/mmq.cuh
cp -f llama.cpp/ggml/src/ggml-cuda/mmvf.cu releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cuda/mmvf.cu
cp -f llama.cpp/ggml/src/ggml-cuda/mmvf.cuh releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cuda/mmvf.cuh
cp -f llama.cpp/ggml/src/ggml-cuda/mmvq.cu releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cuda/mmvq.cu
cp -f llama.cpp/ggml/src/ggml-cuda/rope.cu releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cuda/rope.cu
cp -f llama.cpp/ggml/src/ggml-cuda/set-rows.cu releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cuda/set-rows.cu
cp -f llama.cpp/ggml/src/ggml-cuda/top-k.cu releases/tendou-v0.17.1-stable/source/llama.cpp/ggml/src/ggml-cuda/top-k.cu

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

mkdir -p llama.cpp/build/bin/Release releases/tendou-v0.17.1-stable/bin
cp -f llama.cpp/build-linux/bin/llama-atlas-engine llama.cpp/build-linux/bin/tendou-engine
cp -f llama.cpp/build-linux/bin/llama-atlas-engine llama.cpp/build/bin/Release/llama-atlas-engine
cp -f llama.cpp/build-linux/bin/llama-atlas-engine llama.cpp/build/bin/Release/tendou-engine
cp -f llama.cpp/build-linux/bin/llama-atlas-engine releases/tendou-v0.17.1-stable/bin/tendou-engine
cp -f llama.cpp/build-linux/bin/llama-atlas-engine releases/tendou-v0.17.1-stable/bin/llama-atlas-engine
if [ -f llama.cpp/build-linux/bin/llama-server ]; then
    cp -f llama.cpp/build-linux/bin/llama-server llama.cpp/build/bin/Release/llama-server
    cp -f llama.cpp/build-linux/bin/llama-server releases/tendou-v0.17.1-stable/bin/llama-server
fi
cp -af llama.cpp/build-linux/bin/lib*.so* llama.cpp/build/bin/Release/
cp -af llama.cpp/build-linux/bin/lib*.so* releases/tendou-v0.17.1-stable/bin/
echo "[BUILD_RUNTIME] Success: Linux tendou-engine v0.17.1-stable, llama-server, and shared libraries synced."

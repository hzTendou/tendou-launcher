# llama.cpp integration patch

The native runtime (`tendou-engine` v0.17.1-stable) depends on a local `llama.cpp` checkout patched with Tendou's CUDA/CPU MoE kernels, FP8 E4M3 KV/FlashAttention, `qwen4exp`, Neural MTP, and continuous-batching (`--atlas-parallel`) changes. `llama.cpp.patch` contains the full LF-normalized delta against the local base commit `a58dd6c6e`.

Apply it to a matching checkout:

```bash
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp
git -C llama.cpp checkout a58dd6c6e
git -C llama.cpp apply ../patches/llama.cpp.patch
```

Verify reversibility after regenerating:

```bash
git -C llama.cpp diff HEAD --binary > patches/llama.cpp.patch
git -C llama.cpp apply --reverse --check ../patches/llama.cpp.patch
```

Regenerate the patch only after ensuring `git -C llama.cpp status --short` has zero untracked (`??`) files (mark new files with `git -C llama.cpp add -N`) and rerunning the native (Gates 1–57) and Python test suites.

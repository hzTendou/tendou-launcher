# Tendou Launcher v0.19.0-stable — Sürüm Notları

**Yayın Tarihi:** 2026-12-12  
**Durum:** Kararlı (`VERSION.txt`: `0.19.0-stable`) · Platformlar: Kubuntu 26.04 + Windows 11 (CUDA 13.x `sm_120a`, AVX-512 / AVX2)

---

## Temel Yenilikler (`v0.19.0-stable`)

1. **`fast-v2` `.aexp` Konteyneri & Dual-Pool VRAM + 1-Copy H2D:**
   - 256-bayt hizalı `fast-v2` uzman konteynerleri, `Dual-Pool VRAM` önbelleği ve tek-kopyalı `H2D` aktarımı.
   - `release_uring_pool()` açılış sonrası bellek iadesi ve `Studio server.py` dinamik `VERSION.txt` sürüm seçimi.
2. **Çekirdek & SIMD Hızlandırmaları:**
   - CPU `_ntok` SIMD çekirdekleri (`ggml-cpu.c` / `quants.c`) ve CUDA `block(32,4)` `gate_up_f32_kernel_homog` + `IQ2_XS` gruplu çok-token çekirdekleri.
   - `Qwen3.6-35B` (`93.8–99.5 / 114.9 eff TPS`) ve `Qwen3.8-Flash-Next` (`16.54–20.97 TPS`) üzerinde tam üretim hızı.
3. **Windows 11 Tam Derleme & Deneysel Yeni Model Adaptörleri:**
   - Windows 11 üzerinde `tendou-engine.exe`, `ggml-cuda.dll` (`sm_120a`), `ggml-cpu.dll` ve `atlas-native-tests.exe` (`Gates 1–63 PASS`) derlendi; Python birim testleri (`145 passed, 5 skipped`) doğrulandı.
   - `Qwen4-35B-A3B` (`qwen4exp`, birleşik `hc_*_down_inject` / `attn_qkv_gate` / `ssm_beta_alpha`, `"qwen4"` tokenizer, `10.61 TPS`) ve `NVIDIA-Nemotron-3.5-Super-VL-120B` (`nemotron_h_moe`, `NVFP4 -> Q2_0`, gate'siz `RELU_SQR` MoE + Mamba2 `build_rs` düzeltmesi, `0.14 TPS`) için başlangıç adaptörleri eklendi.

> [!NOTE]
> **v0.20.0 Yol Haritası:** `0.20.0` sürümünde **`Qwen4-35B-A3B`** ve **`NVIDIA-Nemotron-3.5-Super-VL-120B`** modellerine tam destek ve tam hız optimizasyonu (GPU MoE Cache yürütme yolu, yüksek VRAM isabet oranı ve maksimum TPS profili) eklenecektir.

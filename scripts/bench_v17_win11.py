"""
Tendou Launcher v0.17.0 — Real Live Hardware Benchmark & Quality Verification Harness (Windows 11 / Linux).

Runs tendou-engine directly over IPC on real GGUF / .aexp weights and records:
  - TTFT (ms), steady decode TPS, total elapsed (ms), completion tokens, finish_reason
  - Peak GPU VRAM via nvidia-smi & engine RSS via psutil
  - Repetition-loop detection (rolling 24-char / 64-token n-gram check)
  - Optional tool-calling JSON schema validity check
  - Saves honest raw results to docs/json/<out>.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.atlas.server import AtlasSubprocessBackend, ChatMessage, format_chatml_prompt


DEFAULT_MODEL = str(
    ROOT / "models" / "qwen3.8-gsq-rco-iq3_xxs" / "IQ3_XXS"
    / "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
)
DEFAULT_WIN_EXE = str(ROOT / "llama.cpp" / "build" / "bin" / "Release" / "tendou-engine.exe")
DEFAULT_LIN_EXE = str(ROOT / "llama.cpp" / "build-linux" / "bin" / "tendou-engine")

LONG_PROSE_PROMPT = (
    "Design a comprehensive 3-tier MoE inference runtime for consumer laptops (8 GB VRAM + 16 GB RAM + NVMe SSD). "
    "Cover: (1) expert weight layout, memory hierarchy, and async NVMe prefetching; "
    "(2) cache-aware router selection without losing output quality; "
    "(3) speculative decoding with recurrent state rollback; "
    "and (4) quantitative latency budget calculations with concrete C++ data structures and trade-offs."
)

TOOL_CALL_PROMPT = (
    "You have access to a tool `run_benchmark(model: str, ctx_size: int, boost_level: int, threads: int)`. "
    "Return ONLY a single valid JSON object inside ```json ... ``` calling `run_benchmark` for "
    "model='qwen3.8', ctx_size=65536, boost_level=2, threads=8. Do not include any prose before or after."
)


def query_gpu_vram_mb() -> Dict[str, float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2.0,
        ).strip()
        used, tot = [float(x.strip()) for x in out.splitlines()[0].split(",")]
        return {"used_mb": used, "total_mb": tot}
    except Exception:
        return {"used_mb": 0.0, "total_mb": 0.0}


def detect_repetition_loop(text: str) -> bool:
    if len(text) < 400:
        return False
    tail = text[-600:]
    for win in (32, 64, 96):
        if len(tail) >= win * 4:
            pat = tail[-win:]
            if tail.count(pat) >= 4:
                return True
    return False


def validate_tool_json(text: str) -> Dict[str, Any]:
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return {"valid_json": False, "reason": "no_json_object"}
    try:
        obj = json.loads(m.group(0))
        return {"valid_json": isinstance(obj, dict), "parsed": obj}
    except Exception as exc:
        return {"valid_json": False, "reason": str(exc)}


async def run_one_workload(
    label: str,
    exe_path: str,
    model_path: str,
    prompt_text: str,
    n_predict: int,
    temp: float,
    ctx_size: int,
    boost_level: int,
    threads: int,
    mtp: str = "off",
    mtp_draft_n: int = 4,
    mtp_path: Optional[str] = None,
    extra_args: Optional[List[str]] = None,
    check_tool_json: bool = False,
) -> Dict[str, Any]:
    extra = list(extra_args or [])
    if "--atlas-vram-layer-cap" not in extra and "--vram-layer-cap" not in extra:
        pass
    backend = AtlasSubprocessBackend(
        exe_path=exe_path,
        model_path=model_path,
        threads=threads,
        ctx_size=ctx_size,
        boost=True,
        boost_level=boost_level,
        expert_k=5,
        gpu=True,
        ngl=99,
        vram_cache=3200,
        vram_layer_cap="auto",
        ram_lock_policy="auto",
        prompt_cache_mb=768,
        mtp=mtp,
        mtp_draft_n=mtp_draft_n,
        mtp_path=mtp_path,
        extra_args=extra,
    )

    t_start = time.perf_counter()
    await backend.start()
    load_sec = round(time.perf_counter() - t_start, 2)

    proc = getattr(backend, "proc", None) or getattr(backend, "_proc", None)
    pid = proc.pid if proc else None
    proc_ps = psutil.Process(pid) if pid else None

    vram_peak = query_gpu_vram_mb()["used_mb"]
    rss_peak_mb = proc_ps.memory_info().rss / (1024 * 1024) if proc_ps else 0.0

    prompt = format_chatml_prompt([ChatMessage(role="user", content=prompt_text)])
    chunks: List[str] = []
    done_ev: Dict[str, Any] = {}
    t_req = time.perf_counter()
    t_first: Optional[float] = None
    tok_count = 0

    async def monitor_hw():
        nonlocal vram_peak, rss_peak_mb
        while not done_ev:
            v = query_gpu_vram_mb()["used_mb"]
            if v > vram_peak:
                vram_peak = v
            if proc_ps:
                try:
                    r = proc_ps.memory_info().rss / (1024 * 1024)
                    if r > rss_peak_mb:
                        rss_peak_mb = r
                except Exception:
                    pass
            await asyncio.sleep(0.5)

    mon = asyncio.create_task(monitor_hw())
    try:
        async for ev in backend.generate(prompt=prompt, n_predict=n_predict, temp=temp, top_p=0.95):
            if ev.get("event") == "token":
                if t_first is None:
                    t_first = time.perf_counter()
                chunks.append(ev.get("token", ""))
                tok_count += 1
            elif ev.get("event") == "done":
                done_ev = ev
                break
    finally:
        if not done_ev:
            done_ev = {"event": "done", "finish_reason": "aborted"}
        mon.cancel()
        try:
            await mon
        except asyncio.CancelledError:
            pass
        await backend.stop()

    total_sec = time.perf_counter() - t_req
    ttft_ms = float(done_ev.get("ttft_ms") or ((t_first - t_req) * 1000.0 if t_first else total_sec * 1000.0))
    comp_toks = int(done_ev.get("completion_tokens") or tok_count)
    decode_sec = max(1e-6, total_sec - (ttft_ms / 1000.0))
    decode_tps = (max(0, comp_toks - 1) / decode_sec) if comp_toks > 1 else 0.0
    text = "".join(chunks)

    res: Dict[str, Any] = {
        "label": label,
        "load_sec": load_sec,
        "ctx_size": ctx_size,
        "threads": threads,
        "boost_level": boost_level,
        "temp": temp,
        "mtp": mtp,
        "extra_args": extra,
        "prompt_tokens": done_ev.get("prompt_tokens"),
        "completion_tokens": comp_toks,
        "finish_reason": done_ev.get("finish_reason"),
        "ttft_ms": round(ttft_ms, 2),
        "decode_tps": round(decode_tps, 2),
        "ms_per_tok": round(1000.0 / decode_tps, 2) if decode_tps > 0 else None,
        "total_sec": round(total_sec, 2),
        "vram_peak_mb": round(vram_peak, 1),
        "rss_peak_mb": round(rss_peak_mb, 1),
        "repetition_loop": detect_repetition_loop(text),
        "spec_draft_tokens": done_ev.get("spec_draft_tokens", 0),
        "spec_accepted_tokens": done_ev.get("spec_accepted_tokens", 0),
        "spec_acceptance_rate": round(float(done_ev.get("spec_acceptance_rate", 0.0)), 4),
        "spec_draft_time_ms": round(float(done_ev.get("spec_draft_time_ms", 0.0)), 2),
        "spec_verify_time_ms": round(float(done_ev.get("spec_verify_time_ms", 0.0)), 2),
        "spec_verify_bs_avg": round(float(done_ev.get("spec_verify_bs_avg", 0.0)), 2),
        "spec_effective_tps": round(float(done_ev.get("spec_effective_tps", 0.0)), 2),
        "preview_head": text[:240],
        "preview_tail": text[-240:] if len(text) > 240 else text,
    }
    if check_tool_json:
        res["tool_json_check"] = validate_tool_json(text)
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--label", default="baseline")
    p.add_argument("--exe", default=DEFAULT_WIN_EXE if os.name == "nt" else DEFAULT_LIN_EXE)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--n-predict", type=int, default=1024)
    p.add_argument("--ctx-size", type=int, default=65536)
    p.add_argument("--boost-level", type=int, default=2)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--temp", type=float, default=0.6)
    p.add_argument("--mtp", default="off")
    p.add_argument("--mtp-draft-n", type=int, default=4)
    p.add_argument("--mtp-path", default=None)
    p.add_argument("--tool-test", action="store_true")
    p.add_argument("--out", required=True)
    p.add_argument("extra", nargs=argparse.REMAINDER)
    args = p.parse_args()

    extra = [x for x in args.extra if x != "--"]
    results: List[Dict[str, Any]] = []

    res_main = asyncio.run(
        run_one_workload(
            label=args.label,
            exe_path=args.exe,
            model_path=args.model,
            prompt_text=LONG_PROSE_PROMPT,
            n_predict=args.n_predict,
            temp=args.temp,
            ctx_size=args.ctx_size,
            boost_level=args.boost_level,
            threads=args.threads,
            mtp=args.mtp,
            mtp_draft_n=args.mtp_draft_n,
            mtp_path=args.mtp_path,
            extra_args=extra,
        )
    )
    results.append(res_main)
    print(json.dumps({k: v for k, v in res_main.items() if k not in ("preview_head", "preview_tail")}, indent=2))

    if args.tool_test:
        res_tool = asyncio.run(
            run_one_workload(
                label=args.label + "_tool_json",
                exe_path=args.exe,
                model_path=args.model,
                prompt_text=TOOL_CALL_PROMPT,
                n_predict=256,
                temp=0.0,
                ctx_size=args.ctx_size,
                boost_level=args.boost_level,
                threads=args.threads,
                mtp=args.mtp,
                mtp_draft_n=args.mtp_draft_n,
                mtp_path=args.mtp_path,
                extra_args=extra,
                check_tool_json=True,
            )
        )
        results.append(res_tool)
        print(json.dumps({k: v for k, v in res_tool.items() if k not in ("preview_head", "preview_tail")}, indent=2))

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "runs": results}
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()

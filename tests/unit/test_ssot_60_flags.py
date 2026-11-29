from __future__ import annotations

import asyncio
from pathlib import Path
import re

from src.atlas.server import AtlasSubprocessBackend, _PriorityEngineGate
from src.atlas.ui_config import EngineSettingsModel
from src.atlas.ui_telemetry import TelemetryHub

ROOT = Path(__file__).resolve().parents[2]


def test_ssot_60_flags_model_to_cli_and_cpp_parser() -> None:
    """Verifies the 60-flag SSOT contract across EngineSettingsModel, _build_cmd, and atlas-engine.cpp."""
    fields = set(EngineSettingsModel.model_fields.keys())
    assert len(fields) == 60, f"Expected 60 SSOT fields (59 + n_parallel), got {len(fields)}"
    assert "n_parallel" in fields

    # Instantiate backend with all engine-bound flags populated to verify every emitted CLI flag
    backend = AtlasSubprocessBackend(
        exe_path="tendou-engine",
        model_path="dummy.gguf",
        threads=8,
        ctx_size=8192,
        n_parallel=2,
        gpu=True,
        ngl=99,
        vram_cache=2048,
        vram_layer_cap="auto",
        ram_lock_policy="auto",
        prompt_cache_mb=256,
        fp8_kv=True,
        cuda_sched="yield",
        boost=True,
        boost_level=2,
        expert_k=5,
        moe_cache_mib=1024,
        moe_cache_cpu_share=50,
        no_sync_cache=True,
        cascading_migration=True,
        ffn_chunk_size=512,
        odmoe_lead=4,
        odmoe_quick_evict=True,
        spice_conf_high=0.65,
        spice_conf_mid=0.30,
        prefetch_candidates=16,
        tutti_async_io=True,
        tutti_queue_depth=128,
        readback_interval=8,
        p2_gpu_binding=True,
        p2_vram_budget_mib=1024,
        p3_async_transfer=True,
        p3_staging_slots=4,
        p3_queue_depth=8,
        mtp="hybrid",
        mtp_loc="hybrid",
        mtp_draft_n=3,
        mtp_path="dummy-mtp.gguf",
        tlep=True,
        tlep_max_depth=4,
        tlep_min_guard_ms=1.5,
        tlep_pf_bw_budget_mb=128.0,
        aexp_path="dummy.aexp",
        mtp_aexp_path="dummy-mtp.aexp",
        atlas_car=True,
        atlas_car_ratio=2.4,
        atlas_coldcap=True,
        atlas_relax_alpha=0.3,
        atlas_entropy_k1=True,
    )
    cmd = backend._build_cmd()
    assert "--atlas-parallel" in cmd
    assert cmd[cmd.index("--atlas-parallel") + 1] == "2"

    # Extract every --flag emitted by _build_cmd() and verify atlas-engine.cpp or common/arg.cpp parses it
    cpp_src = (ROOT / "src" / "atlas" / "atlas-engine.cpp").read_text(encoding="utf-8", errors="ignore")
    arg_cpp_path = ROOT / "llama.cpp" / "common" / "arg.cpp"
    if not arg_cpp_path.is_file():
        release_args = sorted(ROOT.glob("releases/*/source/llama.cpp/common/arg.cpp"), reverse=True)
        assert release_args, "Expected llama.cpp/common/arg.cpp or releases/*/source/llama.cpp/common/arg.cpp"
        arg_cpp_path = release_args[0]
    arg_src = arg_cpp_path.read_text(encoding="utf-8", errors="ignore")
    combined_src = cpp_src + "\n" + arg_src

    emitted_flags = [tok for tok in cmd[1:] if tok.startswith("--")]
    assert len(emitted_flags) >= 25
    missing = [flag for flag in emitted_flags if f'"{flag}"' not in combined_src]
    assert not missing, f"CLI flags emitted by _build_cmd() but unparsed in C++: {missing}"


def test_priority_engine_gate_n_parallel_2_and_telemetry_slot_keys() -> None:
    """Verifies n_parallel=2 concurrent gate capacity and bidirectional slot_decode_tps / per_slot_decode_tps keys."""
    async def _run() -> None:
        gate = _PriorityEngineGate(max_slots=2)
        entered: list[str] = []
        both_inside = asyncio.Event()

        async def _worker(req_id: str) -> None:
            await gate.acquire(priority=0, req_id=req_id)
            try:
                entered.append(req_id)
                if len(entered) == 2:
                    both_inside.set()
                await asyncio.wait_for(both_inside.wait(), timeout=2.0)
            finally:
                gate.release(req_id=req_id)

        t1 = asyncio.create_task(_worker("req-1"))
        t2 = asyncio.create_task(_worker("req-2"))
        await asyncio.gather(t1, t2)
        assert set(entered) == {"req-1", "req-2"}
        dbg = gate.debug_state()
        assert dbg["max_slots"] == 2
        assert dbg["active_slots"] == 0

    asyncio.run(_run())

    hub = TelemetryHub()
    hub.on_request_start("req-a", prompt_tokens=16)
    hub.on_request_start("req-b", prompt_tokens=16)
    hub.on_token(4, request_id="req-a")
    hub.on_token(4, request_id="req-b")
    snap = hub.snapshot(engine_status="ready", record_history=False)
    assert snap["tps"]["active_requests"] == 2
    assert "per_slot_decode_tps" in snap["tps"]
    assert "slot_decode_tps" in snap["tps"]
    assert snap["tps"]["slot_decode_tps"] == snap["tps"]["per_slot_decode_tps"]

"""Unit & integration tests for Tendou Studio Control Plane (/api/ui/*), Live TPS TelemetryHub, and EngineSettingsModel."""

import time
from pathlib import Path
from fastapi.testclient import TestClient

from src.atlas.server import MockAtlasBackend, create_app
from src.atlas.ui_config import (
    EngineSettingsModel,
    ProfileStore,
    compute_settings_diff,
    get_presets,
    get_settings_schema,
    serialize_to_cli_args,
)
from src.atlas.ui_telemetry import TelemetryHub


def test_engine_settings_model_covers_all_cli_flags_and_serializers():
    cfg = EngineSettingsModel(
        threads=8,
        ctx_size=65536,
        gpu=True,
        gpu_layers=6,
        boost=True,
        boost_level=2,
        mtp="off",
        tlep=True,
        p2_gpu_binding=True,
        p3_async_transfer=True,
    )
    linux_ser = serialize_to_cli_args(cfg, platform="linux")
    win_ser = serialize_to_cli_args(cfg, platform="windows")

    assert linux_ser["command"].startswith("./start_server.sh ")
    assert win_ser["command"].startswith("start_server.cmd ")
    assert "--gpu-layers" in linux_ser["args"]
    assert "--mtp" in linux_ser["args"]
    assert linux_ser["args"][linux_ser["args"].index("--mtp") + 1] == "off"
    assert "--tlep" in linux_ser["args"]
    assert "--p2-gpu-binding" in linux_ser["args"]
    assert "--p3-async-transfer" in linux_ser["args"]
    assert linux_ser["backend_kwargs"]["mtp"] == "off"
    assert linux_ser["backend_kwargs"]["gpu_layers"] == 6

    schema = get_settings_schema(ram_total_gb=14.9, vram_total_mb=8151.0)
    assert schema["total_flags"] >= 67
    assert len(schema["groups"]) == 7
    mtp_field = next(f for f in schema["fields"] if f["key"] == "mtp")
    assert mtp_field["safety_warning"] is not None

    # Default EngineSettingsModel strictly keeps MTP OFF
    assert EngineSettingsModel().mtp == "off"

    presets = get_presets()
    assert len(presets) >= 6
    by_id = {p["id"]: p for p in presets}
    assert {"lossless_turbo", "balanced_hyper", "max_velocity", "overdrive_max", "long_context", "low_vram_safe"}.issubset(by_id.keys())
    for p in presets:
        assert p.get("description")
        assert p.get("quality_note")
        assert p.get("hardware_note")
        validated = EngineSettingsModel(**p["overrides"])
        if p["id"] in ("max_velocity", "overdrive_max"):
            assert validated.mtp == "hybrid"
            assert validated.mtp_aexp_path is not None
        else:
            assert validated.mtp == "off"

    od_cfg = EngineSettingsModel(**by_id["overdrive_max"]["overrides"])
    assert od_cfg.atlas_entropy_k1 is False
    assert od_cfg.odmoe_quick_evict is False
    for plat in ("linux", "windows"):
        od_ser = serialize_to_cli_args(od_cfg, platform=plat)
        assert "--aexp-path" in od_ser["args"]
        assert "--mtp-aexp-path" in od_ser["args"]
        assert "--atlas-car" in od_ser["args"]
        assert "--atlas-coldcap" in od_ser["args"]
        assert "--atlas-relax-alpha" in od_ser["args"]
        assert "--atlas-entropy-k1" not in od_ser["args"]


def test_profile_store_atomic_roundtrip_and_diff(tmp_path):
    store = ProfileStore(tmp_path / "studio_profile.json")
    cfg1 = EngineSettingsModel(threads=8, ctx_size=8192, boost=True)
    store.save(cfg1)
    loaded = store.load()
    assert loaded.threads == 8
    assert loaded.ctx_size == 8192
    assert loaded.mtp == "off"

    cfg2 = EngineSettingsModel(threads=12, ctx_size=65536, boost=False)
    diff = compute_settings_diff(cfg1, cfg2)
    keys = {d["key"] for d in diff}
    assert {"threads", "ctx_size", "boost"}.issubset(keys)


def test_telemetry_hub_live_tps_sliding_window_and_logs():
    hub = TelemetryHub()
    hub.on_request_start("req-1", prompt_tokens=100)
    hub.on_prefill_done(ttft_ms=120.5, prompt_tokens=100, prefix_fork_kind="root_anchor")
    for _ in range(12):
        hub.on_token(1)
        time.sleep(0.01)

    snap_active = hub.snapshot(engine_status="ready", record_history=True)
    assert snap_active["tps"]["is_generating"] is True
    assert snap_active["tps"]["tokens_this_turn"] == 12
    assert snap_active["tps"]["live_decode_tps"] > 10.0
    assert snap_active["tps"]["peak_decode_tps"] >= snap_active["tps"]["live_decode_tps"]
    assert snap_active["tps"]["last_ttft_ms"] == 120.5
    assert snap_active["tps"]["last_prefix_fork_kind"] == "root_anchor"

    hub.on_request_done(prompt_tokens=100, completion_tokens=12, prefix_fork_kind="root_anchor")
    snap_done = hub.snapshot(engine_status="ready", record_history=True)
    assert snap_done["tps"]["is_generating"] is False
    assert snap_done["tps"]["tokens_session_total"] == 12
    assert snap_done["tps"]["last_turn_decode_tps"] > 10.0

    hub.push_log("[ATLAS] Prefill: 256 tokens / 0.50 s = 512.0 TPS", source="engine")
    hub.push_log("[ATLAS] vram_hits=42 ram_hits=38 misses=20 avg_k=2.45", source="engine")
    snap_moe = hub.snapshot(engine_status="ready", record_history=False)
    assert snap_moe["tps"]["last_prefill_tps"] == 512.0
    assert snap_moe["moe_cache"]["tier0_vram_pct"] == 42.0
    assert snap_moe["moe_cache"]["tier1_ram_pct"] == 38.0
    assert snap_moe["moe_cache"]["tier2_nvme_pct"] == 20.0
    assert snap_moe["moe_cache"]["avg_dynamic_k"] == 2.45
    assert len(hub.get_recent_logs()) >= 2


def test_ui_api_endpoints_end_to_end(tmp_path):
    backend = MockAtlasBackend(model_id="qwen3.6-35b")
    app = create_app(backend=backend, host="127.0.0.1", port=18123)
    # Isolate profile and chat writes inside tmp_path so unit tests never touch repo config/data
    from src.atlas.ui_chats import ChatStore
    app.state.studio.profile_store = ProfileStore(tmp_path / "test_profile.json")
    app.state.studio.chat_store = ChatStore(tmp_path / "chats")

    with TestClient(app) as client:
        # 1. /api/ui/state
        r_state = client.get("/api/ui/state")
        assert r_state.status_code == 200
        st = r_state.json()
        assert st["status"] == "ready"
        expected_version = (Path(__file__).resolve().parents[2] / "VERSION.txt").read_text(encoding="utf-8").strip()
        assert st["version"] == expected_version
        assert st["os"] in ("linux", "windows")
        assert "telemetry" in st

        # 2. /api/ui/config/schema & /presets
        r_schema = client.get("/api/ui/config/schema")
        assert r_schema.status_code == 200
        assert r_schema.json()["total_flags"] >= 67

        r_presets = client.get("/api/ui/config/presets")
        assert r_presets.status_code == 200
        assert len(r_presets.json()["presets"]) >= 6

        # 3. GET / PUT /api/ui/config
        r_cfg = client.get("/api/ui/config")
        assert r_cfg.status_code == 200
        assert "./start_server.sh" in r_cfg.json()["cli"]["linux"]
        assert "start_server.cmd" in r_cfg.json()["cli"]["windows"]

        r_put = client.put("/api/ui/config", json={"threads": 12, "ctx_size": 32768, "mock": True})
        assert r_put.status_code == 200
        assert r_put.json()["settings"]["threads"] == 12
        assert "--threads 12" in r_put.json()["cli"]["linux"]
        assert any(d["key"] == "threads" for d in r_put.json()["diff_from_running"])

        # 4. /api/ui/models & /models/scan
        scan_dir = tmp_path / "custom_models"
        scan_dir.mkdir()
        (scan_dir / "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf").write_bytes(b"GGUF" + b"\x00" * 512)
        r_scan = client.post("/api/ui/models/scan", json={"directory": str(scan_dir)})
        assert r_scan.status_code == 200
        assert any(m["filename"] == "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf" for m in r_scan.json()["models"])

        # Bad scan directory returns 400
        assert client.post("/api/ui/models/scan", json={"directory": str(tmp_path / "missing")}).status_code == 400

        # 5. /api/ui/agents/configs
        r_ag = client.get("/api/ui/agents/configs")
        assert r_ag.status_code == 200
        ag = r_ag.json()
        assert "127.0.0.1:18123/v1" in ag["openai_url"]
        assert "ANTHROPIC_BASE_URL" in ag["claude_code"]["linux"]
        assert "opencode.ai" in ag["opencode"]["content"]

        # 6. /api/ui/benchmark/run & /history
        r_bench = client.post("/api/ui/benchmark/run", json={"max_tokens": 16})
        assert r_bench.status_code == 200
        br = r_bench.json()
        assert br["cold"]["tokens"] > 0
        assert br["warm"]["decode_tps"] > 0

        r_hist = client.get("/api/ui/benchmark/history")
        assert r_hist.status_code == 200
        assert r_hist.json()["last_live_run"] is not None

        # 7. /api/ui/engine/stop -> /start -> /restart (Hot-Swap)
        r_stop = client.post("/api/ui/engine/stop")
        assert r_stop.status_code == 200
        assert client.get("/api/ui/state").json()["status"] == "stopped"

        r_start = client.post("/api/ui/engine/start", json={"settings": {"mock": True, "threads": 8}, "save_profile": True})
        assert r_start.status_code == 200
        assert client.get("/api/ui/state").json()["status"] == "ready"

        r_restart = client.post("/api/ui/engine/restart", json={"settings": {"mock": True, "threads": 6}, "save_profile": True})
        assert r_restart.status_code == 200
        assert r_restart.json()["status"] == "ready"
        assert any(d["key"] == "threads" for d in r_restart.json()["applied_diff"])

        # 8. Unknown API routes still return 404 (not SPA index.html), while / serves built SPA
        assert client.get("/v1/nonexistent-endpoint").status_code == 404
        assert client.get("/api/ui/nonexistent").status_code == 404
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert "text/html" in r_root.headers.get("content-type", "")
        assert "Tendou Studio" in r_root.text


def test_benchmark_no_double_counting_and_config_put_contract(tmp_path):
    from src.atlas.server import MockAtlasBackend, create_app, create_parser
    from src.atlas.ui_config import EngineSettingsModel, serialize_to_cli_args

    # 1. --no-odmoe-quick-evict round-trip through serialize_to_cli_args -> create_parser
    cfg = EngineSettingsModel(odmoe_quick_evict=False, threads=6, boost=False)
    ser = serialize_to_cli_args(cfg, platform="linux")
    assert "--no-odmoe-quick-evict" in ser["args"]
    parsed = create_parser().parse_args(ser["args"])
    assert parsed.odmoe_quick_evict is False
    assert parsed.threads == 6
    assert parsed.boost is False

    # 2. /api/ui/benchmark/run must NOT double-count tokens or requests in TelemetryHub
    app = create_app(backend=MockAtlasBackend(), host="127.0.0.1", port=18125, auto_start_engine=True)
    app.state.studio.profile_store.profile_path = tmp_path / "studio_profile.json"
    with TestClient(app) as client:
        r_b = client.post("/api/ui/benchmark/run", json={"prompt": "Write binary search", "max_tokens": 20, "temperature": 0.2})
        assert r_b.status_code == 200
        bdata = r_b.json()
        expected_toks = bdata["cold"]["tokens"] + bdata["warm"]["tokens"]
        st = client.get("/api/ui/state").json()
        assert st["telemetry"]["tps"]["tokens_session_total"] == expected_toks
        assert st["telemetry"]["tps"]["requests_total"] == 2

        # 3. PUT /api/ui/config MUST return running_settings & profile_path so UI keeps pending Hot-Swap diff
        r_put = client.put("/api/ui/config", json={"threads": 4})
        assert r_put.status_code == 200
        pdata = r_put.json()
        assert "running_settings" in pdata
        assert "profile_path" in pdata
        assert pdata["settings"]["threads"] == 4
        assert pdata["running_settings"]["threads"] != 4
        assert any(d["key"] == "threads" for d in pdata["diff_from_running"])

        # 4. Path traversal attempt cannot escape ui/dist/ (falls back safely to SPA index.html, never leaks package.json)
        r_trav = client.get("/../package.json")
        assert r_trav.status_code in (200, 404)
        assert '"devDependencies"' not in r_trav.text


def test_persistent_chats_api_and_context_curve(tmp_path):
    from src.atlas.ui_chats import ChatStore

    backend = MockAtlasBackend(model_id="qwen3.6-35b")
    app = create_app(backend=backend, host="127.0.0.1", port=18127)
    app.state.studio.profile_store = ProfileStore(tmp_path / "studio_profile.json")
    app.state.studio.chat_store = ChatStore(tmp_path / "chats")

    with TestClient(app) as client:
        # Initially empty
        r_empty = client.get("/api/ui/chats")
        assert r_empty.status_code == 200
        assert r_empty.json()["count"] == 0

        # Create a chat
        r_new = client.post("/api/ui/chats", json={"system_prompt": "You are a systems engineer."})
        assert r_new.status_code == 200
        chat = r_new.json()
        cid = chat["id"]
        assert chat["title"] == "New Chat"

        # Upsert Turn 1 user + assistant (auto-derives title from first user prompt)
        r_u1 = client.post(
            f"/api/ui/chats/{cid}/messages",
            json={"id": "u-1", "role": "user", "content": "Explain zero-copy mmap THP pinning in Linux"},
        )
        assert r_u1.status_code == 200
        assert "Explain zero-copy mmap" in r_u1.json()["title"]

        r_a1 = client.post(
            f"/api/ui/chats/{cid}/messages",
            json={
                "id": "a-1",
                "role": "assistant",
                "content": "Zero-copy mlock pins file-backed pages directly.",
                "thinking": "Check page alignment first.",
                "model_id": "qwen3.6-35b",
                "metrics": {
                    "ttft_ms": 145.2,
                    "decode_tps": 92.4,
                    "prefill_tps": 680.0,
                    "prompt_tokens": 120,
                    "completion_tokens": 64,
                    "total_tokens": 184,
                    "duration_ms": 840.0,
                    "context_limit": 65536,
                    "prefix_fork_kind": "cold",
                },
            },
        )
        assert r_a1.status_code == 200
        assert len(r_a1.json()["context_curve"]) == 1

        # Upsert Turn 2 with larger growing context
        client.post(f"/api/ui/chats/{cid}/messages", json={"id": "u-2", "role": "user", "content": "Now benchmark 16K context"})
        r_a2 = client.post(
            f"/api/ui/chats/{cid}/messages",
            json={
                "id": "a-2",
                "role": "assistant",
                "content": "At 16K context, FP8 KV preserves VRAM headroom.",
                "metrics": {
                    "ttft_ms": 210.0,
                    "decode_tps": 88.1,
                    "prompt_tokens": 4200,
                    "completion_tokens": 96,
                    "total_tokens": 4296,
                    "duration_ms": 1300.0,
                    "context_limit": 65536,
                    "prefix_fork_kind": "turn_boundary",
                },
            },
        )
        assert r_a2.status_code == 200
        curve = r_a2.json()["context_curve"]
        assert len(curve) == 2
        assert curve[0]["total_tokens"] == 184
        assert curve[1]["total_tokens"] == 4296
        assert curve[1]["decode_tps"] == 88.1

        # Rename, pin, search, export
        r_upd = client.put(f"/api/ui/chats/{cid}", json={"title": "Hot-RAM Architecture", "pinned": True})
        assert r_upd.status_code == 200
        assert r_upd.json()["title"] == "Hot-RAM Architecture"
        assert r_upd.json()["pinned"] is True

        r_search = client.get("/api/ui/chats?q=FP8")
        assert r_search.status_code == 200
        assert r_search.json()["count"] == 1
        assert r_search.json()["chats"][0]["total_tokens"] == 4296

        r_exp = client.get(f"/api/ui/chats/{cid}/export")
        assert r_exp.status_code == 200
        assert "# Hot-RAM Architecture" in r_exp.json()["markdown"]
        assert "4296 ctx" in r_exp.json()["markdown"] or "Context 4296 tok" in r_exp.json()["markdown"]

        # Reject invalid/path-traversal chat IDs
        assert client.get("/api/ui/chats/..%2F..%2Fetc%2Fpasswd").status_code in (400, 404)
        assert client.get("/api/ui/chats/bad..id").status_code == 400
        assert client.get("/api/ui/chats/nonexistent_chat_1234").status_code == 404

        # Delete
        r_del = client.delete(f"/api/ui/chats/{cid}")
        assert r_del.status_code == 200
        assert client.get("/api/ui/chats").json()["count"] == 0


def test_hot_ram_telemetry_parsing():
    hub = TelemetryHub()
    hub.push_log(
        "[ATLAS-HOTRAM] Zero-Copy Hot-RAM: pinned=9478.0 MiB (26/32 CPU MoE layers, total_cpu_moe=11614.0 MiB, budget=9563.0 MiB, mode=zero-copy-prewarm, mlock_ok=reclaimable, elapsed=2140.5 ms)",
        source="engine",
    )
    snap = hub.snapshot(engine_status="ready", record_history=False)
    assert snap["system"]["hot_ram_mb"] >= 9478.0
    assert snap["system"]["hot_ram_mode"] == "zero-copy-prewarm"
    assert "ram_cached_gb" in snap["system"]
    assert "engine_cpu_pct" in snap["system"]
    # Calling snapshot(backend=None) again must NOT wipe parsed hot_ram_mb/mode
    snap2 = hub.snapshot(backend=None, engine_status="ready", record_history=False)
    assert snap2["system"]["hot_ram_mb"] >= 9478.0
    assert snap2["system"]["hot_ram_mode"] == "zero-copy-prewarm"


def test_chat_title_multiline_and_export_and_completion_timings(tmp_path):
    from src.atlas.autotune import inspect_model_topology
    from src.atlas.ui_chats import ChatStore, derive_chat_title, export_conversation_markdown

    assert derive_chat_title("# Heading Line\nSecond line details here") == "Heading Line"
    assert derive_chat_title("\n\n  First real line  \nSecond") == "First real line"

    store = ChatStore(tmp_path / "chats")
    conv = store.create_chat()
    conv = store.update_chat(conv.id, type("Req", (), {
        "title": "X" * 300,
        "model_id": None,
        "system_prompt": "Line A\nLine B",
        "pinned": None,
        "params": None,
        "messages": None,
    })())
    assert conv is not None
    assert len(conv.title) <= 160
    md = export_conversation_markdown(conv)
    assert "> Line A\n> Line B" in md

    # Verify MTP Q4_0 quant filename detection (not mislabeled as IQ3_XXS)
    fake_mtp = tmp_path / "Qwen3.8-Flash-Next-MTP-Q4_0.gguf"
    fake_mtp.write_bytes(b"NOTGGUF")
    topo = inspect_model_topology(fake_mtp)
    assert topo.quant_type == "Q4_0"

    # Verify /v1/chat/completions emits real timings on both non-stream and SSE stream
    backend = MockAtlasBackend(model_id="qwen3.6-35b")
    app = create_app(backend=backend, host="127.0.0.1", port=18128)
    with TestClient(app) as client:
        r_ns = client.post(
            "/v1/chat/completions",
            json={"model": "qwen3.6-35b", "messages": [{"role": "user", "content": "hi"}], "stream": False},
        )
        assert r_ns.status_code == 200
        body = r_ns.json()
        assert "timings" in body
        assert body["timings"]["ttft_ms"] >= 0
        assert body["timings"]["prefix_fork_kind"] in ("cold", "exact", "turn_boundary", "root_anchor")

        r_st = client.post(
            "/v1/chat/completions",
            json={"model": "qwen3.6-35b", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        )
        assert r_st.status_code == 200
        assert '"timings"' in r_st.text
        assert '"prefix_fork_kind"' in r_st.text


def test_unlimited_max_tokens_and_512e_boost_level(tmp_path):
    from src.atlas.autotune import HardwareProfile, ModelTopology, compute_auto_plan
    from src.atlas.ui_chats import ChatCreateRequest, ChatParams, ChatStore

    # 1) ChatParams allows 0 (Unlimited) and defaults to 4096
    p_default = ChatParams()
    assert p_default.max_tokens == 4096
    store = ChatStore(tmp_path / "chats_unlim")
    conv = store.create_chat(ChatCreateRequest(params=ChatParams(max_tokens=0)))
    assert conv.params.max_tokens == 0

    # 2) Server accepts max_tokens=0 (unlimited) and routes n_predict=0 without fast-lane demotion
    captured = {}

    class CapturingBackend(MockAtlasBackend):
        async def generate(self, prompt, n_predict=512, temp=0.7, top_p=0.9, min_p=None, stop=None, req_id=None, mtp_draft_n=None, session_id=None, priority=None, top_k=None, repeat_penalty=None):
            captured["n_predict"] = n_predict
            captured["top_k"] = top_k
            captured["repeat_penalty"] = repeat_penalty
            captured["priority"] = priority
            async for ev in super().generate(prompt, n_predict=n_predict, temp=temp, top_p=top_p, min_p=min_p, stop=stop, req_id=req_id, mtp_draft_n=mtp_draft_n, session_id=session_id, priority=priority):
                yield ev

    backend = CapturingBackend(model_id="qwen3.8-flash-next")
    app = create_app(backend=backend, host="127.0.0.1", port=18129)
    with TestClient(app) as client:
        r = client.post(
            "/v1/chat/completions",
            json={"model": "qwen3.8-flash-next", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0, "stream": False},
        )
        assert r.status_code == 200
        assert captured["n_predict"] == 0
        assert captured["top_k"] == 40
        assert captured["repeat_penalty"] == 1.08

    # 3) AutoTune recommends Quality-Safe boost_level=1 for 512-expert Qwen3.8, level=2 for 35B
    hw = HardwareProfile(
        has_gpu=True, gpu_name="RTX 5060", vram_total_mb=8151.0, vram_free_mb=7200.0,
        cpu_cores_physical=8, cpu_cores_logical=16, has_avx512_vnni=True, has_avx512_vbmi=True,
        has_avx2=True, ram_total_gb=15.0, ram_avail_gb=11.0, is_windows=False, directstorage_supported=False,
    )
    topo_38b = ModelTopology(
        model_path="/tmp/qwen38.gguf", model_name="Qwen3.8-Flash-Next-IQ3_XXS", architecture="qwen4exp",
        block_count=48, expert_count=512, expert_used_count=10, intermediate_size=640,
        file_size_gb=70.6, quant_type="IQ3_XXS", expert_slice_bytes=3 * 1024 * 1024, is_moe=True,
    )
    topo_35b = ModelTopology(
        model_path="/tmp/qwen35.gguf", model_name="Qwen3.6-35B-A3B-IQ4_XS", architecture="qwen35moe",
        block_count=40, expert_count=256, expert_used_count=8, intermediate_size=1024,
        file_size_gb=16.5, quant_type="IQ4_XS", expert_slice_bytes=1400 * 1024, is_moe=True,
    )
    assert compute_auto_plan(hw, topo_38b, ctx_size=16384).boost_level == 1
    assert compute_auto_plan(hw, topo_35b, ctx_size=16384).boost_level == 2


def test_36b_preset_alias_and_cross_model_sanitization(tmp_path):
    from src.atlas.server import AtlasSubprocessBackend, resolve_model_preset
    from src.atlas.ui_config import detect_model_family, sanitize_settings_for_model

    assert detect_model_family("/models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf") == "qwen3.6-35b"
    assert detect_model_family(None, "36b") == "qwen3.6-35b"
    assert detect_model_family("/models/Qwen3.8-Flash-Next-IQ3_XXS.gguf") == "qwen3.8"

    res_36b = resolve_model_preset("36b")
    res_35b = resolve_model_preset("35b")
    assert res_36b == res_35b

    presets_36b = get_presets(model_path="/models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf")
    by_id_36 = {p["id"]: p for p in presets_36b}
    for pid in ("max_velocity", "overdrive_max"):
        cfg36 = EngineSettingsModel(**by_id_36[pid]["overrides"])
        assert cfg36.mtp == "pld"
        assert cfg36.mtp_path is None
        assert cfg36.mtp_aexp_path is None
        assert cfg36.aexp_path is None or "qwen3.8" not in cfg36.aexp_path.lower()

    # Simulate 38B overdrive_max settings followed by hot-swap to 36B
    presets_38b = {p["id"]: p for p in get_presets()}
    leaked = dict(presets_38b["overdrive_max"]["overrides"])
    sanitized = sanitize_settings_for_model(leaked, model_path="/models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf")
    assert sanitized["mtp"] == "pld"
    assert sanitized["mtp_loc"] is None
    assert sanitized["mtp_path"] is None
    assert sanitized["mtp_aexp_path"] is None
    assert sanitized["aexp_path"] is None or "qwen3.8" not in sanitized["aexp_path"].lower()

    # Subprocess CLI builder must also strip leaked 38B MTP/aexp args when running 36B
    sub = AtlasSubprocessBackend(
        exe_path="tendou-engine",
        model_path="/models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf",
        mtp="hybrid",
        mtp_loc="hybrid",
        mtp_path="models/mtp/Qwen3.8-Flash-Next-MTP-Q4_0.gguf",
        aexp_path="models/qwen3.8-gsq-rco-iq3_xxs/Qwen3.8-Flash-Next-opt2a.aexp",
        mtp_aexp_path="models/mtp/Qwen3.8-Flash-Next-MTP-q2.aexp",
    )
    cmd = sub._build_cmd()
    assert "--atlas-mtp" in cmd
    assert cmd[cmd.index("--atlas-mtp") + 1] == "pld"
    assert "--atlas-mtp-path" not in cmd
    assert "--mtp-aexp-path" not in cmd
    assert not any("Qwen3.8" in a for a in cmd)

    # /api/ui/config/presets honors ?model_path=... and restart sanitizes leaked 38B config
    backend = MockAtlasBackend(model_id="qwen3.8-flash-next")
    app = create_app(backend=backend, host="127.0.0.1", port=18130)
    with TestClient(app) as client:
        r_pre = client.get("/api/ui/config/presets", params={"model_path": "/models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf"})
        assert r_pre.status_code == 200
        pre_map = {p["id"]: p for p in r_pre.json()["presets"]}
        assert pre_map["overdrive_max"]["overrides"]["mtp"] == "pld"
        assert pre_map["overdrive_max"]["overrides"]["mtp_path"] is None


def test_36b_embedded_mtp_gguf_presets_and_sanitization(tmp_path, monkeypatch):
    import struct
    from src.atlas import autotune as _autotune
    from src.atlas import server as _server
    from src.atlas.autotune import HardwareProfile
    from src.atlas.server import AtlasSubprocessBackend
    from src.atlas.ui_config import gguf_has_embedded_mtp, sanitize_settings_for_model

    _rtx5060_hw = HardwareProfile(
        has_gpu=True,
        gpu_name="NVIDIA GeForce RTX 5060 Laptop GPU",
        vram_total_mb=8151.0,
        vram_free_mb=7100.0,
        cpu_cores_physical=8,
        cpu_cores_logical=16,
        has_avx512_vnni=True,
        has_avx512_vbmi=True,
        has_avx2=True,
        ram_total_gb=16.0,
        ram_avail_gb=10.0,
        is_windows=False,
        directstorage_supported=False,
    )
    monkeypatch.setattr(_autotune, "probe_hardware", lambda: _rtx5060_hw)
    monkeypatch.setattr(_server, "probe_hardware", lambda: _rtx5060_hw)

    def _wstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    mtp_gguf = tmp_path / "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf"
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, 0, 3)
    buf += _wstr("general.architecture") + struct.pack("<I", 8) + _wstr("qwen35moe")
    buf += _wstr("qwen35moe.block_count") + struct.pack("<II", 4, 41)
    buf += _wstr("qwen35moe.nextn_predict_layers") + struct.pack("<II", 4, 1)
    mtp_gguf.write_bytes(bytes(buf))

    assert gguf_has_embedded_mtp(str(mtp_gguf)) is True

    presets = {p["id"]: p for p in get_presets(model_path=str(mtp_gguf))}
    for pid in ("max_velocity", "overdrive_max"):
        cfg = EngineSettingsModel(**presets[pid]["overrides"])
        assert cfg.mtp == "vram"
        assert cfg.mtp_loc == "vram"
        assert cfg.mtp_path is None
        assert cfg.mtp_aexp_path is None
        assert cfg.odmoe_quick_evict is False

    # Hot-swap from 38B overdrive_max to embedded-MTP 36B promotes leaked 38B MTP to full-VRAM blk.40 MTP
    presets_38b = {p["id"]: p for p in get_presets()}
    leaked = dict(presets_38b["overdrive_max"]["overrides"])
    sanitized = sanitize_settings_for_model(leaked, model_path=str(mtp_gguf))
    assert sanitized["mtp"] == "vram"
    assert sanitized["mtp_loc"] == "vram"
    assert sanitized["mtp_path"] is None
    assert sanitized["mtp_aexp_path"] is None

    # Embedded-MTP 35B in full-VRAM mode MUST preserve gpu_layers > 0 and vram_cache > 0
    sub_vram = AtlasSubprocessBackend(
        exe_path="tendou-engine",
        model_path=str(mtp_gguf),
        mtp="vram",
        mtp_loc="vram",
        gpu=True,
        gpu_layers=None,
        vram_cache=3200,
    )
    cmd_vram = sub_vram._build_cmd()
    assert cmd_vram[cmd_vram.index("--atlas-mtp") + 1] == "vram"
    assert int(cmd_vram[cmd_vram.index("--atlas-gpu-layers") + 1]) > 0
    assert int(cmd_vram[cmd_vram.index("--atlas-vram-cache") + 1]) > 0

    # Explicit hybrid mode without leaked 38B paths preserves hybrid MTP on embedded 35B GGUF
    sub_hybrid = AtlasSubprocessBackend(
        exe_path="tendou-engine",
        model_path=str(mtp_gguf),
        mtp="hybrid",
        mtp_loc="hybrid",
    )
    cmd_hybrid = sub_hybrid._build_cmd()
    assert "--atlas-mtp" in cmd_hybrid
    assert cmd_hybrid[cmd_hybrid.index("--atlas-mtp") + 1] == "hybrid"

    # Leaked 38B MTP sidecar paths are stripped and promoted to full-VRAM blk.40 MTP
    sub = AtlasSubprocessBackend(
        exe_path="tendou-engine",
        model_path=str(mtp_gguf),
        mtp="hybrid",
        mtp_loc="hybrid",
        mtp_path="models/mtp/Qwen3.8-Flash-Next-MTP-Q4_0.gguf",
        aexp_path="models/qwen3.8-gsq-rco-iq3_xxs/Qwen3.8-Flash-Next-opt2a.aexp",
        mtp_aexp_path="models/mtp/Qwen3.8-Flash-Next-MTP-q2.aexp",
    )
    cmd = sub._build_cmd()
    assert "--atlas-mtp" in cmd
    assert cmd[cmd.index("--atlas-mtp") + 1] == "vram"
    assert "--atlas-mtp-path" not in cmd
    assert "--mtp-aexp-path" not in cmd
    assert not any("Qwen3.8" in a for a in cmd)


def test_telemetry_hub_forwards_spec_draft_and_accepted_tokens():
    hub = TelemetryHub()
    hub.on_request_start("spec-1", prompt_tokens=16)
    hub.on_token(3)
    hub.on_request_done(
        prompt_tokens=16,
        completion_tokens=48,
        decode_tps=65.0,
        spec_effective_tps=74.2,
        spec_acceptance_rate=0.75,
        spec_draft_tokens=40,
        spec_accepted_tokens=30,
    )
    snap = hub.snapshot(engine_status="ready", record_history=False)
    assert snap["tps"]["last_spec_effective_tps"] == 74.2
    assert snap["tps"]["last_spec_acceptance_rate"] == 0.75
    assert snap["tps"]["last_spec_draft_tokens"] == 40
    assert snap["tps"]["last_spec_accepted_tokens"] == 30


def test_telemetry_hub_ssot_consistency_and_benchmark_parity(tmp_path):
    # 1. Sub-80ms burst spikes must NEVER inflate peak_decode_tps
    hub = TelemetryHub()
    hub.on_request_start("burst-1", prompt_tokens=32)
    hub.on_token(2)
    time.sleep(0.03)
    hub.on_token(2)
    snap_burst = hub.snapshot(engine_status="ready", record_history=False)
    assert snap_burst["tps"]["peak_decode_tps"] == 0.0
    hub.on_request_done(prompt_tokens=32, completion_tokens=4)

    # 2. Failed 0-token request decrements requests_total cleanly
    hub.on_request_start("fail-0", prompt_tokens=32)
    hub.on_request_done(prompt_tokens=32, completion_tokens=0, failed=True)
    snap_fail = hub.snapshot(engine_status="ready", record_history=False)
    assert snap_fail["tps"]["requests_total"] == 1

    # 3. tokens_session_total reconciles with authoritative completion_tokens and ingests real engine metrics
    hub.on_request_start("real-1", prompt_tokens=100)
    for _ in range(5):
        hub.on_token(1)
    hub.on_request_done(
        prompt_tokens=100,
        completion_tokens=42,
        ttft_ms=125.0,
        decode_tps=64.5,
        prefill_tps=800.0,
        prefix_fork_kind="turn_boundary",
        prefix_tree_slots=2,
        tier0_vram_hits=100,
        tier1_ram_hits=850,
        tier2_nvme_misses=50,
        avg_dynamic_k=4.25,
        aexp_arena_mb=5120.0,
        spec_effective_tps=71.2,
        spec_acceptance_rate=0.35,
    )
    snap = hub.snapshot(engine_status="ready", record_history=False)
    assert snap["tps"]["tokens_session_total"] == 46
    assert snap["tps"]["last_turn_tokens"] == 42
    assert snap["tps"]["last_turn_decode_tps"] == 64.5
    assert snap["tps"]["peak_decode_tps"] == 64.5
    assert snap["tps"]["last_spec_effective_tps"] == 71.2
    assert snap["tps"]["last_spec_acceptance_rate"] == 0.35
    assert snap["prefix_cache"]["slots_used"] == 2
    assert snap["moe_cache"]["tier0_vram_hits"] == 100
    assert snap["moe_cache"]["tier1_ram_hits"] == 850
    assert snap["moe_cache"]["tier2_nvme_misses"] == 50
    assert snap["moe_cache"]["tier0_vram_pct"] == 10.0
    assert snap["moe_cache"]["tier1_ram_pct"] == 85.0
    assert snap["moe_cache"]["tier2_nvme_pct"] == 5.0
    assert snap["moe_cache"]["avg_dynamic_k"] == 4.25
    assert snap["system"]["hot_ram_mb"] == 5120.0

    # 4. hot_ram_mb must NEVER conflate engine_rss_mb when no arena/mlock is active
    hub2 = TelemetryHub()
    hub2.snapshot(engine_status="ready", record_history=False)  # prime sys metrics cache
    hub2._engine_rss_mb = 4321.0
    snap2 = hub2.snapshot(engine_status="ready", record_history=False)
    assert snap2["system"]["engine_rss_mb"] == 4321.0
    assert snap2["system"]["hot_ram_mb"] == 0.0

    # Startup [ATLAS-AEXP] log parsing sets aexp-slru arena footprint immediately
    hub2.push_log(
        "[ATLAS-AEXP] Direct Managed RAM Arena active (dual-pool): Qwen3.6.aexp (100+100=200 slots = 5.50 GiB / 9.26 GiB total)",
        source="engine",
    )
    snap2_aexp = hub2.snapshot(engine_status="ready", record_history=False)
    assert snap2_aexp["system"]["hot_ram_mode"] == "aexp-slru"
    assert abs(snap2_aexp["system"]["hot_ram_mb"] - 5.50 * 1024.0) < 0.2

    # 5. prefix_cache.slots_used must stay exact (never fabricated as min(prefix_total, 16))
    class _DummyBackend:
        prefix_fork_counts = {"root_anchor": 1, "turn_boundary": 5, "exact": 2, "cold": 1}
        engine_gate = None
        proc = None

    hub.prefix_fork_counts_dummy = None
    snap_slots = hub.snapshot(backend=_DummyBackend(), engine_status="ready", record_history=False)
    assert snap_slots["prefix_cache"]["slots_used"] == 2

    # 6. reset_engine_session clears per-engine metrics cleanly
    hub.reset_engine_session()
    snap_reset = hub.snapshot(engine_status="stopped", record_history=False)
    assert snap_reset["tps"]["last_turn_decode_tps"] == 0.0
    assert snap_reset["tps"]["peak_decode_tps"] == 0.0
    assert snap_reset["prefix_cache"]["slots_used"] == 0
    assert snap_reset["moe_cache"]["tier1_ram_hits"] == 0
    assert snap_reset["system"]["hot_ram_mb"] == 0.0

    # 7. /api/ui/benchmark/run reports exact engine-provided TTFT/TPS matching TelemetryHub
    class _AuthoritativeBackend:
        def __init__(self):
            self.model_id = "qwen3.6-35b"
            self.mtp = "pld"
            self.telemetry_hub = None
            self.prefix_fork_counts = {"root_anchor": 0, "turn_boundary": 0, "exact": 0, "cold": 0}
            self._pass = 0

        async def generate(self, **kwargs):
            self._pass += 1
            ttft = 321.5 if self._pass == 1 else 45.2
            tps = 62.4 if self._pass == 1 else 66.8
            if self.telemetry_hub:
                self.telemetry_hub.on_request_start(kwargs.get("req_id", "b"), prompt_tokens=20)
                self.telemetry_hub.on_token(32)
            yield {"event": "token", "token": "hello ", "n_tokens": 32}
            done_ev = {
                "event": "done",
                "prompt_tokens": 20,
                "completion_tokens": 32,
                "ttft_ms": ttft,
                "decode_tps": tps,
                "prefill_tps": 150.0,
                "spec_effective_tps": 72.5,
                "prefix_fork_kind": "cold" if self._pass == 1 else "turn_boundary",
                "prefix_tree_slots": self._pass,
                "tier0_vram_hits": 12,
                "tier1_ram_hits": 400,
                "tier2_nvme_misses": 8,
                "effective_k": 5.0,
                "aexp_arena_mb": 4096.0,
            }
            if self.telemetry_hub:
                self.telemetry_hub.on_request_done(
                    prompt_tokens=20,
                    completion_tokens=32,
                    ttft_ms=ttft,
                    decode_tps=tps,
                    prefill_tps=150.0,
                    prefix_fork_kind=done_ev["prefix_fork_kind"],
                    prefix_tree_slots=done_ev["prefix_tree_slots"],
                    tier0_vram_hits=12,
                    tier1_ram_hits=400,
                    tier2_nvme_misses=8,
                    avg_dynamic_k=5.0,
                    aexp_arena_mb=4096.0,
                    spec_effective_tps=72.5,
                )
            yield done_ev

        async def start(self):
            return None

        async def stop(self):
            return None

        def is_healthy(self):
            return True

        async def health(self):
            return True

        def info(self):
            return {"model": self.model_id, "backend": "dummy"}

    app_p = create_app(backend=_AuthoritativeBackend(), host="127.0.0.1", port=18131)
    app_p.state.studio.profile_store = ProfileStore(tmp_path / "p.json")
    with TestClient(app_p) as c_p:
        rb = c_p.post("/api/ui/benchmark/run", json={"max_tokens": 32})
        assert rb.status_code == 200
        bres = rb.json()
        assert bres["cold"]["ttft_ms"] == 321.5
        assert bres["cold"]["decode_tps"] == 62.4
        assert bres["warm"]["ttft_ms"] == 45.2
        assert bres["warm"]["decode_tps"] == 66.8
        assert bres["warm"]["spec_effective_tps"] == 72.5
        st_p = c_p.get("/api/ui/state").json()["telemetry"]
        assert st_p["tps"]["last_ttft_ms"] == 45.2
        assert st_p["tps"]["last_turn_decode_tps"] == 66.8
        assert st_p["tps"]["tokens_session_total"] == 64
        assert st_p["prefix_cache"]["slots_used"] == 2


def test_telemetry_hub_aggregate_live_tps_and_zero_draft_spec_guard():
    hub = TelemetryHub()
    hub.on_request_start("req-a", prompt_tokens=32)
    for _ in range(12):
        hub.on_token(1, request_id="req-a")
        time.sleep(0.01)
    live = hub.get_request_live_tps("req-a")
    assert live > 10.0
    snap = hub.snapshot(engine_status="ready", record_history=False)
    assert snap["tps"]["aggregate_decode_tps"] == snap["tps"]["live_decode_tps"]

    # When engine explicitly reports 0 speculative draft tokens, spec_effective_tps must clear to 0.0
    hub.on_request_done(
        prompt_tokens=32,
        completion_tokens=12,
        decode_tps=22.5,
        spec_effective_tps=22.5,
        spec_draft_tokens=0,
        spec_accepted_tokens=0,
        request_id="req-a",
    )
    snap_done = hub.snapshot(engine_status="ready", record_history=False)
    assert snap_done["tps"]["last_turn_decode_tps"] == 22.5
    assert snap_done["tps"]["last_spec_effective_tps"] == 0.0


def test_stop_engine_cancels_active_requests_and_clears_backend(tmp_path):
    from fastapi.testclient import TestClient
    from src.atlas.server import create_app
    from src.atlas.ui_config import ProfileStore

    class _StopTrackingBackend:
        def __init__(self):
            self.model_id = "qwen3.6-35b"
            self.mtp = "vram"
            self.telemetry_hub = None
            self.prefix_fork_counts = {"root_anchor": 0, "turn_boundary": 0, "exact": 0, "cold": 0}
            self.cancelled_all = False
            self.stopped = False

        async def start(self):
            return None

        async def cancel_all(self):
            self.cancelled_all = True

        async def stop(self):
            self.stopped = True

        def is_healthy(self):
            return not self.stopped

        async def health(self):
            return not self.stopped

        def info(self):
            return {"model": self.model_id, "backend": "dummy"}

    backend = _StopTrackingBackend()
    app = create_app(backend=backend, host="127.0.0.1", port=18132)
    app.state.studio.profile_store = ProfileStore(tmp_path / "p.json")
    with TestClient(app) as client:
        r = client.post("/api/ui/engine/stop")
        assert r.status_code == 200
        assert r.json()["status"] == "stopped"
        assert backend.cancelled_all is True
        assert backend.stopped is True
        assert app.state.backend is None


def test_expert_atlas_endpoint_offline_file_and_ipc_plus_v18_telemetry(tmp_path):
    import json
    from fastapi.testclient import TestClient
    from src.atlas.server import create_app
    from src.atlas.ui_config import ProfileStore

    # 1. TelemetryHub exposes v0.18.0 metrics and resets cleanly
    hub = TelemetryHub()
    hub.on_request_start("r1", prompt_tokens=10)
    hub.on_request_done(
        prompt_tokens=10,
        completion_tokens=20,
        atlas_warm_hydrated=48,
        pilot_hit_rate=0.8125,
        pilot_dedup_waits=3,
        coexec_overlap_pct=64.5,
        coexec_gpu_misses=12,
        kv_quant_mode="turbo4",
        cuda_graph_active=True,
        request_id="r1",
    )
    snap = hub.snapshot(engine_status="ready", record_history=False)
    assert snap["atlas_warm_hydrated"] == 48
    assert snap["pilot_hit_rate"] == 0.8125
    assert snap["pilot_dedup_waits"] == 3
    assert snap["coexec_overlap_pct"] == 64.5
    assert snap["coexec_gpu_misses"] == 12
    assert snap["kv_quant_mode"] == "turbo4"
    assert snap["cuda_graph_active"] is True
    assert snap["atlas"]["pilot_hit_rate"] == 0.8125

    # 2. Offline when engine is stopped and no export file exists
    app = create_app(backend=None, host="127.0.0.1", port=18133)
    app.state.studio.profile_store = ProfileStore(tmp_path / "p.json")
    app.state.backend = None
    with TestClient(app) as client:
        r_off = client.get("/api/ui/expert-atlas")
        assert r_off.status_code == 200
        d_off = r_off.json()
        assert d_off["status"] == "offline"
        assert d_off["engine_online"] is False
        assert d_off["layers"] == []
        assert d_off["summary"]["specialist_count"] == 0

        # 3. Exported JSON fallback when engine is stopped
        export_file = tmp_path / "experts_atlas.json"
        export_file.write_text(
            json.dumps({
                "version": 1,
                "model_fingerprint": 12345,
                "model_fingerprint_hex": "0x0000000000003039",
                "n_layers": 2,
                "n_experts": 256,
                "total_tokens": 1024,
                "epoch": 4,
                "domains": ["prose", "code", "tool_json", "reasoning"],
                "layers": [
                    {
                        "layer": 0,
                        "concentration_score": 0.42,
                        "total_activations": 500,
                        "active_experts": 12,
                        "specialist_count": 7,
                        "generalist_count": 5,
                        "top_experts": [],
                    },
                    {
                        "layer": 1,
                        "concentration_score": 0.68,
                        "total_activations": 900,
                        "active_experts": 10,
                        "specialist_count": 8,
                        "generalist_count": 2,
                        "top_experts": [],
                    },
                ],
            }),
            encoding="utf-8",
        )
        app.state.studio.running_settings.atlas_export_json = str(export_file)
        r_file = client.get("/api/ui/expert-atlas")
        assert r_file.status_code == 200
        d_file = r_file.json()
        assert d_file["source"] == "file"
        assert d_file["total_tokens"] == 1024
        assert d_file["summary"]["specialist_count"] == 15
        assert d_file["summary"]["generalist_count"] == 7
        assert d_file["summary"]["top_layer"] == 1

        # 4. Live IPC query when engine backend is healthy
        class _AtlasIpcBackend:
            model_id = "qwen3.6-35b"
            mtp = "off"
            telemetry_hub = None
            prefix_fork_counts = {"root_anchor": 0, "turn_boundary": 0, "exact": 0, "cold": 0}

            async def stop(self):
                return None

            def is_healthy(self):
                return True

            async def query_expert_atlas(self):
                return {
                    "event": "expert_atlas",
                    "version": 1,
                    "model_fingerprint": 999,
                    "model_fingerprint_hex": "0x00000000000003e7",
                    "n_layers": 1,
                    "n_experts": 256,
                    "total_tokens": 2048,
                    "epoch": 8,
                    "layers": [
                        {
                            "layer": 3,
                            "concentration_score": 0.77,
                            "total_activations": 1500,
                            "active_experts": 8,
                            "specialist_count": 6,
                            "generalist_count": 2,
                            "top_experts": [],
                        }
                    ],
                    "pilot_stats": {"hit_rate": 0.91, "dedup_waits": 5},
                    "coexec_stats": {"overlap_pct": 72.5, "gpu_misses": 9},
                    "atlas_warm_hydrated": 64,
                    "kv_quant_mode": "turbo4",
                    "cuda_graph_active": True,
                }

        app.state.backend = _AtlasIpcBackend()
        app.state.studio.engine_status = "ready"
        r_ipc = client.get("/api/ui/expert-atlas")
        assert r_ipc.status_code == 200
        d_ipc = r_ipc.json()
        assert d_ipc["source"] == "ipc"
        assert d_ipc["engine_online"] is True
        assert d_ipc["summary"]["top_layer"] == 3
        assert d_ipc["pilot_stats"]["hit_rate"] == 0.91
        assert d_ipc["coexec_stats"]["overlap_pct"] == 72.5
        assert d_ipc["telemetry"]["kv_quant_mode"] == "turbo4"
        assert d_ipc["telemetry"]["cuda_graph_active"] is True


def test_cross_os_profile_path_normalization(tmp_path):
    import json
    from src.atlas.ui_config import normalize_cross_os_paths

    fake_repo = tmp_path / "tendou-launcher"
    (fake_repo / "releases" / "tendou-v0.18.0-stable" / "bin").mkdir(parents=True)
    linux_exe = fake_repo / "releases" / "tendou-v0.18.0-stable" / "bin" / "tendou-engine"
    linux_exe.write_text("#!/bin/sh\n", encoding="utf-8")
    win_exe = fake_repo / "releases" / "tendou-v0.18.0-stable" / "bin" / "tendou-engine.exe"
    win_exe.write_text("MZ", encoding="utf-8")
    (fake_repo / "models" / "test").mkdir(parents=True)
    gguf = fake_repo / "models" / "test" / "model.gguf"
    gguf.write_text("GGUF", encoding="utf-8")

    # Windows profile loaded on Linux
    win_raw = {
        "exe_path": r"F:\WebProjects\tendou-launcher\releases\tendou-v0.18.0-stable\bin\tendou-engine.exe",
        "model_path": r"F:\WebProjects\tendou-launcher\models\test\model.gguf",
    }
    linux_exe.chmod(0o755)
    # Remove win_exe when testing .exe stripping fallback
    win_exe.unlink()
    norm_linux = normalize_cross_os_paths(win_raw, repo_root=fake_repo, platform_is_nt=False)
    assert norm_linux["exe_path"] == str(linux_exe)
    assert norm_linux["model_path"] == str(gguf)

    # Non-existent exe falls back cleanly to None
    missing_raw = {"exe_path": r"D:\Missing\tendou-engine.exe"}
    assert normalize_cross_os_paths(missing_raw, repo_root=fake_repo, platform_is_nt=False)["exe_path"] is None

    # Linux profile loaded on Windows
    win_exe.write_text("MZ", encoding="utf-8")
    lin_raw = {
        "exe_path": "/mnt/Ortak/WebProjects/tendou-launcher/releases/tendou-v0.18.0-stable/bin/tendou-engine",
        "model_path": "/mnt/Ortak/WebProjects/tendou-launcher/models/test/model.gguf",
    }
    norm_win = normalize_cross_os_paths(lin_raw, repo_root=fake_repo, platform_is_nt=True)
    assert norm_win["exe_path"] == str(win_exe)
    assert norm_win["model_path"] == str(gguf)

    # ProfileStore.load() normalizes automatically
    pstore = ProfileStore(tmp_path / "studio_profile.json")
    pstore.profile_path.write_text(
        json.dumps({"model_path": r"F:\WebProjects\tendou-launcher\models\test\model.gguf"}),
        encoding="utf-8",
    )
    loaded = pstore.load()
    assert "tendou-launcher/models/test/model.gguf" in (loaded.model_path or "").replace("\\", "/")


def test_restart_invalid_model_path_preserves_healthy_backend(tmp_path):
    app = create_app(backend=MockAtlasBackend(model_id="healthy-mock"), host="127.0.0.1", port=8099)
    app.state.studio.profile_store = ProfileStore(tmp_path / "p.json")
    with TestClient(app) as client:
        # Force mock=False with missing model_path so path validation triggers HTTP 400 BEFORE stopping backend
        bad_path = str(tmp_path / "does_not_exist.gguf")
        res = client.post(
            "/api/ui/engine/restart",
            json={"settings": {"mock": False, "model_path": bad_path}, "save_profile": False},
        )
        assert res.status_code == 400
        body = res.json()
        err_msg = body.get("detail") or (body.get("error") or {}).get("message", "")
        assert "not found" in str(err_msg).lower()
        assert app.state.backend is not None
        assert app.state.backend.is_healthy() is True


def test_v18_presets_complete_keys_os_aware_and_cross_model_sanitization(tmp_path, monkeypatch):
    import os
    from src.atlas.ui_config import detect_model_family, resolve_v17_assets_for_model, sanitize_settings_for_model

    required_keys = {
        "atlas_kv_quant",
        "atlas_usage_path",
        "atlas_export_json",
        "atlas_pilot_lookahead",
        "atlas_coexec_overlap",
        "atlas_cuda_graph",
        "atlas_adaptive_draft",
        "vram_cache",
        "vram_layer_cap",
        "prompt_cache_mb",
        "odmoe_quick_evict",
        "fp8_kv",
        "cache_type_k",
        "cache_type_v",
    }

    models = [
        "/models/Qwen3.8-Flash-Next-IQ3_XXS.gguf",
        "/models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf",
        "/models/Qwen3.5-122B-A10B-MXFP4.gguf",
    ]
    for mpath in models:
        presets = get_presets(model_path=mpath)
        assert len(presets) == 6
        for p in presets:
            ov = p["overrides"]
            missing = required_keys - set(ov.keys())
            assert not missing, f"{mpath} preset {p['id']} missing keys: {missing}"
            EngineSettingsModel(**ov)

    # OS-aware 35B max_velocity & overdrive_max: POSIX vs Windows
    m35 = "/models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf"
    with monkeypatch.context() as mp:
        mp.setattr(os, "name", "posix")
        pos = {p["id"]: p["overrides"] for p in get_presets(model_path=m35)}
        assert pos["max_velocity"]["atlas_cuda_graph"] is True
        assert pos["max_velocity"]["atlas_coexec_overlap"] is True
        assert pos["overdrive_max"]["atlas_cuda_graph"] is True
        assert pos["overdrive_max"]["atlas_coexec_overlap"] is True
        assert pos["overdrive_max"]["atlas_kv_quant"] == "turbo4"
        assert pos["overdrive_max"]["fp8_kv"] is None
        assert pos["overdrive_max"]["cache_type_k"] is None
        assert pos["overdrive_max"]["cache_type_v"] is None

    with monkeypatch.context() as mp:
        mp.setattr(os, "name", "nt")
        win = {p["id"]: p["overrides"] for p in get_presets(model_path=m35)}
        assert win["max_velocity"]["atlas_cuda_graph"] is True
        assert win["max_velocity"]["atlas_coexec_overlap"] is False
        assert win["overdrive_max"]["atlas_cuda_graph"] is True
        assert win["overdrive_max"]["atlas_coexec_overlap"] is False
        assert win["overdrive_max"]["atlas_kv_quant"] == "auto"
        assert win["overdrive_max"]["fp8_kv"] is True
        assert win["overdrive_max"]["cache_type_k"] == "f8_e4m3"
        assert win["overdrive_max"]["cache_type_v"] == "f8_e4m3"

    # long_context uses turbo4 + lossless.aexp on 38B and keeps fp8_kv=None
    lc_38 = {p["id"]: p["overrides"] for p in get_presets(model_path="/models/Qwen3.8-Flash-Next-IQ3_XXS.gguf")}["long_context"]
    assert lc_38["ctx_size"] == 131072
    assert lc_38["atlas_kv_quant"] == "turbo4"
    assert lc_38["fp8_kv"] is None
    assert lc_38["cache_type_k"] is None
    assert lc_38["aexp_path"] == "models/qwen3.8-gsq-rco-iq3_xxs/Qwen3.8-Flash-Next-lossless.aexp"

    # 122B assets & presets strictly keep MTP OFF
    assert detect_model_family(None, "122b") == "qwen3.5-122b"
    a122 = resolve_v17_assets_for_model("/models/Qwen3.5-122B-A10B.gguf", "overdrive_max")
    assert a122["mtp"] == "off"
    assert a122["mtp_draft_n"] == 0
    assert a122["aexp_path"] is None
    for p in get_presets(model_path="/models/Qwen3.5-122B-A10B.gguf"):
        assert p["overrides"]["mtp"] == "off"
        assert p["overrides"]["mtp_draft_n"] == 0

    # 36B overdrive -> 38B sanitization clears unsafe 36B flags & enforces 38B bounds
    ov_36 = {p["id"]: p["overrides"] for p in get_presets(model_path=m35)}["overdrive_max"]
    ov_36_leaked = dict(ov_36)
    ov_36_leaked["aexp_path"] = "models/qwen3.6-35b-a3b/Qwen3.6-35B-A3B-opt2a.aexp"
    ov_36_leaked["atlas_cuda_graph"] = True
    ov_36_leaked["atlas_coexec_overlap"] = True
    ov_36_leaked["ctx_size"] = 131072
    san_38_fp8 = sanitize_settings_for_model(
        {**ov_36_leaked, "atlas_kv_quant": "auto"},
        model_path="/models/Qwen3.8-Flash-Next-IQ3_XXS.gguf",
        previous_model_path=m35,
    )
    assert san_38_fp8["atlas_entropy_k1"] is False
    assert san_38_fp8["atlas_cuda_graph"] is False
    assert san_38_fp8["atlas_coexec_overlap"] is False
    assert san_38_fp8["atlas_car_ratio"] <= 2.0
    assert san_38_fp8["atlas_relax_alpha"] <= 0.15
    assert san_38_fp8["ctx_size"] == 65536

    # 38B allows 131K when atlas_kv_quant == "turbo4"
    san_38_t4 = sanitize_settings_for_model(
        {**ov_36_leaked, "atlas_kv_quant": "turbo4", "ctx_size": 131072},
        model_path="/models/Qwen3.8-Flash-Next-IQ3_XXS.gguf",
    )
    assert san_38_t4["ctx_size"] == 131072

    # 122B sanitization forces mtp="off" and mtp_draft_n=0
    san_122 = sanitize_settings_for_model(
        {"mtp": "hybrid", "mtp_mode": "hybrid", "mtp_draft_n": 3, "aexp_path": "models/qwen3.8/x.aexp"},
        model_path="/models/Qwen3.5-122B-A10B.gguf",
        previous_model_path="/models/Qwen3.8-Flash-Next-IQ3_XXS.gguf",
    )
    assert san_122["mtp"] == "off"
    assert san_122["mtp_mode"] == "off"
    assert san_122["mtp_draft_n"] == 0
    assert san_122["aexp_path"] is None
    assert san_122["atlas_cuda_graph"] is False
    assert san_122["atlas_coexec_overlap"] is False


def test_resolve_default_engine_path_prefers_version_txt_and_v19(tmp_path, monkeypatch):
    import os
    from pathlib import Path
    import src.atlas.server as srv

    monkeypatch.delenv("TENDOU_ENGINE_PATH", raising=False)

    # 1. Real repo resolution must pick the VERSION.txt release (tendou-v0.19.0-stable), never v0.18.0-stable
    expected_ver = (Path(__file__).resolve().parents[2] / "VERSION.txt").read_text(encoding="utf-8").strip()
    expected_ver_tag = expected_ver[1:] if expected_ver.startswith("v") else expected_ver
    resolved_real = srv._resolve_default_engine_path().replace("\\", "/")
    assert f"releases/tendou-v{expected_ver_tag}/bin/tendou-engine" in resolved_real
    assert "tendou-v0.18.0-stable" not in resolved_real

    # 2. Synthetic repo: dynamic VERSION.txt takes precedence over hardcoded v0.19.0 / v0.18.0
    fake_repo = tmp_path / "repo"
    fake_srv_file = fake_repo / "src" / "atlas" / "server.py"
    fake_srv_file.parent.mkdir(parents=True)
    fake_srv_file.write_text("", encoding="utf-8")

    bin_name = "tendou-engine.exe" if os.name == "nt" else "tendou-engine"
    for rel in ("tendou-v0.18.0-stable", "tendou-v0.19.0-stable", "tendou-v0.20.0-stable"):
        p = fake_repo / "releases" / rel / "bin" / bin_name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("#!/bin/sh\n", encoding="utf-8")

    monkeypatch.setattr(srv, "__file__", str(fake_srv_file))
    (fake_repo / "VERSION.txt").write_text("0.19.0-stable\n", encoding="utf-8")
    res_v19 = srv._resolve_default_engine_path().replace("\\", "/")
    assert res_v19.endswith(f"releases/tendou-v0.19.0-stable/bin/{bin_name}")

    (fake_repo / "VERSION.txt").write_text("0.20.0-stable\n", encoding="utf-8")
    res_v20 = srv._resolve_default_engine_path().replace("\\", "/")
    assert res_v20.endswith(f"releases/tendou-v0.20.0-stable/bin/{bin_name}")


def test_qwen4_and_nemotron_model_family_adapters():
    from src.atlas import ui_config

    assert ui_config.detect_model_family("models/qwen4-35b-a3b/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf") == "qwen4-35b"
    assert ui_config.detect_model_family(None, "qwen4") == "qwen4-35b"
    assert ui_config.detect_model_family("models/nemotron-3.5-super-vl-120b-gguf/NVFP4/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4-00001-of-00003.gguf") == "nemotron-120b"
    assert ui_config.detect_model_family(None, "nemotron") == "nemotron-120b"

    q4_assets = ui_config.resolve_v17_assets_for_model(
        "models/qwen4-35b-a3b/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        "overdrive_max",
    )
    assert q4_assets["family"] == "qwen4-35b"
    assert q4_assets["mtp"] in ("vram", "hybrid")

    nem_assets = ui_config.resolve_v17_assets_for_model(
        "models/nemotron-3.5-super-vl-120b-gguf/NVFP4/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4-00001-of-00003.gguf",
        "overdrive_max",
    )
    assert nem_assets["family"] == "nemotron-120b"
    # EngineSettingsModel gpu_layers allows 89-layer Nemotron models
    s = ui_config.EngineSettingsModel(gpu_layers=89)
    assert s.gpu_layers == 89











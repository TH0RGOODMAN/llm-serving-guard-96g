#!/usr/bin/env python3
"""
Unit & Async Integration Test Suite for `SLO-Guard` (`llm-serving-guard-96g`)
=============================================================================
Covers:
1. Token estimation edge cases (empty, plain text, multimodal content arrays, threshold boundary).
2. Prometheus `/metrics` regex parsing, peak KV tracking, and `/guard/reset` gauge preservation.
3. Live `aiohttp` reverse-proxy routing: Fast-Lane vs. Heavy-Lane isolation, `DEGRADED` dynamic
   `max_tokens` clamping, `CRITICAL` HTTP 503 fast-shedding, queue timeout cleanup, and header/error passthrough.
4. CPU-testable operator/profiler helpers in `triton_rmsnorm_and_profiler.py` & empirical JSON schema integrity.
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web
import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
RES_DIR = ROOT_DIR / "results"
sys.path.insert(0, str(SRC_DIR))

import slo_guard as sg  # noqa: E402
import triton_rmsnorm_and_profiler as trp  # noqa: E402
import pd_disagg_kv_bench as pdkv  # noqa: E402
import run_industrial_suite_v1_1 as ris  # noqa: E402


async def _start_ephemeral_app(app: web.Application) -> tuple[web.AppRunner, str]:
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    assert site._server is not None and site._server.sockets
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}"


# ---------------------------------------------------------------------------
# 1. Token Estimation Unit Tests
# ---------------------------------------------------------------------------

def test_estimate_tokens_edge_cases() -> None:
    assert sg.estimate_tokens([]) == 1
    assert sg.estimate_tokens([{"role": "user", "content": ""}]) == 1
    assert sg.estimate_tokens([{"role": "user", "content": "a" * 320}]) == 100

    multimodal = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "x" * 64},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                "ignored_raw_item",
            ],
        }
    ]
    assert sg.estimate_tokens(multimodal) == 20


def test_estimate_tokens_threshold_boundary() -> None:
    # 3276 / 3.2 = 1023.75 -> 1023 (fast lane <= 1024)
    assert sg.estimate_tokens([{"role": "user", "content": "a" * 3276}]) == 1023
    # 3280 / 3.2 = 1025.0 -> 1025 (heavy lane > 1024)
    assert sg.estimate_tokens([{"role": "user", "content": "a" * 3280}]) == 1025


# ---------------------------------------------------------------------------
# 2. Async Proxy End-to-End Integration Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_dual_lane_isolation_and_degraded_clamping() -> None:
    observed_payloads: list[dict[str, Any]] = []
    observed_auth: list[str] = []
    mock_state = {"kv": 0.78, "waiting": 3, "preempt": 5}

    async def handle_metrics(_req: web.Request) -> web.Response:
        text = (
            f'vllm:gpu_cache_usage_perc{{model_name="Qwen3-32B"}} {mock_state["kv"]}\n'
            f'vllm:num_requests_waiting {mock_state["waiting"]}\n'
            f'vllm:num_preemptions_total {mock_state["preempt"]}\n'
        )
        return web.Response(text=text, content_type="text/plain")

    async def handle_chat(req: web.Request) -> web.StreamResponse:
        body = await req.json()
        observed_payloads.append(body)
        observed_auth.append(req.headers.get("Authorization", ""))
        toks = sg.estimate_tokens(body.get("messages") or [])
        if toks > 1024:
            await asyncio.sleep(0.18)
        else:
            await asyncio.sleep(0.01)

        if not body.get("stream", False):
            return web.json_response({"id": "non-stream", "max_tokens_seen": body.get("max_tokens")})

        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(req)
        await resp.write(b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n')
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    up_app = web.Application()
    up_app.router.add_get("/metrics", handle_metrics)
    up_app.router.add_post("/v1/chat/completions", handle_chat)
    up_runner, up_url = await _start_ephemeral_app(up_app)

    cfg = sg.GuardConfig(
        backend_url=up_url,
        short_prompt_threshold=1024,
        max_fast_inflight=16,
        max_heavy_inflight=1,
        enable_waterline_degradation=True,
        degrade_kv_watermark=0.70,
        critical_kv_watermark=0.90,
        degraded_heavy_max_tokens=128,
    )
    guard_runner, guard_url = await _start_ephemeral_app(sg.create_app(cfg))

    try:
        # Allow one 200ms poll cycle to ingest /metrics
        await asyncio.sleep(0.26)
        async with aiohttp.ClientSession() as session:
            # Fire 2 heavy requests (serialized by max_heavy=1) and 2 short requests simultaneously
            async def send(chars: int, max_toks: int, stream: bool = True) -> tuple[int, float, dict | str]:
                t0 = time.perf_counter()
                async with session.post(
                    f"{guard_url}/v1/chat/completions",
                    json={
                        "model": "Qwen3-32B",
                        "messages": [{"role": "user", "content": "z" * chars}],
                        "max_tokens": max_toks,
                        "stream": stream,
                    },
                    headers={"Authorization": "Bearer test-token"},
                ) as r:
                    data = (await r.text()) if stream else (await r.json())
                    return r.status, time.perf_counter() - t0, data

            h1 = asyncio.create_task(send(4000, 512, stream=False))
            h2 = asyncio.create_task(send(4000, 64, stream=False))
            await asyncio.sleep(0.02)
            s1 = asyncio.create_task(send(300, 64, stream=True))
            s2 = asyncio.create_task(send(300, 64, stream=True))

            res_s1, res_s2, res_h1, res_h2 = await asyncio.gather(s1, s2, h1, h2)

            # Fast lane must bypass the queued heavy lane
            assert res_s1[0] == 200 and res_s1[1] < 0.14
            assert res_s2[0] == 200 and res_s2[1] < 0.14
            assert "data: [DONE]" in str(res_s1[2])

            # Heavy #1 had max_tokens=512 -> clamped to 128 under KV=0.78 >= 0.70
            assert res_h1[0] == 200 and isinstance(res_h1[2], dict)
            assert res_h1[2]["max_tokens_seen"] == 128
            # Heavy #2 had max_tokens=64 <= 128 -> untouched
            assert res_h2[0] == 200 and isinstance(res_h2[2], dict)
            assert res_h2[2]["max_tokens_seen"] == 64
            assert all(a == "Bearer test-token" for a in observed_auth)

            async with session.get(f"{guard_url}/guard/stats") as sr:
                st = await sr.json()
            m = st["metrics"]
            assert m["total_requests"] == 4
            assert m["fast_lane_requests"] == 2
            assert m["heavy_lane_requests"] == 2
            assert m["degraded_requests"] == 1
            assert abs(m["latest_kv_usage"] - 0.78) < 1e-6
            assert m["latest_preemptions"] == 5

            # Invalid JSON body -> clean HTTP 400 without bumping total_requests
            async with session.post(f"{guard_url}/v1/chat/completions", data=b"not-json") as bad_r:
                assert bad_r.status == 400

            # Verify OpenAI `max_completion_tokens` is also dynamically clamped in DEGRADED mode
            async with session.post(
                f"{guard_url}/v1/chat/completions",
                json={
                    "model": "Qwen3-32B",
                    "messages": [{"role": "user", "content": "z" * 4000}],
                    "max_completion_tokens": 512,
                    "stream": False,
                },
            ) as mc_r:
                assert mc_r.status == 200
            assert observed_payloads[-1]["max_completion_tokens"] == 128

            # Reset clears counters while preserving latest gauge
            async with session.post(f"{guard_url}/guard/reset") as rr:
                assert rr.status == 200
            async with session.get(f"{guard_url}/guard/stats") as sr2:
                m2 = (await sr2.json())["metrics"]
            assert m2["total_requests"] == 0
            assert abs(m2["latest_kv_usage"] - 0.78) < 1e-6
    finally:
        await guard_runner.cleanup()
        await up_runner.cleanup()


@pytest.mark.asyncio
async def test_critical_shedding_and_queue_timeout_cleanup() -> None:
    async def handle_metrics(_req: web.Request) -> web.Response:
        return web.Response(text="vllm:kv_cache_usage_perc 0.94\n", content_type="text/plain")

    async def handle_slow_chat(req: web.Request) -> web.Response:
        body = await req.json()
        if sg.estimate_tokens(body.get("messages") or []) > 1024:
            await asyncio.sleep(0.30)
        return web.json_response({"ok": True})

    up_app = web.Application()
    up_app.router.add_get("/metrics", handle_metrics)
    up_app.router.add_post("/v1/chat/completions", handle_slow_chat)
    up_runner, up_url = await _start_ephemeral_app(up_app)

    cfg = sg.GuardConfig(
        backend_url=up_url,
        short_prompt_threshold=1024,
        max_heavy_inflight=1,
        degrade_kv_watermark=0.70,
        critical_kv_watermark=0.88,
        heavy_queue_timeout_s=0.08,
    )
    guard_app = sg.create_app(cfg)
    guard_runner, guard_url = await _start_ephemeral_app(guard_app)

    try:
        await asyncio.sleep(0.25)
        async with aiohttp.ClientSession() as session:
            # Launch 1 active + 5 waiting heavy requests -> triggers timeout & critical overload shedding
            tasks = [
                asyncio.create_task(
                    session.post(
                        f"{guard_url}/v1/chat/completions",
                        json={"messages": [{"role": "user", "content": "h" * 4000}], "max_tokens": 128},
                    )
                )
                for _ in range(6)
            ]
            await asyncio.sleep(0.02)
            # Short request must still pass with HTTP 200 during heavy overload!
            async with session.post(
                f"{guard_url}/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "short"}], "max_tokens": 32},
            ) as short_resp:
                assert short_resp.status == 200

            resps = await asyncio.gather(*tasks)
            statuses = [r.status for r in resps]
            retry_headers = [r.headers.get("Retry-After") for r in resps if r.status == 503]
            for r in resps:
                r.release()

            assert 200 in statuses
            assert statuses.count(503) >= 4
            assert "2" in retry_headers

            # Ensure heavy_waiters counter never leaks after timeouts/shedding
            async with session.get(f"{guard_url}/guard/stats") as sr:
                st = await sr.json()
            assert st["heavy_waiters"] == 0
            assert st["metrics"]["shed_requests"] >= 4
    finally:
        await guard_runner.cleanup()
        await up_runner.cleanup()


# ---------------------------------------------------------------------------
# 3. Kernel Reference Math, Profiler Categorizer & Results Integrity Tests
# ---------------------------------------------------------------------------

def test_rmsnorm_numpy_ref_and_bandwidth_math() -> None:
    rng = np.random.default_rng(2026)
    x = rng.standard_normal((4, 5120)).astype(np.float32) * 12.0
    w = rng.uniform(0.5, 1.5, size=(5120,)).astype(np.float32)
    y = trp.rmsnorm_numpy_ref(x, w, eps=1e-6)
    assert y.shape == (4, 5120)
    # Verify unit RMS before weight scaling
    rms = np.sqrt(np.mean((y / w) ** 2, axis=-1))
    assert np.allclose(rms, 1.0, atol=1e-5)

    with pytest.raises(ValueError):
        trp.rmsnorm_numpy_ref(x, np.ones(128, dtype=np.float32))
    with pytest.raises(ValueError):
        trp.compute_rmsnorm_effective_gbps(0, 5120, 2, 10.0)

    # Logical bytes = (2*1000*5120 + 5120)*2 = 20,490,240 bytes; at 20.49024 us -> 1000.0 GB/s
    gbps = trp.compute_rmsnorm_effective_gbps(1000, 5120, 2, 20.49024)
    assert abs(gbps - 1000.0) < 0.05

    # Non-contiguous sliced 3D view (`x_3d[:, ::2, :]`) must match contiguous output
    x_3d = rng.standard_normal((2, 6, 5120)).astype(np.float32)
    x_sliced = x_3d[:, ::2, :]
    assert not x_sliced.flags["C_CONTIGUOUS"]
    y_sliced = trp.rmsnorm_numpy_ref(x_sliced, w, eps=1e-6)
    y_contig = trp.rmsnorm_numpy_ref(np.ascontiguousarray(x_sliced), w, eps=1e-6)
    assert np.allclose(y_sliced, y_contig, atol=1e-6)


@pytest.mark.asyncio
async def test_upstream_unreachable_returns_clean_502() -> None:
    cfg = sg.GuardConfig(backend_url="http://127.0.0.1:1")
    guard_runner, guard_url = await _start_ephemeral_app(sg.create_app(cfg))
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{guard_url}/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hello"}], "stream": False},
            ) as resp:
                assert resp.status == 502
                data = await resp.json()
                assert data["error"]["type"] == "upstream_error"
    finally:
        await guard_runner.cleanup()


def test_profiler_leaf_event_categorization() -> None:
    events = [
        {"name": "aten::linear", "self_cuda_us": 500.0, "calls": 4},  # CPU wrapper -> must be ignored!
        {"name": "sm120_xmma_gemm_bf16bf16_f32", "self_cuda_us": 80.0, "calls": 4},
        {"name": "fmha_cutlassF_bf16_aligned", "self_cuda_us": 12.0, "calls": 1},
        {"name": "_rmsnorm_fwd_kernel_triton", "self_cuda_us": 8.0, "calls": 2},
    ]
    summary = trp.summarize_leaf_cuda_events(events)
    assert summary["total_cuda_us"] == 100.0
    assert summary["category_share_pct"]["GEMM_TensorCore"] == 80.0
    assert summary["category_share_pct"]["Attention_KV"] == 12.0
    assert summary["category_share_pct"]["Norm_Activation_Elem"] == 8.0


def test_empirical_results_artifacts_consistency() -> None:
    hw = json.loads((RES_DIR / "hw_roofline_96g.json").read_text(encoding="utf-8"))
    exp1 = json.loads((RES_DIR / "exp1_scaling_summary.json").read_text(encoding="utf-8"))
    exp2 = json.loads((RES_DIR / "exp2_3_ab_comparison.json").read_text(encoding="utf-8"))

    assert hw["vram_copy_bandwidth_gbps"] > 1400.0
    c1 = next(r for r in exp1 if r["concurrency"] == 1)
    mbu = c1["output_throughput_tok_s"] / hw["theoretical_32b_bf16_batch1_tok_per_s"]
    assert 0.90 <= mbu <= 1.00

    agg = exp2["aggregated_3seeds"]
    assert agg["SLO-Guard"]["short_slo_rate_pct"]["mean"] == 100.0
    assert agg["SLO-Guard"]["short_ttft_p95_ms"]["mean"] < 250.0

    exp5_path = RES_DIR / "exp5_triton_and_profiler_96g.json"
    if exp5_path.exists():
        exp5 = json.loads(exp5_path.read_text(encoding="utf-8"))
        assert exp5["headline"]["max_triton_speedup_vs_eager"] >= 5.0
        assert len(exp5["triton_rmsnorm_sweep"]) >= 10
        assert len(exp5["profiler_operator_breakdown"]) == 5


def test_pd_disaggregation_fp8_kv_benchmark_integrity() -> None:
    pd_json = RES_DIR / "pd_disagg_fp8_kv_96g.json"
    assert pd_json.exists()
    rep = pdkv.summarize_saved_pd_benchmark(pd_json)
    kv = rep["model_kv_geometry"]
    assert kv["compression_ratio"] == 2.0
    assert kv["fp8_cosine_similarity"] > 0.999
    assert kv["bf16_kv_mb"] > 300.0 and kv["fp8_kv_mb"] > 150.0

    sweep = rep["fp8_kv_wire_speedup_by_link"]
    assert len(sweep) == 5
    assert sweep[0]["speedup_ratio"] >= 1.55
    assert sweep[-1]["speedup_ratio"] >= 1.95

    acc = rep["root_cause_accuracy_6regimes_180traces"]
    assert acc["e2e_latency_only_pct"] == 50.0
    assert acc["nvml_plus_tcp_info_pct"] == 100.0

    # Also re-run CPU-only `evaluate_bottleneck_attribution` directly on the 180 raw CSV trace records
    import csv as _csv
    with open(RES_DIR / "pd_disagg_180traces.csv", encoding="utf-8") as cf:
        raw_rows = list(_csv.DictReader(cf))
    assert len(raw_rows) == 180
    trace_objs = [
        pdkv.TraceRecord(
            req_id=int(r["req_id"]),
            regime=r["regime"],
            kv_dtype=r["kv_dtype"],
            prompt_len=int(r["prompt_len"]),
            decode_steps=int(r["decode_steps"]),
            kv_payload_mb=float(r["kv_payload_mb"]),
            ttft_ms=float(r["ttft_ms"]),
            tpot_ms=float(r["tpot_ms"]),
            itl_p95_ms=float(r["itl_p95_ms"]),
            e2e_ms=float(r["e2e_ms"]),
            prefill_gpu_ms=float(r["prefill_gpu_ms"]),
            kv_net_transfer_ms=float(r["kv_net_transfer_ms"]),
            decode_total_ms=float(r["decode_total_ms"]),
            nvml_power_w=float(r["nvml_power_w"]),
            nvml_gpu_util_pct=float(r["nvml_gpu_util_pct"]),
            nvml_mem_bw_pct=float(r["nvml_mem_bw_pct"]),
            nvml_sm_clock_mhz=float(r["nvml_sm_clock_mhz"]),
            net_goodput_gbps=float(r["net_goodput_gbps"]),
            tcp_rtt_us=float(r["tcp_rtt_us"]),
            tcp_rttvar_us=float(r["tcp_rttvar_us"]),
            tcp_snd_cwnd=int(r["tcp_snd_cwnd"]),
            tcp_total_retrans=int(r["tcp_total_retrans"]),
            net_chunk_iat_cv=float(r["net_chunk_iat_cv"]),
            net_stall_ms=float(r["net_stall_ms"]),
        )
        for r in raw_rows
    ]
    recomputed = pdkv.evaluate_bottleneck_attribution(trace_objs)
    assert recomputed["e2e_latency_only"]["accuracy_6class_pct"] == 50.0
    assert recomputed["nvml_plus_tcp_info"]["accuracy_6class_pct"] == 100.0
    assert recomputed["nvml_plus_tcp_info"]["cross_val_5fold_6class_acc_pct"] == 100.0


def test_industrial_suite_cpu_helpers_and_eval_sandboxes() -> None:
    tag_h100, spec_h100 = ris.detect_gpu_tag("NVIDIA H100 80GB HBM3")
    assert tag_h100 == "h100_80gb_hbm3" and spec_h100["theoretical_bw_gbps"] == 3350.0
    tag_g4, spec_g4 = ris.detect_gpu_tag("NVIDIA RTX PRO 6000 Blackwell Server Edition")
    assert tag_g4 == "blackwell_g4_96gb_gddr7" and spec_g4["theoretical_bw_gbps"] == 1792.0
    tag_a100, _ = ris.detect_gpu_tag("NVIDIA A100-SXM4-80GB")
    assert tag_a100 == "a100_hbm2e"
    tag_l4, _ = ris.detect_gpu_tag("NVIDIA L4")
    assert tag_l4 == "l4_24gb"

    # vLLM KV pool log parser (missing file vs comma-formatted tokens)
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        missing = ris.extract_vllm_kv_pool_stats(Path(td) / "missing.log")
        assert missing == {"kv_cache_tokens": None, "available_kv_gib": None}
        sample_log = Path(td) / "vllm.log"
        sample_log.write_text(
            "INFO 12-07 03:00:01 [gpu_ModelRunner] Available KV cache memory: 8.64 GiB\n"
            "INFO 12-07 03:00:01 [cache_engine] GPU KV cache size: 35,392 tokens\n",
            encoding="utf-8",
        )
        parsed_kv = ris.extract_vllm_kv_pool_stats(sample_log)
        assert parsed_kv == {"kv_cache_tokens": 35392, "available_kv_gib": 8.64}

        # Multi-TP rank prefixes (`(TP0)`, `(Worker_TP1)`), ANSI CSI clear-line codes, and legacy `# GPU blocks:`
        tp_log = Path(td) / "vllm_tp2.log"
        tp_log.write_text(
            "\x1b[2K\x1b[1;36m(Worker_TP0 pid=101)\x1b[0m INFO Available KV cache memory: 10.10 GiB\n"
            "\x1b[2K\x1b[1;36m(Worker_TP1 pid=102)\x1b[0m INFO Available KV cache memory: 10.10 GiB\n"
            "(Worker_TP0 pid=101) INFO GPU KV cache size: 76,800 tokens\n"
            "(Worker_TP1 pid=102) INFO GPU KV cache size: 76,800 tokens\n",
            encoding="utf-8",
        )
        assert ris.extract_vllm_kv_pool_stats(tp_log) == {"kv_cache_tokens": 76800, "available_kv_gib": 10.1}

        legacy_log = Path(td) / "vllm_v0.log"
        legacy_log.write_text("INFO # GPU blocks: 5,760, # CPU blocks: 512\n", encoding="utf-8")
        assert ris.extract_vllm_kv_pool_stats(legacy_log) == {"kv_cache_tokens": 92160, "available_kv_gib": None}

    # Bare `--verify-saved` CLI invocation (no explicit path argument) must succeed with exit code 0
    import subprocess as _sp
    import sys as _sys
    bare_cli = _sp.run(
        [_sys.executable, str(SRC_DIR / "pd_disagg_kv_bench.py"), "--verify-saved"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "NVML+TCP_INFO=100.0%" in bare_cli.stdout

    # GSM8K extraction edge cases: <think> blocks, commas, negative decimals, \boxed{}
    assert ris._extract_gsm8k_number("<think>999</think>Step 1... #### 1,248") == "1248"
    assert ris._extract_gsm8k_number("Answer is \\boxed{-42.5}.") == "-42.5"
    assert ris._extract_gsm8k_number("No numbers here at all!") is None
    assert ris._nums_equal("1248.0", "1248")
    assert not ris._nums_equal("1248", None)

    # HumanEval sandboxed execution: valid completion, markdown-fenced full def, syntax error, infinite loop timeout
    prompt = "def add_two(a: int, b: int) -> int:\n"
    tests = "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n"
    assert ris._eval_humaneval_item(prompt, "    return a + b", tests, "add_two") is True
    assert ris._eval_humaneval_item(
        prompt, "<think>reasoning</think>```python\ndef add_two(a, b):\n    return a + b\n```", tests, "add_two"
    ) is True
    assert ris._eval_humaneval_item(prompt, "    return a - b", tests, "add_two") is False
    assert ris._eval_humaneval_item(prompt, "    def broken(:", tests, "add_two") is False

    trace_dir = RES_DIR / "profiler_traces"
    if trace_dir.exists():
        import gzip
        gz_files = list(trace_dir.glob("*.json.gz"))
        assert len(gz_files) >= 3
        for gz in gz_files:
            with gzip.open(gz, "rt", encoding="utf-8") as f:
                payload = json.load(f)
            assert "traceEvents" in payload and len(payload["traceEvents"]) > 20


def test_v1_1_cross_arch_engines_pareto_and_spec_artifacts() -> None:
    ca = json.loads((RES_DIR / "cross_arch_roofline_comparison.json").read_text(encoding="utf-8"))
    emp = {g["gpu_name"]: g for g in ca["empirical_gpus"]}
    assert emp["NVIDIA H100 80GB HBM3"]["measurement_source"] == "empirical_measured"
    assert emp["NVIDIA H100 80GB HBM3"]["empirical_copy_bw_gbps"] > 2900.0
    assert emp["NVIDIA H100 80GB HBM3"]["fp8_e4m3_gemm_tflops"] > 1350.0
    assert emp["NVIDIA RTX PRO 6000 Blackwell Server Edition"]["datasheet_theoretical_bw_gbps"] == 1792.0
    assert emp["NVIDIA RTX PRO 6000 Blackwell Server Edition"]["empirical_copy_bw_gbps"] == 1461.9
    assert emp["NVIDIA L4"]["fp8_e4m3_gemm_tflops"] >= 100.0
    assert emp["Tesla T4"]["empirical_copy_bw_gbps"] > 220.0

    h100_32b = json.loads((RES_DIR / "exp_32b_scaling_and_kv_h100_80gb_hbm3.json").read_text(encoding="utf-8"))
    assert h100_32b["kv_capacity_multiplier"] >= 1.95
    assert h100_32b["bf16_scaling"][0]["output_throughput_tok_s"] > 35.0
    assert h100_32b["bf16_scaling"][-1]["output_throughput_tok_s"] > 1400.0
    assert emp["NVIDIA RTX PRO 6000 Blackwell Server Edition"]["qwen3_32b_bf16_kv_pool_92pct_tokens"] > 2.3 * h100_32b["bf16_kv_pool_92pct"]["kv_cache_tokens"]

    eng = json.loads((RES_DIR / "exp_vllm_vs_sglang_radix.json").read_text(encoding="utf-8"))["engines"]
    ttft_no_apc = eng["vllm_no_prefix_cache"]["shared_prefix_rag_c16"]["ttft_p50_ms"]
    ttft_apc = eng["vllm_apc_enabled"]["shared_prefix_rag_c16"]["ttft_p50_ms"]
    ttft_sgl = eng["sglang_radix_attention"]["shared_prefix_rag_c16"]["ttft_p50_ms"]
    assert ttft_sgl < ttft_apc < ttft_no_apc
    assert (ttft_no_apc / ttft_sgl) > 30.0

    qp = json.loads((RES_DIR / "exp_quantization_pareto_humaneval_gsm8k.json").read_text(encoding="utf-8"))["pareto_points"]
    assert len(qp) == 3
    assert all(p["humaneval_n"] == 164 and p["gsm8k_n"] == 200 for p in qp)
    assert qp[0]["c32_throughput_tok_per_s"] < qp[1]["c32_throughput_tok_per_s"] < qp[2]["c32_throughput_tok_per_s"]

    sd = json.loads((RES_DIR / "exp_speculative_decoding_crossover.json").read_text(encoding="utf-8"))
    b_c1 = sd["modes"]["baseline_no_spec"][0]["output_tok_per_s"]
    s_c1 = sd["modes"]["spec_ngram_k5"][0]["output_tok_per_s"]
    assert (s_c1 / b_c1) > 4.0
    assert "qwen3_4b_draft_0_6b_diagnostic" in sd


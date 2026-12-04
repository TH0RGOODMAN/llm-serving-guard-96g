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

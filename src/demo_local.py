#!/usr/bin/env python3
"""
Zero-GPU Roofline-Calibrated Live Demo (`demo_local.py`)
========================================================
Allows engineers and reviewers without a 96GB GPU to exercise the real `SLOGuardProxy`
(`src/slo_guard.py`) end-to-end on a laptop in ~6 seconds:
- Launches a lightweight OpenAI-compatible SSE server calibrated to the empirical
  96GB Blackwell Roofline profile (prefill batch contention + KV cache block occupancy +
  Prometheus `/metrics` endpoint).
- Replays a mixed arrival burst (6 heavy ~3,800-token RAG jobs + 16 interactive ~160-token
  short queries) against Direct Backend vs `SLO-Guard`, reporting live P95 TTFT, SLO
  attainment, and heavy-queue drain time.
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import aiohttp
from aiohttp import web
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slo_guard  # noqa: E402


class RooflineMockBackend:
    """Simulates prefill serialization and KV pool occupancy calibrated to scaled time (10x speedup)."""

    def __init__(self, kv_capacity_tokens: int = 12000) -> None:
        self.kv_capacity = kv_capacity_tokens
        self.active_kv_tokens = 0
        self.waiting = 0
        self.preemptions = 0
        # Scaled prefill compute gate (max 2 heavy prefills saturate SM tensor cores simultaneously)
        self.prefill_sem = asyncio.Semaphore(2)

    async def handle_metrics(self, request: web.Request) -> web.Response:
        usage = min(1.0, self.active_kv_tokens / max(1, self.kv_capacity))
        body = (
            f"vllm:gpu_cache_usage_perc {usage:.4f}\n"
            f"vllm:num_requests_waiting {self.waiting}\n"
            f"vllm:num_preemptions_total {self.preemptions}\n"
        )
        return web.Response(text=body, content_type="text/plain")

    async def handle_chat(self, request: web.Request) -> web.StreamResponse:
        payload = await request.json()
        prompt_toks = slo_guard.estimate_tokens(payload.get("messages") or [])
        max_toks = int(payload.get("max_tokens") or 128)

        self.waiting += 1
        await self.prefill_sem.acquire()
        self.waiting -= 1

        # Scaled prefill time: ~85 ms per 1,000 prompt tokens in 10x accelerated demo time
        prefill_s = max(0.012, (prompt_toks / 1000.0) * 0.085)
        self.active_kv_tokens += prompt_toks
        try:
            await asyncio.sleep(prefill_s)
        finally:
            self.prefill_sem.release()

        resp = web.StreamResponse(
            status=200,
            headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
        )
        await resp.prepare(request)
        try:
            steps = max(2, max_toks // 16)
            for i in range(steps):
                self.active_kv_tokens += 16
                if self.active_kv_tokens > self.kv_capacity:
                    self.preemptions += 1
                    await asyncio.sleep(0.04)
                await asyncio.sleep(0.008)
                chunk = {
                    "id": f"demo-{i}",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": "tok "}, "finish_reason": None}],
                }
                await resp.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
        finally:
            self.active_kv_tokens = max(0, self.active_kv_tokens - (prompt_toks + steps * 16))
        return resp


async def fire_request(session: aiohttp.ClientSession, base_url: str, prompt_chars: int, max_tokens: int, delay_s: float) -> dict:
    await asyncio.sleep(delay_s)
    payload = {
        "model": "Qwen3-32B",
        "messages": [{"role": "user", "content": "x" * prompt_chars}],
        "max_tokens": max_tokens,
        "stream": True,
    }
    t0 = time.perf_counter()
    first_t = None
    chunks = 0
    async with session.post(f"{base_url}/v1/chat/completions", json=payload) as resp:
        ok = resp.status == 200
        async for raw in resp.content:
            line = raw.decode("utf-8", errors="ignore").strip()
            if line.startswith("data:") and line != "data: [DONE]":
                if first_t is None:
                    first_t = time.perf_counter()
                chunks += 1
    t_end = time.perf_counter()
    ttft_ms = ((first_t or t_end) - t0) * 1000.0
    return {"ok": ok, "ttft_ms": ttft_ms, "e2e_ms": (t_end - t0) * 1000.0, "chunks": chunks}


async def run_scenario(target_url: str, label: str) -> dict:
    async with aiohttp.ClientSession() as session:
        heavy_tasks = [
            fire_request(session, target_url, prompt_chars=3800 * 3 + 200, max_tokens=320, delay_s=i * 0.04)
            for i in range(6)
        ]
        short_tasks = [
            fire_request(session, target_url, prompt_chars=160 * 3, max_tokens=64, delay_s=0.08 + j * 0.05)
            for j in range(16)
        ]
        t0 = time.perf_counter()
        results = await asyncio.gather(*(heavy_tasks + short_tasks))
        wall_s = time.perf_counter() - t0

    heavy_res = results[:6]
    short_res = results[6:]
    s_ttfts = [r["ttft_ms"] for r in short_res if r["ok"]]
    # Demo SLO threshold scaled 10x to match accelerated simulation (150 ms == 1.5s real-time)
    slo_ok = sum(1 for v in s_ttfts if v <= 150.0)
    return {
        "label": label,
        "short_slo_pct": round(100.0 * slo_ok / len(short_res), 1),
        "short_ttft_p50_ms": round(float(np.percentile(s_ttfts, 50)), 1),
        "short_ttft_p95_ms": round(float(np.percentile(s_ttfts, 95)), 1),
        "heavy_ok_pct": round(100.0 * sum(1 for r in heavy_res if r["ok"]) / len(heavy_res), 1),
        "drain_s": round(wall_s, 2),
    }


async def async_main() -> None:
    mock = RooflineMockBackend()
    back_app = web.Application()
    back_app.router.add_get("/metrics", mock.handle_metrics)
    back_app.router.add_post("/v1/chat/completions", mock.handle_chat)
    back_runner = web.AppRunner(back_app)
    await back_runner.setup()
    await web.TCPSite(back_runner, "127.0.0.1", 18000).start()

    guard_cfg = slo_guard.GuardConfig(
        backend_url="http://127.0.0.1:18000",
        listen_host="127.0.0.1",
        listen_port=18080,
        short_prompt_threshold=1024,
        max_fast_inflight=24,
        max_heavy_inflight=1,
        enable_waterline_degradation=True,
        degrade_kv_watermark=0.35,
        degraded_heavy_max_tokens=112,
    )
    guard_runner = web.AppRunner(slo_guard.create_app(guard_cfg))
    await guard_runner.setup()
    await web.TCPSite(guard_runner, "127.0.0.1", 18080).start()

    try:
        print("Running 10x-accelerated mixed-burst replay (6 Heavy RAG + 16 Interactive Short SSE streams)...")
        r_direct = await run_scenario("http://127.0.0.1:18000", "Direct Backend (No Guard)")
        await asyncio.sleep(0.3)
        r_guarded = await run_scenario("http://127.0.0.1:18080", "SLO-Guard Proxy (Dual-Lane + Cap)")

        async with aiohttp.ClientSession() as s:
            async with s.get("http://127.0.0.1:18080/guard/stats") as gr:
                gstats = await gr.json()

        print("\n" + "=" * 78)
        print(f"{'Mode':<34} | {'Short SLO%':>10} | {'TTFT P95':>10} | {'Heavy OK':>8} | {'Drain':>6}")
        print("-" * 78)
        for r in (r_direct, r_guarded):
            print(
                f"{r['label']:<34} | {r['short_slo_pct']:>9.1f}% | "
                f"{r['short_ttft_p95_ms']:>8.1f}ms | {r['heavy_ok_pct']:>7.1f}% | {r['drain_s']:>5.2f}s"
            )
        print("=" * 78)
        m = gstats["metrics"]
        print(
            f"[SLO-Guard Telemetry] total={m['total_requests']} | fast_lane={m['fast_lane_requests']} | "
            f"heavy_lane={m['heavy_lane_requests']} | degraded_capped={m['degraded_requests']} | "
            f"peak_kv={m['peak_kv_usage']*100:.1f}%"
        )
    finally:
        await guard_runner.cleanup()
        await back_runner.cleanup()


if __name__ == "__main__":
    asyncio.run(async_main())

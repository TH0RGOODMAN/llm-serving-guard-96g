#!/usr/bin/env python3
"""
Blackwell SM120 FP8 KV Cache Scaling & Two-Layer Memory Footprint Study (`run_fp8_kv_study.py`)
===============================================================================================
Evaluates hardware-layer KV quantization (`--kv-cache-dtype fp8`) alongside gateway-layer
dynamic output budgeting (`SLO-Guard`) on 96GB Blackwell GPUs running `Qwen3-32B`:
1. Extracts total allocatable KV cache token capacity under identical VRAM utilization (`92%`)
   for `BF16` vs `FP8` KV representations.
2. Sweeps concurrent decode throughput (`C = 1 .. 48`) with `FP8` KV enabled.
3. Compares peak KV pool footprint and P95 turnaround latency across three configurations
   under 12-way concurrent long-sequence generation (`BF16-NoGuard`, `BF16+SLO-Guard`, `FP8-KV`).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import aiohttp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_experiments as rexp  # noqa: E402


def extract_kv_tokens_from_vllm_log(log_path: Path) -> dict[str, float | int | None]:
    if not log_path.exists():
        return {"kv_cache_tokens": None, "kv_memory_gib": None}
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    m_tok = re.search(r"GPU KV cache size:\s*([0-9,]+)\s*tokens", txt)
    m_mem = re.search(r"Available KV cache memory:\s*([0-9.]+)\s*GiB", txt)
    return {
        "kv_cache_tokens": int(m_tok.group(1).replace(",", "")) if m_tok else None,
        "kv_memory_gib": float(m_mem.group(1)) if m_mem else None,
    }


async def run_scaling_sweep(endpoint_url: str, model_name: str, concurrencies: list[int]) -> list[dict]:
    rows: list[dict] = []
    timeout = aiohttp.ClientTimeout(total=300)
    connector = aiohttp.TCPConnector(limit=128)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        rng_w = rexp.random.Random(77)
        await asyncio.gather(*[
            rexp.send_streaming_request(
                session, endpoint_url, model_name,
                rexp.build_unique_prompt(rng_w, 160, f"warmup-fp8-{i}"), 32, {"id": i}
            )
            for i in range(2)
        ])
        for c in concurrencies:
            n_reqs = max(8, c * 2) if c <= 8 else c
            rng = rexp.random.Random(2000 + c)
            prompts = [rexp.build_unique_prompt(rng, 256, f"fp8-c{c}-r{i}") for i in range(n_reqs)]
            sem = asyncio.Semaphore(c)

            async def one_call(idx: int) -> dict:
                async with sem:
                    return await rexp.send_streaming_request(
                        session, endpoint_url, model_name, prompts[idx], 96, {"c": c, "idx": idx}
                    )

            t0 = time.perf_counter()
            res = await asyncio.gather(*[one_call(i) for i in range(n_reqs)])
            wall_s = time.perf_counter() - t0
            ok_r = [r for r in res if r["ok"]]
            ttfts = [r["ttft_ms"] for r in ok_r] or [9999.0]
            tpots = [r["tpot_ms"] for r in ok_r if r["tpot_ms"] is not None] or [999.0]
            toks = sum(r["output_chunks"] for r in ok_r)
            rows.append({
                "engine": "vLLM-FP8KV",
                "concurrency": c,
                "output_throughput_tok_s": round(toks / max(0.01, wall_s), 2),
                "ttft_p50_ms": round(float(np.percentile(ttfts, 50)), 2),
                "ttft_p95_ms": round(float(np.percentile(ttfts, 95)), 2),
                "tpot_p50_ms": round(float(np.percentile(tpots, 50)), 2),
            })
    return rows


async def run_footprint_case(target_url: str, vllm_url: str, model_name: str, label: str) -> dict:
    rng = rexp.random.Random(2026)
    prompts = [rexp.build_unique_prompt(rng, 420, f"cliff-{label}-{i}") for i in range(12)]
    timeout = aiohttp.ClientTimeout(total=300)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        m0 = await rexp.fetch_vllm_metrics(session, vllm_url)
        peak_kv = 0.0
        stop_ev = asyncio.Event()

        async def mon() -> None:
            nonlocal peak_kv
            while not stop_ev.is_set():
                m = await rexp.fetch_vllm_metrics(session, vllm_url)
                peak_kv = max(peak_kv, m["kv_usage"])
                await asyncio.sleep(0.15)

        mt = asyncio.create_task(mon())
        t0 = time.perf_counter()
        res = await asyncio.gather(*[
            rexp.send_streaming_request(session, target_url, model_name, prompts[i], 420, {"idx": i})
            for i in range(12)
        ])
        wall_s = time.perf_counter() - t0
        stop_ev.set()
        await mt
        m1 = await rexp.fetch_vllm_metrics(session, vllm_url)

    tpots = [r["tpot_ms"] for r in res if r["ok"] and r["tpot_ms"] is not None]
    e2es = [r["e2e_ms"] for r in res if r["ok"]]
    return {
        "method": label,
        "concurrent_requests": 12,
        "ok_requests": sum(1 for r in res if r["ok"]),
        "peak_kv_usage_pct": round(peak_kv * 100.0, 2),
        "kv_preemptions": int(m1["preemptions"] - m0["preemptions"]),
        "tpot_p50_ms": round(float(np.percentile(tpots, 50)), 2),
        "tpot_p95_ms": round(float(np.percentile(tpots, 95)), 2),
        "e2e_p95_ms": round(float(np.percentile(e2es, 95)), 2),
        "wall_time_s": round(wall_s, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-json", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads(Path(args.meta_json).read_text(encoding="utf-8"))
    model_dir = meta["local_dir"]
    served = meta["repo_id"].split("/")[-1]

    fp8_log = out_dir / "vllm_fp8_kv.log"
    with open(fp8_log, "w", encoding="utf-8") as lf:
        vllm_fp8_full = subprocess.Popen([
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", model_dir, "--served-model-name", served,
            "--dtype", "bfloat16", "--kv-cache-dtype", "fp8",
            "--host", "127.0.0.1", "--port", "8000",
            "--gpu-memory-utilization", "0.92", "--max-model-len", "8192",
            "--disable-log-requests",
        ], stdout=lf, stderr=subprocess.STDOUT)
    try:
        rexp.wait_http_ready("http://127.0.0.1:8000/health", timeout_s=360, proc=vllm_fp8_full)
        fp8_scaling = asyncio.run(run_scaling_sweep("http://127.0.0.1:8000", served, [1, 8, 16, 32, 48]))
    finally:
        vllm_fp8_full.terminate()
        vllm_fp8_full.wait(timeout=20)

    bf16_kv = extract_kv_tokens_from_vllm_log(out_dir / "vllm_exp1.log")
    fp8_kv = extract_kv_tokens_from_vllm_log(fp8_log)

    vllm_bf16 = rexp.start_vllm_server(
        model_dir=model_dir, served_name=served, port=8000,
        gpu_mem_util=0.90, max_model_len=4096, num_gpu_blocks_override=520,
        log_file=str(out_dir / "vllm_cliff_bf16.log"),
    )
    guard_py = str(Path(__file__).resolve().parent / "slo_guard.py")
    guard_proc = subprocess.Popen([
        sys.executable, guard_py, "--backend", "http://127.0.0.1:8000", "--port", "8085",
        "--short-threshold", "100", "--max-heavy", "12",
        "--degrade-kv", "0.0", "--degraded-max-tokens", "180",
    ])
    rexp.wait_http_ready("http://127.0.0.1:8085/guard/stats", timeout_s=30, proc=guard_proc)
    try:
        r_base = asyncio.run(run_footprint_case("http://127.0.0.1:8000", "http://127.0.0.1:8000", served, "BF16-NoGuard"))
        time.sleep(2.0)
        r_guard = asyncio.run(run_footprint_case("http://127.0.0.1:8085", "http://127.0.0.1:8000", served, "BF16+SLO-Guard"))
    finally:
        guard_proc.terminate()
        vllm_bf16.terminate()
        vllm_bf16.wait(timeout=20)

    with open(out_dir / "vllm_cliff_fp8.log", "w", encoding="utf-8") as lf2:
        vllm_fp8_cap = subprocess.Popen([
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", model_dir, "--served-model-name", served,
            "--dtype", "bfloat16", "--kv-cache-dtype", "fp8",
            "--host", "127.0.0.1", "--port", "8000",
            "--gpu-memory-utilization", "0.90", "--max-model-len", "4096",
            "--num-gpu-blocks-override", "1040", "--disable-log-requests",
        ], stdout=lf2, stderr=subprocess.STDOUT)
    try:
        rexp.wait_http_ready("http://127.0.0.1:8000/health", timeout_s=360, proc=vllm_fp8_cap)
        r_fp8 = asyncio.run(run_footprint_case("http://127.0.0.1:8000", "http://127.0.0.1:8000", served, "Blackwell-FP8-KV"))
    finally:
        vllm_fp8_cap.terminate()
        vllm_fp8_cap.wait(timeout=20)

    summary = {
        "bf16_kv_pool_92pct": bf16_kv,
        "fp8_kv_pool_92pct": fp8_kv,
        "kv_capacity_multiplier": round((fp8_kv.get("kv_cache_tokens") or 0) / max(1, bf16_kv.get("kv_cache_tokens") or 1), 2),
        "vllm_fp8_scaling": fp8_scaling,
        "preemption_cliff_study": [r_base, r_guard, r_fp8],
    }
    (out_dir / "exp4_fp8_and_preemption.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

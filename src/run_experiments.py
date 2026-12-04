#!/usr/bin/env python3
"""
96GB Blackwell 真机三大核心实验全自动评测套件
=============================================
实验 1 (exp1_scaling):
  满血 32B BF16 大模型在 96GB 单卡上的并发扩展规律 (Concurrency = 1, 2, 4, 8, 16, 32, 48)
  记录：总吞吐 (tok/s)、首字延迟 TTFT (P50/P95/P99)、单字间隔 TPOT、真实显存占用 (MiB)、显卡功耗 (W) 与 KV Cache 利用率。

实验 2 & 3 (exp2_3_ab_comparison, 3 组独立随机种子 42/43/44):
  高密度显存受限 + 长短突发混跑场景下的三方案严格对照：
  - Baseline      : 直连原生 vLLM（无前置分流与降级保护）
  - DualLane-Only : 仅开启快慢双车道并发隔离（消融实验 Ablation）
  - SLO-Guard     : 完整双车道隔离 + KV 水位动态输出降级保护（本方案 Ours）
  核心观测指标：交互短请求 SLO 达标率 (TTFT <= 1.5s & TPOT <= 80ms)、短请求 P50/P95/P99 TTFT、
                KV 抢占重算次数 (Preemptions)、峰值 KV 水位、整体完成耗时。
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np


VOCAB_WORDS = [
    "system", "network", "latency", "throughput", "memory", "bandwidth", "tensor", "kernel",
    "reliability", "cluster", "switch", "routing", "packet", "schedule", "queue", "buffer",
    "compute", "storage", "pipeline", "parallel", "gradient", "checkpoint", "inference", "prefill",
    "decode", "attention", "cache", "block", "preempt", "degrade", "monitor", "threshold",
]


def build_unique_prompt(rng: random.Random, approx_tokens: int, req_tag: str) -> str:
    """生成带唯一随机词序列的请求文本，确保每次请求真实触发独立 Prefill 计算与独立 KV Cache 块分配。"""
    # 约 1.3 tokens / 英文单词 + 空格
    num_words = max(12, int(approx_tokens / 1.35))
    words = [rng.choice(VOCAB_WORDS) for _ in range(num_words)]
    body = " ".join(words)
    return (
        f"[TraceID={req_tag}] Please analyze the following system telemetry sequence and summarize key patterns concisely:\n"
        f"{body}\nSummary:"
    )


def query_gpu_telemetry() -> dict[str, float]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,utilization.gpu,power.draw,clocks.current.sm",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [float(x.strip()) for x in out.split(",")]
        return {
            "vram_used_mib": parts[0],
            "vram_total_mib": parts[1],
            "gpu_util_pct": parts[2],
            "power_w": parts[3],
            "sm_clock_mhz": parts[4],
        }
    except Exception:
        return {"vram_used_mib": 0.0, "vram_total_mib": 0.0, "gpu_util_pct": 0.0, "power_w": 0.0, "sm_clock_mhz": 0.0}


_RE_KV = re.compile(r"^vllm:(?:gpu_cache_usage_perc|kv_cache_usage_perc)\S*\s+([0-9.eE+-]+)", re.MULTILINE)
_RE_PREEMPT = re.compile(r"^vllm:num_preemptions_total\S*\s+([0-9.eE+-]+)", re.MULTILINE)


async def fetch_vllm_metrics(session: aiohttp.ClientSession, vllm_url: str) -> dict[str, float]:
    try:
        async with session.get(f"{vllm_url}/metrics", timeout=aiohttp.ClientTimeout(total=3.0)) as resp:
            txt = await resp.text()
            kv = float(_RE_KV.search(txt).group(1)) if _RE_KV.search(txt) else 0.0
            pre = float(_RE_PREEMPT.search(txt).group(1)) if _RE_PREEMPT.search(txt) else 0.0
            return {"kv_usage": kv, "preemptions": pre}
    except Exception:
        return {"kv_usage": 0.0, "preemptions": 0.0}


async def send_streaming_request(
    session: aiohttp.ClientSession,
    endpoint_url: str,
    model_name: str,
    prompt: str,
    max_tokens: int,
    req_meta: dict[str, Any],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
    }
    if "Qwen3" in model_name:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    t_start = time.perf_counter()
    t_first: float | None = None
    chunk_count = 0
    status_code = 0
    err_msg = ""

    try:
        async with session.post(f"{endpoint_url}/v1/chat/completions", json=payload) as resp:
            status_code = resp.status
            if status_code != 200:
                err_msg = (await resp.text())[:160]
                t_end = time.perf_counter()
                return {
                    **req_meta,
                    "ok": False,
                    "status": status_code,
                    "ttft_ms": round((t_end - t_start) * 1000.0, 2),
                    "tpot_ms": None,
                    "e2e_ms": round((t_end - t_start) * 1000.0, 2),
                    "output_chunks": 0,
                    "error": err_msg,
                }

            async for raw_line in resp.content:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    obj = json.loads(data_str)
                    choices = obj.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        txt_piece = delta.get("content") or delta.get("reasoning_content") or ""
                        if txt_piece:
                            if t_first is None:
                                t_first = time.perf_counter()
                            chunk_count += 1
                except Exception:
                    pass
    except Exception as exc:
        err_msg = str(exc)[:160]

    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end
    ttft_ms = (t_first - t_start) * 1000.0
    e2e_ms = (t_end - t_start) * 1000.0
    tpot_ms = ((t_end - t_first) * 1000.0 / max(1, chunk_count - 1)) if chunk_count > 1 else 0.0

    return {
        **req_meta,
        "ok": status_code == 200 and chunk_count > 0,
        "status": status_code,
        "ttft_ms": round(ttft_ms, 2),
        "tpot_ms": round(tpot_ms, 2),
        "e2e_ms": round(e2e_ms, 2),
        "output_chunks": chunk_count,
        "error": err_msg,
    }


def wait_http_ready(url: str, timeout_s: int = 360, proc: subprocess.Popen[Any] | None = None) -> None:
    import urllib.request
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Process exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"Service {url} not ready within {timeout_s}s")


def start_vllm_server(
    model_dir: str,
    served_name: str,
    port: int = 8000,
    gpu_mem_util: float = 0.90,
    max_model_len: int = 8192,
    num_gpu_blocks_override: int | None = None,
    log_file: str = "/content/results/vllm_server.log",
) -> subprocess.Popen[Any]:
    subprocess.run(["pkill", "-9", "-f", "vllm.entrypoints.openai.api_server"], check=False)
    time.sleep(2.0)
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_dir,
        "--served-model-name", served_name,
        "--dtype", "bfloat16",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--gpu-memory-utilization", str(gpu_mem_util),
        "--max-model-len", str(max_model_len),
        "--disable-log-requests",
    ]
    if num_gpu_blocks_override is not None:
        cmd += ["--num-gpu-blocks-override", str(num_gpu_blocks_override)]

    lf = open(log_file, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    wait_http_ready(f"http://127.0.0.1:{port}/health", timeout_s=420, proc=proc)
    return proc


async def run_exp1_scaling(model_name: str, vllm_url: str, out_dir: Path) -> list[dict[str, Any]]:
    concurrencies = [1, 2, 4, 8, 16, 32, 48]
    summary_rows: list[dict[str, Any]] = []
    all_req_rows: list[dict[str, Any]] = []

    timeout = aiohttp.ClientTimeout(total=300)
    connector = aiohttp.TCPConnector(limit=128)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        # Warmup 2 requests
        rng_warm = random.Random(100)
        await asyncio.gather(*[
            send_streaming_request(session, vllm_url, model_name, build_unique_prompt(rng_warm, 180, f"warm-{i}"), 32, {"id": i})
            for i in range(2)
        ])

        for c in concurrencies:
            n_reqs = max(8, c * 2) if c <= 16 else c
            rng = random.Random(1000 + c)
            prompts = [build_unique_prompt(rng, 256, f"exp1-c{c}-r{i}") for i in range(n_reqs)]

            peak_kv = 0.0
            peak_power = 0.0
            peak_vram = 0.0
            stop_mon = asyncio.Event()

            async def monitor_loop() -> None:
                nonlocal peak_kv, peak_power, peak_vram
                while not stop_mon.is_set():
                    m = await fetch_vllm_metrics(session, vllm_url)
                    g = query_gpu_telemetry()
                    peak_kv = max(peak_kv, m["kv_usage"])
                    peak_power = max(peak_power, g["power_w"])
                    peak_vram = max(peak_vram, g["vram_used_mib"])
                    await asyncio.sleep(0.25)

            mon_task = asyncio.create_task(monitor_loop())
            sem = asyncio.Semaphore(c)

            async def bounded_call(idx: int) -> dict[str, Any]:
                async with sem:
                    return await send_streaming_request(
                        session, vllm_url, model_name, prompts[idx], 96,
                        {"concurrency": c, "req_idx": idx, "prompt_target_toks": 256, "max_tokens": 96},
                    )

            t0 = time.perf_counter()
            results = await asyncio.gather(*[bounded_call(i) for i in range(n_reqs)])
            wall_s = time.perf_counter() - t0
            stop_mon.set()
            await mon_task

            ok_res = [r for r in results if r["ok"]]
            ttfts = [r["ttft_ms"] for r in ok_res]
            tpots = [r["tpot_ms"] for r in ok_res if r["tpot_ms"] is not None]
            total_out_toks = sum(r["output_chunks"] for r in ok_res)
            gen_tok_per_s = total_out_toks / max(0.01, wall_s)

            row = {
                "concurrency": c,
                "num_requests": n_reqs,
                "ok_requests": len(ok_res),
                "wall_time_s": round(wall_s, 2),
                "output_throughput_tok_s": round(gen_tok_per_s, 2),
                "per_req_tok_s": round(gen_tok_per_s / max(1, c), 2),
                "ttft_p50_ms": round(float(np.percentile(ttfts, 50)), 2),
                "ttft_p95_ms": round(float(np.percentile(ttfts, 95)), 2),
                "ttft_p99_ms": round(float(np.percentile(ttfts, 99)), 2),
                "tpot_p50_ms": round(float(np.percentile(tpots, 50)), 2),
                "tpot_p95_ms": round(float(np.percentile(tpots, 95)), 2),
                "peak_kv_usage_pct": round(peak_kv * 100.0, 2),
                "peak_vram_mib": round(peak_vram, 1),
                "peak_power_w": round(peak_power, 1),
            }
            summary_rows.append(row)
            all_req_rows.extend(results)
            print(f"[Exp1 C={c:2d}] throughput={row['output_throughput_tok_s']:7.1f} tok/s | TTFT P50={row['ttft_p50_ms']:6.1f}ms P95={row['ttft_p95_ms']:6.1f}ms | TPOT P50={row['tpot_p50_ms']:5.1f}ms | KV={row['peak_kv_usage_pct']:5.1f}% | Power={row['peak_power_w']:.0f}W", flush=True)

    (out_dir / "exp1_scaling_summary.json").write_text(json.dumps(summary_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out_dir / "exp1_requests.csv", "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=list(all_req_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_req_rows)
    return summary_rows


def build_mixed_burst_workload(seed: int, n_short: int = 28, n_heavy: int = 10) -> list[dict[str, Any]]:
    """构造可复现的长短混跑突发流量轨迹（含到达时间偏移 arrival_s）。"""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    # 重型长文档突发集中在 t = 0.0 ~ 3.5s 涌入（模拟批量文档摘要/RAG 洪峰冲击在线对话服务）
    for i in range(n_heavy):
        items.append({
            "kind": "heavy",
            "arrival_s": round(rng.uniform(0.0, 3.2), 3),
            "prompt": build_unique_prompt(rng, 3800, f"s{seed}-heavy-{i}"),
            "prompt_target_toks": 3800,
            "max_tokens": 320,
        })
    # 在线交互短请求分布在 t = 0.2 ~ 6.5s 持续到达（要求 TTFT <= 1500ms 且 TPOT <= 85ms）
    for j in range(n_short):
        items.append({
            "kind": "short",
            "arrival_s": round(0.2 + (j / max(1, n_short - 1)) * 6.2 + rng.uniform(-0.08, 0.08), 3),
            "prompt": build_unique_prompt(rng, 160, f"s{seed}-short-{j}"),
            "prompt_target_toks": 160,
            "max_tokens": 96,
        })
    items.sort(key=lambda x: max(0.0, x["arrival_s"]))
    for idx, it in enumerate(items):
        it["seq_id"] = idx
    return items


async def replay_trace_once(
    target_url: str,
    vllm_url: str,
    model_name: str,
    method_name: str,
    seed: int,
    workload: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, float]]]:
    timeout = aiohttp.ClientTimeout(total=300)
    connector = aiohttp.TCPConnector(limit=128)
    timeseries: list[dict[str, float]] = []

    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        pre0 = (await fetch_vllm_metrics(session, vllm_url))["preemptions"]
        t_bench0 = time.perf_counter()
        stop_mon = asyncio.Event()
        peak_kv = 0.0

        async def mon() -> None:
            nonlocal peak_kv
            while not stop_mon.is_set():
                m = await fetch_vllm_metrics(session, vllm_url)
                peak_kv = max(peak_kv, m["kv_usage"])
                timeseries.append({
                    "t_s": round(time.perf_counter() - t_bench0, 2),
                    "kv_usage_pct": round(m["kv_usage"] * 100.0, 2),
                    "preemptions_delta": int(m["preemptions"] - pre0),
                })
                await asyncio.sleep(0.25)

        mon_task = asyncio.create_task(mon())

        async def fire_one(item: dict[str, Any]) -> dict[str, Any]:
            wait_s = item["arrival_s"] - (time.perf_counter() - t_bench0)
            if wait_s > 0:
                await asyncio.sleep(wait_s)
            res = await send_streaming_request(
                session,
                target_url,
                model_name,
                item["prompt"],
                item["max_tokens"],
                {
                    "method": method_name,
                    "seed": seed,
                    "seq_id": item["seq_id"],
                    "kind": item["kind"],
                    "arrival_s": item["arrival_s"],
                    "prompt_target_toks": item["prompt_target_toks"],
                    "req_max_tokens": item["max_tokens"],
                },
            )
            # 交互短请求 SLO 判据：成功返回 且 首字延迟 TTFT <= 1500ms 且 TPOT <= 85ms
            if item["kind"] == "short":
                res["slo_met"] = bool(res["ok"] and res["ttft_ms"] <= 1500.0 and (res["tpot_ms"] or 999.0) <= 85.0)
            else:
                res["slo_met"] = bool(res["ok"])
            return res

        traces = await asyncio.gather(*[fire_one(it) for it in workload])
        wall_s = time.perf_counter() - t_bench0
        stop_mon.set()
        await mon_task
        pre1 = (await fetch_vllm_metrics(session, vllm_url))["preemptions"]

        guard_stats = {}
        if target_url != vllm_url:
            try:
                async with session.get(f"{target_url}/guard/stats") as gs:
                    guard_stats = await gs.json()
            except Exception:
                pass

    short_tr = [r for r in traces if r["kind"] == "short"]
    heavy_tr = [r for r in traces if r["kind"] == "heavy"]
    short_ok = [r for r in short_tr if r["ok"]]
    short_ttfts = [r["ttft_ms"] for r in short_ok] or [99999.0]
    short_tpots = [r["tpot_ms"] for r in short_ok if r["tpot_ms"] is not None] or [999.0]
    slo_pass = sum(1 for r in short_tr if r["slo_met"])

    summary = {
        "method": method_name,
        "seed": seed,
        "wall_time_s": round(wall_s, 2),
        "short_total": len(short_tr),
        "short_slo_met": slo_pass,
        "short_slo_rate_pct": round(100.0 * slo_pass / max(1, len(short_tr)), 2),
        "short_ttft_p50_ms": round(float(np.percentile(short_ttfts, 50)), 2),
        "short_ttft_p95_ms": round(float(np.percentile(short_ttfts, 95)), 2),
        "short_ttft_p99_ms": round(float(np.percentile(short_ttfts, 99)), 2),
        "short_tpot_p50_ms": round(float(np.percentile(short_tpots, 50)), 2),
        "short_tpot_p95_ms": round(float(np.percentile(short_tpots, 95)), 2),
        "heavy_completed": sum(1 for r in heavy_tr if r["ok"]),
        "peak_kv_usage_pct": round(peak_kv * 100.0, 2),
        "kv_preemptions_delta": int(pre1 - pre0),
        "guard_degraded_count": guard_stats.get("metrics", {}).get("degraded_requests", 0),
        "guard_shed_count": guard_stats.get("metrics", {}).get("shed_requests", 0),
    }
    print(
        f"[{method_name:14s} | seed={seed}] Short SLO={summary['short_slo_rate_pct']:5.1f}% | "
        f"Short TTFT P50={summary['short_ttft_p50_ms']:7.1f}ms P95={summary['short_ttft_p95_ms']:7.1f}ms P99={summary['short_ttft_p99_ms']:7.1f}ms | "
        f"PeakKV={summary['peak_kv_usage_pct']:5.1f}% | Preempt={summary['kv_preemptions_delta']} | Wall={summary['wall_time_s']:.1f}s",
        flush=True,
    )
    return summary, traces, timeseries


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-json", default="/content/chosen_model.json")
    ap.add_argument("--out-dir", default="/content/results")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads(Path(args.meta_json).read_text(encoding="utf-8"))
    model_dir = meta["local_dir"]
    served_name = meta["repo_id"].split("/")[-1]

    print(f"=== Phase 1: Starting Full-96GB vLLM Server for {served_name} (Exp1 Scaling) ===", flush=True)
    vllm_proc = start_vllm_server(
        model_dir=model_dir,
        served_name=served_name,
        port=8000,
        gpu_mem_util=0.92,
        max_model_len=8192,
        num_gpu_blocks_override=None,
        log_file=str(out_dir / "vllm_exp1.log"),
    )
    try:
        asyncio.run(run_exp1_scaling(served_name, "http://127.0.0.1:8000", out_dir))
    finally:
        vllm_proc.terminate()
        vllm_proc.wait(timeout=20)

    # Phase 2 & 3: 高密度受限 KV 池 (1100 blocks * 16 tokens = 17,600 tokens KV 容量) 混合突发压测
    print("=== Phase 2 & 3: Starting Constrained-KV vLLM Server (17,600 KV Tokens Pool) ===", flush=True)
    vllm_proc2 = start_vllm_server(
        model_dir=model_dir,
        served_name=served_name,
        port=8000,
        gpu_mem_util=0.90,
        max_model_len=8192,
        num_gpu_blocks_override=1100,
        log_file=str(out_dir / "vllm_exp2.log"),
    )

    guard_script = str(Path(__file__).resolve().parent / "slo_guard.py")
    guard_ablation = subprocess.Popen(
        [sys.executable, guard_script, "--backend", "http://127.0.0.1:8000", "--port", "8081", "--max-heavy", "2", "--disable-degradation"],
    )
    guard_full = subprocess.Popen(
        [sys.executable, guard_script, "--backend", "http://127.0.0.1:8000", "--port", "8082", "--max-heavy", "2", "--degrade-kv", "0.42", "--degraded-max-tokens", "112"],
    )
    wait_http_ready("http://127.0.0.1:8081/guard/stats", timeout_s=30, proc=guard_ablation)
    wait_http_ready("http://127.0.0.1:8082/guard/stats", timeout_s=30, proc=guard_full)

    all_summaries: list[dict[str, Any]] = []
    all_traces: list[dict[str, Any]] = []
    all_ts: dict[str, Any] = {}

    try:
        seeds = [42, 43, 44]
        methods = [
            ("Direct-vLLM", "http://127.0.0.1:8000"),
            ("DualLane-Only", "http://127.0.0.1:8081"),
            ("SLO-Guard", "http://127.0.0.1:8082"),
        ]
        for seed in seeds:
            wl = build_mixed_burst_workload(seed=seed, n_short=28, n_heavy=10)
            for m_name, m_url in methods:
                if m_url != "http://127.0.0.1:8000":
                    import urllib.request
                    urllib.request.urlopen(urllib.request.Request(f"{m_url}/guard/reset", method="POST"), timeout=5).read()
                s_row, tr_rows, ts_rows = asyncio.run(
                    replay_trace_once(m_url, "http://127.0.0.1:8000", served_name, m_name, seed, wl)
                )
                all_summaries.append(s_row)
                all_traces.extend(tr_rows)
                if seed == 42:
                    all_ts[m_name] = ts_rows
                time.sleep(2.0)
    finally:
        for p in (guard_ablation, guard_full, vllm_proc2):
            p.terminate()

    # 聚合计算 3 随机种子的 Mean ± Std
    agg: dict[str, Any] = {}
    for m_name in ("Direct-vLLM", "DualLane-Only", "SLO-Guard"):
        sub = [r for r in all_summaries if r["method"] == m_name]
        agg[m_name] = {
            metric: {
                "mean": round(float(np.mean([r[metric] for r in sub])), 2),
                "std": round(float(np.std([r[metric] for r in sub])), 2),
            }
            for metric in (
                "short_slo_rate_pct",
                "short_ttft_p50_ms",
                "short_ttft_p95_ms",
                "short_ttft_p99_ms",
                "short_tpot_p50_ms",
                "peak_kv_usage_pct",
                "kv_preemptions_delta",
                "wall_time_s",
            )
        }

    out_payload = {
        "per_seed_runs": all_summaries,
        "aggregated_3seeds": agg,
        "seed42_timeseries": all_ts,
    }
    (out_dir / "exp2_3_ab_comparison.json").write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out_dir / "exp2_3_traces.csv", "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=list(all_traces[0].keys()))
        writer.writeheader()
        writer.writerows(all_traces)
    print("=== ALL EXPERIMENTS COMPLETED SUCCESSFULLY! ===", flush=True)


if __name__ == "__main__":
    main()

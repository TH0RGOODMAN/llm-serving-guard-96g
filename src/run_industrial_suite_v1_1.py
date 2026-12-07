#!/usr/bin/env python3
"""
Industrial LLM Serving Benchmark Suite v1.1 (`run_industrial_suite_v1_1.py`)
============================================================================
Extension module for `llm-serving-guard-96g` executing four production-grade GPU benchmarks:

1. `roofline_profiler`:
   - Cross-architecture Roofline microbenchmark (`Blackwell G4 96GB GDDR7` vs `H100` / `A100` / `L4` / `T4`),
     recording datasheet theoretical peak vs empirical intra-GPU copy BW, PCIe H2D/D2H, Tensor-Core GEMM TFLOPS,
     `@triton.jit` fused `RMSNorm`, and exporting gzipped `torch.profiler` Perfetto traces (`.json.gz`).
2. `vllm_vs_sglang`:
   - Head-to-head comparison of `vLLM` (with & without Automatic Prefix Caching) vs `SGLang`
     (`RadixAttention` + overlap scheduler) under clean Python 3.11/3.12 across shared-prefix multi-turn RAG
     and high-concurrency continuous batching (`C = 1, 16, 32`).
3. `quant_pareto`:
   - Accuracy-Throughput-VRAM Pareto frontier (`16-bit Unquantized` vs `8-bit INT8/FP8` vs `4-bit AWQ INT4`
     plus larger-model `8B AWQ INT4`) evaluated on authoritative **HumanEval (`164` full test problems,
     sandboxed `Pass@1`)** and **GSM8K (`200` test problems, `Exact Match %`)**, paired with `C=1` & `C=32`
     throughput (`tok/s`) and VRAM footprint (`GiB`).
4. `spec_decode`:
   - Speculative Decoding (`Qwen3-0.6B` draft / prompt-lookup `ngram`) across concurrency `C = 1, 2, 4, 8, 16, 32`,
     quantifying `C=1` latency speedup and the exact batch-size compute-crossover point (`C*`).
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import gzip
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:  # pragma: no cover - allows CPU-only CI without PyTorch installed
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

DATASHEET_SPECS: dict[str, dict[str, Any]] = {
    "H100": {
        "arch": "NVIDIA Hopper (SM 9.0)",
        "mem_type": "80 GB HBM3",
        "theoretical_bw_gbps": 3350.0,
        "theoretical_tc_tflops": 989.5,
        "theoretical_bf16_tflops": 989.5,
    },
    "RTX PRO 6000": {
        "arch": "NVIDIA Blackwell (SM 12.0)",
        "mem_type": "96 GB GDDR7 (ECC)",
        "theoretical_bw_gbps": 1792.0,
        "theoretical_tc_tflops": 503.8,
        "theoretical_bf16_tflops": 503.8,
    },
    "A100": {
        "arch": "NVIDIA Ampere (SM 8.0)",
        "mem_type": "A100 HBM2e",
        "theoretical_bw_gbps": 1935.0,
        "theoretical_tc_tflops": 312.0,
        "theoretical_bf16_tflops": 312.0,
    },
    "L4": {
        "arch": "NVIDIA Ada Lovelace (SM 8.9)",
        "mem_type": "24 GB GDDR6",
        "theoretical_bw_gbps": 300.0,
        "theoretical_tc_tflops": 121.0,
        "theoretical_bf16_tflops": 121.0,
    },
    "T4": {
        "arch": "NVIDIA Turing (SM 7.5)",
        "mem_type": "16 GB GDDR6 (ECC)",
        "theoretical_bw_gbps": 320.0,
        "theoretical_tc_tflops": 65.0,
        "theoretical_bf16_tflops": 0.0,
    },
}


def detect_gpu_tag(gpu_name: str) -> tuple[str, dict[str, Any]]:
    u = gpu_name.upper()
    if "H100" in u:
        return "h100_80gb_hbm3", DATASHEET_SPECS["H100"]
    if "PRO 6000" in u or "BLACKWELL" in u:
        return "blackwell_g4_96gb_gddr7", DATASHEET_SPECS["RTX PRO 6000"]
    if "A100" in u:
        return "a100_hbm2e", DATASHEET_SPECS["A100"]
    if "L4" in u:
        return "l4_24gb", DATASHEET_SPECS["L4"]
    if "T4" in u:
        return "t4_16gb_gddr6", DATASHEET_SPECS["T4"]
    slug = re.sub(r"[^a-z0-9]+", "_", gpu_name.lower()).strip("_")
    return slug, {"arch": "NVIDIA GPU", "mem_type": "VRAM", "theoretical_bw_gbps": 0.0, "theoretical_tc_tflops": 0.0, "theoretical_bf16_tflops": 0.0}


def wait_http_ready(url: str, timeout_s: float = 480.0, proc: subprocess.Popen | None = None) -> None:
    import urllib.request
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Server exited early (code={proc.returncode}) waiting for {url}")
        try:
            with urllib.request.urlopen(url, timeout=4) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"Timed out waiting for {url} after {timeout_s}s")


def kill_serving_processes() -> None:
    for pat in ("vllm.entrypoints", "sglang.launch_server", "sglang::", "VLLM::"):
        subprocess.run(["pkill", "-9", "-f", pat], check=False)
    time.sleep(2.5)
    if HAS_TORCH and torch.cuda.is_available():
        torch.cuda.empty_cache()


def query_vram_used_gib() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        return round(float(out) / 1024.0, 2)
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Stage 1: Cross-Architecture Roofline + Triton + Perfetto Trace (.json.gz)
# ---------------------------------------------------------------------------

def _run_triton_rmsnorm_sweep_any_dtype(hidden_dim: int, peak_bw_gbps: float, dtype: "torch.dtype") -> list[dict[str, Any]]:
    import triton_rmsnorm_and_profiler as trp

    token_counts = [1, 32, 512, 2048, 8192, 32768]
    weight = torch.ones(hidden_dim, dtype=dtype, device="cuda") * 1.05
    l2_flush = torch.empty((128 * 1024 * 1024,), dtype=torch.uint8, device="cuda")

    for nw in (1, 128, 2048):
        xw = torch.randn((nw, hidden_dim), dtype=dtype, device="cuda")
        _ = trp.triton_rmsnorm(xw, weight)
    torch.cuda.synchronize()

    rows: list[dict[str, Any]] = []
    elem_bytes = 2
    for n in token_counts:
        x = torch.randn((n, hidden_dim), dtype=dtype, device="cuda")
        y_eager = trp.eager_rmsnorm(x, weight)
        y_triton = trp.triton_rmsnorm(x, weight)
        max_diff = float((y_eager.float() - y_triton.float()).abs().max().item())

        eager_us = trp._bench_cuda_callable(lambda: trp.eager_rmsnorm(x, weight), l2_flush)
        triton_us = trp._bench_cuda_callable(lambda: trp.triton_rmsnorm(x, weight), l2_flush)
        eager_gbps = trp.compute_rmsnorm_effective_gbps(n, hidden_dim, elem_bytes, eager_us)
        triton_gbps = trp.compute_rmsnorm_effective_gbps(n, hidden_dim, elem_bytes, triton_us)
        rows.append({
            "num_tokens": n,
            "hidden_dim": hidden_dim,
            "dtype": str(dtype).replace("torch.", ""),
            "eager_latency_us": eager_us,
            "triton_latency_us": triton_us,
            "triton_speedup_vs_eager": round(eager_us / max(0.01, triton_us), 2),
            "eager_eff_gbps": eager_gbps,
            "triton_eff_gbps": triton_gbps,
            "triton_pct_of_copy_bw": round(100.0 * triton_gbps / max(1e-3, peak_bw_gbps), 2),
            "max_abs_diff": round(max_diff, 6),
        })
        del x, y_eager, y_triton
    del l2_flush
    torch.cuda.empty_cache()
    return rows


def run_stage_roofline_and_profiler(out_dir: Path) -> dict[str, Any]:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import hw_roofline_probe as hrp
    import triton_rmsnorm_and_profiler as trp

    props = torch.cuda.get_device_properties(0)
    gpu_tag, ds = detect_gpu_tag(props.name)
    tc_dtype = torch.bfloat16 if props.major >= 8 else torch.float16
    tc_dtype_name = "bf16" if props.major >= 8 else "fp16"
    print(f"[Stage 1] Running Roofline + Triton + Perfetto Trace Export on {props.name} ({gpu_tag}, {tc_dtype_name})...", flush=True)

    pcie = hrp.measure_pcie_bandwidth_gbs()
    vram_bw = hrp.measure_vram_bandwidth_gbs()
    tc_tflops = hrp.measure_gemm_tflops(8192, tc_dtype)
    fp32_tflops = hrp.measure_gemm_tflops(4096, torch.float32)

    fp8_tflops = 0.0
    if (props.major, props.minor) >= (8, 9):
        try:
            n = 8192
            a_fp8 = torch.randn((n, n), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
            b_fp8 = torch.randn((n, n), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn).t()
            sc_a = torch.tensor(1.0, device="cuda", dtype=torch.float32)
            sc_b = torch.tensor(1.0, device="cuda", dtype=torch.float32)
            for _ in range(5):
                _ = torch._scaled_mm(a_fp8, b_fp8, scale_a=sc_a, scale_b=sc_b, out_dtype=torch.bfloat16)
            torch.cuda.synchronize()
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            iters = 25
            ev0.record()
            for _ in range(iters):
                _ = torch._scaled_mm(a_fp8, b_fp8, scale_a=sc_a, scale_b=sc_b, out_dtype=torch.bfloat16)
            ev1.record()
            torch.cuda.synchronize()
            fp8_tflops = round((2.0 * (n ** 3) * iters / 1e12) / (ev0.elapsed_time(ev1) / 1000.0), 2)
            del a_fp8, b_fp8
            torch.cuda.empty_cache()
        except Exception as exc:
            print(f"[Stage 1] FP8 _scaled_mm note: {exc}", flush=True)

    trace_dir = out_dir / "profiler_traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    trace_gz_path = trace_dir / f"{gpu_tag}_qwen3_gqa_triton_perfetto_trace.json.gz"

    device = torch.device("cuda:0")
    # Qwen3-32B single-layer GQA + SwiGLU geometry (`D=5120, inter=25600, 64Q/8KV`, ~0.85 GB single layer)
    d_model, n_q, n_kv, head_dim, d_ff = 5120, 64, 8, 80, 25600
    wq = nn.Linear(d_model, n_q * head_dim, bias=False, device=device, dtype=tc_dtype)
    wk = nn.Linear(d_model, n_kv * head_dim, bias=False, device=device, dtype=tc_dtype)
    wv = nn.Linear(d_model, n_kv * head_dim, bias=False, device=device, dtype=tc_dtype)
    wo = nn.Linear(n_q * head_dim, d_model, bias=False, device=device, dtype=tc_dtype)
    w_gate = nn.Linear(d_model, d_ff, bias=False, device=device, dtype=tc_dtype)
    w_up = nn.Linear(d_model, d_ff, bias=False, device=device, dtype=tc_dtype)
    w_down = nn.Linear(d_ff, d_model, bias=False, device=device, dtype=tc_dtype)
    norm_w = torch.ones(d_model, device=device, dtype=tc_dtype)

    x_pre = torch.randn((2, 1024, d_model), device=device, dtype=tc_dtype)
    x_dec1 = torch.randn((1, 1, d_model), device=device, dtype=tc_dtype)
    x_dec32 = torch.randn((32, 1, d_model), device=device, dtype=tc_dtype)
    k_cache32 = torch.randn((32, n_kv, 1024, head_dim), device=device, dtype=tc_dtype)
    v_cache32 = torch.randn((32, n_kv, 1024, head_dim), device=device, dtype=tc_dtype)

    def _run_step(x_in: "torch.Tensor", is_prefill: bool) -> "torch.Tensor":
        bsz, seqlen, _ = x_in.shape
        h = trp.triton_rmsnorm(x_in.reshape(-1, d_model), norm_w, 1e-6).view(bsz, seqlen, d_model)
        q = wq(h).view(bsz, seqlen, n_q, head_dim).transpose(1, 2)
        k = wk(h).view(bsz, seqlen, n_kv, head_dim).transpose(1, 2)
        v = wv(h).view(bsz, seqlen, n_kv, head_dim).transpose(1, 2)
        if is_prefill:
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        else:
            attn = F.scaled_dot_product_attention(
                q, k_cache32[:bsz], v_cache32[:bsz], is_causal=False, enable_gqa=True
            )
        y = x_in + wo(attn.transpose(1, 2).contiguous().view(bsz, seqlen, d_model))
        h2 = trp.triton_rmsnorm(y.reshape(-1, d_model), norm_w, 1e-6).view(bsz, seqlen, d_model)
        return y + w_down(F.silu(w_gate(h2)) * w_up(h2))

    leaf_breakdown: dict[str, Any] = {}
    with torch.inference_mode():
        for _ in range(3):
            _ = _run_step(x_pre, True)
            _ = _run_step(x_dec1, False)
            _ = _run_step(x_dec32, False)
        torch.cuda.synchronize()

        with tempfile.TemporaryDirectory() as td:
            raw_json = Path(td) / "trace.json"
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=True,
            ) as prof:
                with torch.profiler.record_function("Prefill_B2_S1024"):
                    for _ in range(2):
                        _ = _run_step(x_pre, True)
                with torch.profiler.record_function("Decode_B1_KV1024_MemoryBound"):
                    for _ in range(4):
                        _ = _run_step(x_dec1, False)
                with torch.profiler.record_function("Decode_B32_KV1024_BatchedGQA"):
                    for _ in range(4):
                        _ = _run_step(x_dec32, False)
                torch.cuda.synchronize()
            prof.export_chrome_trace(str(raw_json))
            with open(raw_json, "rb") as fin, gzip.open(trace_gz_path, "wb", compresslevel=6) as fout:
                shutil.copyfileobj(fin, fout)

            ev_rows = []
            record_scopes = {"Prefill_B2_S1024", "Decode_B1_KV1024_MemoryBound", "Decode_B32_KV1024_BatchedGQA"}
            for evt in prof.key_averages():
                if evt.key in record_scopes:
                    continue
                cuda_us = float(getattr(evt, "self_device_time_total", getattr(evt, "self_cuda_time_total", 0.0)))
                if cuda_us > 0:
                    ev_rows.append({"name": evt.key, "self_cuda_us": cuda_us, "calls": int(evt.count)})
            leaf_breakdown = trp.summarize_leaf_cuda_events(ev_rows)

    del wq, wk, wv, wo, w_gate, w_up, w_down, x_pre, x_dec1, x_dec32, k_cache32, v_cache32
    torch.cuda.empty_cache()

    triton_rows = _run_triton_rmsnorm_sweep_any_dtype(5120, vram_bw, tc_dtype)
    theo_bw = ds["theoretical_bw_gbps"]
    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gpu_tag": gpu_tag,
        "gpu_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "sm_count": props.multi_processor_count,
        "vram_gib": round(props.total_memory / (1024 ** 3), 2),
        "datasheet_architecture": ds["arch"],
        "datasheet_theoretical_bw_gbps": theo_bw,
        "empirical_vram_copy_bw_gbps": vram_bw,
        "copy_bw_pct_of_datasheet": round(100.0 * vram_bw / theo_bw, 2) if theo_bw > 0 else None,
        "pcie_h2d_gbps": pcie["h2d_gbps"],
        "pcie_d2h_gbps": pcie["d2h_gbps"],
        "tensor_core_dtype": tc_dtype_name,
        "tensor_core_gemm_tflops": tc_tflops,
        "fp8_e4m3_gemm_tflops": fp8_tflops,
        "fp32_gemm_tflops": fp32_tflops,
        "roofline_ridge_flop_per_byte": round((tc_tflops * 1000.0) / vram_bw, 2),
        "triton_rmsnorm_sweep": triton_rows,
        "profiler_leaf_cuda_summary": leaf_breakdown,
        "perfetto_trace_file": f"profiler_traces/{trace_gz_path.name}",
        "perfetto_trace_size_kb": round(trace_gz_path.stat().st_size / 1024.0, 2),
    }
    out_file = out_dir / f"cross_arch_roofline_{gpu_tag}.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Stage 1 Done] Saved {out_file} and Perfetto trace {trace_gz_path} ({summary['perfetto_trace_size_kb']} KB)", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Async OpenAI Streaming Benchmark Helpers
# ---------------------------------------------------------------------------

async def _stream_chat_req(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra_body:
        payload.update(extra_body)

    t0 = time.perf_counter()
    first_t = None
    last_t = None
    chunks = 0
    completion_tokens = 0
    text_parts: list[str] = []
    async with session.post(f"{base_url}/v1/chat/completions", json=payload) as resp:
        ok = resp.status == 200
        async for raw_line in resp.content:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            now = time.perf_counter()
            try:
                obj = json.loads(line[5:].strip())
                if isinstance(obj.get("usage"), dict) and obj["usage"].get("completion_tokens"):
                    completion_tokens = int(obj["usage"]["completion_tokens"])
                choices = obj.get("choices") or []
                delta = choices[0].get("delta", {}) if choices else {}
                tok = delta.get("content") or delta.get("reasoning_content") or ""
                if tok:
                    if first_t is None:
                        first_t = now
                    last_t = now
                    chunks += 1
                    text_parts.append(tok)
            except Exception:
                pass
    t_end = time.perf_counter()
    actual_toks = completion_tokens if completion_tokens > 0 else chunks
    ttft_ms = ((first_t or t_end) - t0) * 1000.0
    tpot_ms = ((last_t - first_t) * 1000.0 / max(1, actual_toks - 1)) if (first_t and last_t and actual_toks > 1) else ttft_ms
    return {
        "ok": ok,
        "ttft_ms": round(ttft_ms, 2),
        "tpot_ms": round(tpot_ms, 2),
        "e2e_ms": round((t_end - t0) * 1000.0, 2),
        "out_chunks": actual_toks,
        "sse_steps": chunks,
        "mean_tokens_per_step": round(actual_toks / max(1, chunks), 2),
        "text": "".join(text_parts),
    }


async def _run_batch_workload(
    base_url: str,
    model: str,
    prompts: list[list[dict[str, str]]],
    concurrency: int,
    max_tokens: int,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    timeout = aiohttp.ClientTimeout(total=600)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        for i in range(min(2, len(prompts))):
            await _stream_chat_req(session, base_url, model, prompts[i], 32, extra_body)

        async def _guarded(msgs: list[dict[str, str]]) -> dict[str, Any]:
            async with sem:
                return await _stream_chat_req(session, base_url, model, msgs, max_tokens, extra_body)

        t_wall0 = time.perf_counter()
        results = await asyncio.gather(*[_guarded(m) for m in prompts])
        wall_s = time.perf_counter() - t_wall0

    ok_res = [r for r in results if r["ok"] and r["out_chunks"] > 0]
    total_toks = sum(r["out_chunks"] for r in ok_res)
    per_req_tps = [r["out_chunks"] / max(1e-3, r["e2e_ms"] / 1000.0) for r in ok_res]
    return {
        "requests": len(prompts),
        "ok_requests": len(ok_res),
        "concurrency": concurrency,
        "wall_s": round(wall_s, 3),
        "req_per_s": round(len(ok_res) / max(1e-6, wall_s), 2),
        "output_tok_per_s": round(total_toks / max(1e-6, wall_s), 2),
        "per_req_tok_s": round(float(np.mean(per_req_tps)), 2) if per_req_tps else 0.0,
        "ttft_p50_ms": round(float(np.percentile([r["ttft_ms"] for r in ok_res], 50)), 2),
        "ttft_p95_ms": round(float(np.percentile([r["ttft_ms"] for r in ok_res], 95)), 2),
        "tpot_p50_ms": round(float(np.percentile([r["tpot_ms"] for r in ok_res], 50)), 2),
        "tpot_p95_ms": round(float(np.percentile([r["tpot_ms"] for r in ok_res], 95)), 2),
        "e2e_p50_ms": round(float(np.percentile([r["e2e_ms"] for r in ok_res], 50)), 2),
    }


# ---------------------------------------------------------------------------
# Stage 2: vLLM vs SGLang (RadixAttention) Head-to-Head Benchmark
# ---------------------------------------------------------------------------

def _make_shared_rag_prompts(n_reqs: int = 32) -> list[list[dict[str, str]]]:
    shared_doc = (
        "Production AI Infrastructure Cluster Architecture Reference:\n"
        + "\n".join(
            f"Section {i}: Node-{i:02d} operates dual PCIe Gen5 x16 links, PagedAttention block tables (block_size=16), "
            f"continuous batching iteration-level preemption watermarks, FP8 e4m3fn KV cache quantization scales, "
            f"and NVML power/memory-controller telemetry loops for SLO-aware admission control."
            for i in range(1, 38)
        )
    )
    questions = [
        f"Question #{q}: Based on Section {(q % 35) + 1}, summarize the key latency-throughput trade-off in 2 bullet points. /no_think"
        for q in range(n_reqs)
    ]
    return [[{"role": "system", "content": shared_doc}, {"role": "user", "content": q}] for q in questions]


def _make_unique_prompts(n_reqs: int = 32) -> list[list[dict[str, str]]]:
    rng = random.Random(2026)
    words = ["roofline", "tensor", "prefill", "decode", "radix", "paged", "kvcache", "bandwidth", "kernel", "triton"]
    out = []
    for i in range(n_reqs):
        prefix = " ".join(rng.choice(words) for _ in range(300))
        out.append([{"role": "user", "content": f"[UniqueDoc-{i}-{rng.randint(1000,9999)}] {prefix}\nSummarize key systems concepts briefly. /no_think"}])
    return out


def _env_with_venv_bin(py_exe: str) -> dict[str, str]:
    env = os.environ.copy()
    bin_dir = os.path.dirname(os.path.abspath(py_exe))
    env["PATH"] = f"{bin_dir}:/usr/local/cuda/bin:{env.get('PATH', '')}"
    return env


def run_stage_vllm_vs_sglang(
    model_id: str,
    vllm_python: str,
    sglang_python: str,
    out_dir: Path,
) -> dict[str, Any]:
    props = torch.cuda.get_device_properties(0)
    vram_gib = props.total_memory / (1024 ** 3)
    if model_id == "auto":
        model_id = "Qwen/Qwen3-8B" if vram_gib >= 22.0 else "Qwen/Qwen3-4B"
    dtype_vllm = "bfloat16" if props.major >= 8 else "half"
    dtype_sgl = "bfloat16" if props.major >= 8 else "float16"
    sgl_extra = ["--attention-backend", "triton", "--disable-cuda-graph"] if props.major < 8 else []

    shared_prompts = _make_shared_rag_prompts(32)
    unique_prompts = _make_unique_prompts(32)
    extra_no_think = {"chat_template_kwargs": {"enable_thinking": False}}

    configs = [
        (
            "vllm_no_prefix_cache",
            [
                vllm_python, "-m", "vllm.entrypoints.openai.api_server",
                "--model", model_id, "--served-model-name", "qwen3",
                "--dtype", dtype_vllm, "--port", "8101",
                "--gpu-memory-utilization", "0.92", "--max-model-len", "4096", "--max-num-seqs", "32", "--max-num-batched-tokens", "2048",
                "--no-enable-prefix-caching", "--disable-log-requests",
            ],
            "http://127.0.0.1:8101",
        ),
        (
            "vllm_apc_enabled",
            [
                vllm_python, "-m", "vllm.entrypoints.openai.api_server",
                "--model", model_id, "--served-model-name", "qwen3",
                "--dtype", dtype_vllm, "--port", "8102",
                "--gpu-memory-utilization", "0.92", "--max-model-len", "4096", "--max-num-seqs", "32", "--max-num-batched-tokens", "2048",
                "--enable-prefix-caching", "--disable-log-requests",
            ],
            "http://127.0.0.1:8102",
        ),
        (
            "sglang_radix_attention",
            [
                sglang_python, "-m", "sglang.launch_server",
                "--model-path", model_id, "--served-model-name", "qwen3",
                "--dtype", dtype_sgl, "--host", "127.0.0.1", "--port", "8103",
                "--mem-fraction-static", "0.85", "--context-length", "4096", "--max-running-requests", "32", "--chunked-prefill-size", "2048", "--cuda-graph-max-bs-decode", "32",
            ] + sgl_extra,
            "http://127.0.0.1:8103",
        ),
    ]

    out_p = out_dir / "exp_vllm_vs_sglang_radix.json"
    existing_engines: dict[str, Any] = {}
    if out_p.exists():
        try:
            existing_engines = json.loads(out_p.read_text(encoding="utf-8")).get("engines", {})
        except Exception:
            existing_engines = {}

    results: dict[str, Any] = {
        "gpu_name": props.name,
        "python_version": sys.version.split()[0],
        "model": model_id,
        "dtype": dtype_sgl,
        "engines": dict(existing_engines),
    }
    for name, cmd, url in configs:
        if name in results["engines"]:
            print(f"[Stage 2] Reusing already-completed {name}", flush=True)
            continue
        kill_serving_processes()
        print(f"[Stage 2] Launching {name}: {' '.join(cmd)}", flush=True)
        lf = open(out_dir / f"{name}.log", "w", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=_env_with_venv_bin(cmd[0]))
        try:
            wait_http_ready(f"{url}/health", timeout_s=540, proc=proc)
            # Prime shared prefix once so RadixAttention / APC tree has cached the system document
            asyncio.run(_run_batch_workload(url, "qwen3", shared_prompts[:2], 1, 48, extra_no_think))
            rag_c16 = asyncio.run(_run_batch_workload(url, "qwen3", shared_prompts, 16, 80, extra_no_think))
            uniq_c1 = asyncio.run(_run_batch_workload(url, "qwen3", unique_prompts[:8], 1, 80, extra_no_think))
            uniq_c32 = asyncio.run(_run_batch_workload(url, "qwen3", unique_prompts, 32, 80, extra_no_think))
            results["engines"][name] = {
                "shared_prefix_rag_c16": rag_c16,
                "unique_prefix_c1": uniq_c1,
                "unique_prefix_c32": uniq_c32,
                "vram_used_gib": query_vram_used_gib(),
            }
            print(f"[Stage 2 Done: {name}] {json.dumps(results['engines'][name])}", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except Exception:
                proc.kill()
            lf.close()
            kill_serving_processes()

    out_p = out_dir / "exp_vllm_vs_sglang_radix.json"
    out_p.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


# ---------------------------------------------------------------------------
# Stage 3: Quantization Accuracy-Throughput Pareto (HumanEval 164 & GSM8K 200)
# ---------------------------------------------------------------------------

def _extract_python_code(raw_text: str, entry_point: str) -> str:
    txt = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    m = re.search(r"```(?:python)?\s*(.*?)```", txt, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    return txt


def _eval_humaneval_item(prompt: str, generated: str, test_code: str, entry_point: str) -> bool:
    code = _extract_python_code(generated, entry_point)
    if f"def {entry_point}" in code:
        full_prog = f"from typing import *\nimport math, collections, heapq, itertools, functools, re\n{code}\n\n{test_code}\ncheck({entry_point})\n"
    else:
        lines = code.splitlines()
        indented = "\n".join(("    " + ln if not ln.startswith((" ", "\t")) and ln.strip() else ln) for ln in lines)
        full_prog = f"{prompt}\n{indented}\n\n{test_code}\ncheck({entry_point})\n"
    try:
        r = subprocess.run([sys.executable, "-c", full_prog], capture_output=True, text=True, timeout=3.5)
        return r.returncode == 0
    except Exception:
        return False


def _extract_gsm8k_number(text: str) -> str | None:
    txt = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    m_hash = re.findall(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", txt)
    if m_hash:
        return m_hash[-1].replace(",", "")
    m_box = re.findall(r"\\boxed\{([-+]?\d[\d,]*(?:\.\d+)?)\}", txt)
    if m_box:
        return m_box[-1].replace(",", "")
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", txt)
    return nums[-1].replace(",", "") if nums else None


def _nums_equal(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) < 1e-4
    except Exception:
        return a.strip() == b.strip()


def run_stage_quantization_pareto(vllm_python: str, out_dir: Path) -> dict[str, Any]:
    from datasets import load_dataset

    props = torch.cuda.get_device_properties(0)
    vram_gib = props.total_memory / (1024 ** 3)
    cc = (props.major, props.minor)

    print("[Stage 3] Loading authoritative HumanEval (164) & GSM8K (200) datasets...", flush=True)
    he_ds = list(load_dataset("openai/openai_humaneval", split="test"))
    gsm_ds = list(load_dataset("openai/gsm8k", "main", split="test"))[:200]

    he_prompts = [
        [
            {"role": "system", "content": "Complete the following Python function accurately. Output ONLY valid Python code inside a ```python``` block. /no_think"},
            {"role": "user", "content": f"```python\n{item['prompt']}\n``` /no_think"},
        ]
        for item in he_ds
    ]
    gsm_prompts = [
        [
            {"role": "system", "content": "Solve the math problem step by step concisely and end your final line with `#### <number>`. /no_think"},
            {"role": "user", "content": f"{item['question']} /no_think"},
        ]
        for item in gsm_ds
    ]

    if vram_gib >= 22.0:
        fp8_flags = ["--dtype", "auto", "--kv-cache-dtype", "fp8"] if cc >= (8, 9) else ["--dtype", "float16"]
        fp8_label = "FP8_W8A8_8B" if cc >= (8, 9) else "FP8_Marlin_8B"
        variants = [
            ("BF16_8B", "Qwen/Qwen3-8B", ["--dtype", "bfloat16"]),
            (fp8_label, "Qwen/Qwen3-8B-FP8", fp8_flags),
            ("AWQ_INT4_8B", "Qwen/Qwen3-8B-AWQ", ["--quantization", "awq_marlin", "--dtype", "float16"]),
        ]
    else:
        awq_backend = "awq_marlin" if cc >= (8, 0) else "awq"
        variants = [
            ("FP16_4B", "Qwen/Qwen3-4B", ["--dtype", "half"]),
            ("INT8_W8_4B", "Qwen/Qwen3-4B", ["--quantization", "bitsandbytes", "--load-format", "bitsandbytes", "--dtype", "half"]),
            ("AWQ_INT4_4B", "Qwen/Qwen3-4B-AWQ", ["--quantization", awq_backend, "--dtype", "half"]),
            ("AWQ_INT4_8B", "Qwen/Qwen3-8B-AWQ", ["--quantization", awq_backend, "--dtype", "half"]),
        ]

    extra_no_think = {"chat_template_kwargs": {"enable_thinking": False}}
    pareto_rows: list[dict[str, Any]] = []

    for label, model_repo, extra_flags in variants:
        kill_serving_processes()
        port = 8110
        url = f"http://127.0.0.1:{port}"
        cmd = [
            vllm_python, "-m", "vllm.entrypoints.openai.api_server",
            "--model", model_repo, "--served-model-name", "qwen3-eval",
            "--port", str(port), "--gpu-memory-utilization", "0.92",
            "--max-model-len", "3072", "--max-num-seqs", "32", "--max-num-batched-tokens", "2048", "--disable-log-requests",
        ] + extra_flags

        print(f"[Stage 3] Launching {label} ({model_repo}): {' '.join(cmd)}", flush=True)
        lf = open(out_dir / f"quant_{label}.log", "w", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=_env_with_venv_bin(cmd[0]))
        try:
            wait_http_ready(f"{url}/health", timeout_s=540, proc=proc)
            vram_used = query_vram_used_gib()

            c1_perf = asyncio.run(_run_batch_workload(url, "qwen3-eval", gsm_prompts[:6], 1, 96, extra_no_think))
            c32_perf = asyncio.run(_run_batch_workload(url, "qwen3-eval", gsm_prompts[:48], 32, 96, extra_no_think))

            async def _eval_all() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
                sem = asyncio.Semaphore(32)
                timeout = aiohttp.ClientTimeout(total=900)
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async def _one(msgs: list[dict[str, str]], m_tok: int) -> dict[str, Any]:
                        async with sem:
                            return await _stream_chat_req(session, url, "qwen3-eval", msgs, m_tok, extra_no_think)
                    he_outs = await asyncio.gather(*[_one(m, 320) for m in he_prompts])
                    gsm_outs = await asyncio.gather(*[_one(m, 288) for m in gsm_prompts])
                    return he_outs, gsm_outs

            he_outs, gsm_outs = asyncio.run(_eval_all())
            he_pass = sum(
                1 for item, out in zip(he_ds, he_outs)
                if _eval_humaneval_item(item["prompt"], out["text"], item["test"], item["entry_point"])
            )
            gsm_pass = sum(
                1 for item, out in zip(gsm_ds, gsm_outs)
                if _nums_equal(_extract_gsm8k_number(out["text"]), _extract_gsm8k_number(item["answer"]))
            )

            row = {
                "variant": label,
                "model_repo": model_repo,
                "humaneval_n": len(he_ds),
                "humaneval_pass_at_1_pct": round(100.0 * he_pass / len(he_ds), 2),
                "gsm8k_n": len(gsm_ds),
                "gsm8k_exact_match_pct": round(100.0 * gsm_pass / len(gsm_ds), 2),
                "c1_decode_tok_per_s": c1_perf["output_tok_per_s"],
                "c1_tpot_p50_ms": c1_perf["tpot_p50_ms"],
                "c32_throughput_tok_per_s": c32_perf["output_tok_per_s"],
                "c32_ttft_p50_ms": c32_perf["ttft_p50_ms"],
                "engine_vram_gib": vram_used,
            }
            pareto_rows.append(row)
            print(f"[Stage 3 Done: {label}] {json.dumps(row)}", flush=True)
        except Exception as exc:
            print(f"[Stage 3 Warning: {label}] {exc}", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except Exception:
                proc.kill()
            lf.close()
            kill_serving_processes()

    out_json = {
        "gpu_name": props.name,
        "benchmarks": ["openai/openai_humaneval (N=164 full)", "openai/gsm8k (N=200 test)"],
        "pareto_points": pareto_rows,
    }
    (out_dir / "exp_quantization_pareto_humaneval_gsm8k.json").write_text(
        json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if pareto_rows:
        with open(out_dir / "exp_quantization_pareto.csv", "w", newline="", encoding="utf-8") as cf:
            w = csv.DictWriter(cf, fieldnames=list(pareto_rows[0].keys()))
            w.writeheader()
            w.writerows(pareto_rows)
    return out_json


# ---------------------------------------------------------------------------
# Stage 4: Speculative Decoding Crossover Study (Batch Size C = 1..32)
# ---------------------------------------------------------------------------

def run_stage_speculative_decoding(vllm_python: str, out_dir: Path) -> dict[str, Any]:
    props = torch.cuda.get_device_properties(0)
    vram_gib = props.total_memory / (1024 ** 3)
    target_model = "Qwen/Qwen3-8B" if vram_gib >= 35.0 else "Qwen/Qwen3-4B"
    dtype_flag = "bfloat16" if props.major >= 8 else "half"

    base_code = (
        "class AsyncTokenBucketLimiter:\n"
        "    def __init__(self, rate_per_sec: float, burst_capacity: int):\n"
        "        self.rate = rate_per_sec\n"
        "        self.capacity = burst_capacity\n"
        "        self.tokens = float(burst_capacity)\n"
        "        self.updated_at = time.monotonic()\n"
        "    async def acquire(self, cost: float = 1.0) -> bool:\n"
        "        now = time.monotonic()\n"
        "        self.tokens = min(self.capacity, self.tokens + (now - self.updated_at) * self.rate)\n"
        "        self.updated_at = now\n"
        "        if self.tokens >= cost:\n"
        "            self.tokens -= cost\n"
        "            return True\n"
        "        return False\n"
    )
    prompts = [
        [
            {"role": "user", "content": f"Refactor and extend the following Python class by preserving its methods and adding `__aenter__`, `__aexit__`, `reset()`, and docstrings:\n```python\n{base_code}\n``` /no_think"}
        ]
        for _ in range(32)
    ]
    extra_no_think = {"chat_template_kwargs": {"enable_thinking": False}}
    concurrencies = [1, 2, 4, 8, 16, 32]

    modes = [
        ("baseline_no_spec", []),
        (
            "spec_ngram_k5",
            [
                "--speculative-config",
                json.dumps({"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_max": 4}),
            ],
        ),
        (
            "spec_draft_qwen3_0_6b_k4",
            [
                "--speculative-config",
                json.dumps({"model": "Qwen/Qwen3-0.6B", "num_speculative_tokens": 4}),
            ],
        ),
    ]

    out_data: dict[str, Any] = {
        "gpu_name": props.name,
        "target_model": f"{target_model} ({dtype_flag})",
        "concurrencies": concurrencies,
        "modes": {},
        "crossover_concurrency": None,
    }

    for m_name, spec_flags in modes:
        kill_serving_processes()
        port = 8120
        url = f"http://127.0.0.1:{port}"
        cmd = [
            vllm_python, "-m", "vllm.entrypoints.openai.api_server",
            "--model", target_model, "--served-model-name", "qwen3-spec",
            "--dtype", dtype_flag, "--port", str(port),
            "--gpu-memory-utilization", "0.80", "--max-model-len", "3072",
            "--disable-log-requests",
        ] + spec_flags
        print(f"[Stage 4] Launching {m_name} ...", flush=True)
        lf = open(out_dir / f"spec_{m_name}.log", "w", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=_env_with_venv_bin(cmd[0]))
        try:
            wait_http_ready(f"{url}/health", timeout_s=540, proc=proc)
            curve = []
            for c in concurrencies:
                n_r = max(4, min(32, c * 2))
                m_res = asyncio.run(_run_batch_workload(url, "qwen3-spec", prompts[:n_r], c, 128, extra_no_think))
                curve.append(m_res)
                print(f"  [{m_name} C={c}] total_tok/s={m_res['output_tok_per_s']}, per_req_tok/s={m_res['per_req_tok_s']}", flush=True)
            out_data["modes"][m_name] = curve
        except Exception as exc:
            print(f"[Stage 4 Warning] {m_name} encountered: {exc}", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except Exception:
                proc.kill()
            lf.close()
            kill_serving_processes()

    # Compute crossover C* where baseline total/per-req tok/s catches up to speculative decoding
    base_curve = out_data["modes"].get("baseline_no_spec")
    spec_curve = out_data["modes"].get("spec_draft_qwen3_0_6b_k4") or out_data["modes"].get("spec_ngram_k5")
    if isinstance(base_curve, list) and isinstance(spec_curve, list) and len(base_curve) == len(spec_curve):
        for b_pt, s_pt in zip(base_curve, spec_curve):
            if b_pt["output_tok_per_s"] >= s_pt["output_tok_per_s"] and b_pt["concurrency"] > 1:
                out_data["crossover_concurrency"] = b_pt["concurrency"]
                break

    (out_dir / "exp_speculative_decoding_crossover.json").write_text(
        json.dumps(out_data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out_data


# ---------------------------------------------------------------------------
# Stage 5: High-End 80GB/96GB 32B Concurrency & KV-Pool Comparison (H100 vs G4)
# ---------------------------------------------------------------------------

def extract_vllm_kv_pool_stats(log_path: Path) -> dict[str, Any]:
    if not log_path.exists():
        return {"kv_cache_tokens": None, "available_kv_gib": None}
    raw_txt = log_path.read_text(encoding="utf-8", errors="replace")
    txt = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", raw_txt)
    tok_matches = re.findall(r"GPU KV cache size:\s*([0-9,]+)\s*tokens", txt)
    mem_matches = re.findall(r"Available KV cache memory:\s*(-?[0-9.]+)\s*GiB", txt)
    kv_tokens = int(tok_matches[-1].replace(",", "")) if tok_matches else None
    if kv_tokens is None:
        blk_matches = re.findall(r"#\s*GPU blocks:\s*([0-9,]+)", txt)
        if blk_matches:
            kv_tokens = int(blk_matches[-1].replace(",", "")) * 16
    return {
        "kv_cache_tokens": kv_tokens,
        "available_kv_gib": round(float(mem_matches[-1]), 2) if mem_matches else None,
    }


def _sample_gpu_power_and_vram() -> tuple[float, float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,power.draw", "--format=csv,noheader,nounits"],
            text=True,
            timeout=4,
        ).strip().splitlines()[0]
        parts = [float(x.strip()) for x in out.split(",")]
        return round(parts[0], 1), round(parts[1], 1)
    except Exception:
        return 0.0, 0.0


def run_stage_high_end_32b_scaling(vllm_python: str, out_dir: Path) -> dict[str, Any]:
    props = torch.cuda.get_device_properties(0)
    gpu_tag, ds = detect_gpu_tag(props.name)
    vram_gib = round(props.total_memory / (1024 ** 3), 2)
    cc = (props.major, props.minor)
    model_id = "Qwen/Qwen3-32B" if vram_gib >= 72.0 else ("Qwen/Qwen3-14B" if vram_gib >= 36.0 else "Qwen/Qwen3-8B")
    served = model_id.split("/")[-1]
    extra_no_think = {"chat_template_kwargs": {"enable_thinking": False}, "ignore_eos": True}

    rng = random.Random(2026)
    vocab = ["system", "network", "latency", "throughput", "memory", "bandwidth", "tensor", "kernel", "prefill", "decode", "cache", "block"]
    prompts_48 = [
        [{"role": "user", "content": f"[Req={i}] Summarize telemetry patterns concisely:\n" + " ".join(rng.choice(vocab) for _ in range(185)) + "\nSummary: /no_think"}]
        for i in range(48)
    ]

    kv_modes: list[tuple[str, list[str], list[int]]] = [
        ("bf16_kv", [], [1, 2, 4, 8, 16, 32, 48]),
    ]
    if cc >= (8, 9):
        kv_modes.append(("fp8_kv", ["--kv-cache-dtype", "fp8"], [1, 8, 16, 32, 48]))

    report: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gpu_tag": gpu_tag,
        "gpu_name": props.name,
        "vram_gib": vram_gib,
        "datasheet_bw_gbps": ds["theoretical_bw_gbps"],
        "model": model_id,
        "gpu_memory_utilization": 0.92,
        "max_model_len": 8192,
        "bf16_kv_pool_92pct": {},
        "fp8_kv_pool_92pct": {},
        "kv_capacity_multiplier": None,
        "bf16_scaling": [],
        "fp8_scaling": [],
    }

    re_kv_metric = re.compile(r"^vllm:(?:gpu_cache_usage_perc|kv_cache_usage_perc)\S*\s+([0-9.eE+-]+)", re.MULTILINE)

    for mode_key, extra_flags, conc_list in kv_modes:
        kill_serving_processes()
        port = 8130
        url = f"http://127.0.0.1:{port}"
        log_p = out_dir / f"vllm_32b_{gpu_tag}_{mode_key}.log"
        cmd = [
            vllm_python, "-m", "vllm.entrypoints.openai.api_server",
            "--model", model_id, "--served-model-name", served,
            "--dtype", "bfloat16", "--host", "127.0.0.1", "--port", str(port),
            "--gpu-memory-utilization", "0.92", "--max-model-len", "8192",
            "--max-num-seqs", "48", "--disable-log-requests",
        ] + extra_flags
        print(f"[Stage 5] Launching {mode_key} on {props.name}: {' '.join(cmd)}", flush=True)
        lf = open(log_p, "w", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=_env_with_venv_bin(cmd[0]))
        try:
            wait_http_ready(f"{url}/health", timeout_s=720, proc=proc)
            lf.flush()
            pool_stats = extract_vllm_kv_pool_stats(log_p)
            report[f"{mode_key}_pool_92pct"] = pool_stats
            print(f"[Stage 5] {mode_key} KV Pool: {pool_stats}", flush=True)

            rows = []
            for c in conc_list:
                n_reqs = max(8, c * 2) if c <= 8 else c
                peak_vram, peak_pwr, peak_kv = [0.0], [0.0], [0.0]
                stop_mon = asyncio.Event()

                async def _run_with_mon() -> dict[str, Any]:
                    async def _mon() -> None:
                        async with aiohttp.ClientSession() as msess:
                            while not stop_mon.is_set():
                                vm, pw = _sample_gpu_power_and_vram()
                                peak_vram[0] = max(peak_vram[0], vm)
                                peak_pwr[0] = max(peak_pwr[0], pw)
                                try:
                                    async with msess.get(f"{url}/metrics", timeout=aiohttp.ClientTimeout(total=2.0)) as mr:
                                        mtxt = await mr.text()
                                        mk = re_kv_metric.search(mtxt)
                                        if mk:
                                            peak_kv[0] = max(peak_kv[0], float(mk.group(1)) * 100.0)
                                except Exception:
                                    pass
                                await asyncio.sleep(0.25)

                    mt = asyncio.create_task(_mon())
                    try:
                        return await _run_batch_workload(url, served, prompts_48[:n_reqs], c, 96, extra_no_think)
                    finally:
                        stop_mon.set()
                        await mt

                perf = asyncio.run(_run_with_mon())
                row = {
                    "concurrency": c,
                    "num_requests": n_reqs,
                    "ok_requests": perf["ok_requests"],
                    "wall_time_s": perf["wall_s"],
                    "output_throughput_tok_s": perf["output_tok_per_s"],
                    "per_req_tok_s": perf["per_req_tok_s"],
                    "ttft_p50_ms": perf["ttft_p50_ms"],
                    "ttft_p95_ms": perf["ttft_p95_ms"],
                    "tpot_p50_ms": perf["tpot_p50_ms"],
                    "tpot_p95_ms": perf["tpot_p95_ms"],
                    "peak_kv_usage_pct": round(peak_kv[0], 2),
                    "peak_vram_mib": peak_vram[0],
                    "peak_power_w": peak_pwr[0],
                }
                rows.append(row)
                print(f"  [{mode_key} C={c}] {json.dumps(row)}", flush=True)

            if mode_key == "bf16_kv":
                report["bf16_scaling"] = rows
            else:
                report["fp8_scaling"] = rows
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except Exception:
                proc.kill()
            lf.close()
            kill_serving_processes()

    b_tok = report["bf16_kv_pool_92pct"].get("kv_cache_tokens")
    f_tok = report["fp8_kv_pool_92pct"].get("kv_cache_tokens")
    if b_tok and f_tok:
        report["kv_capacity_multiplier"] = round(f_tok / max(1, b_tok), 2)

    out_f = out_dir / f"exp_32b_scaling_and_kv_{gpu_tag}.json"
    out_f.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Stage 5 Done] Saved {out_f}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Industrial LLM Serving Benchmark Suite v1.1")
    ap.add_argument(
        "--stage",
        choices=["all", "roofline", "roofline_profiler", "vllm_vs_sglang", "quant_pareto", "spec_decode", "high_end_32b_scaling"],
        default="all",
    )
    ap.add_argument("--out-dir", default="./results")
    ap.add_argument("--vllm-python", default=sys.executable)
    ap.add_argument("--sglang-python", default=sys.executable)
    ap.add_argument("--model-id", default="auto")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.stage in ("all", "roofline", "roofline_profiler"):
        run_stage_roofline_and_profiler(out_dir)
    if args.stage in ("all", "vllm_vs_sglang"):
        run_stage_vllm_vs_sglang(args.model_id, args.vllm_python, args.sglang_python, out_dir)
    if args.stage in ("all", "quant_pareto"):
        run_stage_quantization_pareto(args.vllm_python, out_dir)
    if args.stage in ("all", "spec_decode"):
        run_stage_speculative_decoding(args.vllm_python, out_dir)
    if args.stage == "high_end_32b_scaling":
        run_stage_high_end_32b_scaling(args.vllm_python, out_dir)


if __name__ == "__main__":
    main()

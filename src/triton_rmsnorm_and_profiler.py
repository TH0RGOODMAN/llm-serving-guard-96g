#!/usr/bin/env python3
"""
Triton Fused RMSNorm Kernel & PyTorch CUDA Operator Profiler (`triton_rmsnorm_and_profiler.py`)
===============================================================================================
Bridges system-level Roofline analysis with operator/kernel-level execution on 96GB Blackwell GPUs:
1. Custom `@triton.jit` Single-Pass Register-Resident Fused RMSNorm (`BF16` I/O, `FP32` variance
   accumulation in SRAM/registers) vs. Unfused PyTorch Eager & `torch.compile` across `Qwen3-32B`
   hidden dimension (`D = 5120`), measuring latency (us), numerical fidelity (`max_abs_diff`),
   and effective GDDR7 memory bandwidth (`GB/s` vs. `1,461.9 GB/s` empirical copy ceiling).
2. `torch.profiler` (`ProfilerActivity.CUDA`) leaf-kernel breakdown on a 4-layer `Qwen3-32B`-geometry
   GQA + SwiGLU + RMSNorm decoder stack (`hidden=5120, intermediate=25600, heads=64, kv_heads=8`),
   quantifying the shift from Tensor-Core GEMM dominance in Prefill (`Seq=2048`) to memory-bound
   Attention / Norm / Elementwise kernels in Decode (`Seq=1, KV=2048`).

CPU-safe helpers (`rmsnorm_numpy_ref`, `compute_rmsnorm_effective_gbps`, `classify_cuda_kernel_category`,
`summarize_leaf_cuda_events`) are importable without a GPU for deterministic `pytest` CI verification.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


# ---------------------------------------------------------------------------
# 1. Pure-Python / NumPy Reference & Analytical Helpers (CPU-Testable in CI)
# ---------------------------------------------------------------------------

def rmsnorm_numpy_ref(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Reference FP32-accumulated Root Mean Square Layer Normalization (`Qwen3RMSNorm` semantics)."""
    if x.ndim < 1:
        raise ValueError("Input tensor x must be at least 1D")
    if x.shape[-1] != weight.shape[0]:
        raise ValueError(f"Hidden dim mismatch: {x.shape[-1]} != {weight.shape[0]}")
    x_f32 = x.astype(np.float32, copy=False)
    w_f32 = weight.astype(np.float32, copy=False)
    mean_sq = np.mean(np.square(x_f32), axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(mean_sq + float(eps))
    return (x_f32 * rstd * w_f32).astype(x.dtype, copy=False)


def compute_rmsnorm_effective_gbps(
    num_tokens: int,
    hidden_dim: int,
    elem_bytes: int = 2,
    latency_us: float = 1.0,
) -> float:
    """
    Computes effective algorithmic memory bandwidth (GB/s) for RMSNorm:
    Minimum required global memory traffic = Read X (N*D) + Read W (D) + Write Y (N*D).
    """
    if num_tokens <= 0 or hidden_dim <= 0 or elem_bytes <= 0 or latency_us <= 0.0:
        raise ValueError("All arguments must be strictly positive")
    logical_bytes = (2 * int(num_tokens) * int(hidden_dim) + int(hidden_dim)) * int(elem_bytes)
    seconds = float(latency_us) * 1e-6
    return round((logical_bytes / 1e9) / seconds, 2)


def classify_cuda_kernel_category(kernel_name: str) -> str:
    """Maps a low-level CUDA device kernel symbol to one of four Roofline operator categories."""
    low = (kernel_name or "").lower()
    # Ignore pure CUDA synchronization / memcpy overhead if caller filters kernels
    if any(k in low for k in (
        "flash", "fmha", "sdpa", "attention", "paged_attention", "cudnn_sdpa", "efficient_attention"
    )):
        return "Attention_KV"
    if any(k in low for k in (
        "gemm", "cutlass", "cublas", "nvjet", "xmma", "wgmma", "mma", "splitk", "matmul", "gemv"
    )):
        return "GEMM_TensorCore"
    if any(k in low for k in (
        "rmsnorm", "layer_norm", "triton", "elementwise", "silu", "reduce", "rsqrt",
        "pow", "mul", "add", "copy", "cat", "rope", "rotary", "index"
    )):
        return "Norm_Activation_Elem"
    return "Other_CUDA"


def summarize_leaf_cuda_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Aggregates leaf CUDA kernel timings (`self_cuda_us > 0`) without double-counting CPU `aten::` wrappers.
    Each item in `events` expects `{"name": str, "self_cuda_us": float, "calls": int}`.
    """
    buckets = {
        "GEMM_TensorCore": 0.0,
        "Attention_KV": 0.0,
        "Norm_Activation_Elem": 0.0,
        "Other_CUDA": 0.0,
    }
    valid_kernels: list[dict[str, Any]] = []
    for ev in events:
        us = float(ev.get("self_cuda_us", 0.0))
        name = str(ev.get("name", ""))
        if us <= 0.0 or not name:
            continue
        # Exclude CPU aten:: dispatch ops if any slipped through with non-zero self device time
        if name.startswith("aten::") or name.startswith("ProfilerStep"):
            continue
        cat = classify_cuda_kernel_category(name)
        buckets[cat] += us
        valid_kernels.append({
            "name": name,
            "category": cat,
            "self_cuda_us": round(us, 2),
            "calls": int(ev.get("calls", 1)),
        })

    total_us = sum(buckets.values())
    pct = {
        k: round(100.0 * v / total_us, 2) if total_us > 0 else 0.0
        for k, v in buckets.items()
    }
    valid_kernels.sort(key=lambda x: x["self_cuda_us"], reverse=True)
    return {
        "total_cuda_us": round(total_us, 2),
        "category_cuda_us": {k: round(v, 2) for k, v in buckets.items()},
        "category_share_pct": pct,
        "top_kernels": valid_kernels[:8],
    }


# ---------------------------------------------------------------------------
# 2. Triton Fused Single-Pass RMSNorm Kernel & PyTorch Modules
# ---------------------------------------------------------------------------

if HAS_TRITON:
    @triton.jit
    def _rmsnorm_fwd_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        stride_x_row,
        stride_y_row,
        D,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        x_row_ptr = X_ptr + row_idx * stride_x_row
        y_row_ptr = Y_ptr + row_idx * stride_y_row

        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < D

        # Single global memory read of X row -> kept in SRAM/registers in FP32
        x = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / D
        rstd = 1.0 / tl.sqrt(mean_sq + eps)

        w = tl.load(W_ptr + cols, mask=mask, other=0.0)
        out_dtype = Y_ptr.dtype.element_ty
        # Match Qwen3RMSNorm BF16 rounding: cast normalized x to output dtype, then multiply weight
        y = (x * rstd).to(out_dtype) * w.to(out_dtype)
        tl.store(y_row_ptr + cols, y, mask=mask)

    @triton.jit
    def _rmsnorm_fwd_tiled_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        stride_x_row,
        stride_y_row,
        D,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Two-pass tiled fallback for ultra-wide hidden dimensions (D > 16,384) to prevent register spill."""
        row_idx = tl.program_id(0)
        x_row_ptr = X_ptr + row_idx * stride_x_row
        y_row_ptr = Y_ptr + row_idx * stride_y_row

        acc_sq = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
        for off in range(0, D, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < D
            x_tile = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            acc_sq += x_tile * x_tile
        rstd = 1.0 / tl.sqrt(tl.sum(acc_sq, axis=0) / D + eps)

        out_dtype = Y_ptr.dtype.element_ty
        for off in range(0, D, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < D
            x_tile = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            w_tile = tl.load(W_ptr + cols, mask=mask, other=0.0)
            y_tile = (x_tile * rstd).to(out_dtype) * w_tile.to(out_dtype)
            tl.store(y_row_ptr + cols, y_tile, mask=mask)


def _validate_rmsnorm_inputs(x: "torch.Tensor", weight: "torch.Tensor", eps: float) -> None:
    if x.ndim < 1:
        raise ValueError("Input tensor x must be at least 1D")
    if weight.ndim != 1 or x.shape[-1] != weight.shape[0]:
        raise ValueError(f"Hidden dim mismatch: x.shape[-1]={x.shape[-1]} vs weight.shape={tuple(weight.shape)}")
    if eps < 0.0:
        raise ValueError("eps must be non-negative")


def triton_rmsnorm(x: "torch.Tensor", weight: "torch.Tensor", eps: float = 1e-6) -> "torch.Tensor":
    """Launches `@triton.jit` Fused RMSNorm over arbitrary leading dimensions (single-pass <=16K, tiled >16K)."""
    if not HAS_TRITON or torch is None:
        raise RuntimeError("Triton and PyTorch with CUDA are required to launch triton_rmsnorm")
    _validate_rmsnorm_inputs(x, weight, eps)
    orig_shape = x.shape
    d = orig_shape[-1]
    if x.numel() == 0:
        return torch.empty_like(x)

    x_2d = x.contiguous().view(-1, d)
    w_1d = weight.contiguous()
    n_rows = x_2d.shape[0]
    y_2d = torch.empty_like(x_2d)

    if d <= 16384:
        block_size = triton.next_power_of_2(d)
        num_warps = 4 if block_size <= 1024 else (8 if block_size <= 8192 else 16)
        _rmsnorm_fwd_kernel[(n_rows,)](
            x_2d,
            w_1d,
            y_2d,
            x_2d.stride(0),
            y_2d.stride(0),
            d,
            eps,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
    else:
        _rmsnorm_fwd_tiled_kernel[(n_rows,)](
            x_2d,
            w_1d,
            y_2d,
            x_2d.stride(0),
            y_2d.stride(0),
            d,
            eps,
            BLOCK_SIZE=4096,
            num_warps=8,
        )
    return y_2d.view(orig_shape)


def eager_rmsnorm(x: "torch.Tensor", weight: "torch.Tensor", eps: float = 1e-6) -> "torch.Tensor":
    """Standard HuggingFace `Qwen3RMSNorm` eager implementation (multiple global memory round-trips)."""
    _validate_rmsnorm_inputs(x, weight, eps)
    in_dtype = x.dtype
    x_f32 = x.to(torch.float32)
    variance = x_f32.pow(2).mean(-1, keepdim=True)
    x_norm = x_f32 * torch.rsqrt(variance + eps)
    return weight.to(in_dtype) * x_norm.to(in_dtype)


# ---------------------------------------------------------------------------
# 3. 96GB Blackwell Benchmark & `torch.profiler` Harness
# ---------------------------------------------------------------------------

def _bench_cuda_callable(fn, l2_flush_buf: "torch.Tensor", warmup: int = 25, rep: int = 100) -> float:
    """
    Measures median single-call GPU latency in microseconds (us).
    Uses `triton.testing.do_bench` (which automatically flushes L2 cache between launches) when available.
    """
    if HAS_TRITON and hasattr(triton, "testing") and hasattr(triton.testing, "do_bench"):
        try:
            ms = triton.testing.do_bench(fn, warmup=warmup, rep=rep, return_mode="median")
            val_ms = float(ms[0]) if isinstance(ms, (list, tuple)) else float(ms)
            return round(val_ms * 1000.0, 2)
        except Exception:
            pass

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(rep):
        l2_flush_buf.zero_()
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        fn()
        e_ev.record()
        torch.cuda.synchronize()
        times_ms.append(s_ev.elapsed_time(e_ev))
    return round(float(np.median(times_ms)) * 1000.0, 2)


def run_rmsnorm_sweep(hidden_dim: int = 5120, peak_vram_bw_gbps: float = 1461.9) -> list[dict[str, Any]]:
    token_counts = [1, 8, 32, 128, 512, 1024, 2048, 4096, 8192, 16384, 32768]
    weight = torch.ones(hidden_dim, dtype=torch.bfloat16, device="cuda") * 1.05
    # 256 MB L2 cache flush buffer (exceeds RTX PRO 6000 Blackwell 128 MB L2 cache)
    l2_flush = torch.empty((256 * 1024 * 1024,), dtype=torch.uint8, device="cuda")

    compiled_rmsnorm = None
    try:
        cand = torch.compile(eager_rmsnorm, dynamic=True)
        for nw in (1, 128, 4096):
            xw = torch.randn((nw, hidden_dim), dtype=torch.bfloat16, device="cuda")
            _ = cand(xw, weight)
        compiled_rmsnorm = cand
    except Exception as comp_err:
        print(f"[WARN] torch.compile fallback to eager ({comp_err})")

    for nw in (1, 128, 4096):
        xw = torch.randn((nw, hidden_dim), dtype=torch.bfloat16, device="cuda")
        _ = triton_rmsnorm(xw, weight)
    torch.cuda.synchronize()

    rows: list[dict[str, Any]] = []
    for n in token_counts:
        torch.manual_seed(42 + n)
        x = torch.randn((n, hidden_dim), dtype=torch.bfloat16, device="cuda")
        y_eager = eager_rmsnorm(x, weight)
        y_triton = triton_rmsnorm(x, weight)
        max_diff = float((y_eager.float() - y_triton.float()).abs().max().item())

        eager_us = _bench_cuda_callable(lambda: eager_rmsnorm(x, weight), l2_flush)
        compile_us = (
            _bench_cuda_callable(lambda: compiled_rmsnorm(x, weight), l2_flush)
            if compiled_rmsnorm is not None
            else eager_us
        )
        triton_us = _bench_cuda_callable(lambda: triton_rmsnorm(x, weight), l2_flush)

        eager_gbps = compute_rmsnorm_effective_gbps(n, hidden_dim, 2, eager_us)
        compile_gbps = compute_rmsnorm_effective_gbps(n, hidden_dim, 2, compile_us)
        triton_gbps = compute_rmsnorm_effective_gbps(n, hidden_dim, 2, triton_us)

        rows.append({
            "num_tokens": n,
            "hidden_dim": hidden_dim,
            "eager_latency_us": eager_us,
            "torch_compile_latency_us": compile_us,
            "triton_latency_us": triton_us,
            "triton_speedup_vs_eager": round(eager_us / max(0.01, triton_us), 2),
            "triton_speedup_vs_compile": round(compile_us / max(0.01, triton_us), 2),
            "eager_eff_gbps": eager_gbps,
            "torch_compile_eff_gbps": compile_gbps,
            "triton_eff_gbps": triton_gbps,
            "triton_pct_of_roofline_bw": round(100.0 * triton_gbps / peak_vram_bw_gbps, 2),
            "max_abs_diff_bf16": round(max_diff, 6),
        })
        del x, y_eager, y_triton
    torch.cuda.empty_cache()
    return rows


_BaseModule = nn.Module if nn is not None else object


class Qwen32BGeometryBlock(_BaseModule):  # type: ignore[misc]
    """
    Exact single-layer operator geometry of `Qwen/Qwen3-32B` (`BF16`):
    - `hidden_size = 5120`, `intermediate_size = 25600` (SwiGLU: gate, up, down)
    - `num_attention_heads = 64`, `num_key_value_heads = 8` (8:1 GQA), `head_dim = 80`
    Supports toggling `use_triton_norm` to measure end-to-end block latency & kernel share.
    """

    def __init__(self, use_triton_norm: bool = False) -> None:
        super().__init__()
        self.hidden_size = 5120
        self.num_heads = 64
        self.num_kv_heads = 8
        self.head_dim = 80
        self.inter_size = 25600
        self.use_triton_norm = use_triton_norm

        self.norm1_w = nn.Parameter(torch.ones(self.hidden_size, dtype=torch.bfloat16))
        self.norm2_w = nn.Parameter(torch.ones(self.hidden_size, dtype=torch.bfloat16))
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False, dtype=torch.bfloat16)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False, dtype=torch.bfloat16)

        self.gate_proj = nn.Linear(self.hidden_size, self.inter_size, bias=False, dtype=torch.bfloat16)
        self.up_proj = nn.Linear(self.hidden_size, self.inter_size, bias=False, dtype=torch.bfloat16)
        self.down_proj = nn.Linear(self.inter_size, self.hidden_size, bias=False, dtype=torch.bfloat16)

    def _norm(self, x: "torch.Tensor", w: "torch.Tensor") -> "torch.Tensor":
        if self.use_triton_norm:
            return triton_rmsnorm(x, w)
        return eager_rmsnorm(x, w)

    def forward(
        self,
        x: "torch.Tensor",
        k_cache: "torch.Tensor | None" = None,
        v_cache: "torch.Tensor | None" = None,
    ) -> "torch.Tensor":
        bsz, seqlen, _ = x.shape
        h = self._norm(x, self.norm1_w)
        q = self.q_proj(h).view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)
        k_new = self.k_proj(h).view(bsz, seqlen, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v_new = self.v_proj(h).view(bsz, seqlen, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if k_cache is not None and v_cache is not None:
            # Pre-allocated static KV buffer: in-place write single new token, read full context
            k_cache[:, :, -seqlen:, :].copy_(k_new)
            v_cache[:, :, -seqlen:, :].copy_(v_new)
            k, v = k_cache, v_cache
            is_causal = False
        else:
            k, v = k_new, v_new
            is_causal = seqlen > 1

        try:
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, enable_gqa=True)
        except Exception:
            g_rep = self.num_heads // self.num_kv_heads
            attn_out = F.scaled_dot_product_attention(
                q, k.repeat_interleave(g_rep, dim=1), v.repeat_interleave(g_rep, dim=1), is_causal=is_causal
            )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seqlen, self.hidden_size)
        x = x + self.o_proj(attn_out)

        h2 = self._norm(x, self.norm2_w)
        mlp_out = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + mlp_out


def run_profiler_breakdown(num_layers: int = 4) -> list[dict[str, Any]]:
    """
    Profiles a 4-layer `Qwen3-32B`-geometry stack under `torch.profiler` (`ProfilerActivity.CUDA`)
    across Prefill (`Compute-Bound`) and Decode (`Memory-Bound`) regimes.
    """
    from torch.profiler import ProfilerActivity, profile

    stack_eager = nn.ModuleList([Qwen32BGeometryBlock(use_triton_norm=False) for _ in range(num_layers)]).cuda().eval()
    stack_triton = nn.ModuleList([Qwen32BGeometryBlock(use_triton_norm=True) for _ in range(num_layers)]).cuda().eval()
    # Share weights so VRAM usage stays compact (~4.1 GB on 96GB GPU)
    for b_e, b_t in zip(stack_eager, stack_triton):
        b_t.load_state_dict(b_e.state_dict())

    scenarios = [
        {"regime": "Prefill_B2_S2048_Eager", "label": "Prefill (B=2, S=2048)", "batch": 2, "seq": 2048, "kv_len": 0, "triton_norm": False},
        {"regime": "Decode_B1_KV2048_Eager", "label": "Decode B=1 (Eager Norm)", "batch": 1, "seq": 1, "kv_len": 2048, "triton_norm": False},
        {"regime": "Decode_B1_KV2048_Triton", "label": "Decode B=1 (Triton Norm)", "batch": 1, "seq": 1, "kv_len": 2048, "triton_norm": True},
        {"regime": "Decode_B32_KV2048_Eager", "label": "Decode B=32 (Eager Norm)", "batch": 32, "seq": 1, "kv_len": 2048, "triton_norm": False},
        {"regime": "Decode_B32_KV2048_Triton", "label": "Decode B=32 (Triton Norm)", "batch": 32, "seq": 1, "kv_len": 2048, "triton_norm": True},
    ]

    results: list[dict[str, Any]] = []
    with torch.inference_mode():
        for sc in scenarios:
            b = sc["batch"]
            s = sc["seq"]
            kv = sc["kv_len"]
            mods = stack_triton if sc["triton_norm"] else stack_eager

            x = torch.randn((b, s, 5120), dtype=torch.bfloat16, device="cuda")
            k_cache = torch.randn((b, 8, kv + s, 80), dtype=torch.bfloat16, device="cuda") if kv > 0 else None
            v_cache = torch.randn((b, 8, kv + s, 80), dtype=torch.bfloat16, device="cuda") if kv > 0 else None

            def step_fn():
                h = x
                for layer in mods:
                    h = layer(h, k_cache, v_cache)
                return h

            for _ in range(8):
                _ = step_fn()
            torch.cuda.synchronize()

            active_steps = 10
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
                for _ in range(active_steps):
                    _ = step_fn()
                torch.cuda.synchronize()

            raw_events: list[dict[str, Any]] = []
            for evt in prof.key_averages():
                self_dev_us = float(
                    getattr(evt, "self_device_time_total", getattr(evt, "self_cuda_time_total", 0.0))
                )
                # Exclude pure CPU events (in PyTorch 2.4+, CPU ops have self_cpu_time_total, CUDA kernels have device_type == CUDA)
                dev_type = str(getattr(evt, "device_type", ""))
                if self_dev_us > 0.0 and ("CUDA" in dev_type.upper() or not evt.key.startswith("aten::")):
                    raw_events.append({
                        "name": evt.key,
                        "self_cuda_us": self_dev_us / active_steps,
                        "calls": int(evt.count // max(1, active_steps)),
                    })

            summary = summarize_leaf_cuda_events(raw_events)
            results.append({
                **sc,
                "num_layers_profiled": num_layers,
                "per_step_cuda_us": summary["total_cuda_us"],
                "extrapolated_64layer_ms": round(summary["total_cuda_us"] * (64.0 / num_layers) / 1000.0, 2),
                "category_cuda_us": summary["category_cuda_us"],
                "category_share_pct": summary["category_share_pct"],
                "top_kernels": summary["top_kernels"],
            })
            del x, k_cache, v_cache
            torch.cuda.empty_cache()

    del stack_eager, stack_triton
    torch.cuda.empty_cache()
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="96GB Blackwell Triton Fused RMSNorm & torch.profiler Benchmark")
    ap.add_argument("--out-dir", default="/content/results")
    ap.add_argument("--peak-bw-gbps", type=float, default=1461.90)
    args = ap.parse_args()

    if torch is None or not torch.cuda.is_available() or not HAS_TRITON:
        raise RuntimeError("CUDA GPU and Triton are required to run hardware benchmark.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    props = torch.cuda.get_device_properties(0)
    print(f"[GPU] {props.name} | SM {props.major}.{props.minor} | VRAM {props.total_memory / (1024**3):.2f} GiB | Triton {triton.__version__}")

    t0 = time.perf_counter()
    rmsnorm_rows = run_rmsnorm_sweep(hidden_dim=5120, peak_vram_bw_gbps=args.peak_bw_gbps)
    profiler_rows = run_profiler_breakdown(num_layers=4)
    elapsed_s = round(time.perf_counter() - t0, 2)

    csv_path = out_dir / "exp5_triton_rmsnorm_sweep.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=list(rmsnorm_rows[0].keys()))
        writer.writeheader()
        writer.writerows(rmsnorm_rows)

    peak_triton_bw = max(r["triton_eff_gbps"] for r in rmsnorm_rows)
    peak_eager_bw = max(r["eager_eff_gbps"] for r in rmsnorm_rows)
    peak_speedup = max(r["triton_speedup_vs_eager"] for r in rmsnorm_rows)
    worst_diff = max(r["max_abs_diff_bf16"] for r in rmsnorm_rows)

    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gpu_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "triton_version": triton.__version__,
        "benchmark_wall_time_s": elapsed_s,
        "reference_gddr7_copy_bw_gbps": args.peak_bw_gbps,
        "headline": {
            "hidden_dim_qwen3_32b": 5120,
            "peak_triton_eff_gbps": peak_triton_bw,
            "peak_eager_eff_gbps": peak_eager_bw,
            "peak_triton_pct_of_gddr7_ceiling": round(100.0 * peak_triton_bw / args.peak_bw_gbps, 2),
            "max_triton_speedup_vs_eager": peak_speedup,
            "max_abs_diff_bf16": worst_diff,
        },
        "triton_rmsnorm_sweep": rmsnorm_rows,
        "profiler_operator_breakdown": profiler_rows,
    }
    json_path = out_dir / "exp5_triton_and_profiler_96g.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload["headline"], ensure_ascii=False, indent=2))
    print("=== EXP5 TRITON & PROFILER COMPLETED SUCCESSFULLY! ===")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
GPU Hardware Roofline & Memory-Hierarchy Microbenchmark (`hw_roofline_probe.py`)
===============================================================================
Measures three physical constants required for first-principles LLM serving analysis:
1. Host-to-Device (H2D) & Device-to-Host (D2H) pinned PCIe bandwidth (GB/s), quantifying
   the cross-tier latency penalty when KV cache blocks spill/swap to host DRAM.
2. Intra-GPU VRAM copy bandwidth (GB/s), establishing the theoretical single-stream
   (`Batch=1`) decode ceiling (`VRAM_BW / Model_Weight_Bytes`).
3. BF16 / FP32 Tensor Core GEMM throughput (TFLOPS), deriving the empirical Roofline
   ridge point (`FLOPs/Byte`) separating memory-bound decode from compute-bound prefill.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path

import torch


def measure_pcie_bandwidth_gbs(size_mb: int = 1024, iters: int = 8) -> dict[str, float]:
    numel = (size_mb * 1024 * 1024) // 2  # float16 = 2 bytes
    host_pinned = torch.empty(numel, dtype=torch.float16, pin_memory=True).normal_()
    dev_buf = torch.empty(numel, dtype=torch.float16, device="cuda")

    # Warmup
    for _ in range(2):
        dev_buf.copy_(host_pinned, non_blocking=True)
    torch.cuda.synchronize()

    # Host -> Device (H2D)
    t0 = time.perf_counter()
    for _ in range(iters):
        dev_buf.copy_(host_pinned, non_blocking=True)
    torch.cuda.synchronize()
    h2d_s = time.perf_counter() - t0
    bytes_total = numel * 2 * iters
    h2d_gbs = (bytes_total / 1e9) / h2d_s

    # Device -> Host (D2H)
    for _ in range(2):
        host_pinned.copy_(dev_buf, non_blocking=True)
    torch.cuda.synchronize()

    t1 = time.perf_counter()
    for _ in range(iters):
        host_pinned.copy_(dev_buf, non_blocking=True)
    torch.cuda.synchronize()
    d2h_s = time.perf_counter() - t1
    d2h_gbs = (bytes_total / 1e9) / d2h_s

    del host_pinned, dev_buf
    torch.cuda.empty_cache()
    return {"h2d_gbps": round(h2d_gbs, 2), "d2h_gbps": round(d2h_gbs, 2)}


def measure_vram_bandwidth_gbs(size_mb: int = 2048, iters: int = 20) -> float:
    numel = (size_mb * 1024 * 1024) // 2  # bfloat16 = 2 bytes
    src = torch.randn(numel, dtype=torch.bfloat16, device="cuda")
    dst = torch.empty_like(src)

    for _ in range(4):
        dst.copy_(src)
    torch.cuda.synchronize()

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    start_ev.record()
    for _ in range(iters):
        dst.copy_(src)
    end_ev.record()
    torch.cuda.synchronize()

    ms = start_ev.elapsed_time(end_ev)
    # 1 copy = 1 read + 1 write = 2 * size bytes moved across GDDR7 bus
    total_bytes = 2 * numel * 2 * iters
    gbps = (total_bytes / 1e9) / (ms / 1000.0)
    del src, dst
    torch.cuda.empty_cache()
    return round(gbps, 2)


def measure_gemm_tflops(n: int = 8192, dtype: torch.dtype = torch.bfloat16, iters: int = 25) -> float:
    a = torch.randn((n, n), dtype=dtype, device="cuda")
    b = torch.randn((n, n), dtype=dtype, device="cuda")

    for _ in range(5):
        _ = torch.matmul(a, b)
    torch.cuda.synchronize()

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    start_ev.record()
    for _ in range(iters):
        _ = torch.matmul(a, b)
    end_ev.record()
    torch.cuda.synchronize()

    ms = start_ev.elapsed_time(end_ev)
    flops = 2.0 * (n ** 3) * iters
    tflops = (flops / 1e12) / (ms / 1000.0)
    del a, b
    torch.cuda.empty_cache()
    return round(tflops, 2)


def main(out_path: str = "/content/results/hw_roofline_96g.json") -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    props = torch.cuda.get_device_properties(0)

    mem_gb = 0.0
    with open("/proc/meminfo", encoding="utf-8") as f:
        for ln in f:
            if ln.startswith("MemTotal:"):
                mem_gb = round(int(ln.split()[1]) / (1024 * 1024), 2)
                break

    smi_raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,power.limit,clocks.max.sm,clocks.max.mem,pcie.link.gen.current,pcie.link.width.current",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()

    pcie = measure_pcie_bandwidth_gbs()
    vram_bw = measure_vram_bandwidth_gbs()
    bf16_tflops = measure_gemm_tflops(8192, torch.bfloat16)
    fp32_tflops = measure_gemm_tflops(4096, torch.float32)
    ridge_point = round((bf16_tflops * 1000.0) / vram_bw, 2)  # FLOPs / Byte

    # 理论单并发 32B BF16 解码速度上限估算 (权重约 65.5 GB)
    theoretical_32b_batch1_tok_s = round(vram_bw / 65.5, 2)

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gpu_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "multiprocessor_count": props.multi_processor_count,
        "vram_total_mib": round(props.total_memory / (1024 ** 2), 1),
        "vram_total_gb": round(props.total_memory / (1024 ** 3), 2),
        "cpu_cores": os.cpu_count(),
        "system_ram_gb": mem_gb,
        "disk_free_gb": round(shutil.disk_usage("/content").free / (1024 ** 3), 2),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "nvidia_smi_summary": smi_raw,
        "pcie_h2d_gbps": pcie["h2d_gbps"],
        "pcie_d2h_gbps": pcie["d2h_gbps"],
        "vram_copy_bandwidth_gbps": vram_bw,
        "vram_over_pcie_ratio": round(vram_bw / max(0.1, pcie["h2d_gbps"]), 1),
        "bf16_gemm_tflops": bf16_tflops,
        "fp32_gemm_tflops": fp32_tflops,
        "roofline_ridge_flop_per_byte": ridge_point,
        "theoretical_32b_bf16_batch1_tok_per_s": theoretical_32b_batch1_tok_s,
    }
    Path(out_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

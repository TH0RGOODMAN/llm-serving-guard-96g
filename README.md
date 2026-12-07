# SLO-Guard: Reliability-Aware Dual-Lane Admission & KV-Waterline QoS for 32B LLM Serving on 96GB Blackwell GPU

[![CI](https://github.com/TH0RGOODMAN/llm-serving-guard-96g/actions/workflows/ci.yml/badge.svg)](https://github.com/TH0RGOODMAN/llm-serving-guard-96g/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](./src/slo_guard.py)
[![Engine](https://img.shields.io/badge/Engine-vLLM%200.34%20%7C%20OpenAI%20SSE-00A67E)](./src/run_experiments.py)
[![Hardware](https://img.shields.io/badge/Hardware-Hopper%20H100%2080GB%20%2B%20Blackwell%2096GB%20%2B%20Ada%20L4-76B900?logo=nvidia&logoColor=white)](./results/cross_arch_roofline_comparison.json)
[![Model](https://img.shields.io/badge/Model-Qwen3--32B%20(BF16%20%26%20FP8%20KV)-5C6BC0)](./results/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

**[English](./README.md) | [简体中文说明 (README_CN.md)](./README_CN.md)**

**SLO-Guard** is a lightweight (`~260 LoC`), non-intrusive async OpenAI-compatible reverse proxy that protects interactive Service-Level Objectives (**SLO**) in high-density Large Language Model (LLM) serving without patching engine internals. Benchmarked across **four NVIDIA GPU generations** — **NVIDIA H100 SXM5 (`80 GB` HBM3, `SM 9.0`, `700W` TDP)**, **NVIDIA RTX PRO 6000 Blackwell Server Edition (`96 GB` GDDR7, `SM 12.0`, `600W` TDP)**, **NVIDIA L4 (`24 GB` GDDR6, `SM 8.9`)**, and **Tesla T4 (`16 GB` GDDR6, `SM 7.5`)** — serving unquantized **`Qwen/Qwen3-32B` (`BF16`, `~65.5 GB` weights)** and `Qwen3-8B`, this repository combines first-principles **4-generation Roofline calibration**, **`H100 80GB HBM3` vs. `Blackwell 96GB GDDR7` throughput–capacity trade-off analysis**, **native `FP8` KV cache evaluation**, and **3-seed mixed-burst ablation studies**.

### Headline Empirical Results
- **4-Generation Empirical Roofline & `H100 80GB HBM3` vs. `Blackwell 96GB GDDR7` Trade-Off (`Qwen3-32B` BF16 & FP8 KV)**:
  - **Hopper H100 (`80 GB` HBM3, `700W` SXM5)**: Measures **`3,024.35 GB/s` empirical `cudaMemcpyD2D` bandwidth** (**`90.3%`** of `3,350 GB/s` HBM3 spec), **`786.19 TFLOPS` BF16** and **`1,434.59 TFLOPS` native `FP8 e4m3fn` GEMM (`1.82×`)**; `vLLM 0.34.0` (`FlashAttention-3`) reaches **`39.64 tok/s` at `C=1`** (`TPOT = 25.08 ms`, **`85.9%` copy ceiling / `77.5%` datasheet MBU**, **`1.87×` faster** than Blackwell `96GB`) and **`1,455.19 tok/s` at `C=48`** (`2.19×` faster, `3.6×` lower P50 TTFT `558.0 ms`), while `80 GB` VRAM leaves only `10.1 GiB` (`37,888` BF16 → `76,800` FP8 KV tokens, `2.03×`).
  - **RTX PRO 6000 Blackwell (`96 GB` GDDR7, `600W`)**: Separates **`1,792.0 GB/s` datasheet pin bandwidth** from **`1,461.9 GB/s` empirical copy bandwidth** (`81.6%` of spec, `25.7×` faster than `56.9 GB/s` PCIe H2D) and `408.67 TFLOPS` BF16 (`279.55 FLOPs/Byte` ridge); `C=1` decode (`21.19 tok/s`) achieves **`94.9%` copy ceiling (`77.5%` datasheet MBU)**, scaling to **`664.4 tok/s` (`BF16`) / `674.1 tok/s` (`FP8 KV`)** at `C=48`, while `+16 GB` extra VRAM yields a **`2.43×` larger BF16 KV pool (`92,160` tokens; `2.25×` at `173,056` FP8 KV tokens)** than `80GB H100`.
  - **Ada L4 (`24 GB` GDDR6) & Turing T4 (`16 GB` GDDR6)**: Verifies **`102.0 TFLOPS` native `FP8` GEMM (`1.72×` over BF16)** on L4 and archives raw Perfetto Chrome Traces (`results/profiler_traces/{h100_80gb_hbm3,l4_24gb,t4_16gb_gddr6}_*.json.gz`).
- **22.4× Tail-TTFT Reduction & Zero Job Drops (3 Random Seeds)**: Under bursty mixed workloads (`10 × 3.8K-tok` heavy RAG prefills + `28 × 160-tok` interactive queries), native `vLLM` suffers Head-of-Line starvation (`25.0%` short-query SLO attainment, `3,483.1 ms` P95 TTFT), while static throttling (`Dual-Lane Only`) causes `20%` heavy-job queue timeouts. **SLO-Guard** achieves **`100.0%` short-query SLO (`155.8 ms` P95 TTFT)** and **`100.0%` heavy-job completion** while cutting gated burst drain time by **`23.1%`** vs. static `Dual-Lane Only` (`62.0s → 47.7s`).
- **Blackwell SM120 Native `FP8` KV Synergy**: Enabling `--kv-cache-dtype fp8` expands the 92%-VRAM KV pool by **`1.88×`** (`92,160 → 173,056` tokens), lifts `C=48` throughput to **`674.1 tok/s`**, and halves concurrent long-decode KV footprint (`30.06% → 15.01%`).
- **Custom `@triton.jit` Fused RMSNorm & `torch.profiler` CUDA Breakdown**: Single-pass register-resident Triton `RMSNorm` (`D = 5120`) delivers **`7.31×–11.06×` speedup** over unfused Eager PyTorch across Hopper & Blackwell (`1.06×–1.65×` over `torch.compile`), sustaining **`2,964.2 GB/s` off-chip HBM3 bandwidth on `H100`** (**`98.0%` of HBM3 copy ceiling**, `2,504.8 → 226.4 µs` at `N=32K`), **`1,522.8 GB/s` off-chip GDDR7 bandwidth on `Blackwell`** (`2,450.5 GB/s` L2-boosted at `N=2K`), and **`235.1 GB/s` (`98.9%` copy ceiling) on `L4`**; leaf CUDA profiling (`ProfilerActivity.CUDA`) confirms the transition from Hopper `nvjet_sm90_tst` / Blackwell `cutlass` Tensor-Core GEMM (`84.1%–88.0%` in Prefill) to memory-bound `cublasGemv`/small-M linear projection (`93.8%–96.6%` at `B=1`) and `flash_fwd_splitkv` KV reads (`15.2%` at `B=32`), while Triton cuts Norm/Activation CUDA time by **`62.4%–69.7%`**.

---

## System Architecture

```mermaid
flowchart LR
    Req["Mixed Arrival Stream<br/>(Short Interactive + Heavy RAG Burst)"] --> Guard["SLO-Guard Async Proxy<br/>(src/slo_guard.py)"]
    Guard -->|"Est. Prompt <= 1024 tok<br/>Isolated Fast Semaphore"| Fast["Fast Lane<br/>(P95 TTFT: 155.8 ms)"]
    Guard -->|"Est. Prompt > 1024 tok<br/>Bounded max_heavy=2"| Heavy["Heavy Lane +<br/>Dynamic Output Cap"]
    Fast --> Engine["vLLM 0.34.0 + Qwen3-32B<br/>RTX PRO 6000 Blackwell (96GB)"]
    Heavy --> Engine
    Engine -->|"SM120 --kv-cache-dtype fp8"| Pool["1.88x KV Pool Expansion<br/>(92,160 -> 173,056 Tokens)"]
    Engine -.->|"200ms Async Poll /metrics<br/>(KV Usage & Waiting Queue)"| Guard
```

---

## 5-Second Laptop Quickstart (No GPU Required)

Want to see `SLO-Guard` route live SSE streams on your own laptop without a 96GB GPU? Run the self-contained Roofline-calibrated replay sandbox:

```bash
pip install aiohttp numpy
python src/demo_local.py
```

---

## 1. Hardware Roofline & 96GB Concurrency Scaling (`Qwen3-32B` BF16)

| Physical Metric | Measured Value | Systems Implication |
| :--- | :---: | :--- |
| **GPU Architecture** | NVIDIA RTX PRO 6000 Blackwell (`SM 12.0`, 188 SMs) | `97,887 MiB` GDDR7 (`600 W` TDP, `512-bit @ 28 Gbps`) |
| **Datasheet Theoretical Peak vs. Empirical Copy BW** | **`1,792.0 GB/s` (Spec) / `1,461.90 GB/s` (`cudaMemcpyD2D`)** | `Qwen3-32B` (`65.5 GB`) `B=1` ceiling: **`27.36 tok/s` (Spec) / `22.32 tok/s` (Copy)** |
| **PCIe Pinned Transfer Bandwidth** | **`56.90 GB/s` (H2D) / `56.56 GB/s` (D2H)** | `25.7×` slower than GDDR7 — explains CPU KV-swap latency cliff |
| **BF16 Tensor Core GEMM Peak** | **`408.67 TFLOPS`** | Empirical Roofline Ridge Point = **`279.55 FLOPs/Byte`** |
| **Observed `vLLM 0.34.0` `C=1` Decode** | **`21.19 tok/s`** (`TPOT = 47.0 ms`) | **`94.9%` of empirical copy ceiling (`77.5%` of `1,792 GB/s` datasheet MBU)** |

![Concurrency Scaling & KV/Power Profile](./figures/fig1_scaling_and_memory.png)

| Concurrency (`C`) | Total Decode Throughput (`tok/s`) | TTFT P50 (`ms`) | TTFT P95 (`ms`) | TPOT P50 (`ms`) | Peak KV Usage (`%`) | Peak GPU Power (`W`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `21.2` | `67.0` | `69.2` | `47.0` | `0.4%` | `413 W` |
| **2** | `42.2` | `119.9` | `130.1` | `46.6` | `0.8%` | `385 W` |
| **4** | `83.4` | `205.3` | `220.9` | `46.4` | `1.7%` | `413 W` |
| **8** | `159.7` | `357.0` | `385.3` | `46.7` | `3.3%` | `466 W` |
| **16** | `292.7` | `688.1` | `701.9` | `47.9` | `6.7%` | `544 W` |
| **32** | `497.9` | `867.8` | `1383.8` | `55.3` | `13.3%` | **`608 W` (TDP Knee)** |
| **48** | **`664.4` (`31.3×`)** | `2015.2` | `2015.6` | `51.8` | `20.0%` | **`610 W` (Power Bound)** |

---

## 2. Mixed-Burst Congestion & 3-Seed Ablation (`Seeds = 42, 43, 44`)

Under a high-density KV cache pool (`1,100` blocks = `17,600` KV tokens) hit by **10 bursty heavy document requests** (`~3,800` prompt tokens, `320` max output tokens) alongside **28 continuous interactive queries** (`~160` prompt tokens, **SLO: `TTFT ≤ 1.5s` & `TPOT ≤ 85ms`**):

![KV Trajectory & Per-Request TTFT](./figures/fig2_burst_kv_and_ttft_trace.png)

![3-Seed Ablation Metrics](./figures/fig3_ablation_slo_metrics.png)

| Method | Short-Query SLO Goodput (`%`) | Short TTFT P50 (`ms`) | Short TTFT P95 (`ms`) | Short TTFT P99 (`ms`) | Heavy Burst Completion (`%`) | Total Burst Drain Time (`s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Direct `vLLM` (Baseline)** | `25.0% ± 0.0%` | `2044.6 ± 196.6` | `3483.1 ± 128.2` | `3674.8 ± 215.8` | `100.0%` | `23.5 ± 0.1s` |
| **Dual-Lane Only (Ablation)** | **`100.0% ± 0.0%`** | `134.0 ± 0.2` | `157.4 ± 1.6` | `159.2 ± 1.8` | `80.0%` *(20% timeout)* | `62.0 ± 0.1s` |
| **SLO-Guard (Full Stack)** | **`100.0% ± 0.0%`** | **`135.6 ± 1.6`** | **`155.8 ± 0.8` (`22.4×` faster)** | **`158.3 ± 1.5` (`23.2×` faster)** | **`100.0%` (`0` drops)** | **`47.7 ± 0.1s` (`-23.1%` vs. Dual-Lane)** |

---

## 3. Blackwell Native `FP8` KV Cache + Gateway Two-Layer Defense

![Blackwell FP8 KV & Two-Layer Optimization](./figures/fig4_fp8_and_preemption_defense.png)

- **Hardware Layer (`--kv-cache-dtype fp8`)**: Expands allocatable KV capacity under 92% VRAM (`~23.5 GiB` free after `65.5 GB` weights) from **`92,160` to `173,056` tokens (`1.88×`)**, raising `C=48` throughput to **`674.1 tok/s`** and cutting 12-way long-decode peak KV footprint in half (`30.06% → 15.01%`).
- **Gateway Layer (`SLO-Guard`)**: Dynamically caps elastic heavy generation budgets under backlog pressure, shrinking P95 end-to-end turnaround by **`55.4%`** (`21.09s → 9.41s`).

---

## 4. Operator-Level `@triton.jit` Kernel & `torch.profiler` CUDA Breakdown

To connect macro-level Roofline curves with micro-level GPU execution on `SM 12.0` (`Triton 3.8.0`, `PyTorch 2.14.1+cu130`), `src/triton_rmsnorm_and_profiler.py` benchmarks a custom single-pass `@triton.jit` Fused `RMSNorm` (`D = 5120`, FP32 SRAM variance accumulation, BF16 I/O) and profiles a `Qwen3-32B`-geometry GQA + SwiGLU layer stack (`hidden=5120, inter=25600, 64Q/8KV`):

![Triton Fused RMSNorm & torch.profiler CUDA Breakdown](./figures/fig5_triton_and_kernel_profile.png)

| Operator / Profiling Regime | Key Empirical Measurement (96GB Blackwell) | Hardware Mechanism |
| :--- | :---: | :--- |
| **`RMSNorm` `N=1` (`3.46 µs` vs `25.28 µs`)** | **`7.31×` faster** than Eager (`1.59×` vs `compile`) | Eliminates multi-kernel launch & intermediate HBM round-trips |
| **`RMSNorm` `N=2,048` (`42.0 MB` I/O)** | **`2,450.5 GB/s`** (`7.94×` vs Eager `308.6 GB/s`) | Write-back residency inside Blackwell's **128 MB L2 cache** |
| **`RMSNorm` `N=32,768` (`671.1 MB` I/O)** | **`1,522.8 GB/s`** (`9.49×` vs Eager `160.5 GB/s`) | True off-chip **GDDR7 steady-state streaming** (`335.5 MB/tensor > 128 MB` L2) |
| **`Prefill (B=2, S=2048)` Leaf Kernels** | **`84.1%`** `cutlass` Tensor-Core GEMM / `3.3%` FlashAttn | Compute-bound dense GEMM regime (`>279.6 FLOPs/Byte`) |
| **`Decode (B=1, KV=2048, Triton)`** | **`96.6%`** `cublasGemv`/Linear (`42.55 ms` 64-layer extrap.) | Strict weight-streaming GEMV (`43.89 ms` Eager; matches `vLLM` `47.0 ms`) |
| **`Decode (B=32, KV=2048)` Leaf Kernels** | **`15.2%`** `flash_fwd_splitkv`; Norm/Elem **`-69.7%`** | Batched KV reads rise `9×`, motivating `FP8 KV` + Triton fusion |

---

## 5. v1.1 Industrial Extensions: Engine Comparison, Quantization Pareto, Speculative Decoding & PD Disaggregation

To complement single-node QoS gating with production engine/precision/disaggregation trade-offs (`src/run_industrial_suite_v1_1.py`, `src/pd_disagg_kv_bench.py`, and [`docs/pd_disaggregation_and_fp8_kv_engineering.md`](./docs/pd_disaggregation_and_fp8_kv_engineering.md)):

![Industrial Extensions v1.1](./figures/fig6_industrial_pareto_and_engines.png)

![4-Gen Roofline & H100 80GB HBM3 vs Blackwell 96GB GDDR7 Qwen3-32B Trade-Off](./figures/fig7_h100_vs_blackwell_96g.png)

| High-End Single-GPU `Qwen3-32B` Metric | **NVIDIA H100 SXM5 (`80 GB` HBM3, `700W`)** | **RTX PRO 6000 Blackwell (`96 GB` GDDR7, `600W`)** | Architectural Takeaway |
| :--- | :---: | :---: | :--- |
| **Spec vs. Empirical Copy BW (`GB/s`)** | **`3,350.0` / `3,024.35` (`90.3%`)** | `1,792.0` / `1,461.90` (`81.6%`) | 5120-bit HBM3 achieves higher sustained bus efficiency |
| **`@triton.jit` Off-Chip `RMSNorm` (`N=32K`)** | **`2,964.22 GB/s` (`98.0%` copy, `11.06×`)** | `1,522.80 GB/s` (`85.0%` spec, `9.49×`) | Near-ceiling off-chip streaming on both Hopper & Blackwell |
| **Dense Tensor-Core GEMM (`BF16` / `FP8`)** | **`786.19` / `1,434.59 TFLOPS` (`1.82×`)** | `408.67 TFLOPS` (BF16) | Hopper WGMMA (`nvjet_sm90_tst`) dominates prefill compute |
| **`C=1` Decode (`tok/s` / `TPOT P50`)** | **`39.64 tok/s` (`25.08 ms`, `77.5%` MBU)** | `21.19 tok/s` (`46.96 ms`, `77.5%` MBU) | **`1.87×` faster** single-stream decode on HBM3 |
| **`C=48` Batch Throughput & `TTFT P50`** | **`1,455.19 tok/s` (`558.0 ms`, `652 W`)** | `664.42 tok/s` (`2,015.2 ms`, `610 W`) | **`2.19×` higher** batch throughput & **`3.6×` lower** TTFT |
| **92%-VRAM KV Pool (`BF16` → `FP8 KV`)** | `37,888` → `76,800` tokens (`10.1 GiB`) | **`92,160` → `173,056` tokens (`23.5 GiB`)** | **`2.43×` BF16 / `2.25×` FP8** KV capacity on 96GB Blackwell |

1. **4-Generation Empirical Roofline & Archived Perfetto CUDA Traces (`results/cross_arch_roofline_comparison.json`, `results/exp_32b_scaling_and_kv_h100_80gb_hbm3.json`, `results/profiler_traces/*.json.gz`)**:
   - **Hopper H100 (`SM 9.0`, `80GB HBM3`, `700W` SXM5)**: `3,350.0 GB/s` datasheet peak vs. **`3,024.35 GB/s` D2D copy (`90.3%`)** and **`2,964.22 GB/s` Triton `RMSNorm` (`98.0%` of copy BW, `11.06×` vs. Eager)**; **`786.19 TFLOPS` BF16** and **`1,434.59 TFLOPS` native `FP8 e4m3fn` GEMM (`1.82×`)**; `Qwen3-32B` scales from **`39.64 tok/s` (`C=1`) to `1,455.19 tok/s` (`C=48`)** while `--kv-cache-dtype fp8` expands the tight `10.1 GiB` KV pool **`2.03×`** (`37,888 → 76,800` tokens, cutting `C=48` KV occupancy from `43.15% → 23.44%`).
   - **RTX PRO 6000 Blackwell (`SM 12.0`, `96GB GDDR7`)**: `1,792.0 GB/s` datasheet peak vs. `1,461.9 GB/s` D2D copy (`81.6%`) and `1,522.8 GB/s` Triton off-chip streaming (`85.0%` of datasheet; `2,450.5 GB/s` L2-resident), `408.67 TFLOPS` BF16, providing **`2.43×` larger BF16 KV capacity (`92,160` tokens; `173,056` with FP8 KV)** than 80GB H100.
   - **NVIDIA L4 (`SM 8.9` Ada, `24GB GDDR6`)**: `300.0 GB/s` datasheet vs. `237.75 GB/s` copy (`79.3%`) and **`235.11 GB/s` Triton `RMSNorm` (`98.9%` of copy BW, `9.01×` vs. Eager)**; native `FP8 e4m3fn` Tensor-Core GEMM reaches **`102.00 TFLOPS` (`1.72×` over `59.38 TFLOPS` BF16)**.
   - **Tesla T4 (`SM 7.5` Turing, `16GB GDDR6`)**: `320.0 GB/s` datasheet vs. `232.37 GB/s` copy (`72.6%`) and `232.60 GB/s` Triton FP16 `RMSNorm` (`8.94×` vs. Eager), `23.97 TFLOPS` FP16. Raw Perfetto traces (`h100_80gb_hbm3_*.json.gz`, `l4_24gb_*.json.gz`, `t4_16gb_*.json.gz`) are permanently archived for `ui.perfetto.dev` inspection.
2. **Clean Python 3.12.15 `vLLM 0.34.0` vs. `SGLang 1.0.0 (RadixAttention)` (`Qwen/Qwen3-8B` BF16 on `L4`, `results/exp_vllm_vs_sglang_radix.json`)**:
   - **Shared-Prefix Multi-Turn RAG (`C=16`, 32 queries)**: `vLLM (No APC)` requires `12,794.4 ms` P50 TTFT (`52.8 tok/s`); `vLLM (APC Enabled)` drops P50 TTFT **`26.1×`** to `490.3 ms` (`200.1 tok/s`); **`SGLang (RadixAttention + Overlap Scheduler)`** drops P50 TTFT **`38.4×`** to **`333.4 ms` (`32.0%` lower TTFT than `vLLM APC`)** at **`210.0 tok/s`**, and reaches **`257.4 tok/s`** on unique-prefix `C=32` batching (`-21.5%` P50 TTFT vs. `vLLM APC`).
3. **Authoritative Quantization Accuracy–Throughput Pareto (`HumanEval N=164` Full & `GSM8K N=200`, `Qwen3-8B` on `L4`, `results/exp_quantization_pareto_humaneval_gsm8k.json`)**:
   - **`BF16` (`Qwen/Qwen3-8B`)**: HumanEval **`81.10%`**, GSM8K **`93.00%`** | `C=1`: `16.40 tok/s` (`60.0 ms` TPOT) | `C=32`: `299.4 tok/s`.
   - **`Native FP8 W8A8 + FP8 KV` (`Qwen/Qwen3-8B-FP8`)**: HumanEval **`79.88%`** (`-1.22%`), GSM8K **`92.50%`** (`-0.50%`) | `C=1`: **`28.94 tok/s` (`1.76×`)** | `C=32`: **`480.5 tok/s` (`1.60×`)**.
   - **`AWQ Marlin INT4` (`Qwen/Qwen3-8B-AWQ`)**: HumanEval **`82.93%`**, GSM8K **`92.00%`** (`-1.00%`) | `C=1`: **`46.50 tok/s` (`2.84×`)** | `C=32`: **`686.7 tok/s` (`2.29×`)**.
4. **Speculative Decoding Regimes & Compute Compression (`results/exp_speculative_decoding_crossover.json`)**:
   - On high-acceptance code maintenance (`Qwen3-8B` BF16 + `ngram k=5`, measured via exact `include_usage` token counts), speculative decoding accelerates `C=1` decode by **`4.39×` (`16.65 → 73.17 tok/s`, TPOT `59.97 → 13.14 ms`)**, compressing to **`2.95×` at `C=32`** (`436.7 → 1,289.6 tok/s`) as multi-token verification pushes Tensor Cores toward the Roofline ridge; conversely, low-acceptance rewrites (`~15%` match) incur immediate `<1.0×` compute penalties (`0.98×` at `C=1` → `0.67×` at `C=32`), and eager `Qwen3-0.6B` draft execution on a fast `4B` target (`0.57×`) highlights draft kernel-launch overhead when `T_draft_launch ≈ T_target`.
5. **Prefill–Decode (PD) Disaggregated `FP8` KV Transport (`96GB Blackwell`, `src/pd_disagg_kv_bench.py`)**:
   - Compresses 36-layer `Qwen3-8B` (`2,048`-tok) KV blocks **`2.0×`** (`301.99 → 150.99 MB`, `0.99965` cosine similarity, `~4.7 ms` GPU cast+dequant), yielding **`1.60×` unthrottled (`38.9 → 24.3 ms`) to `1.98×` (`1,018.2 → 514.1 ms` at `2.4 Gbps`)** end-to-end transfer speedup, while fusing NVML + Linux `TCP_INFO` lifts 6-regime compute-vs-network bottleneck attribution from `50.0%` (latency-only) to **`100.0%`** across `180` traces.

---

## 6. Engineering Boundaries & Reproduction

- **Design Scope**: `SLO-Guard` intentionally operates as an engine-agnostic OpenAI HTTP/SSE proxy (`~1 ms` forwarding overhead) rather than patching internal scheduler C++/Python loops. Character-based token estimation keeps event-loop latency negligible; strict-schema tasks (e.g., non-truncatable JSON/code generation) should disable `max_tokens` clamping (`--disable-degradation`) and route heavy overflow to a dedicated batch replica.

```text
llm-serving-guard-96g/
├── src/
│   ├── slo_guard.py          # Async OpenAI SSE Dual-Lane + Waterline QoS reverse proxy
│   ├── demo_local.py         # Zero-GPU laptop live replay sandbox (~6s end-to-end)
│   ├── hw_roofline_probe.py  # PCIe H2D/D2H, GDDR7 BW & BF16 GEMM Roofline microbenchmark
│   ├── run_experiments.py    # Automated Qwen3-32B BF16 scaling & 3-seed ablation harness
│   ├── run_fp8_kv_study.py             # Blackwell SM120 FP8 KV capacity & footprint benchmark
│   ├── triton_rmsnorm_and_profiler.py  # Custom @triton.jit Fused RMSNorm & torch.profiler CUDA breakdown
│   ├── run_industrial_suite_v1_1.py    # Cross-arch Roofline/Perfetto, SGLang vs vLLM, Quant Pareto & SpecDecode
│   ├── pd_disagg_kv_bench.py           # PD disaggregated KV TCP/DMA transport & FP8 wire compression benchmark
│   ├── make_figures.py                 # Publication-grade 300-DPI PNG + vector PDF plot generator (Fig 1-5)
│   └── make_figures_v1_1.py            # Publication-grade plot generator for v1.1 industrial suite (Fig 6 & Fig 7)
├── docs/
│   └── pd_disaggregation_and_fp8_kv_engineering.md
├── tests/
│   └── test_slo_guard.py               # Automated unit & async SSE proxy integration suite (pytest)
├── results/                            # Verifiable JSON summaries, CSV traces & profiler_traces/*.json.gz
├── figures/                  # 300-DPI PNG and vector PDF benchmark figures
├── requirements.txt
└── LICENSE
```

```bash
# 1. Automated pytest suite + Zero-GPU local live demo + PD KV trace verification
pytest -v
python src/demo_local.py
python src/pd_disagg_kv_bench.py --verify-saved ./results/pd_disagg_fp8_kv_96g.json

# 2. Full 96GB GPU Roofline, Triton Kernel, v1.1 Industrial Suite & vLLM Qwen3-32B reproduction
python src/hw_roofline_probe.py
python src/triton_rmsnorm_and_profiler.py --out-dir ./results
python src/run_industrial_suite_v1_1.py --stage all --out-dir ./results
python src/pd_disagg_kv_bench.py --run-gpu --out-dir ./results
python src/run_experiments.py --meta-json ./model_meta.json --out-dir ./results
python src/run_fp8_kv_study.py --meta-json ./model_meta.json --out-dir ./results
python src/make_figures.py --results-dir ./results --figures-dir ./figures
python src/make_figures_v1_1.py --results-dir ./results --figures-dir ./figures
```

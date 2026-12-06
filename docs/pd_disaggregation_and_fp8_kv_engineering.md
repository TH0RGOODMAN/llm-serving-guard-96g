# Prefill–Decode (PD) Disaggregated KV-Cache Transport & Native FP8 Wire Compression (96GB Blackwell Empirical Note)

## 1. Engineering Problem Statement

In disaggregated Large Language Model (LLM) serving architectures (such as Mooncake, DistServe, and SGLang PD Disaggregation), **compute-bound Prefill** and **memory-bandwidth-bound Decode** run on separate GPU pools so long-context Prefill bursts never stall interactive `TPOT`. However, disaggregation introduces a new critical path inside **Time-to-First-Token (`TTFT`)**:

$$\text{TTFT}_{\text{PD}} = T_{\text{Prefill GPU}} + T_{\text{KV Transfer (DMA + Network)}} + T_{\text{First Decode Step}}$$

In production troubleshooting and architecture sizing, two engineering questions arise immediately:
1. **Wire Bandwidth Sizing & `FP8` Compression Gain**: For a `Qwen3-8B` (`36` layers, `32Q / 8KV` GQA, `head_dim = 128`) serving `2,048`-token RAG contexts, how large is the per-request KV payload, how much GPU latency does `BF16 → FP8 (e4m3fn) → BF16` quantization add, and what net transfer speedup does `FP8` achieve across congested vs. high-speed TCP/RDMA links?
2. **Compute vs. Network Root-Cause Attribution**: When `TTFT` spikes in a PD cluster while `/health` remains `200 OK`, passive E2E latency monitors cannot tell whether the Prefill GPU is compute-throttled or the KV transport link is congested/paused. What minimal host + kernel telemetry resolves this ambiguity?

---

## 2. Experimental Setup (`NVIDIA RTX PRO 6000 Blackwell · 96 GB GDDR7`)

- **Model & KV Footprint**: Exact 36-layer `Qwen3-8B` GQA (`BF16` weights `13.89 GB` resident on GDDR7, micro-batched prefill `3 × 2,048` tokens, active decode batch `8`).
- **Single-Request KV Payload (`2,048` tokens)**:
  - `BF16` KV tensor (`[2, 36, 1, 8, 2048, 128]`): **`301.99 MB`** (`288.0 MiB`).
  - Native `FP8` (`torch.float8_e4m3fn` + FP32 scale): **`150.99 MB`** (`2.00×` payload reduction).
- **Transport Pipeline**: `Prefill GPU -> Pinned Host DRAM -> Linux Kernel TCP Socket (SO_MAX_PACING_RATE) -> Pinned Host DRAM -> Decode GPU KV Pool`.
- **Sampled Telemetry (`180` requests across `6` controlled fault regimes)**:
  - **Service Layer**: `TTFT`, `TPOT`, `ITL P95`, `E2E`.
  - **Compute Layer (`pynvml` @ 25 Hz)**: GPU Power (`W`), SM Util (`%`), Memory-Controller Bandwidth Util (`%`), SM Clock (`MHz`).
  - **Transport Layer (Linux `getsockopt(TCP_INFO)` + Receiver Timestamps)**: Socket Goodput (`Gbps`), `TCP RTT / RTTVar (µs)`, Retransmissions, Chunk Inter-Arrival CV (`IAT_CV`).

---

## 3. Key Empirical Findings

### 3.1 `FP8` (`float8_e4m3fn`) vs. `BF16` KV Wire Compression Sweep

Quantizing real 36-layer `Qwen3-8B` KV activations into Blackwell native `float8_e4m3fn` preserves **`0.999653` cosine similarity** (`2.64%` relative L2 error) while adding only **`4.71–4.74 ms`** total GPU quantize + dequantize overhead:

| Link Capacity (`SO_MAX_PACING_RATE`) | `BF16` KV Transfer (`301.99 MB`) | `FP8` KV Transfer (`150.99 MB`) | GPU Quant + Dequant Overhead | Net Transfer Speedup | Latency Saved |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Unthrottled Loopback (`~62.2 Gbps`)** | `38.87 ms` | **`24.26 ms`** | `4.71 ms` | **`1.60×`** | `-37.6%` |
| **`16.0 Gbps` (`~2.0 GB/s`)** | `162.39 ms` | **`86.15 ms`** | `4.72 ms` | **`1.89×`** | `-47.0%` |
| **`9.6 Gbps` (`~1.2 GB/s`, Congested 10GbE)** | `263.09 ms` | **`136.50 ms`** | `4.73 ms` | **`1.93×`** | `-48.1%` |
| **`4.8 Gbps` (`~0.6 GB/s`)** | `514.92 ms` | **`262.47 ms`** | `4.74 ms` | **`1.96×`** | `-49.0%` |
| **`2.4 Gbps` (`~0.3 GB/s`)** | `1018.24 ms` | **`514.14 ms`** | `4.74 ms` | **`1.98×`** | `-49.5%` |

**Engineering Takeaway**: Whenever cross-node KV transport bandwidth falls below `50 Gbps` (e.g., standard `10G/25G` Ethernet TCP or oversubscribed leaf-spine ToR switches), the `4.7 ms` `FP8` cast cost is amortized `3×–100×` over by halving wire serialization time, approaching the ideal `2.0×` speedup (`1.89×–1.98×`).

### 3.2 Disentangling Compute Contention vs. KV Fabric Congestion (`180` Traces)

| Operating Condition (`30` reqs each) | `TTFT` P50 (`ms`) | Prefill GPU (`ms`) | KV Wire (`ms`) | `TPOT` P50 (`ms`) | GPU Power (`W`) | Mem BW Util (`%`) | KV Goodput (`Gbps`) | Chunk `IAT_CV` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Healthy Baseline** | `309.8` | `259.3` | `36.4` | `13.70` | `444.3 W` | `46.3%` | `95.1` | `0.28` |
| **Prefill/Decode SM Contention** | `499.5` | **`433.2`** | `37.4` | `29.50` | **`562.2 W`** | `37.4%` | `99.3` | `0.29` |
| **Decode GDDR7 BW Saturation** | `467.7` | `386.6` | `40.7` | **`41.18`** | `364.4 W` | **`76.1%`** | `98.0` | `0.29` |
| **KV Link Throttle (`9.6 Gbps`)** | `538.5` | `260.3` | **`263.8`** | `14.17` | `343.9 W` | `33.7%` | **`9.6`** | `0.05` |
| **KV Link Micro-Burst Stall / Jitter** | `497.6` | `260.1` | **`223.0`** | `14.17` | `355.7 W` | `34.4%` | **`11.5`** | **`26.58`** |
| **Compound (VRAM Sat. + `9.6 Gbps` Link)** | **`693.9`** | `385.1` | **`268.3`** | **`41.18`** | `336.0 W` | **`74.4%`** | **`9.6`** | `0.06` |

- **Why E2E Latency Alone Fails (`50.0%` accuracy)**: A `9.6 Gbps` KV link throttle (`TTFT = 538.5 ms`) and micro-burst pauses (`TTFT = 497.6 ms`) produce nearly the same E2E `TTFT` spike (`~500 ms`) as GPU SM contention (`499.5 ms`).
- **Why GPU NVML Alone Still Misses Compound & Burst Modes (`66.7%` accuracy)**: NVML tells whether the GPU is contended, but is blind to concurrent KV link throttling (`Compound`) and cannot separate steady link bandwidth caps (`IAT_CV = 0.05`) from PFC/retransmission micro-bursts (`IAT_CV = 26.58`).
- **NVML + Kernel `TCP_INFO` Fusion (`100.0%` on `180` traces, `100.0%` 5-fold CV)**: Combining `pynvml` (`Power`, `MemBW%`) with zero-copy socket `Goodput` and `IAT_CV` cleanly isolates Prefill compute, KV fabric throughput, KV fabric burstiness, and Decode memory saturation without modifying model weights.

---

## 4. Quick Verification Command

```bash
python src/pd_disagg_kv_bench.py --verify-saved ./results/pd_disagg_fp8_kv_96g.json
```

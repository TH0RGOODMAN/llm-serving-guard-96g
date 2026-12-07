# SLO-Guard：面向 32B 大模型推理服务的双车道流控与 KV 水位自适应降级网关（Hopper H100 80GB + Blackwell 96GB 四代真机实测）

[![CI](https://github.com/TH0RGOODMAN/llm-serving-guard-96g/actions/workflows/ci.yml/badge.svg)](https://github.com/TH0RGOODMAN/llm-serving-guard-96g/actions/workflows/ci.yml)

**[English Documentation (README.md)](./README.md) | 简体中文**

本项目针对大语言模型（LLM）高密度在线推理中典型的**混合突发队头阻塞（Head-of-Line Blocking）**与**长队列超时丢单**等服务性能可靠性退化问题，在不侵入修改底层推理引擎源码的前提下，设计并实现了兼容标准 OpenAI SSE 流式协议的轻量化异步反向代理网关 **`SLO-Guard`**（约 260 行纯异步 Python）。全套实验横跨 **NVIDIA H100 SXM5（80 GB HBM3，SM 9.0，700W）**、**NVIDIA RTX PRO 6000 Blackwell Server Edition（96 GB GDDR7，SM 12.0，600W）**、**NVIDIA L4（24 GB）** 与 **T4（16 GB）** 四代架构及非量化满血 **`Qwen/Qwen3-32B`（BF16 精度，权重约 65.5 GB）** 完成闭环验证。

---

## 核心实测结论速览

1. **跨四代架构 Roofline 第一性原理标定（`src/hw_roofline_probe.py`、`src/run_industrial_suite_v1_1.py`）**：
   - **Hopper H100（80GB HBM3，700W SXM5）**：实测显存内部拷贝上限 **`3,024.35 GB/s`**（达标称 `3,350 GB/s` 的 **`90.3%`**），BF16 / 原生 `FP8 e4m3fn` 矩阵算力达 **`786.19 / 1,434.59 TFLOPS`（`1.82×`）**，`Qwen3-32B` 在 `C=1` 达 **`39.64 tok/s`**、`C=48` 达 **`1,455.19 tok/s`**（较 96GB Blackwell 提速 **`1.87×～2.19×`**）。
   - **RTX PRO 6000 Blackwell（96GB GDDR7，600W）**：严格区分显卡规格书**标称理论峰值带宽 `1,792.0 GB/s`**（`512-bit × 28 Gbps`，对应 `Qwen3-32B` 单流极限 `27.36 tok/s`）与 **`cudaMemcpyD2D` 实测显存内部拷贝上限 `1,461.9 GB/s`**（达标称峰值 `81.6%`），主机锁页内存 PCIe 双向带宽 **`56.9 / 56.6 GB/s`**（相差 **`25.7 倍`**，量化解释 KV 跨层换出卡顿根源），BF16 矩阵峰值算力 **`408.67 TFLOPS`**（算术强度拐点 **`279.55 FLOPs/Byte`**）；`vLLM 0.34.0` 单并发（`C=1`）实测达 **`21.19 tok/s`**（占实测拷贝天花板 `22.32 tok/s` 的 **`94.9%`**、占规格书理论峰值带宽的 **`77.5%` MBU**），并发扩展至 `C=48` 时总吞吐提升 **`31.3 倍`**至 **`664.4 tok/s`**，并在 `C=32` 精准观测到 **`608W` 物理功耗墙拐点**。
2. **三组独立随机种子消融对比（`Seeds = 42, 43, 44`）**：
   - 在受限高密度 KV 池（`17,600` 词元）混跑 **10 条突发长文档请求（输入约 3,800 词元）+ 28 条交互短查询（输入约 160 词元，SLO：`TTFT ≤ 1.5s`）** 场景下：
   - **原生 `Direct vLLM`**：短查询 SLO 达标率暴跌至 **`25.0%`**，P95 首字延迟劣化至 **`3,483.1 ms`**；
   - **纯分道消融 `Dual-Lane Only`**：短查询恢复 `100%` 达标，但排在队尾的 **`20%` 重型任务排队超 45s 超时丢单**（总排空耗时 `62.0s`）；
   - **完整 `SLO-Guard`（快慢双车道隔离 + 水位/积压动态输出限长）**：短查询 P95 TTFT 压缩 **`22.4 倍`**至 **`155.8 ms`**，实现**短查询 SLO 与重型任务完成率双 `100.0%`**，且较纯静态分道将总排空耗时缩短 **`23.1%`（`62.0s → 47.7s`）**。
3. **Blackwell 原生 `FP8 KV Cache` + 网关双层协同（`src/run_fp8_kv_study.py`）**：
   - 同等 92% 显存分配率下启用 `--kv-cache-dtype fp8`，并发上下文池由 `92,160` 词元扩容 **`1.88 倍`**至 **`173,056` 词元**，`C=48` 峰值吞吐升至 **`674.1 tok/s`**，12 并发长序列解码峰值 KV 占用由 `30.06%` 精准减半至 **`15.01%`**，配合网关动态预算控制将 P95 端到端周转耗时压缩 **`55.4%`**（`21.1s → 9.4s`）。
4. **算子级 `@triton.jit` 融合核函数与 `torch.profiler` CUDA 拆解（`src/triton_rmsnorm_and_profiler.py`）**：
   - 手写单遍寄存器驻留融合算子 **Triton Fused `RMSNorm`**（`Qwen3-32B` 隐藏维 `D=5120`，`BF16`），较原生 PyTorch Eager 提速 **`7.31×～11.06×`**（较 `torch.compile` 提速 `1.06×～1.65×`），在 `H100` 片外 HBM3 稳态区实现 **`2,964.2 GB/s`**（达拷贝上限 `98.0%`），在 `Blackwell` 超出 128MB L2 缓存的 `N=32,768` 稳态区实现 **`1,522.8 GB/s`** 片外 GDDR7 有效流式带宽（`N=2,048` L2 驻留峰值达 **`2,450.5 GB/s`**）；
   - 基于 `torch.profiler` 叶子级 CUDA 核函数拆解印证：Prefill（`B=2, S=2048`）由 `cutlass` Tensor Core 稠密矩阵乘主导（**`84.1%`**）；单流 Decode（`B=1`）切换为访存受限 `cublasGemv`（64 层折算 `42.55 ms`，与 `vLLM` 实测 `47.0 ms` 高度吻合）；高并发 Decode（`B=32`）下 `flash_fwd_splitkv` 显存注意力读取占比跃升 9 倍至 **`15.2%`**，且融合算子将归一化/逐元素核耗时削减 **`62.4%～69.7%`**。

---

## 零显卡本机 5 秒交互演示

无需 GPU 环境，在任意笔记本上即可启动 Roofline 标定模拟后端与真实的 `SLOGuardProxy` 网关，现场回放长短混合 SSE 突发流量并观察分流降级指标：

```bash
pip install aiohttp numpy pytest pytest-asyncio
pytest -v
python src/demo_local.py
```

---

## 实测图表一览

- **图 1：并发吞吐/首字延迟拐点与显存功耗剖析**  
  ![图1](./figures/fig1_scaling_and_memory.png)
- **图 2：混合突发负载下实时 KV 水位轨迹与短查询队头阻塞消除**  
  ![图2](./figures/fig2_burst_kv_and_ttft_trace.png)
- **图 3：三组独立随机种子服务可靠性与尾延迟消融对比**  
  ![图3](./figures/fig3_ablation_slo_metrics.png)
- **图 4：Blackwell SM120 FP8 KV 扩容效应与双层防抢占验证**  
  ![图4](./figures/fig4_fp8_and_preemption_defense.png)
- **图 5：Triton 单遍融合 RMSNorm 带宽曲线与 `torch.profiler` Prefill/Decode 核函数拆解**  
  ![图5](./figures/fig5_triton_and_kernel_profile.png)
- **图 6（v1.1 扩展）：`vLLM` vs `SGLang (RadixAttention)`、HumanEval/GSM8K 量化帕累托、投机采样工况与 PD 分离式 `FP8` KV 跨网传输**  
  ![图6](./figures/fig6_industrial_pareto_and_engines.png)
- **图 7（四代架构与双旗舰对标）：Hopper `H100 80GB HBM3` vs Blackwell `RTX PRO 6000 96GB GDDR7` 在满血 `Qwen3-32B` 下的带宽效率、并发吞吐与 KV 容量池权衡**  
  ![图7](./figures/fig7_h100_vs_blackwell_96g.png)

---

## v1.1 工业推理扩展实测摘要（四代架构 Roofline / H100 vs Blackwell 32B 权衡 / 引擎对标 / 量化帕累托 / 投机采样 / PD 分离）

详见 `src/run_industrial_suite_v1_1.py`、`src/pd_disagg_kv_bench.py` 与工程说明 [`docs/pd_disaggregation_and_fp8_kv_engineering.md`](./docs/pd_disaggregation_and_fp8_kv_engineering.md)：

1. **四代 GPU 真机 Roofline、`H100 80GB HBM3` vs `Blackwell 96GB GDDR7` 选型边界与原生 Perfetto 火焰图归档（`results/cross_arch_roofline_comparison.json`、`results/exp_32b_scaling_and_kv_h100_80gb_hbm3.json`、`results/profiler_traces/*.json.gz`）**：
   - **`Hopper H100 80GB HBM3`（700W SXM5）**：标称 `3,350.0 GB/s`，`cudaMemcpyD2D` 实测拷贝达 **`3,024.35 GB/s`（占标称 `90.3%`，显著高于 GDDR7/GDDR6 的 `72.6%–81.6%`）**，`@triton.jit` 融合 `RMSNorm` 达 **`2,964.22 GB/s`（占拷贝上限 `98.0%`，较 Eager 提速 `11.06×`）**，BF16 GEMM **`786.19 TFLOPS`**、原生 `FP8 e4m3fn` GEMM 达 **`1,434.59 TFLOPS`（`1.82×`）**；部署 `Qwen3-32B`（`FlashAttention-3`）在 `C=1` 达 **`39.64 tok/s`**（较 96GB Blackwell 提速 **`1.87×`**，标称 MBU 同为 **`77.5%`**）、`C=48` 飙升至 **`1,455.19 tok/s`**（提速 **`2.19×`**，P50 TTFT 仅 `558.0 ms`）。但受 80GB 显存限制，92% 水位下仅剩 `10.1 GiB` 可用 KV 空间（BF16 `37,888` Tokens → 开启 `FP8 KV` 扩容 **`2.03×`** 至 `76,800` Tokens）。
   - **`Blackwell RTX PRO 6000 96GB GDDR7` vs `H100 80GB HBM3`**：96GB Blackwell 虽受 `1,461.9 GB/s` 拷贝带宽限制使单流解码为 `21.19 tok/s`，但多出的近 `16 GB` 净显存令可用 KV 池达 **`23.51 GiB`（BF16 `92,160` Tokens，为 H100 的 `2.43×`；FP8 KV 达 `173,056` Tokens，为 H100 的 `2.25×`）**，量化揭示**“低延迟/高吞吐选 HBM3 H100，超长上下文/高并发多轮状态驻留选 96GB Blackwell + FP8 KV”**的工业选型准则。永久归档 `h100_80gb_hbm3`、`l4_24gb`、`t4_16gb_gddr6` 三份原生 `.json.gz` Perfetto 追踪文件。
2. **纯净 Python 3.12 `vLLM 0.34.0` vs `SGLang 1.0.0 (RadixAttention)`（`Qwen3-8B` BF16，`L4`）**：共享长前缀多轮 RAG（`C=16`）下，`SGLang` 将 P50 首字延迟由无前缀缓存 `vLLM` 的 `12,794.4 ms` 压缩 **`38.4×`** 至 **`333.4 ms`**（较 `vLLM APC` 的 `490.3 ms` 再降 **`32.0%`**），非共享 `C=32` 批处理吞吐达 **`257.4 tok/s`**。
3. **权威数据集量化精度—吞吐帕累托（`HumanEval N=164` 全集沙箱执行 & `GSM8K N=200`，`Qwen3-8B`）**：`BF16`（`81.10%` / `93.00%`，`C=1` `16.4 tok/s`，`C=32` `299.4 tok/s`）→ 原生 `FP8 W8A8 + FP8 KV`（`79.88%` / `92.50%`，单流提速 **`1.76×`** 至 `28.9 tok/s`、`C=32` 提速 **`1.60×`** 至 `480.5 tok/s`）→ `AWQ Marlin INT4`（`82.93%` / `92.00%`，单流提速 **`2.84×`** 至 `46.5 tok/s`、`C=32` 提速 **`2.29×`** 至 `686.7 tok/s`）。
4. **投机采样（Speculative Decoding）双工况对比（`results/exp_speculative_decoding_crossover.json`）**：高接受率增量代码维护下 `Qwen3-8B + ngram(k=5)` 在 `C=1` 实现 **`4.39×`** 吞吐提速（`16.65 → 73.17 tok/s`，TPOT `59.97 → 13.14 ms`），随并发升至 `C=32` 受验证算力挤压收敛至 `2.95×`；低接受率重写场景在 `C=1..32` 陷入 `<1.0×` 冗余验证损耗（`0.98× → 0.67×`）。
5. **Prefill–Decode (PD) 分离架构 `FP8` KV 在线传输压缩（`96GB Blackwell`）**：`Qwen3-8B` 跨节点 KV 载荷减半（`301.99 → 150.99 MB`，余弦相似度 `0.99965`），端到端传输提速 **`1.60×～1.98×`**，融合 NVML + `TCP_INFO` 将 180 条轨迹六工况瓶颈归因准确率由 `50.0%` 提升至 **`100.0%`**。

---

## 工程边界说明

1. **轻量字符估算与分词权衡**：为保证网关事件循环转发开销低于 `1~2 ms`，当前采用字符长度线性折算估算输入词元数；针对高密度代码或特殊符号场景可扩展接入异步分词缓存。
2. **弹性输出与严格结构化输出区分**：动态收紧 `max_tokens` 适用于文档摘要、知识问答等弹性生成任务；对于不可截断的 JSON / 代码生成请求，建议关闭长度降级（`--disable-degradation`）并结合多副本路由将超额长请求卸载至离线批处理实例。

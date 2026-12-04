# SLO-Guard：面向 32B 大模型推理服务的双车道流控与 KV 水位自适应降级网关（96GB Blackwell 真机实测）

[![CI](https://github.com/TH0RGOODMAN/llm-serving-guard-96g/actions/workflows/ci.yml/badge.svg)](https://github.com/TH0RGOODMAN/llm-serving-guard-96g/actions/workflows/ci.yml)

**[English Documentation (README.md)](./README.md) | 简体中文**

本项目针对大语言模型（LLM）高密度在线推理中典型的**混合突发队头阻塞（Head-of-Line Blocking）**与**长队列超时丢单**等服务性能可靠性退化问题，在不侵入修改底层推理引擎源码的前提下，设计并实现了兼容标准 OpenAI SSE 流式协议的轻量化异步反向代理网关 **`SLO-Guard`**（约 260 行纯异步 Python）。全套实验基于单卡 **NVIDIA RTX PRO 6000 Blackwell Server Edition（96 GB GDDR7，SM 12.0，600W TDP）** 与非量化满血 **`Qwen/Qwen3-32B`（BF16 精度，权重约 65.5 GB）** 完成闭环验证。

---

## 核心实测结论速览

1. **Roofline 第一性原理标定（`src/hw_roofline_probe.py`）**：
   - 实测 GDDR7 显存内部读写带宽 **`1,461.9 GB/s`**，主机锁页内存 PCIe 双向带宽 **`56.9 / 56.6 GB/s`**（相差 **`25.7 倍`**，量化解释 KV 跨层换出卡顿根源），BF16 矩阵峰值算力 **`408.67 TFLOPS`**（算术强度拐点 **`279.55 FLOPs/Byte`**）。
   - 单并发（`C=1`）解码理论带宽上限为 `22.32 tok/s`，`vLLM 0.34.0` 实测达 **`21.19 tok/s`**（**模型带宽利用率 MBU = `94.9%`（约 `95%`）**）；并发扩展至 `C=48` 时总吞吐提升 **`31.3 倍`**至 **`664.4 tok/s`**，并在 `C=32` 精准观测到 **`608W` 物理功耗墙拐点**。
2. **三组独立随机种子消融对比（`Seeds = 42, 43, 44`）**：
   - 在受限高密度 KV 池（`17,600` 词元）混跑 **10 条突发长文档请求（输入约 3,800 词元）+ 28 条交互短查询（输入约 160 词元，SLO：`TTFT ≤ 1.5s`）** 场景下：
   - **原生 `Direct vLLM`**：短查询 SLO 达标率暴跌至 **`25.0%`**，P95 首字延迟劣化至 **`3,483.1 ms`**；
   - **纯分道消融 `Dual-Lane Only`**：短查询恢复 `100%` 达标，但排在队尾的 **`20%` 重型任务排队超 45s 超时丢单**（总排空耗时 `62.0s`）；
   - **完整 `SLO-Guard`（快慢双车道隔离 + 水位/积压动态输出限长）**：短查询 P95 TTFT 压缩 **`22.4 倍`**至 **`155.8 ms`**，实现**短查询 SLO 与重型任务完成率双 `100.0%`**，且较纯静态分道将总排空耗时缩短 **`23.1%`（`62.0s → 47.7s`）**。
3. **Blackwell 原生 `FP8 KV Cache` + 网关双层协同（`src/run_fp8_kv_study.py`）**：
   - 同等 92% 显存分配率下启用 `--kv-cache-dtype fp8`，并发上下文池由 `92,160` 词元扩容 **`1.88 倍`**至 **`173,056` 词元**，`C=48` 峰值吞吐升至 **`674.1 tok/s`**，12 并发长序列解码峰值 KV 占用由 `30.06%` 精准减半至 **`15.01%`**，配合网关动态预算控制将 P95 端到端周转耗时压缩 **`55.4%`**（`21.1s → 9.4s`）。
4. **算子级 `@triton.jit` 融合核函数与 `torch.profiler` CUDA 拆解（`src/triton_rmsnorm_and_profiler.py`）**：
   - 手写单遍寄存器驻留融合算子 **Triton Fused `RMSNorm`**（`Qwen3-32B` 隐藏维 `D=5120`，`BF16`），较原生 PyTorch Eager 提速 **`7.31×～10.54×`**（较 `torch.compile` 提速 `1.06×～1.65×`），在超出 128MB L2 缓存的 `N=32,768` 稳态区实现 **`1,522.8 GB/s`** 片外 GDDR7 有效流式带宽（`N=2,048` L2 驻留峰值达 **`2,450.5 GB/s`**）；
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

---

## 工程边界说明

1. **轻量字符估算与分词权衡**：为保证网关事件循环转发开销低于 `1~2 ms`，当前采用字符长度线性折算估算输入词元数；针对高密度代码或特殊符号场景可扩展接入异步分词缓存。
2. **弹性输出与严格结构化输出区分**：动态收紧 `max_tokens` 适用于文档摘要、知识问答等弹性生成任务；对于不可截断的 JSON / 代码生成请求，建议关闭长度降级（`--disable-degradation`）并结合多副本路由将超额长请求卸载至离线批处理实例。

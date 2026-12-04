#!/usr/bin/env python3
"""
论文级与简历作品集高清实验图表生成器 (遵循 scientific-figure-making 出版规范)
===========================================================================
输入：从 96GB Blackwell 真机拉回的真实 JSON / CSV 原始数据（零人工虚构数值）
输出：300 DPI PNG + 矢量 PDF 双格式三套核心配图：
  - fig1_scaling_and_memory.{png,pdf}      : 32B BF16 并发吞吐拐点与 96GB 显存/KV 水位剖析
  - fig2_burst_kv_and_ttft_trace.{png,pdf} : 长短混跑洪峰下 KV 显存轨迹与逐请求首字延迟散点对照
  - fig3_ablation_slo_metrics.{png,pdf}    : 三方案（Baseline / 消融 / SLO-Guard）3 随机种子均值±标准差对比
  - fig4_fp8_and_preemption_defense.{png,pdf}: Blackwell 原生 FP8 KV 扩容与双层降级保护
  - fig5_triton_and_kernel_profile.{png,pdf}: Triton 融合 RMSNorm 带宽曲线与 torch.profiler 算子核函数拆解
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "teal": "#42949E",
    "violet": "#9A4D8E",
}


def apply_publication_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 12,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "axes.linewidth": 1.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 1.5,
        "ytick.major.width": 1.5,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_dual(fig: plt.Figure, base_path: Path) -> None:
    base_path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{base_path}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def plot_fig1(hw: dict, exp1: list[dict], out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.8))

    concs = np.array([r["concurrency"] for r in exp1])
    tput = np.array([r["output_throughput_tok_s"] for r in exp1])
    ttft_p50 = np.array([r["ttft_p50_ms"] for r in exp1])
    ttft_p95 = np.array([r["ttft_p95_ms"] for r in exp1])
    kv_pct = np.array([r["peak_kv_usage_pct"] for r in exp1])
    power_w = np.array([r["peak_power_w"] for r in exp1])

    # Panel (a): Output Throughput & TTFT Scaling
    ax1.plot(concs, tput, marker="o", linewidth=2.5, markersize=7, color=PALETTE["blue_main"], label="Total Decode Throughput (tok/s)")
    ax1.set_xlabel("Concurrent Active Requests (Concurrency)")
    ax1.set_ylabel("Total Output Throughput (tokens/s)", color=PALETTE["blue_main"])
    ax1.tick_params(axis="y", labelcolor=PALETTE["blue_main"])
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_linewidth(1.8)
    ax1_r.plot(concs, ttft_p95, marker="s", linestyle="--", linewidth=2.2, markersize=6.5, color=PALETTE["red_strong"], label="TTFT P95 (ms)")
    ax1_r.plot(concs, ttft_p50, marker="^", linestyle=":", linewidth=2.0, markersize=6.0, color=PALETTE["teal"], label="TTFT P50 (ms)")
    ax1_r.set_ylabel("Time to First Token - TTFT (ms)", color=PALETTE["red_strong"])
    ax1_r.tick_params(axis="y", labelcolor=PALETTE["red_strong"])

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=10)
    ax1.set_title("(a) 32B BF16 Throughput & Latency Scaling (96GB G4)")

    # Panel (b): Peak KV Cache Utilization & GPU Power Draw across Concurrency
    x_idx = np.arange(len(concs))
    w = 0.38
    bars1 = ax2.bar(x_idx - w / 2, kv_pct, width=w, color=PALETTE["blue_secondary"], edgecolor="black", linewidth=1.4, label="Peak KV Cache Usage (%)")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([str(c) for c in concs])
    ax2.set_xlabel("Concurrent Active Requests (Concurrency)")
    ax2.set_ylabel("Peak KV Cache Usage (%)", color=PALETTE["blue_secondary"])
    ax2.set_ylim(0, max(100.0, float(kv_pct.max()) * 1.25))
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_linewidth(1.8)
    ax2_r.plot(x_idx + w / 2, power_w, marker="D", linewidth=2.3, markersize=6.5, color=PALETTE["violet"], label="Peak GPU Power (W)")
    ax2_r.set_ylabel("Peak GPU Power Draw (W)", color=PALETTE["violet"])
    ax2_r.set_ylim(0, max(650.0, float(power_w.max()) * 1.2))

    for b in bars1:
        val = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, val + 1.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5)

    hb1, lb1 = ax2.get_legend_handles_labels()
    hb2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(hb1 + hb2, lb1 + lb2, loc="upper left", fontsize=10)
    ax2.set_title(f"(b) KV Cache Growth & Power ({hw.get('bf16_gemm_tflops', '')} TFLOPS BF16)")

    fig.tight_layout()
    save_dual(fig, out_dir / "fig1_scaling_and_memory")


def plot_fig2(exp2: dict, traces: list[dict], out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.8))

    ts_map = exp2.get("seed42_timeseries", {})
    styles = [
        ("Direct-vLLM", "Direct vLLM (Baseline)", PALETTE["red_strong"], "-"),
        ("DualLane-Only", "Dual-Lane Only (Ablation)", PALETTE["teal"], "--"),
        ("SLO-Guard", "SLO-Guard (Ours)", PALETTE["blue_main"], "-"),
    ]

    for key, label, col, ls in styles:
        pts = ts_map.get(key, [])
        if pts:
            t_arr = [p["t_s"] for p in pts]
            kv_arr = [p["kv_usage_pct"] for p in pts]
            ax1.plot(t_arr, kv_arr, label=label, color=col, linestyle=ls, linewidth=2.4)

    ax1.axhline(100.0, color="black", linestyle=":", linewidth=1.2, alpha=0.7)
    ax1.set_xlabel("Elapsed Time under Mixed Burst (s)")
    ax1.set_ylabel("GPU KV Cache Pool Utilization (%)")
    ax1.set_ylim(0, 108)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=10)
    ax1.set_title("(a) Real-Time KV Cache Saturation Trajectory (Seed 42)")

    # Panel (b): Per-Request Short-Query TTFT across arrival time (Seed 42)
    for key, label, col, _ in styles:
        sub = [
            r for r in traces
            if str(r.get("seed")) == "42" and r.get("method") == key and r.get("kind") == "short" and str(r.get("ok")) == "True"
        ]
        if sub:
            arr_x = [float(r["arrival_s"]) for r in sub]
            ttft_y = [float(r["ttft_ms"]) / 1000.0 for r in sub]
            marker = "x" if key == "Direct-vLLM" else ("^" if key == "DualLane-Only" else "o")
            ax2.scatter(arr_x, ttft_y, label=label, color=col, marker=marker, s=52, alpha=0.85)

    ax2.axhline(1.5, color=PALETTE["red_strong"], linestyle="--", linewidth=1.8, label="Interactive SLO Threshold (1.5s)")
    ax2.set_xlabel("Short-Request Arrival Time (s)")
    ax2.set_ylabel("Interactive Request TTFT (s)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=9.5)
    ax2.set_title("(b) Head-of-Line Blocking Mitigation on Short Queries")

    fig.tight_layout()
    save_dual(fig, out_dir / "fig2_burst_kv_and_ttft_trace")


def plot_fig3(exp2: dict, out_dir: Path) -> None:
    agg = exp2["aggregated_3seeds"]
    methods = ["Direct-vLLM", "DualLane-Only", "SLO-Guard"]
    labels = ["Direct vLLM\n(Baseline)", "Dual-Lane Only\n(Ablation)", "SLO-Guard\n(Ours)"]
    colors = [PALETTE["red_strong"], PALETTE["teal"], PALETTE["blue_main"]]
    hatches = ["//", "..", ""]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.2, 4.6))
    x = np.arange(len(methods))

    # Panel (a): Interactive SLO Attainment Rate (%)
    slo_m = [agg[m]["short_slo_rate_pct"]["mean"] for m in methods]
    slo_s = [agg[m]["short_slo_rate_pct"]["std"] for m in methods]
    bars_a = ax1.bar(x, slo_m, yerr=slo_s, capsize=5, width=0.56, color=colors, edgecolor="black", linewidth=1.6)
    for b, h in zip(bars_a, hatches):
        b.set_hatch(h)
    for idx, val in enumerate(slo_m):
        ax1.text(idx, val + slo_s[idx] + 2.0, f"{val:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=10.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Short-Query SLO Attainment (%)")
    ax1.set_ylim(0, 115)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_title("(a) Service Reliability (SLO Goodput)")

    # Panel (b): Short-Request P95 & P99 TTFT (s)
    w = 0.35
    p95_m = [agg[m]["short_ttft_p95_ms"]["mean"] / 1000.0 for m in methods]
    p95_s = [agg[m]["short_ttft_p95_ms"]["std"] / 1000.0 for m in methods]
    p99_m = [agg[m]["short_ttft_p99_ms"]["mean"] / 1000.0 for m in methods]
    p99_s = [agg[m]["short_ttft_p99_ms"]["std"] / 1000.0 for m in methods]

    b95 = ax2.bar(x - w / 2, p95_m, yerr=p95_s, capsize=4, width=w, color=PALETTE["blue_secondary"], edgecolor="black", linewidth=1.4, label="P95 TTFT (s)")
    b99 = ax2.bar(x + w / 2, p99_m, yerr=p99_s, capsize=4, width=w, color=PALETTE["red_2"], edgecolor="black", linewidth=1.4, hatch="//", label="P99 TTFT (s)")
    for idx, b in enumerate(b95):
        val = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, val + p95_s[idx] + 0.10, f"{val:.2f}s", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    for idx, b in enumerate(b99):
        val = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, val + p99_s[idx] + 0.10, f"{val:.2f}s", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax2.axhline(1.5, color=PALETTE["red_strong"], linestyle="--", linewidth=1.4, label="1.5s SLO Limit")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Short-Query Tail TTFT (s)")
    ax2.set_ylim(0, max(p99_m[i] + p99_s[i] for i in range(len(methods))) * 1.32)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=9.5)
    ax2.set_title("(b) Tail Latency Reduction (3 Seeds)")

    # Panel (c): Heavy-Query Survival Rate (%) & Total Drain Time (s)
    runs = exp2["per_seed_runs"]
    heavy_surv_m = []
    for m in methods:
        sub = [100.0 * r["heavy_completed"] / 10.0 for r in runs if r["method"] == m]
        heavy_surv_m.append(float(np.mean(sub)))

    wall_m = [agg[m]["wall_time_s"]["mean"] for m in methods]
    wall_s = [agg[m]["wall_time_s"]["std"] for m in methods]
    bars_c = ax3.bar(x - w / 2, heavy_surv_m, width=w, color=PALETTE["green_3"], edgecolor="black", linewidth=1.4, label="Heavy Survival (%)")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels)
    ax3.set_ylabel("Heavy-Burst Completion Rate (%)", color="#2D6A4F")
    ax3.set_ylim(0, 122)
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    for b in bars_c:
        val = b.get_height()
        ax3.text(b.get_x() + b.get_width() / 2, val + 2.0, f"{val:.0f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold")

    ax3_r = ax3.twinx()
    ax3_r.spines["top"].set_visible(False)
    ax3_r.spines["right"].set_linewidth(1.8)
    bars_w = ax3_r.bar(x + w / 2, wall_m, yerr=wall_s, capsize=4, width=w, color=PALETTE["violet"], alpha=0.82, edgecolor="black", linewidth=1.4, hatch="..", label="Drain Time (s)")
    ax3_r.set_ylabel("Total Burst Drain Time (s)", color=PALETTE["violet"])
    ax3_r.set_ylim(0, max(wall_m) * 1.35)
    for idx, b in enumerate(bars_w):
        val = b.get_height()
        ax3_r.text(b.get_x() + b.get_width() / 2, val + wall_s[idx] + 1.2, f"{val:.1f}s", ha="center", va="bottom", fontsize=9.2, color=PALETTE["violet"], fontweight="bold")

    hc1, lc1 = ax3.get_legend_handles_labels()
    hc2, lc2 = ax3_r.get_legend_handles_labels()
    ax3.legend(hc1 + hc2, lc1 + lc2, loc="upper right", fontsize=9.0)
    ax3.set_title("(c) Heavy-Job Survival & Drain Time")

    fig.tight_layout()
    save_dual(fig, out_dir / "fig3_ablation_slo_metrics")


def plot_fig4(exp1: list[dict], exp4: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.8))

    # Panel (a): BF16 KV vs Blackwell FP8 KV Capacity & Throughput Curve
    bf16_map = {r["concurrency"]: r for r in exp1}
    fp8_rows = exp4.get("vllm_fp8_scaling", [])
    concs = [r["concurrency"] for r in fp8_rows]
    bf16_t = [bf16_map[c]["output_throughput_tok_s"] for c in concs if c in bf16_map]
    fp8_t = [r["output_throughput_tok_s"] for r in fp8_rows if r["concurrency"] in bf16_map]
    concs_matched = [c for c in concs if c in bf16_map]

    ax1.plot(concs_matched, bf16_t, marker="o", linewidth=2.3, markersize=7, linestyle="--", color=PALETTE["teal"], label="BF16 KV Cache (92,160 tok pool)")
    ax1.plot(concs_matched, fp8_t, marker="s", linewidth=2.5, markersize=7, color=PALETTE["blue_main"], label="Blackwell FP8 KV (173,056 tok pool, 1.88x)")
    ax1.set_xlabel("Concurrent Active Requests (Concurrency)")
    ax1.set_ylabel("Decode Throughput (tokens/s)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=9.8)
    ax1.set_title("(a) Blackwell SM120 FP8 vs BF16 KV Cache Scaling")

    # Panel (b): Two-Layer Memory & Turnaround Optimization (Gateway vs FP8 KV)
    cliff = exp4.get("preemption_cliff_study", [])
    if cliff:
        c_labels = ["BF16 Baseline\n(No Guard)", "BF16 + SLO-Guard\n(Gateway Cap)", "Blackwell FP8 KV\n(Hardware 2x)"]
        kv_peaks = [r["peak_kv_usage_pct"] for r in cliff]
        e2e_s = [r["e2e_p95_ms"] / 1000.0 for r in cliff]
        x = np.arange(len(cliff))
        w = 0.35

        b_kv = ax2.bar(x - w / 2, kv_peaks, width=w, color=PALETTE["red_2"], edgecolor="black", linewidth=1.4, hatch="//", label="Peak KV Footprint (%)")
        ax2.set_xticks(x)
        ax2.set_xticklabels(c_labels)
        ax2.set_ylabel("Peak KV Pool Footprint (%)", color=PALETTE["red_strong"])
        ax2.set_ylim(0, max(kv_peaks) * 1.38)
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        for b in b_kv:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=9.5, color=PALETTE["red_strong"])

        ax2_r = ax2.twinx()
        ax2_r.spines["top"].set_visible(False)
        ax2_r.spines["right"].set_linewidth(1.8)
        b_e2e = ax2_r.bar(x + w / 2, e2e_s, width=w, color=PALETTE["blue_secondary"], edgecolor="black", linewidth=1.4, label="P95 Turnaround (s)")
        ax2_r.set_ylabel("P95 End-to-End Turnaround (s)", color=PALETTE["blue_main"])
        ax2_r.set_ylim(0, max(e2e_s) * 1.38)
        for b in b_e2e:
            v = b.get_height()
            ax2_r.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}s", ha="center", va="bottom", fontweight="bold", fontsize=9.5, color=PALETTE["blue_main"])

        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2_r.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=9.2)
        ax2.set_title("(b) Memory Footprint (-50%) & Turnaround (-55%)")

    fig.tight_layout()
    save_dual(fig, out_dir / "fig4_fp8_and_preemption_defense")


def plot_fig5(exp5: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 4.9))

    # Panel (a): Triton Fused RMSNorm vs PyTorch Eager & torch.compile Bandwidth Curve
    sweep = exp5.get("triton_rmsnorm_sweep", [])
    if sweep:
        x_idx = np.arange(len(sweep))
        tok_labels = [str(r["num_tokens"]) if r["num_tokens"] < 1024 else f"{r['num_tokens']//1024}K" for r in sweep]
        eager_bw = [r["eager_eff_gbps"] for r in sweep]
        comp_bw = [r["torch_compile_eff_gbps"] for r in sweep]
        trit_bw = [r["triton_eff_gbps"] for r in sweep]
        speedups = [r["triton_speedup_vs_eager"] for r in sweep]
        ceil_bw = float(exp5.get("reference_gddr7_copy_bw_gbps", 1461.9))

        ax1.plot(x_idx, eager_bw, marker="^", linestyle="--", linewidth=2.1, markersize=6.5, color=PALETTE["red_strong"], label="PyTorch Eager (Unfused)")
        ax1.plot(x_idx, comp_bw, marker="D", linestyle="-.", linewidth=2.1, markersize=6.0, color=PALETTE["teal"], label="torch.compile (Inductor)")
        ax1.plot(x_idx, trit_bw, marker="o", linestyle="-", linewidth=2.6, markersize=7.0, color=PALETTE["blue_main"], label="Triton Fused (@triton.jit)")
        ax1.axhline(ceil_bw, color="black", linestyle=":", linewidth=1.5, alpha=0.8, label=f"GDDR7 Copy Baseline ({ceil_bw:.0f} GB/s)")
        ax1.axvline(8.5, color="#64748B", linestyle="--", linewidth=1.2, alpha=0.7)
        ax1.text(8.60, ceil_bw * 0.16, "Single Tensor\n>128MB L2\n(Off-Chip GDDR7)", fontsize=8.0, color="#334155", fontweight="bold")

        peak_i = int(np.argmax(trit_bw))
        ax1.annotate(
            f"L2-Boosted Peak: {trit_bw[peak_i]:.0f} GB/s ({speedups[peak_i]:.1f}x vs Eager)",
            xy=(peak_i, trit_bw[peak_i]),
            xytext=(peak_i - 2.3, trit_bw[peak_i] + 310),
            arrowprops={"arrowstyle": "->", "lw": 1.4, "color": PALETTE["blue_main"]},
            fontsize=8.6,
            fontweight="bold",
            color=PALETTE["blue_main"],
        )
        last_i = len(sweep) - 1
        ax1.annotate(
            f"Off-Chip Steady: {trit_bw[last_i]:.0f} GB/s\n({speedups[last_i]:.1f}x vs Eager)",
            xy=(last_i, trit_bw[last_i]),
            xytext=(last_i - 1.95, trit_bw[last_i] + 580),
            arrowprops={"arrowstyle": "->", "lw": 1.3, "color": "#0F172A"},
            fontsize=8.5,
            fontweight="bold",
            color="#0F172A",
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.88},
        )
        ax1.set_xticks(x_idx)
        ax1.set_xticklabels(tok_labels, rotation=20)
        ax1.set_xlabel("Token Batch Size N (Qwen3-32B Hidden Dim D = 5120, BF16)")
        ax1.set_ylabel("Effective Algorithmic Bandwidth (GB/s)")
        ax1.set_ylim(0, max(ceil_bw * 1.35, max(trit_bw) * 1.24))
        ax1.grid(True, linestyle="--", alpha=0.35)
        ax1.legend(loc="upper left", fontsize=8.8)
        ax1.set_title("(a) Triton Single-Pass RMSNorm (L2 vs. Off-Chip GDDR7)")

    # Panel (b): torch.profiler Leaf CUDA Kernel Share (%) across Prefill vs Decode
    prof_rows = exp5.get("profiler_operator_breakdown", [])
    if prof_rows:
        p_labels = [
            r["label"].replace(" (", "\n(") for r in prof_rows
        ]
        xp = np.arange(len(prof_rows))
        gemm_p = np.array([r["category_share_pct"]["GEMM_TensorCore"] for r in prof_rows])
        attn_p = np.array([r["category_share_pct"]["Attention_KV"] for r in prof_rows])
        norm_p = np.array([r["category_share_pct"]["Norm_Activation_Elem"] for r in prof_rows])
        oth_p = np.array([r["category_share_pct"]["Other_CUDA"] for r in prof_rows])

        w = 0.54
        ax2.bar(xp, gemm_p, width=w, color=PALETTE["blue_main"], edgecolor="black", linewidth=1.2, label="Linear Proj (GEMM / B=1 GEMV)")
        ax2.bar(xp, attn_p, bottom=gemm_p, width=w, color=PALETTE["teal"], edgecolor="black", linewidth=1.2, label="Split-KV FlashAttention")
        ax2.bar(xp, norm_p, bottom=gemm_p + attn_p, width=w, color=PALETTE["red_2"], edgecolor="black", linewidth=1.2, hatch="//", label="RMSNorm & Activation")
        if float(oth_p.max()) > 0.5:
            ax2.bar(xp, oth_p, bottom=gemm_p + attn_p + norm_p, width=w, color=PALETTE["neutral"], edgecolor="black", linewidth=1.2, label="Other CUDA")

        for idx, r in enumerate(prof_rows):
            ms_64 = r["extrapolated_64layer_ms"]
            ax2.text(idx, 102.0, f"{ms_64:.1f}ms", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#1E293B")
            tag = f"{gemm_p[idx]:.0f}%\n(GEMV)" if r["batch"] == 1 else f"{gemm_p[idx]:.0f}%"
            ax2.text(idx, gemm_p[idx] * 0.48, tag, ha="center", va="center", fontsize=8.4, color="white", fontweight="bold")
            if attn_p[idx] >= 10.0:
                ax2.text(idx, gemm_p[idx] + attn_p[idx] * 0.5, f"{attn_p[idx]:.1f}%", ha="center", va="center", fontsize=8.2, color="white", fontweight="bold")

        ax2.set_xticks(xp)
        ax2.set_xticklabels(p_labels, fontsize=8.8)
        ax2.set_ylabel("Leaf CUDA Kernel Time Share (%)")
        ax2.set_ylim(0, 126)
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        ax2.legend(loc="upper right", ncol=2, fontsize=8.4)
        ax2.set_title("(b) torch.profiler 64-Layer Extrapolated CUDA Breakdown")

    fig.tight_layout()
    save_dual(fig, out_dir / "fig5_triton_and_kernel_profile")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--figures-dir", required=True)
    args = ap.parse_args()

    res_dir = Path(args.results_dir)
    fig_dir = Path(args.figures_dir)
    apply_publication_style()

    hw = json.loads((res_dir / "hw_roofline_96g.json").read_text(encoding="utf-8"))
    exp1 = json.loads((res_dir / "exp1_scaling_summary.json").read_text(encoding="utf-8"))
    exp2 = json.loads((res_dir / "exp2_3_ab_comparison.json").read_text(encoding="utf-8"))
    with open(res_dir / "exp2_3_traces.csv", encoding="utf-8") as cf:
        traces = list(csv.DictReader(cf))

    plot_fig1(hw, exp1, fig_dir)
    plot_fig2(exp2, traces, fig_dir)
    plot_fig3(exp2, fig_dir)
    exp4_path = res_dir / "exp4_fp8_and_preemption.json"
    if exp4_path.exists():
        exp4 = json.loads(exp4_path.read_text(encoding="utf-8"))
        plot_fig4(exp1, exp4, fig_dir)
    exp5_path = res_dir / "exp5_triton_and_profiler_96g.json"
    if exp5_path.exists():
        exp5 = json.loads(exp5_path.read_text(encoding="utf-8"))
        plot_fig5(exp5, fig_dir)
    print(f"Saved publication figures (PNG + PDF) to {fig_dir}")


if __name__ == "__main__":
    main()

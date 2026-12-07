#!/usr/bin/env python3
"""
Publication-Grade Figure Generator for Industrial Serving Extensions v1.1 (`make_figures_v1_1.py`)
==================================================================================================
Follows `scientific-figure-making` house conventions (`PALETTE`, `pdf.fonttype=42`, 300-DPI PNG + PDF).
Generates `figures/fig6_industrial_pareto_and_engines.{png,pdf}` (2x2 multi-panel layout):
  (a) Engine Comparison: `vLLM (No APC)` vs `vLLM (APC)` vs `SGLang (RadixAttention)` on Shared-Prefix RAG & Batching
  (b) Quantization Accuracy-Throughput Pareto: `BF16` vs `FP8` vs `AWQ INT4` on HumanEval (N=164) & GSM8K (N=200)
  (c) Speculative Decoding Batch Crossover: `C=1..32` Throughput & Latency Speedup Curve
  (d) PD Disaggregated KV Transport: `BF16` (302 MB) vs `FP8` (151 MB) Wire Latency & `1.60x-1.98x` Speedup
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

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
        "font.size": 11.5,
        "axes.titlesize": 12.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 11.2,
        "axes.linewidth": 1.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 1.5,
        "ytick.major.width": 1.5,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def finalize_figure(fig: plt.Figure, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_base}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def render_fig6(results_dir: Path, figures_dir: Path) -> Path:
    apply_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.6))
    ax_a, ax_b, ax_c, ax_d = axes.flatten()

    # ------------------------------------------------------------------
    # Panel (a): vLLM vs SGLang (RadixAttention)
    # ------------------------------------------------------------------
    eng_p = results_dir / "exp_vllm_vs_sglang_radix.json"
    if eng_p.exists():
        eng_data: dict[str, Any] = json.loads(eng_p.read_text(encoding="utf-8"))
        engines = eng_data["engines"]
        keys = ["vllm_no_prefix_cache", "vllm_apc_enabled", "sglang_radix_attention"]
        labels = ["vLLM\n(No APC)", "vLLM\n(APC On)", "SGLang\n(RadixAttn)"]
        rag_ttft = [engines[k]["shared_prefix_rag_c16"]["ttft_p50_ms"] for k in keys if k in engines]
        rag_tput = [engines[k]["shared_prefix_rag_c16"]["output_tok_per_s"] for k in keys if k in engines]
        c32_tput = [engines[k]["unique_prefix_c32"]["output_tok_per_s"] for k in keys if k in engines]
        valid_labels = [labels[i] for i, k in enumerate(keys) if k in engines]

        x = np.arange(len(valid_labels))
        w = 0.33
        b1 = ax_a.bar(x - w / 2, rag_tput, width=w, color=PALETTE["blue_main"], edgecolor="black", linewidth=1.3, label="Shared-Prefix RAG C=16 (tok/s)")
        b2 = ax_a.bar(x + w / 2, c32_tput, width=w, color=PALETTE["teal"], edgecolor="black", linewidth=1.3, label="Unique-Prompt C=32 (tok/s)")
        ax_a.set_xticks(x)
        ax_a.set_xticklabels(valid_labels)
        ax_a.set_ylabel("Output Throughput (tokens/s)", color=PALETTE["blue_main"])
        ax_a.set_ylim(0, max(max(rag_tput), max(c32_tput)) * 1.44)
        ax_a.grid(axis="y", linestyle="--", alpha=0.32)

        ax_ar = ax_a.twinx()
        ax_ar.spines["top"].set_visible(False)
        ax_ar.spines["right"].set_linewidth(1.6)
        ax_ar.plot(x, rag_ttft, marker="D", linewidth=2.4, markersize=7, color=PALETTE["red_strong"], label="RAG P50 TTFT (ms)")
        ax_ar.set_ylabel("Shared-Prefix P50 TTFT (ms)", color=PALETTE["red_strong"])
        ax_ar.tick_params(axis="y", labelcolor=PALETTE["red_strong"])
        ax_ar.set_ylim(0, max(rag_ttft) * 1.42)

        for b in list(b1) + list(b2):
            v = b.get_height()
            ax_a.text(b.get_x() + b.get_width() / 2, v + 7, f"{v:.0f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold")
        for idx_t, t_val in enumerate(rag_ttft):
            lbl_t = f"{t_val/1000.0:.1f}s" if t_val >= 1000.0 else f"{t_val:.0f}ms"
            y_off = 550 if idx_t == 0 else 780
            ax_ar.text(
                x[idx_t],
                t_val + y_off,
                lbl_t,
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color=PALETTE["red_strong"],
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88),
            )
        h1, l1 = ax_a.get_legend_handles_labels()
        h2, l2 = ax_ar.get_legend_handles_labels()
        ax_a.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.8)
        gpu_short = eng_data.get("gpu_name", "Cloud GPU").replace("NVIDIA ", "")
        ax_a.set_title(f"(a) vLLM vs SGLang RadixAttention ({gpu_short})")

    # ------------------------------------------------------------------
    # Panel (b): Quantization Pareto (BF16 vs FP8 vs AWQ INT4)
    # ------------------------------------------------------------------
    qp_p = results_dir / "exp_quantization_pareto_humaneval_gsm8k.json"
    if qp_p.exists():
        qp_data = json.loads(qp_p.read_text(encoding="utf-8"))
        rows = qp_data["pareto_points"]
        names = [r["variant"].replace("_", "\n") for r in rows]
        he_acc = [r["humaneval_pass_at_1_pct"] for r in rows]
        gsm_acc = [r["gsm8k_exact_match_pct"] for r in rows]
        c32_tp = [r["c32_throughput_tok_per_s"] for r in rows]

        x = np.arange(len(rows))
        w = 0.34
        ba1 = ax_b.bar(x - w / 2, he_acc, width=w, color=PALETTE["blue_secondary"], edgecolor="black", linewidth=1.3, label="HumanEval Pass@1 (%, N=164)")
        ba2 = ax_b.bar(x + w / 2, gsm_acc, width=w, color=PALETTE["green_3"], edgecolor="black", linewidth=1.3, label="GSM8K Exact Match (%, N=200)")
        ax_b.set_xticks(x)
        ax_b.set_xticklabels(names, fontsize=9.8)
        ax_b.set_ylabel("Task Accuracy (%)")
        ax_b.set_ylim(0, 132.0)
        ax_b.grid(axis="y", linestyle="--", alpha=0.32)

        for b in list(ba1) + list(ba2):
            v = b.get_height()
            ax_b.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold")

        ax_br = ax_b.twinx()
        ax_br.spines["top"].set_visible(False)
        ax_br.spines["right"].set_linewidth(1.6)
        ax_br.plot(x, c32_tp, marker="s", linewidth=2.4, markersize=7, color=PALETTE["violet"], label="C=32 Throughput (tok/s)")
        ax_br.set_ylabel("C=32 Decode Throughput (tok/s)", color=PALETTE["violet"])
        ax_br.tick_params(axis="y", labelcolor=PALETTE["violet"])
        ax_br.set_ylim(0, max(c32_tp) * 1.38)

        hb1, lb1 = ax_b.get_legend_handles_labels()
        hb2, lb2 = ax_br.get_legend_handles_labels()
        ax_b.legend(hb1 + hb2, lb1 + lb2, loc="upper left", fontsize=8.9, ncol=1)
        ax_b.set_title("(b) Quantization Accuracy-Throughput Pareto (Qwen3-8B)")

    # ------------------------------------------------------------------
    # Panel (c): Speculative Decoding Speedup & Batch Scaling Regimes
    # ------------------------------------------------------------------
    sd_p = results_dir / "exp_speculative_decoding_crossover.json"
    if sd_p.exists():
        sd_data = json.loads(sd_p.read_text(encoding="utf-8"))
        base_rows = sd_data["modes"]["baseline_no_spec"]
        spec_key = next((k for k in sd_data["modes"] if k != "baseline_no_spec"), "spec_ngram_k5")
        spec_rows = sd_data["modes"][spec_key]
        cs = [r["concurrency"] for r in base_rows]
        sp_high = [s["output_tok_per_s"] / max(1e-3, b["output_tok_per_s"]) for b, s in zip(base_rows, spec_rows)]

        ax_c.plot(cs, sp_high, marker="^", linewidth=2.5, markersize=7.5, color=PALETTE["blue_main"], label="High-Accept Code Edit (Qwen3-8B, ngram k=5)")
        diag4b = sd_data.get("qwen3_4b_draft_0_6b_diagnostic", {}).get("modes", {})
        if "baseline_no_spec" in diag4b and "spec_ngram_k5" in diag4b:
            b4 = diag4b["baseline_no_spec"]
            s4 = diag4b["spec_ngram_k5"]
            sp_low = [s["output_tok_per_s"] / max(1e-3, b["output_tok_per_s"]) for b, s in zip(b4, s4)]
            ax_c.plot(cs, sp_low, marker="s", linewidth=2.3, markersize=6.8, color=PALETTE["red_strong"], label="Low-Accept Rewrite (Compute Penalty < 1.0x)")
        if "baseline_no_spec" in diag4b and "spec_draft_qwen3_0_6b_k4" in diag4b:
            b4 = diag4b["baseline_no_spec"]
            d4 = diag4b["spec_draft_qwen3_0_6b_k4"]
            sp_dr = [s["output_tok_per_s"] / max(1e-3, b["output_tok_per_s"]) for b, s in zip(b4, d4)]
            ax_c.plot(cs, sp_dr, marker="o", linestyle="--", linewidth=2.0, markersize=6.2, color=PALETTE["violet"], label="Eager 0.6B Draft -> 4B Target (Launch Overhead)")

        ax_c.axhline(1.0, color="#555555", linestyle=":", linewidth=1.6, label="1.0x Parity Threshold")
        ax_c.set_xscale("log", base=2)
        ax_c.set_xticks(cs)
        ax_c.set_xticklabels([str(c) for c in cs])
        ax_c.set_xlabel("Concurrent Requests (Batch Size / Concurrency C)")
        ax_c.set_ylabel("Throughput Speedup vs. Standard Decode (x)")
        ax_c.set_ylim(0.2, max(sp_high) * 1.24)
        ax_c.grid(True, linestyle="--", alpha=0.32)
        for cx, sy in zip(cs, sp_high):
            ax_c.text(cx, sy + 0.12, f"{sy:.2f}x", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=PALETTE["blue_main"])
        ax_c.legend(loc="upper right", fontsize=8.6)
        ax_c.set_title("(c) Speculative Decoding Regimes & Batch Compression")

    # ------------------------------------------------------------------
    # Panel (d): PD Disaggregated KV Transport (96GB Blackwell)
    # ------------------------------------------------------------------
    pd_p = results_dir / "pd_disagg_fp8_kv_96g.json"
    if pd_p.exists():
        pd_data = json.loads(pd_p.read_text(encoding="utf-8"))
        sweep = pd_data["fp8_wire_compression_sweep"]
        links = [r["link_capacity_label"] for r in sweep]
        bf16_ms = [r["bf16_kv_e2e_ms"] for r in sweep]
        fp8_ms = [r["fp8_kv_e2e_ms"] for r in sweep]
        sp = [r["speedup_ratio"] for r in sweep]

        x = np.arange(len(links))
        w = 0.31
        gap = 0.03
        bd1 = ax_d.bar(x - (w / 2 + gap), bf16_ms, width=w, color=PALETTE["red_2"], edgecolor="black", linewidth=1.3, label="BF16 KV (302.0 MB)")
        bd2 = ax_d.bar(x + (w / 2 + gap), fp8_ms, width=w, color=PALETTE["blue_main"], edgecolor="black", linewidth=1.3, label="FP8 e4m3fn KV (151.0 MB)")
        ax_d.set_xticks(x)
        ax_d.set_xticklabels(links, fontsize=9.8)
        ax_d.set_xlabel("Inter-Node KV Fabric Bandwidth")
        ax_d.set_ylabel("End-to-End KV Transfer Time (ms)")
        ax_d.set_yscale("log")
        ax_d.set_ylim(14.0, 1750.0)
        ax_d.grid(axis="y", linestyle="--", alpha=0.32)

        for i, b in enumerate(bd2):
            v = b.get_height()
            ax_d.text(
                b.get_x() + b.get_width() * 0.56,
                v * 1.13,
                f"{sp[i]:.2f}x",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color=PALETTE["blue_main"],
            )

        ax_d.legend(loc="upper left", fontsize=9.5)
        ax_d.set_title("(d) PD Disaggregated FP8 KV Wire Compression (96GB G4)")

    fig.tight_layout(pad=1.6)
    out_base = figures_dir / "fig6_industrial_pareto_and_engines"
    finalize_figure(fig, out_base)
    return out_base


def render_fig7(results_dir: Path, figures_dir: Path) -> Path | None:
    ca_p = results_dir / "cross_arch_roofline_comparison.json"
    h100_32b_p = results_dir / "exp_32b_scaling_and_kv_h100_80gb_hbm3.json"
    g4_bf16_p = results_dir / "exp1_scaling_summary.json"
    g4_fp8_p = results_dir / "exp4_fp8_and_preemption.json"
    if not (ca_p.exists() and h100_32b_p.exists() and g4_bf16_p.exists() and g4_fp8_p.exists()):
        return None

    apply_publication_style()
    ca = json.loads(ca_p.read_text(encoding="utf-8"))
    h100_32b = json.loads(h100_32b_p.read_text(encoding="utf-8"))
    g4_bf16 = json.loads(g4_bf16_p.read_text(encoding="utf-8"))
    g4_fp8 = json.loads(g4_fp8_p.read_text(encoding="utf-8"))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.2, 4.9), gridspec_kw={"width_ratios": [1.18, 1.18, 0.92]})

    # (a) 4-Generation Empirical Memory Bandwidth & @triton.jit RMSNorm Efficiency
    gpus = ca["empirical_gpus"]
    short_names = []
    for g in gpus:
        nm = g["gpu_name"]
        if "H100" in nm:
            short_names.append("Hopper H100\n(80GB HBM3)")
        elif "PRO 6000" in nm or "Blackwell" in nm:
            short_names.append("Blackwell G4\n(96GB GDDR7)")
        elif "L4" in nm:
            short_names.append("Ada L4\n(24GB GDDR6)")
        else:
            short_names.append("Turing T4\n(16GB GDDR6)")

    spec_bw = [g["datasheet_theoretical_bw_gbps"] for g in gpus]
    copy_bw = [g["empirical_copy_bw_gbps"] for g in gpus]
    tri_bw = [g["triton_rmsnorm_offchip_bw_gbps"] for g in gpus]

    x = np.arange(len(gpus))
    w = 0.26
    b_s = ax1.bar(x - w, spec_bw, width=w, color=PALETTE["neutral"], edgecolor="black", linewidth=1.2, label="Datasheet Peak (GB/s)")
    b_c = ax1.bar(x, copy_bw, width=w, color=PALETTE["blue_secondary"], edgecolor="black", linewidth=1.2, label="Empirical D2D Copy (GB/s)")
    b_t = ax1.bar(x + w, tri_bw, width=w, color=PALETTE["blue_main"], edgecolor="black", linewidth=1.2, label="@triton.jit RMSNorm (% Spec)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, fontsize=9.2)
    ax1.set_ylabel("Memory Bandwidth (GB/s)")
    ax1.set_ylim(0, max(spec_bw) * 1.28)
    ax1.grid(axis="y", linestyle="--", alpha=0.32)
    for idx, b in enumerate(b_t):
        v = b.get_height()
        pct = 100.0 * v / max(1e-3, spec_bw[idx])
        ax1.text(b.get_x() + b.get_width() / 2, v + 55, f"{v:.0f}\n({pct:.0f}%)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PALETTE["blue_main"])
    ax1.legend(loc="upper right", fontsize=8.4)
    ax1.set_title("(a) 4-Arch Roofline & Triton Bus Efficiency")

    # (b) Qwen3-32B Concurrency Scaling: H100 80GB HBM3 vs Blackwell 96GB GDDR7
    h_bf = h100_32b["bf16_scaling"]
    h_fp = h100_32b.get("fp8_scaling", [])
    ax2.plot(
        [r["concurrency"] for r in h_bf],
        [r["output_throughput_tok_s"] for r in h_bf],
        marker="o", linewidth=2.5, markersize=6.8, color=PALETTE["red_strong"],
        label="H100 80GB HBM3 (BF16 KV)",
    )
    if h_fp:
        ax2.plot(
            [r["concurrency"] for r in h_fp],
            [r["output_throughput_tok_s"] for r in h_fp],
            marker="^", linestyle="--", linewidth=2.2, markersize=6.5, color=PALETTE["violet"],
            label="H100 80GB HBM3 (FP8 KV)",
        )
    ax2.plot(
        [r["concurrency"] for r in g4_bf16],
        [r["output_throughput_tok_s"] for r in g4_bf16],
        marker="s", linewidth=2.5, markersize=6.8, color=PALETTE["blue_main"],
        label="Blackwell 96GB GDDR7 (BF16 KV)",
    )
    ax2.plot(
        [r["concurrency"] for r in g4_fp8["vllm_fp8_scaling"]],
        [r["output_throughput_tok_s"] for r in g4_fp8["vllm_fp8_scaling"]],
        marker="D", linestyle="--", linewidth=2.2, markersize=6.2, color=PALETTE["teal"],
        label="Blackwell 96GB GDDR7 (FP8 KV)",
    )
    ax2.set_xlabel("Concurrent Streams (C)")
    ax2.set_ylabel("Qwen3-32B Decode Throughput (tok/s)")
    max_tp = max(
        max(r["output_throughput_tok_s"] for r in h_bf),
        max(r["output_throughput_tok_s"] for r in (h_fp or h_bf)),
    )
    ax2.set_ylim(0, max_tp * 1.26)
    ax2.grid(True, linestyle="--", alpha=0.32)
    ax2.legend(loc="upper left", fontsize=8.3)
    ax2.set_title("(b) Qwen3-32B Throughput: HBM3 vs GDDR7")

    # (c) 92%-VRAM Allocatable KV Cache Token Pool: 80GB H100 vs 96GB Blackwell G4
    h_kv_bf = (h100_32b["bf16_kv_pool_92pct"].get("kv_cache_tokens") or 0) / 1000.0
    h_kv_fp = (h100_32b["fp8_kv_pool_92pct"].get("kv_cache_tokens") or 0) / 1000.0
    g_kv_bf = g4_fp8["bf16_kv_pool_92pct"]["kv_cache_tokens"] / 1000.0
    g_kv_fp = g4_fp8["fp8_kv_pool_92pct"]["kv_cache_tokens"] / 1000.0

    xc = np.arange(2)
    wc = 0.34
    bc1 = ax3.bar(xc - wc / 2, [h_kv_bf, g_kv_bf], width=wc, color=PALETTE["red_2"], edgecolor="black", linewidth=1.2, label="BF16 KV Pool")
    bc2 = ax3.bar(xc + wc / 2, [h_kv_fp, g_kv_fp], width=wc, color=PALETTE["green_3"], edgecolor="black", linewidth=1.2, label="FP8 KV Pool")
    ax3.set_xticks(xc)
    ax3.set_xticklabels(["H100 SXM5\n(80 GB HBM3)", "Blackwell G4\n(96 GB GDDR7)"], fontsize=9.4)
    ax3.set_ylabel("Allocatable KV Cache Capacity (K Tokens)")
    ax3.set_ylim(0, max(h_kv_fp, g_kv_fp) * 1.30)
    ax3.grid(axis="y", linestyle="--", alpha=0.32)
    for b in list(bc1) + list(bc2):
        v = b.get_height()
        ax3.text(b.get_x() + b.get_width() / 2, v + 3.0, f"{v:.1f}K", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax3.legend(loc="upper left", fontsize=8.6)
    ax3.set_title("(c) 32B KV Capacity: 80GB vs 96GB")

    fig.tight_layout(pad=1.4)
    out_base = figures_dir / "fig7_h100_vs_blackwell_96g"
    finalize_figure(fig, out_base)
    return out_base


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=str(Path(__file__).resolve().parent.parent / "results"))
    ap.add_argument("--figures-dir", default=str(Path(__file__).resolve().parent.parent / "figures"))
    args = ap.parse_args()
    rdir, fdir = Path(args.results_dir), Path(args.figures_dir)
    out6 = render_fig6(rdir, fdir)
    print(f"Saved {out6}.png and {out6}.pdf")
    out7 = render_fig7(rdir, fdir)
    if out7 is not None:
        print(f"Saved {out7}.png and {out7}.pdf")


if __name__ == "__main__":
    main()

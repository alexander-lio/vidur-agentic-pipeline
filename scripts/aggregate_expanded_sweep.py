#!/usr/bin/env python3
"""
Aggregate expanded sweep results across workloads and knob variants.

Reads per-combo summary CSVs from reports/expanded/{trace}/ and produces:
  - cross_workload_comparison.csv  — all traces side by side
  - workload_scheduler_heatmap.png — which scheduler wins per workload type
  - chunk_size_impact.png          — Sarathi p99 vs chunk_size
  - vllm_tokens_impact.png         — vLLM p99 vs max_tokens_in_batch

Usage:
    python scripts/aggregate_expanded_sweep.py --expanded-dir reports/expanded
"""

import argparse
import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS_ORDERED = [
    "llama3-8b", "llama3-70b", "llama2-7b", "llama2-70b",
    "codellama-34b", "phi-2", "internlm-20b", "qwen-72b",
]
SCHEDULERS_ORDERED = ["sarathi", "vllm", "orca"]
TRACES_ORDERED = ["conv", "code", "arxiv"]

SCHED_COLORS = {"sarathi": "#4CAF50", "vllm": "#2196F3", "orca": "#F44336"}
TRACE_COLORS = {"conv": "#2196F3", "code": "#9C27B0", "arxiv": "#FF9800"}


def load_workload_results(expanded_dir: str) -> pd.DataFrame:
    """Load all per-combo summary CSVs from reports/expanded/{trace}/{model}/{scheduler}/."""
    rows = []
    base = Path(expanded_dir)

    for trace in TRACES_ORDERED:
        trace_dir = base / trace
        if not trace_dir.exists():
            print(f"  WARNING: Missing trace dir {trace_dir}", file=sys.stderr)
            continue
        for model in MODELS_ORDERED:
            for sched in SCHEDULERS_ORDERED:
                sched_dir = trace_dir / model / sched
                if not sched_dir.exists():
                    continue
                for csv_name in ["exp1_summary.csv", "baseline_summary.csv"]:
                    csv_path = sched_dir / csv_name
                    if csv_path.exists():
                        df = pd.read_csv(csv_path)
                        df["trace"] = trace
                        df["model"] = model
                        df["scheduler"] = sched
                        rows.append(df)
                        print(f"  Loaded {trace}/{model}/{sched} ({len(df)} rows)")
                        break

    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def load_knob_results(expanded_dir: str, knob_type: str) -> pd.DataFrame:
    """Load knob sweep results (chunk_size or vllm_tokens variants)."""
    rows = []
    base = Path(expanded_dir)

    if knob_type == "chunk_size":
        pattern = re.compile(r"sarathi_chunk(\d+)")
    else:
        pattern = re.compile(r"vllm_tokens(\d+)")

    for trace in TRACES_ORDERED:
        trace_dir = base / trace
        if not trace_dir.exists():
            continue
        for model in MODELS_ORDERED:
            model_dir = trace_dir / model
            if not model_dir.exists():
                continue
            for sched_dir in sorted(model_dir.iterdir()):
                if not sched_dir.is_dir():
                    continue
                m = pattern.match(sched_dir.name)
                if not m:
                    continue
                knob_val = int(m.group(1))
                for csv_name in ["exp1_summary.csv", "baseline_summary.csv"]:
                    csv_path = sched_dir / csv_name
                    if csv_path.exists():
                        df = pd.read_csv(csv_path)
                        df["trace"] = trace
                        df["model"] = model
                        df["knob_value"] = knob_val
                        rows.append(df)
                        print(f"  Loaded {trace}/{model}/{sched_dir.name} ({len(df)} rows)")
                        break

    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def write_cross_workload_csv(df: pd.DataFrame, out_dir: str) -> None:
    """Write unified cross-workload comparison CSV."""
    cols = ["trace", "model", "scheduler", "qps", "e2e_p50", "e2e_p99",
            "throughput_rps", "ttft_p50", "ttft_p99", "gpu_busy_pct",
            "mean_batch_size"]
    cols = [c for c in cols if c in df.columns]
    out = df[cols].sort_values(["trace", "model", "scheduler", "qps"])
    path = os.path.join(out_dir, "cross_workload_comparison.csv")
    out.to_csv(path, index=False)
    print(f"\nCross-workload CSV: {path} ({len(out)} rows)")


def plot_workload_scheduler_heatmap(df: pd.DataFrame, out_dir: str) -> None:
    """Heatmap: for each (trace, model), which scheduler has lowest p99 at mid load."""
    # Use QPS=5 as representative mid-load point
    mid = df[df["qps"].between(4, 6)].copy()
    if mid.empty:
        mid = df.copy()

    traces_present = [t for t in TRACES_ORDERED if t in mid["trace"].values]
    models_present = [m for m in MODELS_ORDERED if m in mid["model"].values]
    if not traces_present or not models_present:
        print("  WARNING: Not enough data for heatmap", file=sys.stderr)
        return

    # Build matrix: best scheduler per (trace, model)
    fig, axes = plt.subplots(1, len(traces_present), figsize=(6 * len(traces_present), 6),
                             squeeze=False)

    for ti, trace in enumerate(traces_present):
        ax = axes[0, ti]
        trace_df = mid[mid["trace"] == trace]

        p99_matrix = np.full((len(models_present), len(SCHEDULERS_ORDERED)), np.nan)
        for mi, model in enumerate(models_present):
            for si, sched in enumerate(SCHEDULERS_ORDERED):
                subset = trace_df[(trace_df["model"] == model) &
                                  (trace_df["scheduler"] == sched)]
                if not subset.empty:
                    p99_matrix[mi, si] = subset["e2e_p99"].mean()

        im = ax.imshow(p99_matrix, cmap="YlOrRd", aspect="auto")
        ax.set_xticks(range(len(SCHEDULERS_ORDERED)))
        ax.set_xticklabels(SCHEDULERS_ORDERED, fontsize=10)
        ax.set_yticks(range(len(models_present)))
        ax.set_yticklabels(models_present, fontsize=9)
        ax.set_title(f"Workload: {trace}", fontsize=12)

        for mi in range(len(models_present)):
            for si in range(len(SCHEDULERS_ORDERED)):
                val = p99_matrix[mi, si]
                if not np.isnan(val):
                    color = "white" if val > np.nanmean(p99_matrix) else "black"
                    ax.text(si, mi, f"{val:.1f}", ha="center", va="center",
                            fontsize=8, color=color, fontweight="bold")

        fig.colorbar(im, ax=ax, shrink=0.8, label="p99 latency (s)")

    plt.suptitle("E2E p99 Latency by Scheduler and Workload (QPS~5)", fontsize=14)
    plt.tight_layout()
    path = os.path.join(out_dir, "workload_scheduler_heatmap.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Heatmap: {path}")


def plot_chunk_size_impact(df: pd.DataFrame, out_dir: str) -> None:
    """Plot Sarathi p99 vs chunk_size for each model."""
    if df.empty:
        print("  WARNING: No chunk_size sweep data", file=sys.stderr)
        return

    models_present = sorted(df["model"].unique())
    fig, axes = plt.subplots(1, len(models_present),
                             figsize=(5 * len(models_present), 5), squeeze=False)

    for mi, model in enumerate(models_present):
        ax = axes[0, mi]
        model_df = df[df["model"] == model]

        for knob_val in sorted(model_df["knob_value"].unique()):
            subset = model_df[model_df["knob_value"] == knob_val].sort_values("qps")
            ax.plot(subset["qps"], subset["e2e_p99"], "o-", linewidth=1.5,
                    markersize=4, label=f"chunk={knob_val}")

        ax.set_xlabel("QPS", fontsize=10)
        ax.set_ylabel("E2E p99 (s)", fontsize=10)
        ax.set_title(model, fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=0)

    plt.suptitle("Sarathi: p99 Latency vs Chunk Size", fontsize=13)
    plt.tight_layout()
    path = os.path.join(out_dir, "chunk_size_impact.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Chunk size plot: {path}")


def plot_vllm_tokens_impact(df: pd.DataFrame, out_dir: str) -> None:
    """Plot vLLM p99 vs max_tokens_in_batch for each model."""
    if df.empty:
        print("  WARNING: No vllm_tokens sweep data", file=sys.stderr)
        return

    models_present = sorted(df["model"].unique())
    fig, axes = plt.subplots(1, len(models_present),
                             figsize=(5 * len(models_present), 5), squeeze=False)

    for mi, model in enumerate(models_present):
        ax = axes[0, mi]
        model_df = df[df["model"] == model]

        for knob_val in sorted(model_df["knob_value"].unique()):
            subset = model_df[model_df["knob_value"] == knob_val].sort_values("qps")
            ax.plot(subset["qps"], subset["e2e_p99"], "o-", linewidth=1.5,
                    markersize=4, label=f"tokens={knob_val}")

        ax.set_xlabel("QPS", fontsize=10)
        ax.set_ylabel("E2E p99 (s)", fontsize=10)
        ax.set_title(model, fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=0)

    plt.suptitle("vLLM: p99 Latency vs max_tokens_in_batch", fontsize=13)
    plt.tight_layout()
    path = os.path.join(out_dir, "vllm_tokens_impact.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"vLLM tokens plot: {path}")


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate expanded sweep results across workloads and knob variants")
    parser.add_argument("--expanded-dir", required=True,
                        help="Root directory: reports/expanded/")
    args = parser.parse_args()

    if not os.path.isdir(args.expanded_dir):
        print(f"ERROR: Directory not found: {args.expanded_dir}", file=sys.stderr)
        sys.exit(1)

    out_dir = args.expanded_dir
    os.makedirs(out_dir, exist_ok=True)

    # Workload sweep results
    print("Loading workload sweep results...")
    wl_df = load_workload_results(args.expanded_dir)
    if not wl_df.empty:
        traces = wl_df["trace"].nunique()
        models = wl_df["model"].nunique()
        print(f"Loaded {len(wl_df)} rows: {traces} traces × {models} models")
        write_cross_workload_csv(wl_df, out_dir)
        plot_workload_scheduler_heatmap(wl_df, out_dir)
    else:
        print("WARNING: No workload sweep data found", file=sys.stderr)

    # Chunk size sweep
    print("\nLoading chunk_size sweep results...")
    chunk_df = load_knob_results(args.expanded_dir, "chunk_size")
    plot_chunk_size_impact(chunk_df, out_dir)

    # vLLM tokens sweep
    print("\nLoading vllm_tokens sweep results...")
    tokens_df = load_knob_results(args.expanded_dir, "vllm_tokens")
    plot_vllm_tokens_impact(tokens_df, out_dir)

    print(f"\nAll outputs written to {out_dir}/")


if __name__ == "__main__":
    main()

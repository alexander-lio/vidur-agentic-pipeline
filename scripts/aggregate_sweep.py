#!/usr/bin/env python3
"""
Aggregate all baseline sweep results across models and schedulers.

Reads per-combo summary CSVs produced by aggregate_exp1.py and produces:
  - sweep_summary.csv:     unified table with model/scheduler columns
  - saturation_qps.png:    grouped bar chart of saturation QPS per model×scheduler
  - latency_heatmap.png:   p50/p99 heatmaps at saturation QPS
  - throughput_grid.png:    2×4 grid of throughput-vs-QPS curves

Usage:
    python scripts/aggregate_sweep.py --baseline-dir reports/baseline
    python scripts/aggregate_sweep.py --baseline-dir reports/exp1_baseline --test
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS_ORDERED = [
    "llama3-8b",
    "llama3-70b",
    "llama2-7b",
    "llama2-70b",
    "codellama-34b",
    "phi-2",
    "internlm-20b",
    "qwen-72b",
]

SCHEDULERS_ORDERED = ["sarathi", "vllm", "orca"]

SCHED_COLORS = {
    "sarathi": "#4CAF50",
    "vllm":    "#2196F3",
    "orca":    "#F44336",
}


def find_saturation_qps(df: pd.DataFrame, tp_col: str = "throughput_rps",
                         qps_col: str = "qps") -> float | None:
    """Find the QPS where throughput gain drops below 10% of initial slope."""
    if len(df) < 3:
        return None
    tp = df[tp_col].values
    qps = df[qps_col].values
    gains = np.diff(tp) / np.diff(qps)
    if len(gains) == 0 or gains[0] <= 0:
        return None
    initial_slope = gains[0]
    for i, g in enumerate(gains):
        if g < 0.1 * initial_slope:
            return float(qps[i])
    return None


def load_all_summaries(baseline_dir: str, test_mode: bool = False) -> pd.DataFrame:
    """Load all per-combo summary CSVs and merge into one DataFrame."""
    rows = []
    base = Path(baseline_dir)

    if test_mode:
        # Test mode: treat baseline_dir as a single-combo exp1 directory
        # (e.g., reports/exp1_baseline with exp1_summary.csv)
        for csv_name in ["baseline_summary.csv", "exp1_summary.csv"]:
            csv_path = base / csv_name
            if csv_path.exists():
                df = pd.read_csv(csv_path)
                df["model"] = "llama3-8b"
                df["scheduler"] = "sarathi"
                rows.append(df)
                print(f"  Loaded {csv_path} ({len(df)} rows)")
                break
        if not rows:
            print(f"WARNING: No summary CSV found in {baseline_dir}", file=sys.stderr)
    else:
        for model_short in MODELS_ORDERED:
            for sched in SCHEDULERS_ORDERED:
                csv_path = base / model_short / sched / "baseline_summary.csv"
                if not csv_path.exists():
                    # Fall back to exp1_summary.csv naming
                    csv_path = base / model_short / sched / "exp1_summary.csv"
                if not csv_path.exists():
                    print(f"  WARNING: Missing {model_short}/{sched} — skipping",
                          file=sys.stderr)
                    continue
                df = pd.read_csv(csv_path)
                df["model"] = model_short
                df["scheduler"] = sched
                rows.append(df)
                print(f"  Loaded {model_short}/{sched} ({len(df)} QPS points)")

    if not rows:
        return pd.DataFrame()

    combined = pd.concat(rows, ignore_index=True)

    # Normalize column names: aggregate_exp1 uses 'qps' and 'throughput_rps'
    # but aggregate_exp2/exp4 use 'pipeline_qps' and 'pipeline_throughput'.
    # Standardize to the exp1 naming convention.
    renames = {}
    if "pipeline_qps" in combined.columns and "qps" not in combined.columns:
        renames["pipeline_qps"] = "qps"
    if "pipeline_throughput" in combined.columns and "throughput_rps" not in combined.columns:
        renames["pipeline_throughput"] = "throughput_rps"
    if renames:
        combined = combined.rename(columns=renames)

    return combined


def write_sweep_csv(df: pd.DataFrame, out_dir: str) -> None:
    """Write the unified sweep_summary.csv."""
    cols = ["model", "scheduler", "qps", "e2e_p50", "e2e_p99", "throughput_rps",
            "ttft_p50", "ttft_p99", "gpu_busy_pct", "mean_batch_size"]
    # Keep only columns that exist
    cols = [c for c in cols if c in df.columns]
    out = df[cols].sort_values(["model", "scheduler", "qps"])
    path = os.path.join(out_dir, "sweep_summary.csv")
    out.to_csv(path, index=False)
    print(f"\nSweep summary CSV saved to {path} ({len(out)} rows)")


def plot_saturation_bars(df: pd.DataFrame, out_dir: str) -> None:
    """Grouped bar chart: x=model, colors=scheduler, y=saturation QPS."""
    sat_data = []
    for model in MODELS_ORDERED:
        for sched in SCHEDULERS_ORDERED:
            subset = df[(df["model"] == model) & (df["scheduler"] == sched)]
            if subset.empty:
                continue
            subset = subset.sort_values("qps")
            sat = find_saturation_qps(subset)
            sat_data.append({"model": model, "scheduler": sched,
                             "saturation_qps": sat if sat is not None else float("nan")})

    if not sat_data:
        print("  WARNING: No saturation data to plot", file=sys.stderr)
        return

    sat_df = pd.DataFrame(sat_data)
    models_present = [m for m in MODELS_ORDERED if m in sat_df["model"].values]
    scheds_present = [s for s in SCHEDULERS_ORDERED if s in sat_df["scheduler"].values]

    if not models_present or not scheds_present:
        return

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(models_present))
    width = 0.25
    offsets = np.linspace(-width, width, len(scheds_present))

    for i, sched in enumerate(scheds_present):
        vals = []
        for model in models_present:
            row = sat_df[(sat_df["model"] == model) & (sat_df["scheduler"] == sched)]
            vals.append(row["saturation_qps"].values[0] if len(row) > 0 else float("nan"))
        bars = ax.bar(x + offsets[i], vals, width, label=sched,
                      color=SCHED_COLORS.get(sched, "gray"), alpha=0.85)
        # Annotate bars with values
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                        f"{v:.1f}", ha="center", va="bottom", fontsize=8)

    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Saturation QPS", fontsize=12)
    ax.set_title("Saturation QPS by Model and Scheduler\n"
                 "(QPS where throughput gain < 10% of initial slope)", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(models_present, rotation=30, ha="right", fontsize=10)
    ax.legend(fontsize=11)
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    path = os.path.join(out_dir, "saturation_qps.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saturation bar chart saved to {path}")


def plot_latency_heatmap(df: pd.DataFrame, out_dir: str) -> None:
    """Heatmaps of p50 and p99 at saturation QPS."""
    models_present = [m for m in MODELS_ORDERED if m in df["model"].values]
    scheds_present = [s for s in SCHEDULERS_ORDERED if s in df["scheduler"].values]

    if not models_present or not scheds_present:
        print("  WARNING: Not enough data for heatmap", file=sys.stderr)
        return

    p50_matrix = np.full((len(models_present), len(scheds_present)), np.nan)
    p99_matrix = np.full((len(models_present), len(scheds_present)), np.nan)

    for mi, model in enumerate(models_present):
        for si, sched in enumerate(scheds_present):
            subset = df[(df["model"] == model) & (df["scheduler"] == sched)]
            if subset.empty:
                continue
            subset = subset.sort_values("qps")
            sat = find_saturation_qps(subset)
            if sat is None:
                # Use the highest QPS as fallback
                row = subset.iloc[-1]
            else:
                # Find the row closest to saturation QPS
                idx = (subset["qps"] - sat).abs().idxmin()
                row = subset.loc[idx]
            p50_matrix[mi, si] = row["e2e_p50"]
            p99_matrix[mi, si] = row["e2e_p99"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    for ax, matrix, title in [
        (ax1, p50_matrix, "E2E Latency p50 (s) at Saturation"),
        (ax2, p99_matrix, "E2E Latency p99 (s) at Saturation"),
    ]:
        im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")
        ax.set_xticks(range(len(scheds_present)))
        ax.set_xticklabels(scheds_present, fontsize=11)
        ax.set_yticks(range(len(models_present)))
        ax.set_yticklabels(models_present, fontsize=10)
        ax.set_title(title, fontsize=12)

        # Annotate cells
        for mi in range(len(models_present)):
            for si in range(len(scheds_present)):
                val = matrix[mi, si]
                if not np.isnan(val):
                    color = "white" if val > np.nanmean(matrix) else "black"
                    ax.text(si, mi, f"{val:.1f}", ha="center", va="center",
                            fontsize=9, color=color, fontweight="bold")

        fig.colorbar(im, ax=ax, shrink=0.8)

    plt.suptitle("Latency at Saturation QPS by Model and Scheduler", fontsize=13)
    plt.tight_layout()
    path = os.path.join(out_dir, "latency_heatmap.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Latency heatmap saved to {path}")


def plot_throughput_grid(df: pd.DataFrame, out_dir: str) -> None:
    """2x4 grid of throughput-vs-QPS subplots, one per model."""
    models_present = [m for m in MODELS_ORDERED if m in df["model"].values]
    scheds_present = [s for s in SCHEDULERS_ORDERED if s in df["scheduler"].values]

    if not models_present:
        print("  WARNING: No models to plot throughput grid", file=sys.stderr)
        return

    nrows = 2
    ncols = 4
    fig, axes = plt.subplots(nrows, ncols, figsize=(20, 10), sharey=False)
    axes_flat = axes.flatten()

    for idx, model in enumerate(models_present):
        ax = axes_flat[idx]
        for sched in scheds_present:
            subset = df[(df["model"] == model) & (df["scheduler"] == sched)]
            if subset.empty:
                continue
            subset = subset.sort_values("qps")
            ax.plot(subset["qps"], subset["throughput_rps"], "o-",
                    color=SCHED_COLORS.get(sched, "gray"), linewidth=1.5,
                    markersize=4, label=sched)

        # Ideal line
        all_qps = df[df["model"] == model]["qps"].sort_values().unique()
        if len(all_qps) > 0:
            ax.plot(all_qps, all_qps, ":", color="gray", alpha=0.4, linewidth=1,
                    label="ideal")

        ax.set_title(model, fontsize=11)
        ax.set_xlabel("QPS", fontsize=9)
        ax.set_ylabel("Throughput (req/s)", fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=0)
        if idx == 0:
            ax.legend(fontsize=8, loc="upper left")

    # Hide unused subplots
    for idx in range(len(models_present), nrows * ncols):
        axes_flat[idx].set_visible(False)

    plt.suptitle("Throughput vs QPS by Model and Scheduler (A100)", fontsize=14)
    plt.tight_layout()
    path = os.path.join(out_dir, "throughput_grid.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Throughput grid saved to {path}")


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate all baseline sweep results across models and schedulers")
    parser.add_argument("--baseline-dir", required=True,
                        help="Root directory containing {model}/{scheduler}/ subdirs")
    parser.add_argument("--test", action="store_true",
                        help="Test mode: treat baseline-dir as a single-combo directory")
    args = parser.parse_args()

    if not os.path.isdir(args.baseline_dir):
        print(f"ERROR: Directory not found: {args.baseline_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading summaries from {args.baseline_dir}...")
    df = load_all_summaries(args.baseline_dir, test_mode=args.test)

    if df.empty:
        print("ERROR: No data loaded. Check that summary CSVs exist.", file=sys.stderr)
        sys.exit(1)

    models_found = df["model"].nunique()
    scheds_found = df["scheduler"].nunique()
    print(f"Loaded {len(df)} rows across {models_found} model(s) × {scheds_found} scheduler(s)")

    # Output goes to the baseline dir
    out_dir = args.baseline_dir
    os.makedirs(out_dir, exist_ok=True)

    write_sweep_csv(df, out_dir)
    plot_saturation_bars(df, out_dir)
    plot_latency_heatmap(df, out_dir)
    plot_throughput_grid(df, out_dir)

    print(f"\nAll outputs written to {out_dir}/")


if __name__ == "__main__":
    main()

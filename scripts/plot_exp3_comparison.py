#!/usr/bin/env python3
"""
Plot Experiment 3 scheduler comparison results.

Produces a grouped bar chart comparing p50/p99 latency, throughput,
and GPU utilization across schedulers.

Usage:
    python scripts/plot_exp3_comparison.py --report-dir reports/exp3_scheduler_cmp
"""

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def find_run_dir(base_dir: str) -> str | None:
    """Find the timestamped subdirectory Vidur creates.

    Prefers a subdir that has BOTH request_metrics.csv AND a plots/ directory,
    falling back to any subdir with request_metrics.csv if none has plots/.
    """
    base = Path(base_dir)
    if not base.exists():
        return None
    if (base / "request_metrics.csv").exists():
        return str(base)
    fallback = None
    for subdir in sorted(base.iterdir(), reverse=True):  # newest first
        if subdir.is_dir() and (subdir / "request_metrics.csv").exists():
            if (subdir / "plots").is_dir():
                return str(subdir)
            if fallback is None:
                fallback = str(subdir)
    return fallback


def load_scheduler_metrics(sched_name: str, run_base: str) -> dict | None:
    run_dir = find_run_dir(run_base)
    if run_dir is None:
        print(f"  WARNING: No results for {sched_name} at {run_base}", file=sys.stderr)
        return None

    req_df = pd.read_csv(Path(run_dir) / "request_metrics.csv")

    # Find e2e column
    e2e_col = None
    for c in req_df.columns:
        if "e2e" in c.lower() and "normalized" not in c.lower():
            e2e_col = c
            break
    if e2e_col is None:
        return None

    e2e = req_df[e2e_col].dropna()

    # Find TTFT column
    ttft_col = None
    for c in req_df.columns:
        if "prefill" in c.lower() and "e2e" in c.lower() and "normalized" not in c.lower():
            ttft_col = c
            break
    ttft = req_df[ttft_col].dropna() if ttft_col else pd.Series(dtype=float)

    # GPU utilization from plots/replica_1_stage_1_busy_time_percent.json
    gpu_busy = float("nan")
    plots_dir = Path(run_dir) / "plots"
    if plots_dir.exists():
        for f in plots_dir.glob("*busy_time_percent.json"):
            with open(f) as fh:
                stats = json.load(fh)
            for key, val in stats.items():
                if "weighted_mean" in key:
                    gpu_busy = val
                    break
            break

    # Batch size from plots/batch_size.csv
    mean_batch_size = float("nan")
    if plots_dir.exists():
        batch_csv = plots_dir / "batch_size.csv"
        if batch_csv.exists():
            batch_df = pd.read_csv(batch_csv)
            if "batch_size" in batch_df.columns:
                mean_batch_size = batch_df["batch_size"].mean()

    return {
        "scheduler": sched_name,
        "e2e_p50": e2e.quantile(0.50),
        "e2e_p99": e2e.quantile(0.99),
        "e2e_mean": e2e.mean(),
        "ttft_p50": ttft.quantile(0.50) if len(ttft) > 0 else float("nan"),
        "ttft_p99": ttft.quantile(0.99) if len(ttft) > 0 else float("nan"),
        "num_completed": len(e2e),
        "gpu_busy_pct": gpu_busy,
        "mean_batch_size": mean_batch_size,
    }


def plot_comparison(df: pd.DataFrame, report_dir: str):
    schedulers = df["scheduler"].tolist()
    x = np.arange(len(schedulers))
    width = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # E2E Latency
    ax = axes[0]
    ax.bar(x - width / 2, df["e2e_p50"], width, label="p50", color="#2196F3")
    ax.bar(x + width / 2, df["e2e_p99"], width, label="p99", color="#F44336")
    ax.set_xlabel("Scheduler")
    ax.set_ylabel("E2E Latency (seconds)")
    ax.set_title("E2E Latency Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(schedulers)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # TTFT
    ax = axes[1]
    if not df["ttft_p50"].isna().all():
        ax.bar(x - width / 2, df["ttft_p50"], width, label="p50", color="#9C27B0")
        ax.bar(x + width / 2, df["ttft_p99"], width, label="p99", color="#FF9800")
    ax.set_xlabel("Scheduler")
    ax.set_ylabel("TTFT (seconds)")
    ax.set_title("Time to First Token")
    ax.set_xticks(x)
    ax.set_xticklabels(schedulers)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # GPU Utilization
    ax = axes[2]
    colors = ["#4CAF50", "#2196F3", "#FF9800"]
    ax.bar(x, df["gpu_busy_pct"], 0.5, color=colors[: len(schedulers)])
    ax.set_xlabel("Scheduler")
    ax.set_ylabel("GPU Busy Time (%)")
    ax.set_title("GPU Utilization")
    ax.set_xticks(x)
    ax.set_xticklabels(schedulers)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)

    plt.suptitle("Experiment 3: Scheduler Comparison (3-Agent Chain at 80% Saturation)", fontsize=13)
    plt.tight_layout()
    out_path = os.path.join(report_dir, "exp3_scheduler_comparison.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Plot saved to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-dir", required=True)
    args = parser.parse_args()

    schedulers = ["sarathi", "vllm", "orca"]
    results = []
    for sched in schedulers:
        run_base = os.path.join(args.report_dir, f"sim_{sched}")
        m = load_scheduler_metrics(sched, run_base)
        if m:
            results.append(m)
            print(f"  {sched}: e2e_p50={m['e2e_p50']:.3f}s  e2e_p99={m['e2e_p99']:.3f}s  gpu={m['gpu_busy_pct']:.1f}%")

    if not results:
        print("ERROR: No results found.", file=sys.stderr)
        sys.exit(1)

    df = pd.DataFrame(results)
    csv_path = os.path.join(args.report_dir, "exp3_summary.csv")
    df.to_csv(csv_path, index=False)
    print(f"Summary CSV: {csv_path}")
    plot_comparison(df, args.report_dir)


if __name__ == "__main__":
    main()

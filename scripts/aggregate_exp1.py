#!/usr/bin/env python3
"""
Aggregate Experiment 1 results across QPS sweep runs.

Reads request_metrics.csv and batch_metrics.csv from each run directory,
computes summary statistics, writes a combined CSV, and produces plots.

Usage:
    python scripts/aggregate_exp1.py \
        --report-dir reports/exp1_baseline \
        --qps-values 0.5 1 2 3 5 8 10 15 20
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
    """Find the timestamped subdirectory Vidur creates inside the run dir.

    Prefers a subdir that has BOTH request_metrics.csv AND a plots/ directory,
    falling back to any subdir with request_metrics.csv if none has plots/.
    """
    base = Path(base_dir)
    if not base.exists():
        return None
    # First check if request_metrics.csv is directly in base_dir
    if (base / "request_metrics.csv").exists():
        return str(base)
    # Look one level deeper — prefer subdirs with plots/
    fallback = None
    for subdir in sorted(base.iterdir(), reverse=True):  # newest first
        if subdir.is_dir() and (subdir / "request_metrics.csv").exists():
            if (subdir / "plots").is_dir():
                return str(subdir)
            if fallback is None:
                fallback = str(subdir)
    return fallback


def load_utilization(run_dir: str) -> float:
    """Extract average GPU busy-time % from the utilization JSON file."""
    plots_dir = Path(run_dir) / "plots"
    if not plots_dir.exists():
        return float("nan")

    # Vidur writes plots/replica_1_stage_1_busy_time_percent.json
    for f in plots_dir.glob("*busy_time_percent.json"):
        with open(f) as fh:
            stats = json.load(fh)
        # Key is e.g. "replica_1_stage_1_busy_time_percent_weighted_mean"
        for key, val in stats.items():
            if "weighted_mean" in key:
                return val
        return float("nan")

    return float("nan")


def compute_metrics_for_run(qps: float, run_base_dir: str) -> dict | None:
    """Compute summary metrics for a single QPS run."""
    run_dir = find_run_dir(run_base_dir)
    if run_dir is None:
        print(f"  WARNING: No results found for QPS={qps} at {run_base_dir}", file=sys.stderr)
        return None

    req_csv = Path(run_dir) / "request_metrics.csv"

    req_df = pd.read_csv(req_csv)

    # E2E latency
    e2e_col = None
    for candidate in [
        "request_e2e_time",
        "Request E2E Time (sec)",
        "Request E2E Time",
    ]:
        if candidate in req_df.columns:
            e2e_col = candidate
            break
    if e2e_col is None:
        # Fall back to first column that contains 'e2e'
        for c in req_df.columns:
            if "e2e" in c.lower() and "normalized" not in c.lower():
                e2e_col = c
                break
    if e2e_col is None:
        print(f"  WARNING: Cannot find e2e latency column in {req_csv}", file=sys.stderr)
        print(f"  Columns: {list(req_df.columns)}", file=sys.stderr)
        return None

    e2e = req_df[e2e_col].dropna()

    # TTFT (prefill time e2e)
    ttft_col = None
    for candidate in [
        "prefill_time_e2e",
        "Prefill Time E2E (sec)",
        "Prefill Time E2E",
    ]:
        if candidate in req_df.columns:
            ttft_col = candidate
            break
    if ttft_col is None:
        for c in req_df.columns:
            if "prefill" in c.lower() and "e2e" in c.lower() and "normalized" not in c.lower():
                ttft_col = c
                break

    ttft = req_df[ttft_col].dropna() if ttft_col else pd.Series(dtype=float)

    num_completed = len(e2e)

    # Throughput: completed requests / total simulation wall-clock time.
    # For Exp1, all requests are independent Poisson arrivals at the given QPS.
    # The expected arrival span is num_requests / qps. The last request still
    # needs to finish, so total time ~ arrival_span + tail_latency.
    # We use the p99 e2e as a conservative estimate of when the last request finishes.
    arrival_span = num_completed / qps if qps > 0 else 1
    total_time = arrival_span + e2e.quantile(0.99)
    throughput = num_completed / total_time

    # Batch size from plots/batch_size.csv (CDF with columns: cdf, batch_size)
    mean_batch_size = float("nan")
    batch_csv = Path(run_dir) / "plots" / "batch_size.csv"
    if batch_csv.exists():
        batch_df = pd.read_csv(batch_csv)
        if "batch_size" in batch_df.columns:
            mean_batch_size = batch_df["batch_size"].mean()

    gpu_busy_pct = load_utilization(run_dir)

    return {
        "qps": qps,
        "num_completed": num_completed,
        "e2e_p50": e2e.quantile(0.50),
        "e2e_p99": e2e.quantile(0.99),
        "e2e_mean": e2e.mean(),
        "ttft_p50": ttft.quantile(0.50) if len(ttft) > 0 else float("nan"),
        "ttft_p99": ttft.quantile(0.99) if len(ttft) > 0 else float("nan"),
        "throughput_rps": throughput,
        "gpu_busy_pct": gpu_busy_pct,
        "mean_batch_size": mean_batch_size,
    }


def find_saturation_qps(df: pd.DataFrame) -> float | None:
    """Find the QPS at which throughput stops meaningfully increasing.

    Uses a simple heuristic: saturation is where throughput gain per QPS step
    drops below 10% of the initial slope.
    """
    if len(df) < 3:
        return None

    tp = df["throughput_rps"].values
    qps = df["qps"].values

    # Compute per-step throughput gain
    gains = np.diff(tp) / np.diff(qps)
    if len(gains) == 0 or gains[0] <= 0:
        return None

    initial_slope = gains[0]
    for i, g in enumerate(gains):
        if g < 0.1 * initial_slope:
            # Saturation is between qps[i] and qps[i+1]
            return float(qps[i])

    return None


def plot_results(df: pd.DataFrame, report_dir: str):
    """Create latency-vs-QPS plot with saturation line."""
    fig, ax1 = plt.subplots(figsize=(10, 6))

    color_p50 = "#2196F3"
    color_p99 = "#F44336"

    ax1.plot(df["qps"], df["e2e_p50"], "o-", color=color_p50, linewidth=2, markersize=6, label="E2E Latency p50")
    ax1.plot(df["qps"], df["e2e_p99"], "s--", color=color_p99, linewidth=2, markersize=6, label="E2E Latency p99")

    ax1.set_xlabel("Queries Per Second (QPS)", fontsize=12)
    ax1.set_ylabel("End-to-End Latency (seconds)", fontsize=12)
    ax1.set_title("Experiment 1: Baseline Latency vs QPS\n(Meta-Llama-3-8B, A100, Sarathi)", fontsize=13)

    # Saturation line
    sat_qps = find_saturation_qps(df)
    if sat_qps is not None:
        ax1.axvline(x=sat_qps, color="gray", linestyle=":", linewidth=2, alpha=0.7)
        ax1.annotate(
            f"Saturation ~{sat_qps} QPS",
            xy=(sat_qps, ax1.get_ylim()[1] * 0.9),
            fontsize=10,
            color="gray",
            ha="right",
        )

    ax1.legend(loc="upper left", fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Secondary axis: throughput
    ax2 = ax1.twinx()
    color_tp = "#4CAF50"
    ax2.plot(df["qps"], df["throughput_rps"], "^-.", color=color_tp, linewidth=1.5, markersize=5, alpha=0.7, label="Throughput (req/s)")
    ax2.set_ylabel("Throughput (requests/sec)", fontsize=12, color=color_tp)
    ax2.tick_params(axis="y", labelcolor=color_tp)
    ax2.legend(loc="upper right", fontsize=10)

    plt.tight_layout()
    out_path = os.path.join(report_dir, "exp1_latency_vs_qps.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Plot saved to {out_path}")

    # TTFT plot
    if not df["ttft_p50"].isna().all():
        fig2, ax = plt.subplots(figsize=(10, 6))
        ax.plot(df["qps"], df["ttft_p50"], "o-", color="#9C27B0", linewidth=2, markersize=6, label="TTFT p50")
        ax.plot(df["qps"], df["ttft_p99"], "s--", color="#FF9800", linewidth=2, markersize=6, label="TTFT p99")
        ax.set_xlabel("Queries Per Second (QPS)", fontsize=12)
        ax.set_ylabel("Time to First Token (seconds)", fontsize=12)
        ax.set_title("Experiment 1: TTFT vs QPS", fontsize=13)
        if sat_qps is not None:
            ax.axvline(x=sat_qps, color="gray", linestyle=":", linewidth=2, alpha=0.7)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        out_path2 = os.path.join(report_dir, "exp1_ttft_vs_qps.png")
        fig2.savefig(out_path2, dpi=150)
        plt.close(fig2)
        print(f"TTFT plot saved to {out_path2}")


def main():
    parser = argparse.ArgumentParser(description="Aggregate Experiment 1 QPS sweep results")
    parser.add_argument("--report-dir", required=True, help="Base report directory")
    parser.add_argument("--qps-values", nargs="+", type=float, required=True, help="QPS values that were swept")
    args = parser.parse_args()

    results = []
    for qps in sorted(args.qps_values):
        # Bash may create dirs as sim_qps_1 (int) or sim_qps_0.5 (float)
        # while Python float formatting gives sim_qps_1.0. Try both.
        run_base = os.path.join(args.report_dir, f"sim_qps_{qps}")
        if not os.path.exists(run_base) and qps == int(qps):
            run_base = os.path.join(args.report_dir, f"sim_qps_{int(qps)}")
        metrics = compute_metrics_for_run(qps, run_base)
        if metrics is not None:
            results.append(metrics)
            print(f"  QPS={qps:5.1f}  e2e_p50={metrics['e2e_p50']:.3f}s  e2e_p99={metrics['e2e_p99']:.3f}s  throughput={metrics['throughput_rps']:.2f} req/s")

    if not results:
        print("ERROR: No results found. Check that simulations ran correctly.", file=sys.stderr)
        sys.exit(1)

    df = pd.DataFrame(results)
    csv_path = os.path.join(args.report_dir, "exp1_summary.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSummary CSV saved to {csv_path}")

    plot_results(df, args.report_dir)


if __name__ == "__main__":
    main()

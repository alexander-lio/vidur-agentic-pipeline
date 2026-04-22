#!/usr/bin/env python3
"""
Aggregate Experiment 2 (agentic pipeline) results across QPS sweep runs.

Like aggregate_exp1.py but aware that QPS is pipeline-level (not request-level).
Each pipeline generates multiple requests (e.g. 3 for a linear chain), so
throughput and arrival span calculations must account for this.

Usage:
    python scripts/aggregate_exp2.py \
        --report-dir reports/exp2_agentic_chain \
        --qps-values 0.5 1 2 3 5 8 10 15 20 \
        --agents-per-pipeline 3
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


def load_utilization(run_dir: str) -> float:
    """Extract average GPU busy-time % from the utilization JSON file."""
    plots_dir = Path(run_dir) / "plots"
    if not plots_dir.exists():
        return float("nan")
    # Vidur writes plots/replica_1_stage_1_busy_time_percent.json
    for f in plots_dir.glob("*busy_time_percent.json"):
        with open(f) as fh:
            stats = json.load(fh)
        for key, val in stats.items():
            if "weighted_mean" in key:
                return val
        return float("nan")
    return float("nan")


def _find_column(df: pd.DataFrame, candidates: list[str], fallback_pattern: str = None) -> str | None:
    """Find a column by trying exact matches, then a substring pattern."""
    for c in candidates:
        if c in df.columns:
            return c
    if fallback_pattern:
        for c in df.columns:
            if fallback_pattern in c.lower() and "normalized" not in c.lower():
                return c
    return None


def compute_metrics_for_run(
    pipeline_qps: float,
    run_base_dir: str,
    agents_per_pipeline: int,
) -> dict | None:
    """Compute summary metrics for a single agentic QPS run."""
    run_dir = find_run_dir(run_base_dir)
    if run_dir is None:
        print(f"  WARNING: No results found for QPS={pipeline_qps} at {run_base_dir}", file=sys.stderr)
        return None

    req_csv = Path(run_dir) / "request_metrics.csv"

    req_df = pd.read_csv(req_csv)

    # E2E latency (covers ALL requests — root + child agents)
    e2e_col = _find_column(req_df, ["request_e2e_time", "Request E2E Time (sec)", "Request E2E Time"], "e2e")
    if e2e_col is None:
        print(f"  WARNING: Cannot find e2e latency column in {req_csv}", file=sys.stderr)
        print(f"  Columns: {list(req_df.columns)}", file=sys.stderr)
        return None
    e2e = req_df[e2e_col].dropna()

    # TTFT
    ttft_col = _find_column(req_df, ["prefill_time_e2e", "Prefill Time E2E (sec)", "Prefill Time E2E"])
    if ttft_col is None:
        for c in req_df.columns:
            if "prefill" in c.lower() and "e2e" in c.lower() and "normalized" not in c.lower():
                ttft_col = c
                break
    ttft = req_df[ttft_col].dropna() if ttft_col else pd.Series(dtype=float)

    num_completed = len(e2e)
    num_pipelines = num_completed / agents_per_pipeline if agents_per_pipeline > 0 else num_completed

    # Throughput: pipeline_qps determines the arrival span of root requests.
    # The arrival span for pipelines is num_pipelines / pipeline_qps.
    # Total simulation time ~ arrival_span + time for last pipeline to fully complete.
    # The last pipeline's total time is at most the sum of the per-agent e2e times
    # (in a chain), but we approximate with the p99 of ALL request e2e times.
    pipeline_arrival_span = num_pipelines / pipeline_qps if pipeline_qps > 0 else 1
    total_time = pipeline_arrival_span + e2e.quantile(0.99)

    # Pipeline throughput: completed pipelines per second
    pipeline_throughput = num_pipelines / total_time
    # Request throughput: completed requests per second
    request_throughput = num_completed / total_time

    # Batch size from plots/batch_size.csv (CDF with columns: cdf, batch_size)
    mean_batch_size = float("nan")
    batch_csv = Path(run_dir) / "plots" / "batch_size.csv"
    if batch_csv.exists():
        batch_df = pd.read_csv(batch_csv)
        if "batch_size" in batch_df.columns:
            mean_batch_size = batch_df["batch_size"].mean()

    gpu_busy_pct = load_utilization(run_dir)

    return {
        "pipeline_qps": pipeline_qps,
        "effective_request_qps": pipeline_qps * agents_per_pipeline,
        "num_completed_requests": num_completed,
        "num_completed_pipelines": int(num_pipelines),
        "e2e_p50": e2e.quantile(0.50),
        "e2e_p99": e2e.quantile(0.99),
        "e2e_mean": e2e.mean(),
        "ttft_p50": ttft.quantile(0.50) if len(ttft) > 0 else float("nan"),
        "ttft_p99": ttft.quantile(0.99) if len(ttft) > 0 else float("nan"),
        "pipeline_throughput": pipeline_throughput,
        "request_throughput": request_throughput,
        "gpu_busy_pct": gpu_busy_pct,
        "mean_batch_size": mean_batch_size,
    }


def find_saturation_qps(df: pd.DataFrame) -> float | None:
    """Find the pipeline QPS at which pipeline throughput stops increasing."""
    if len(df) < 3:
        return None
    tp = df["pipeline_throughput"].values
    qps = df["pipeline_qps"].values
    gains = np.diff(tp) / np.diff(qps)
    if len(gains) == 0 or gains[0] <= 0:
        return None
    initial_slope = gains[0]
    for i, g in enumerate(gains):
        if g < 0.1 * initial_slope:
            return float(qps[i])
    return None


def plot_results(df: pd.DataFrame, report_dir: str, agents_per_pipeline: int):
    """Create latency-vs-QPS plot with dual x-axis (pipeline QPS + effective request QPS)."""
    fig, ax1 = plt.subplots(figsize=(10, 6))

    color_p50 = "#2196F3"
    color_p99 = "#F44336"

    ax1.plot(df["pipeline_qps"], df["e2e_p50"], "o-", color=color_p50, linewidth=2, markersize=6, label="E2E Latency p50")
    ax1.plot(df["pipeline_qps"], df["e2e_p99"], "s--", color=color_p99, linewidth=2, markersize=6, label="E2E Latency p99")

    ax1.set_xlabel("Pipeline Arrival QPS", fontsize=12)
    ax1.set_ylabel("End-to-End Latency (seconds)", fontsize=12)
    ax1.set_title(
        f"Experiment 2: Agentic Chain ({agents_per_pipeline}-agent) Latency vs QPS\n"
        "(Meta-Llama-3-8B, A100, Sarathi)",
        fontsize=13,
    )

    # Secondary x-axis: effective request QPS
    ax_top = ax1.secondary_xaxis("top", functions=(
        lambda x: x * agents_per_pipeline,
        lambda x: x / agents_per_pipeline,
    ))
    ax_top.set_xlabel("Effective Request QPS", fontsize=11, color="gray")

    # Saturation line
    sat_qps = find_saturation_qps(df)
    if sat_qps is not None:
        ax1.axvline(x=sat_qps, color="gray", linestyle=":", linewidth=2, alpha=0.7)
        ax1.annotate(
            f"Saturation ~{sat_qps} pipeline QPS",
            xy=(sat_qps, ax1.get_ylim()[1] * 0.9),
            fontsize=10,
            color="gray",
            ha="right",
        )

    ax1.legend(loc="upper left", fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Secondary y-axis: pipeline throughput
    ax2 = ax1.twinx()
    color_tp = "#4CAF50"
    ax2.plot(df["pipeline_qps"], df["pipeline_throughput"], "^-.", color=color_tp, linewidth=1.5, markersize=5, alpha=0.7, label="Pipeline throughput")
    ax2.set_ylabel("Pipelines completed/sec", fontsize=12, color=color_tp)
    ax2.tick_params(axis="y", labelcolor=color_tp)
    ax2.legend(loc="upper right", fontsize=10)

    plt.tight_layout()
    out_path = os.path.join(report_dir, "exp2_latency_vs_qps.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Plot saved to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Aggregate Experiment 2 agentic QPS sweep results")
    parser.add_argument("--report-dir", required=True, help="Base report directory")
    parser.add_argument("--qps-values", nargs="+", type=float, required=True, help="Pipeline QPS values that were swept")
    parser.add_argument("--agents-per-pipeline", type=int, default=3, help="Number of agents per pipeline")
    args = parser.parse_args()

    results = []
    for qps in sorted(args.qps_values):
        run_base = os.path.join(args.report_dir, f"sim_qps_{qps}")
        if not os.path.exists(run_base) and qps == int(qps):
            run_base = os.path.join(args.report_dir, f"sim_qps_{int(qps)}")
        metrics = compute_metrics_for_run(qps, run_base, args.agents_per_pipeline)
        if metrics is not None:
            results.append(metrics)
            print(
                f"  pipe_QPS={qps:5.1f}  e2e_p50={metrics['e2e_p50']:.3f}s  "
                f"e2e_p99={metrics['e2e_p99']:.3f}s  "
                f"pipe_tp={metrics['pipeline_throughput']:.2f}/s  "
                f"req_tp={metrics['request_throughput']:.2f}/s"
            )

    if not results:
        print("ERROR: No results found. Check that simulations ran correctly.", file=sys.stderr)
        sys.exit(1)

    df = pd.DataFrame(results)
    csv_path = os.path.join(args.report_dir, "exp2_summary.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSummary CSV saved to {csv_path}")

    plot_results(df, args.report_dir, args.agents_per_pipeline)


if __name__ == "__main__":
    main()

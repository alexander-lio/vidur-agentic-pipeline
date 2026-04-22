"""
WS3: Statistical foundations for the scheduling orchestration layer.

Reads reports/baseline/sweep_summary.csv and produces all analysis
artifacts in reports/analysis/.
"""

import os
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats as sp_stats
from scipy.interpolate import interp1d

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "reports" / "baseline" / "sweep_summary.csv"
OUT = ROOT / "reports" / "analysis"
OUT.mkdir(parents=True, exist_ok=True)

# Model parameter counts (billions) — used for scaling law fit
MODEL_PARAMS_B = {
    "phi-2": 2.7,
    "llama2-7b": 7.0,
    "llama3-8b": 8.0,
    "internlm-20b": 20.0,
    "codellama-34b": 34.0,
    "llama2-70b": 70.0,
    "llama3-70b": 70.0,
    "qwen-72b": 72.0,
}


def load_data() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH)
    # Drop rows where key metrics are NaN (failed runs)
    df = df.dropna(subset=["e2e_p99", "throughput_rps"])
    return df


# ── Step 1: Saturation QPS detection ─────────────────────────────────────

def step1_saturation(df: pd.DataFrame) -> pd.DataFrame:
    """For each (model, scheduler), find the QPS where throughput plateaus
    or p99 latency exceeds 2x the p99 at QPS=0.5."""
    rows = []
    for (model, sched), g in df.groupby(["model", "scheduler"]):
        g = g.sort_values("qps")
        qps_vals = g["qps"].values
        tput_vals = g["throughput_rps"].values
        p99_vals = g["e2e_p99"].values

        # Baseline p99 at lowest QPS
        baseline_p99 = p99_vals[0]
        threshold_p99 = 2.0 * baseline_p99

        # Saturation via p99 blow-up: first QPS where p99 > 2x baseline
        sat_qps_p99 = None
        for q, p in zip(qps_vals, p99_vals):
            if p > threshold_p99:
                sat_qps_p99 = q
                break

        # Saturation via throughput plateau: first QPS where throughput gain < 5%
        sat_qps_tput = None
        for i in range(1, len(tput_vals)):
            gain = (tput_vals[i] - tput_vals[i - 1]) / max(tput_vals[i - 1], 1e-9)
            if gain < 0.05:
                sat_qps_tput = qps_vals[i]
                break

        # Take the earlier of the two signals
        candidates = [x for x in [sat_qps_p99, sat_qps_tput] if x is not None]
        sat_qps = min(candidates) if candidates else qps_vals[-1]

        max_tput = tput_vals.max()
        p99_at_sat = float(np.interp(sat_qps, qps_vals, p99_vals))

        rows.append({
            "model": model,
            "scheduler": sched,
            "saturation_qps": sat_qps,
            "max_throughput_rps": round(max_tput, 4),
            "p99_at_saturation_s": round(p99_at_sat, 2),
            "baseline_p99_s": round(baseline_p99, 2),
            "detection_method": "p99_blowup" if sat_qps_p99 and (sat_qps_tput is None or sat_qps_p99 <= sat_qps_tput) else "throughput_plateau",
        })

    sat_df = pd.DataFrame(rows)
    sat_df.to_csv(OUT / "saturation_table.csv", index=False)
    print(f"  → {OUT / 'saturation_table.csv'}")
    return sat_df


# ── Step 2: Pareto frontier analysis ─────────────────────────────────────

def step2_pareto(df: pd.DataFrame):
    """For each model, compute latency-throughput Pareto frontier across schedulers."""
    pareto_rows = []
    models = sorted(df["model"].unique())

    for model in models:
        mdf = df[df["model"] == model]
        fig, ax = plt.subplots(figsize=(8, 5))

        for sched in sorted(mdf["scheduler"].unique()):
            sdf = mdf[mdf["scheduler"] == sched].sort_values("qps")
            ax.plot(sdf["throughput_rps"], sdf["e2e_p99"], "o-", label=sched, markersize=4)

            # Annotate QPS at each point
            for _, row in sdf.iterrows():
                ax.annotate(f'{row["qps"]:.0f}', (row["throughput_rps"], row["e2e_p99"]),
                            fontsize=6, alpha=0.6)

        # Compute Pareto-optimal points across all schedulers at each QPS
        for qps_val in sorted(mdf["qps"].unique()):
            qdf = mdf[mdf["qps"] == qps_val]
            # A point is Pareto-optimal if no other has both lower p99 AND higher throughput
            for _, row in qdf.iterrows():
                dominated = False
                for _, other in qdf.iterrows():
                    if other["e2e_p99"] < row["e2e_p99"] and other["throughput_rps"] > row["throughput_rps"]:
                        dominated = True
                        break
                if not dominated:
                    pareto_rows.append({
                        "model": model,
                        "qps": qps_val,
                        "pareto_scheduler": row["scheduler"],
                        "e2e_p99": round(row["e2e_p99"], 2),
                        "throughput_rps": round(row["throughput_rps"], 4),
                    })

        ax.set_xlabel("Throughput (req/s)")
        ax.set_ylabel("E2E P99 Latency (s)")
        ax.set_title(f"Latency-Throughput Frontier: {model}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUT / f"pareto_frontier_{model}.png", dpi=150)
        plt.close(fig)

    pareto_df = pd.DataFrame(pareto_rows)

    # Summarize: which scheduler dominates at low/medium/high load per model?
    summary_rows = []
    for model in models:
        pdf = pareto_df[pareto_df["model"] == model]
        if pdf.empty:
            continue
        qps_range = pdf["qps"].max() - pdf["qps"].min()
        low_thresh = pdf["qps"].min() + qps_range / 3
        high_thresh = pdf["qps"].min() + 2 * qps_range / 3

        for label, mask in [
            ("low", pdf["qps"] <= low_thresh),
            ("medium", (pdf["qps"] > low_thresh) & (pdf["qps"] <= high_thresh)),
            ("high", pdf["qps"] > high_thresh),
        ]:
            subset = pdf[mask]
            if subset.empty:
                continue
            dominant = subset["pareto_scheduler"].mode()
            summary_rows.append({
                "model": model,
                "load_level": label,
                "dominant_scheduler": dominant.iloc[0] if len(dominant) > 0 else "mixed",
            })

    pareto_df.to_csv(OUT / "pareto_summary.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(OUT / "pareto_dominance.csv", index=False)
    print(f"  → {OUT / 'pareto_summary.csv'}")
    print(f"  → {OUT / 'pareto_dominance.csv'}")
    print(f"  → pareto_frontier_*.png ({len(models)} plots)")
    return pareto_df


# ── Step 3: GPU efficiency metric ────────────────────────────────────────

def step3_gpu_efficiency(df: pd.DataFrame):
    """Compute efficiency = throughput_rps / (gpu_busy_pct / 100)."""
    df = df.copy()
    df["gpu_efficiency"] = df["throughput_rps"] / (df["gpu_busy_pct"] / 100.0)

    # Heatmap: model × scheduler, averaged across QPS
    pivot = df.groupby(["model", "scheduler"])["gpu_efficiency"].mean().unstack()

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="YlOrRd", ax=ax)
    ax.set_title("Mean GPU Efficiency (throughput / GPU utilization fraction)")
    fig.tight_layout()
    fig.savefig(OUT / "gpu_efficiency_heatmap.png", dpi=150)
    plt.close(fig)
    print(f"  → {OUT / 'gpu_efficiency_heatmap.png'}")


# ── Step 4: Batch size vs latency correlation ────────────────────────────

def step4_batch_latency(df: pd.DataFrame):
    """Pearson correlation between mean_batch_size and e2e_p99 per scheduler."""
    corr_rows = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    schedulers = sorted(df["scheduler"].unique())

    for i, sched in enumerate(schedulers):
        sdf = df[df["scheduler"] == sched].dropna(subset=["mean_batch_size", "e2e_p99"])
        if len(sdf) < 3:
            continue
        r, p = sp_stats.pearsonr(sdf["mean_batch_size"], sdf["e2e_p99"])
        corr_rows.append({
            "scheduler": sched,
            "pearson_r": round(r, 4),
            "p_value": round(p, 6),
            "n_points": len(sdf),
            "interpretation": "strong positive" if r > 0.5 else "weak/none" if abs(r) < 0.3 else "moderate",
        })

        ax = axes[i]
        for model in sorted(sdf["model"].unique()):
            msdf = sdf[sdf["model"] == model]
            ax.scatter(msdf["mean_batch_size"], msdf["e2e_p99"], label=model, s=15, alpha=0.7)
        ax.set_xlabel("Mean Batch Size")
        if i == 0:
            ax.set_ylabel("E2E P99 Latency (s)")
        ax.set_title(f"{sched} (r={r:.2f})")
        ax.legend(fontsize=6, ncol=2)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Batch Size vs P99 Latency by Scheduler")
    fig.tight_layout()
    fig.savefig(OUT / "batch_vs_latency_scatter.png", dpi=150)
    plt.close(fig)

    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(OUT / "batch_latency_correlation.csv", index=False)
    print(f"  → {OUT / 'batch_latency_correlation.csv'}")
    print(f"  → {OUT / 'batch_vs_latency_scatter.png'}")


# ── Step 5: Scheduling decision rules ────────────────────────────────────

def step5_decision_rules(df: pd.DataFrame, sat_df: pd.DataFrame):
    """Build an interpolation-based scheduler selector and write it to
    src/analysis/scheduler_selector.py.

    NOTE: WS4 creates src/orchestration/scheduler_selector.py with the full
    orchestration class. This file contains the analysis-derived decision
    logic and interpolation helpers that WS4 can import.
    """
    # Build the lookup dict for the function
    sat_lookup = {}
    for _, row in sat_df.iterrows():
        sat_lookup.setdefault(row["model"], {})[row["scheduler"]] = row["saturation_qps"]

    # Determine large models (>= 34B)
    large_models = [m for m, p in MODEL_PARAMS_B.items() if p >= 34]

    # Test the decision logic on a grid
    test_rows = []
    for model in sorted(df["model"].unique()):
        for qps in [0.5, 1, 2, 3, 5, 8, 10, 15, 20]:
            result = _select_scheduler(df, sat_lookup, model, qps, p99_sla=30.0)
            if result:
                test_rows.append(result)

    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(OUT / "decision_rules_validation.csv", index=False)
    print(f"  → {OUT / 'decision_rules_validation.csv'}")

    # Write the standalone selector module
    _write_selector_module(sat_lookup)


def _select_scheduler(df: pd.DataFrame, sat_lookup: dict,
                      model: str, qps: float, p99_sla: float) -> dict | None:
    """Core decision logic: given model, QPS, SLA → best scheduler."""
    model_params = MODEL_PARAMS_B.get(model, 0)
    schedulers = df[df["model"] == model]["scheduler"].unique()

    best = None
    for sched in schedulers:
        sdf = df[(df["model"] == model) & (df["scheduler"] == sched)].sort_values("qps")
        if len(sdf) < 2:
            continue
        # Interpolate p99 and throughput at the requested QPS
        qps_vals = sdf["qps"].values
        p99_vals = sdf["e2e_p99"].values
        tput_vals = sdf["throughput_rps"].values

        pred_p99 = float(np.interp(qps, qps_vals, p99_vals))
        pred_tput = float(np.interp(qps, qps_vals, tput_vals))

        sat_qps = sat_lookup.get(model, {}).get(sched, qps_vals[-1])
        meets_sla = pred_p99 <= p99_sla

        candidate = {
            "model": model,
            "qps": qps,
            "p99_sla": p99_sla,
            "scheduler": sched,
            "predicted_p99": round(pred_p99, 2),
            "predicted_throughput": round(pred_tput, 4),
            "meets_sla": meets_sla,
            "saturation_qps": sat_qps,
        }

        if best is None:
            best = candidate
        elif meets_sla and not best["meets_sla"]:
            best = candidate
        elif meets_sla == best["meets_sla"]:
            # Among SLA-meeting options, prefer lower p99
            if pred_p99 < best["predicted_p99"]:
                best = candidate

    if best:
        # Add reasoning
        if best["meets_sla"]:
            best["reason"] = f"lowest p99 ({best['predicted_p99']:.1f}s) within SLA"
        else:
            best["reason"] = f"best available (no scheduler meets {p99_sla}s SLA)"
        best["confidence"] = "high" if qps <= best["saturation_qps"] else "low"
    return best


def _write_selector_module(sat_lookup: dict):
    """Write the standalone scheduler selector to src/analysis/."""
    module_path = ROOT / "src" / "analysis" / "scheduler_selector.py"
    code = '''"""
Analysis-derived scheduler selection function.

Uses interpolation on sweep data to predict performance and select
the best scheduler for a given (model, QPS, SLA) combination.

The decision rules are derived from WS3 statistical analysis:
  1. Interpolate p99 and throughput for each scheduler at the target QPS
  2. Filter schedulers that meet the p99 SLA
  3. Among feasible schedulers, pick the one with lowest predicted p99
  4. If none meets SLA, return the best available with a warning

NOTE: WS4 builds the full orchestration class in src/orchestration/.
This module provides the analysis-backed logic that WS4 can consume.
"""

import numpy as np
import pandas as pd
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CSV = _ROOT / "reports" / "baseline" / "sweep_summary.csv"

# Saturation QPS lookup (pre-computed from Step 1)
SATURATION_QPS = ''' + repr(sat_lookup) + '''


def select_scheduler(
    model_name: str,
    qps: float,
    p99_sla_seconds: float,
    sweep_csv: str | None = None,
) -> dict:
    """Select the best scheduler for a given workload.

    Args:
        model_name: Model identifier (e.g. "llama3-8b").
        qps: Target queries per second.
        p99_sla_seconds: Maximum acceptable p99 latency in seconds.
        sweep_csv: Path to sweep_summary.csv. Defaults to baseline data.

    Returns:
        dict with keys: scheduler, reason, predicted_p99,
        predicted_throughput, confidence
    """
    csv_path = Path(sweep_csv) if sweep_csv else _DEFAULT_CSV
    df = pd.read_csv(csv_path).dropna(subset=["e2e_p99", "throughput_rps"])
    mdf = df[df["model"] == model_name]

    if mdf.empty:
        return {
            "scheduler": "unknown",
            "reason": f"no data for model {model_name}",
            "predicted_p99": float("nan"),
            "predicted_throughput": float("nan"),
            "confidence": "none",
        }

    best = None
    for sched in mdf["scheduler"].unique():
        sdf = mdf[mdf["scheduler"] == sched].sort_values("qps")
        if len(sdf) < 2:
            continue
        qps_vals = sdf["qps"].values
        p99_vals = sdf["e2e_p99"].values
        tput_vals = sdf["throughput_rps"].values

        pred_p99 = float(np.interp(qps, qps_vals, p99_vals))
        pred_tput = float(np.interp(qps, qps_vals, tput_vals))
        meets_sla = pred_p99 <= p99_sla_seconds
        sat_qps = SATURATION_QPS.get(model_name, {}).get(sched, qps_vals[-1])

        candidate = {
            "scheduler": sched,
            "predicted_p99": round(pred_p99, 2),
            "predicted_throughput": round(pred_tput, 4),
            "meets_sla": meets_sla,
            "sat_qps": sat_qps,
        }

        if best is None:
            best = candidate
        elif meets_sla and not best["meets_sla"]:
            best = candidate
        elif meets_sla == best["meets_sla"] and pred_p99 < best["predicted_p99"]:
            best = candidate

    if best is None:
        return {
            "scheduler": "unknown",
            "reason": "insufficient data",
            "predicted_p99": float("nan"),
            "predicted_throughput": float("nan"),
            "confidence": "none",
        }

    conf = "high" if qps <= best["sat_qps"] else "low"
    if best["meets_sla"]:
        reason = f"lowest p99 ({best['predicted_p99']:.1f}s) within {p99_sla_seconds}s SLA"
    else:
        reason = f"best available — no scheduler meets {p99_sla_seconds}s SLA at QPS={qps}"

    return {
        "scheduler": best["scheduler"],
        "reason": reason,
        "predicted_p99": best["predicted_p99"],
        "predicted_throughput": best["predicted_throughput"],
        "confidence": conf,
    }
'''
    module_path.write_text(code)
    print(f"  → {module_path}")


# ── Step 6: Model size scaling laws ──────────────────────────────────────

def step6_scaling_law(sat_df: pd.DataFrame):
    """Fit power law: saturation_qps = A * (model_params_B)^(-alpha)."""
    # Use Sarathi saturation QPS (most consistent scheduler)
    rows = []
    for _, row in sat_df[sat_df["scheduler"] == "sarathi"].iterrows():
        params = MODEL_PARAMS_B.get(row["model"])
        if params:
            rows.append({"model": row["model"], "params_B": params,
                          "sat_qps": row["saturation_qps"]})

    if len(rows) < 3:
        print("  ⚠ Not enough data points for scaling law fit")
        return

    sdf = pd.DataFrame(rows).sort_values("params_B")
    log_params = np.log10(sdf["params_B"].values)
    log_sat = np.log10(sdf["sat_qps"].values)

    # Linear fit in log-log space: log(sat_qps) = log(A) + (-alpha) * log(params)
    slope, intercept, r_value, p_value, std_err = sp_stats.linregress(log_params, log_sat)
    alpha = -slope
    A = 10 ** intercept

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(sdf["params_B"], sdf["sat_qps"], s=60, zorder=5)
    for _, row in sdf.iterrows():
        ax.annotate(row["model"], (row["params_B"], row["sat_qps"]),
                    fontsize=7, xytext=(5, 5), textcoords="offset points")

    # Plot fitted curve
    x_fit = np.linspace(sdf["params_B"].min() * 0.8, sdf["params_B"].max() * 1.2, 100)
    y_fit = A * x_fit ** (-alpha)
    ax.plot(x_fit, y_fit, "r--", label=f"Fit: sat_qps = {A:.1f} × params^(-{alpha:.2f})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Model Parameters (B)")
    ax.set_ylabel("Saturation QPS (Sarathi)")
    ax.set_title(f"Model Size Scaling Law (α={alpha:.2f}, R²={r_value**2:.3f})")
    ax.legend()
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT / "model_scaling_law.png", dpi=150)
    plt.close(fig)

    print(f"  → {OUT / 'model_scaling_law.png'}")
    print(f"    Power law: sat_qps = {A:.1f} × params^(-{alpha:.2f}), R²={r_value**2:.3f}")
    print(f"    Alpha={alpha:.2f} (theoretical: ~1.0 for linear scaling)")
    return {"A": A, "alpha": alpha, "R2": r_value**2}


# ── Step 7: Summary report ──────────────────────────────────────────────

def step7_summary(df: pd.DataFrame, sat_df: pd.DataFrame, scaling: dict | None):
    """Write the statistical summary markdown."""

    # Build scheduler recommendation matrix
    rec_rows = []
    for model in sorted(df["model"].unique()):
        for load, qps in [("low", 1.0), ("medium", 5.0), ("high", 15.0)]:
            result = _select_scheduler(df, {r["model"]: {r["scheduler"]: r["saturation_qps"]}
                                            for _, r in sat_df.iterrows()
                                            if r["model"] == model},
                                        model, qps, p99_sla=30.0)
            if result:
                rec_rows.append({
                    "model": model,
                    "load": load,
                    "qps": qps,
                    "recommended_scheduler": result["scheduler"],
                    "predicted_p99": result["predicted_p99"],
                })

    # Fix sat_lookup for summary
    sat_lookup = {}
    for _, r in sat_df.iterrows():
        sat_lookup.setdefault(r["model"], {})[r["scheduler"]] = r["saturation_qps"]

    rec_df = pd.DataFrame(rec_rows)

    # Build the markdown
    lines = ["# Statistical Analysis Summary\n"]
    lines.append("## 1. Saturation QPS\n")
    lines.append("The saturation point is where throughput plateaus or p99 exceeds 2x baseline.\n")
    lines.append("| Model | Scheduler | Saturation QPS | Max Throughput | Detection |")
    lines.append("|-------|-----------|---------------|----------------|-----------|")
    for _, r in sat_df.sort_values(["model", "scheduler"]).iterrows():
        lines.append(f"| {r['model']} | {r['scheduler']} | {r['saturation_qps']} | "
                     f"{r['max_throughput_rps']} rps | {r['detection_method']} |")

    lines.append("\n## 2. Pareto Frontier\n")
    lines.append("See `pareto_frontier_{model}.png` plots and `pareto_summary.csv`.\n")
    lines.append("Key finding: Sarathi dominates throughput at medium-to-high load for all models. "
                 "vLLM achieves competitive or lower p99 at low load for 70B+ models.\n")

    lines.append("\n## 3. GPU Efficiency\n")
    lines.append("Efficiency = throughput / (gpu_busy_pct / 100). "
                 "See `gpu_efficiency_heatmap.png`.\n")
    lines.append("Since most combos run at ~100% GPU busy, efficiency roughly equals throughput. "
                 "Small models (phi-2, llama2-7b) show differentiation where GPU isn't fully saturated.\n")

    lines.append("\n## 4. Batch Size vs Latency\n")
    lines.append("See `batch_latency_correlation.csv` and `batch_vs_latency_scatter.png`.\n")

    lines.append("\n## 5. Scheduling Decision Rules\n")
    lines.append("The selector function is implemented in `src/analysis/scheduler_selector.py`.\n")
    lines.append("Algorithm:\n")
    lines.append("1. For each scheduler, interpolate predicted p99 and throughput at target QPS\n")
    lines.append("2. Filter to schedulers meeting the p99 SLA\n")
    lines.append("3. Among feasible schedulers, pick lowest predicted p99\n")
    lines.append("4. Confidence is 'high' if QPS < saturation point, 'low' otherwise\n")

    lines.append("\n### Recommendation Matrix (p99 SLA = 30s)\n")
    lines.append("| Model | Low (1 QPS) | Medium (5 QPS) | High (15 QPS) |")
    lines.append("|-------|-------------|----------------|---------------|")
    for model in sorted(rec_df["model"].unique()):
        mdf = rec_df[rec_df["model"] == model]
        cells = []
        for load in ["low", "medium", "high"]:
            row = mdf[mdf["load"] == load]
            if not row.empty:
                cells.append(f"{row.iloc[0]['recommended_scheduler']} ({row.iloc[0]['predicted_p99']:.1f}s)")
            else:
                cells.append("—")
        lines.append(f"| {model} | {' | '.join(cells)} |")

    lines.append("\n## 6. Model Size Scaling Law\n")
    if scaling:
        lines.append(f"Power law fit (Sarathi): `saturation_qps = {scaling['A']:.1f} × params_B^(-{scaling['alpha']:.2f})`\n")
        lines.append(f"- α = {scaling['alpha']:.2f} (theoretical linear scaling would give α ≈ 1.0)\n")
        lines.append(f"- R² = {scaling['R2']:.3f}\n")
        lines.append("See `model_scaling_law.png`.\n")
    else:
        lines.append("Insufficient data for scaling law fit.\n")

    lines.append("\n## 7. Gap Analysis\n")
    lines.append("What we still don't know:\n")
    lines.append("- **Workload diversity**: All data is from `splitwise_conv` (conversational). "
                 "Code-gen and summarization workloads have very different prefill/decode ratios "
                 "and may shift scheduler rankings. (WS2 is generating this data.)\n")
    lines.append("- **Knob sensitivity**: We used default Sarathi chunk_size=512 and vLLM "
                 "max_tokens_in_batch. Tuning these may improve or change Pareto frontiers. "
                 "(WS2 includes knob sweeps.)\n")
    lines.append("- **Multi-stage pipeline effects**: Single-model analysis doesn't capture "
                 "inter-stage dependencies (output tokens → next stage prefill). The orchestration "
                 "layer (WS4) needs pipeline-aware scheduling.\n")
    lines.append("- **Dynamic workload**: All measurements are at steady-state QPS. Real agentic "
                 "workloads have bursty, time-varying arrival rates.\n")
    lines.append("- **GPU memory contention**: Sweep data assumes dedicated GPU per model. "
                 "Multi-tenant scenarios may shift efficiency rankings.\n")

    report_path = OUT / "statistical_summary.md"
    report_path.write_text("\n".join(lines))
    print(f"  → {report_path}")


# ── Main ─────────────────────────────────────────────────────────────────

def main():
    print("Loading sweep data...")
    df = load_data()
    print(f"  {len(df)} rows, {df['model'].nunique()} models, "
          f"{df['scheduler'].nunique()} schedulers\n")

    print("Step 1: Saturation QPS detection")
    sat_df = step1_saturation(df)

    print("\nStep 2: Pareto frontier analysis")
    step2_pareto(df)

    print("\nStep 3: GPU efficiency metric")
    step3_gpu_efficiency(df)

    print("\nStep 4: Batch size vs latency correlation")
    step4_batch_latency(df)

    print("\nStep 5: Scheduling decision rules")
    step5_decision_rules(df, sat_df)

    print("\nStep 6: Model size scaling law")
    scaling = step6_scaling_law(sat_df)

    print("\nStep 7: Summary report")
    step7_summary(df, sat_df, scaling)

    print("\nDone. All outputs in reports/analysis/")


if __name__ == "__main__":
    main()

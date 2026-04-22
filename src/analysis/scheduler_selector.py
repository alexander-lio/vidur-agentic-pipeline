"""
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
SATURATION_QPS = {'codellama-34b': {'orca': 1.0, 'sarathi': 2.0, 'vllm': 2.0}, 'internlm-20b': {'orca': 1.0, 'sarathi': 2.0, 'vllm': 2.0}, 'llama2-70b': {'orca': 1.0, 'sarathi': 2.0, 'vllm': 8.0}, 'llama2-7b': {'orca': 2.0, 'sarathi': 5.0, 'vllm': 3.0}, 'llama3-70b': {'orca': 1.0, 'sarathi': 2.0, 'vllm': 8.0}, 'llama3-8b': {'orca': 5.0, 'sarathi': 5.0, 'vllm': 5.0}, 'phi-2': {'orca': 10.0, 'sarathi': 5.0, 'vllm': 5.0}, 'qwen-72b': {'orca': 2.0, 'sarathi': 2.0, 'vllm': 10.0}}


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

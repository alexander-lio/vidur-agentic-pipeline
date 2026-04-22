"""Rule-based + interpolation-based scheduler selection."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import interp1d

from .models.sweep_data import SweepData


class SchedulerSelector:
    """Select the best scheduler for a given (model, qps, SLA) using sweep data."""

    def __init__(self, sweep_csv_path: str) -> None:
        self.sweep = SweepData(sweep_csv_path)
        self._interpolators: dict[tuple[str, str, str], interp1d] = {}
        self._build_interpolators()

    def _build_interpolators(self) -> None:
        """Build piecewise-linear interpolators for each (model, scheduler, metric)."""
        metrics = ["e2e_p99", "throughput_rps", "gpu_busy_pct"]
        for model in self.sweep.models:
            for sched in self.sweep.schedulers:
                for metric in metrics:
                    qps_vals, metric_vals = self.sweep.get_metric(
                        model, sched, metric
                    )
                    if len(qps_vals) < 2:
                        continue
                    self._interpolators[(model, sched, metric)] = interp1d(
                        qps_vals,
                        metric_vals,
                        kind="linear",
                        bounds_error=False,
                        fill_value=(metric_vals[0], metric_vals[-1]),
                    )

    def predict_performance(
        self, model: str, scheduler: str, qps: float
    ) -> dict:
        """Interpolate performance metrics for a (model, scheduler) at given QPS.

        Returns:
            {"e2e_p99": float, "throughput_rps": float, "gpu_busy_pct": float}
        """
        result = {}
        for metric in ["e2e_p99", "throughput_rps", "gpu_busy_pct"]:
            key = (model, scheduler, metric)
            if key in self._interpolators:
                result[metric] = float(self._interpolators[key](qps))
            else:
                result[metric] = float("nan")
        return result

    def select(
        self,
        model: str,
        qps: float,
        p99_sla: float,
        prefer_throughput: bool = False,
    ) -> dict:
        """Select the best scheduler for the given constraints.

        Algorithm:
            1. For each scheduler, predict p99 at given QPS
            2. Filter to schedulers that meet p99_sla
            3. Among feasible: pick highest throughput if prefer_throughput,
               else pick lowest p99
            4. If no scheduler meets SLA, return the best available with warning

        Returns:
            {"scheduler": str, "predicted_p99": float,
             "predicted_throughput": float, "predicted_gpu_busy_pct": float,
             "meets_sla": bool, "reason": str}
        """
        candidates = []
        for sched in self.sweep.schedulers:
            perf = self.predict_performance(model, sched, qps)
            if np.isnan(perf["e2e_p99"]):
                continue
            candidates.append(
                {
                    "scheduler": sched,
                    "predicted_p99": perf["e2e_p99"],
                    "predicted_throughput": perf["throughput_rps"],
                    "predicted_gpu_busy_pct": perf["gpu_busy_pct"],
                    "meets_sla": perf["e2e_p99"] <= p99_sla,
                }
            )

        if not candidates:
            return {
                "scheduler": "unknown",
                "predicted_p99": float("nan"),
                "predicted_throughput": float("nan"),
                "predicted_gpu_busy_pct": float("nan"),
                "meets_sla": False,
                "reason": f"No sweep data for model={model}",
            }

        # Split into feasible (meets SLA) and infeasible
        feasible = [c for c in candidates if c["meets_sla"]]

        if feasible:
            if prefer_throughput:
                best = max(feasible, key=lambda c: c["predicted_throughput"])
                reason = (
                    f"Selected {best['scheduler']} for highest throughput "
                    f"({best['predicted_throughput']:.3f} rps) among "
                    f"{len(feasible)} SLA-feasible schedulers"
                )
            else:
                best = min(feasible, key=lambda c: c["predicted_p99"])
                reason = (
                    f"Selected {best['scheduler']} for lowest p99 "
                    f"({best['predicted_p99']:.2f}s) among "
                    f"{len(feasible)} SLA-feasible schedulers"
                )
        else:
            # No scheduler meets SLA — pick the one closest
            best = min(candidates, key=lambda c: c["predicted_p99"])
            reason = (
                f"WARNING: No scheduler meets p99_sla={p99_sla}s. "
                f"Best available is {best['scheduler']} with "
                f"predicted p99={best['predicted_p99']:.2f}s"
            )

        best["reason"] = reason
        return best

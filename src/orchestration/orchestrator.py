"""Main orchestrator that ties scheduler selection, workload profiling, and SLA monitoring."""

from __future__ import annotations

from .scheduler_selector import SchedulerSelector
from .sla_monitor import SLAMonitor
from .workload_profiler import WorkloadProfiler


class Orchestrator:
    """Top-level orchestration layer.

    Observes request arrivals and completions, periodically recommends whether
    to keep or switch the active scheduler based on workload profile and SLA.
    """

    def __init__(
        self,
        model: str,
        sweep_csv_path: str,
        p99_sla: float = 10.0,
        check_interval: float = 30.0,
    ) -> None:
        self.model = model
        self.p99_sla = p99_sla
        self.check_interval = check_interval
        self.selector = SchedulerSelector(sweep_csv_path)
        self.profiler = WorkloadProfiler()
        self.monitor = SLAMonitor(p99_sla)
        self._current_scheduler: str | None = None
        self._current_config: dict = {}

    def observe_request(
        self, timestamp: float, prefill_tokens: int, decode_tokens: int
    ) -> None:
        """Record an incoming request for workload profiling."""
        self.profiler.record_request(timestamp, prefill_tokens, decode_tokens)

    def observe_completion(self, e2e_latency: float) -> None:
        """Record a completed request for SLA monitoring."""
        self.monitor.record_completion(e2e_latency)

    def get_recommendation(self) -> dict:
        """Evaluate whether to keep or switch the current scheduler.

        Logic:
            1. Get current workload profile (QPS, token stats)
            2. Get current SLA status
            3. If SLA ok and switching would lose < 5% throughput → keep
            4. Else → reselect

        Returns:
            {"action": "keep"|"switch", "scheduler": str,
             "config": dict, "reason": str,
             "workload_profile": dict, "sla_stats": dict}
        """
        profile = self.profiler.get_profile()
        sla_stats = self.monitor.get_stats()
        qps = profile["qps"]

        # Get best recommendation from selector
        recommendation = self.selector.select(
            model=self.model,
            qps=qps,
            p99_sla=self.p99_sla,
            prefer_throughput=False,
        )
        recommended_scheduler = recommendation["scheduler"]

        action = "switch"
        reason = recommendation["reason"]

        # Decide if we should keep the current scheduler
        if self._current_scheduler is not None:
            sla_ok = sla_stats["sla_ok"]

            if sla_ok and recommended_scheduler == self._current_scheduler:
                action = "keep"
                reason = (
                    f"SLA satisfied (p99={sla_stats['p99']:.2f}s <= "
                    f"{self.p99_sla}s) with current scheduler "
                    f"{self._current_scheduler}"
                )
            elif sla_ok and recommended_scheduler != self._current_scheduler:
                # Check if switching gains meaningful throughput
                current_perf = self.selector.predict_performance(
                    self.model, self._current_scheduler, qps
                )
                new_perf = self.selector.predict_performance(
                    self.model, recommended_scheduler, qps
                )
                throughput_gain = (
                    (new_perf["throughput_rps"] - current_perf["throughput_rps"])
                    / current_perf["throughput_rps"]
                    if current_perf["throughput_rps"] > 0
                    else 1.0
                )
                if throughput_gain < 0.05:
                    action = "keep"
                    reason = (
                        f"SLA satisfied and switching to "
                        f"{recommended_scheduler} gains only "
                        f"{throughput_gain:.1%} throughput — keeping "
                        f"{self._current_scheduler}"
                    )
                else:
                    reason = (
                        f"SLA satisfied but {recommended_scheduler} offers "
                        f"{throughput_gain:.1%} throughput improvement over "
                        f"{self._current_scheduler}"
                    )

        # Update state if switching
        if action == "switch":
            self._current_scheduler = recommended_scheduler
            self._current_config = {
                "predicted_p99": recommendation["predicted_p99"],
                "predicted_throughput": recommendation["predicted_throughput"],
            }

        return {
            "action": action,
            "scheduler": self._current_scheduler,
            "config": self._current_config,
            "reason": reason,
            "workload_profile": profile,
            "sla_stats": sla_stats,
        }

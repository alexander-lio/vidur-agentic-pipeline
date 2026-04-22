"""Track live p50/p99 latency and detect SLA violations."""

from __future__ import annotations

from collections import deque
import statistics


class SLAMonitor:
    """Sliding-window SLA monitor over recent request completions."""

    def __init__(self, p99_sla: float, window_requests: int = 100) -> None:
        self._latencies: deque[float] = deque(maxlen=window_requests)
        self.p99_sla = p99_sla

    def record_completion(self, e2e_latency_seconds: float) -> None:
        """Record the end-to-end latency of a completed request."""
        self._latencies.append(e2e_latency_seconds)

    def get_stats(self) -> dict:
        """Compute current latency statistics.

        Returns:
            {"p50": float, "p99": float, "sla_violation_rate": float,
             "sla_ok": bool}
        """
        if not self._latencies:
            return {
                "p50": 0.0,
                "p99": 0.0,
                "sla_violation_rate": 0.0,
                "sla_ok": True,
            }

        sorted_lat = sorted(self._latencies)
        n = len(sorted_lat)
        p50 = sorted_lat[int(n * 0.50)]
        p99 = sorted_lat[min(int(n * 0.99), n - 1)]
        violations = sum(1 for l in self._latencies if l > self.p99_sla)
        violation_rate = violations / n

        return {
            "p50": p50,
            "p99": p99,
            "sla_violation_rate": violation_rate,
            "sla_ok": p99 <= self.p99_sla,
        }

    def should_rebalance(self) -> bool:
        """True if p99 exceeds 1.2x the SLA target (20% headroom violation)."""
        stats = self.get_stats()
        return stats["p99"] > 1.2 * self.p99_sla

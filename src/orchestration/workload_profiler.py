"""Characterize incoming requests: arrival rate, token distribution, workload type."""

from __future__ import annotations

import statistics


class WorkloadProfiler:
    """Maintains a sliding window of request arrivals and token statistics."""

    def __init__(self, window_seconds: float = 60.0) -> None:
        self.window_seconds = window_seconds
        # Each entry: (timestamp, num_prefill_tokens, num_decode_tokens)
        self._arrivals: list[tuple[float, int, int]] = []

    def record_request(
        self, timestamp: float, prefill_tokens: int, decode_tokens: int
    ) -> None:
        """Record a new request arrival."""
        self._arrivals.append((timestamp, prefill_tokens, decode_tokens))
        self._evict(timestamp)

    def _evict(self, now: float) -> None:
        """Remove arrivals older than the window."""
        cutoff = now - self.window_seconds
        # Find first index within window
        i = 0
        while i < len(self._arrivals) and self._arrivals[i][0] < cutoff:
            i += 1
        if i > 0:
            self._arrivals = self._arrivals[i:]

    def get_profile(self) -> dict:
        """Compute workload profile over the current window.

        Returns:
            {
                "qps": float,
                "mean_prefill_tokens": float,
                "mean_decode_tokens": float,
                "pd_ratio": float,              # prefill / decode ratio
                "workload_type": str,           # "conversational"|"code_gen"|"summarization"
                "token_variance": float,        # variance of total tokens per request
            }
        """
        if not self._arrivals:
            return {
                "qps": 0.0,
                "mean_prefill_tokens": 0.0,
                "mean_decode_tokens": 0.0,
                "pd_ratio": 0.0,
                "workload_type": "unknown",
                "token_variance": 0.0,
            }

        n = len(self._arrivals)

        # Compute time span
        if n >= 2:
            time_span = self._arrivals[-1][0] - self._arrivals[0][0]
            qps = n / time_span if time_span > 0 else float(n)
        else:
            qps = 1.0 / self.window_seconds

        prefills = [a[1] for a in self._arrivals]
        decodes = [a[2] for a in self._arrivals]
        totals = [p + d for p, d in zip(prefills, decodes)]

        mean_prefill = statistics.mean(prefills)
        mean_decode = statistics.mean(decodes)
        pd_ratio = mean_prefill / mean_decode if mean_decode > 0 else float("inf")
        token_variance = statistics.variance(totals) if n >= 2 else 0.0

        # Classify workload type
        if mean_prefill > 2000:
            workload_type = "summarization"
        elif pd_ratio >= 10 and mean_decode < 20:
            workload_type = "code_gen"
        else:
            workload_type = "conversational"

        return {
            "qps": qps,
            "mean_prefill_tokens": mean_prefill,
            "mean_decode_tokens": mean_decode,
            "pd_ratio": pd_ratio,
            "workload_type": workload_type,
            "token_variance": token_variance,
        }

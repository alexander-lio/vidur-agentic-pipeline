"""Tests for the orchestration module using actual sweep_summary.csv."""

from __future__ import annotations

import math
import os
import pytest

SWEEP_CSV = os.path.join(
    os.path.dirname(__file__),
    "..",
    "reports",
    "baseline",
    "sweep_summary.csv",
)


# ---------------------------------------------------------------------------
# SweepData
# ---------------------------------------------------------------------------


class TestSweepData:
    def test_load(self):
        from src.orchestration.models.sweep_data import SweepData

        sd = SweepData(SWEEP_CSV)
        assert len(sd.models) == 8
        assert set(sd.schedulers) == {"orca", "sarathi", "vllm"}

    def test_get_series(self):
        from src.orchestration.models.sweep_data import SweepData

        sd = SweepData(SWEEP_CSV)
        series = sd.get_series("llama3-8b", "sarathi")
        assert series is not None
        assert len(series) == 9  # 9 QPS values
        # QPS should be sorted
        qps = series["qps"].tolist()
        assert qps == sorted(qps)

    def test_get_metric(self):
        from src.orchestration.models.sweep_data import SweepData

        sd = SweepData(SWEEP_CSV)
        qps_vals, p99_vals = sd.get_metric("llama3-8b", "sarathi", "e2e_p99")
        assert len(qps_vals) == 9
        assert all(v > 0 for v in p99_vals)

    def test_unknown_model(self):
        from src.orchestration.models.sweep_data import SweepData

        sd = SweepData(SWEEP_CSV)
        assert sd.get_series("nonexistent", "sarathi") is None
        assert sd.get_qps_values("nonexistent", "sarathi") == []


# ---------------------------------------------------------------------------
# SchedulerSelector
# ---------------------------------------------------------------------------


class TestSchedulerSelector:
    def test_predict_performance_interpolates(self):
        from src.orchestration.scheduler_selector import SchedulerSelector

        sel = SchedulerSelector(SWEEP_CSV)
        # QPS=1.5 is between 1.0 and 2.0 — should interpolate
        perf = sel.predict_performance("llama3-8b", "sarathi", 1.5)
        assert not math.isnan(perf["e2e_p99"])
        assert not math.isnan(perf["throughput_rps"])
        assert perf["throughput_rps"] > 0

    def test_predict_performance_extrapolates(self):
        from src.orchestration.scheduler_selector import SchedulerSelector

        sel = SchedulerSelector(SWEEP_CSV)
        # QPS=25 is beyond the max (20) — should clamp to edge value
        perf = sel.predict_performance("llama3-8b", "sarathi", 25.0)
        assert not math.isnan(perf["e2e_p99"])

    def test_select_meets_sla(self):
        from src.orchestration.scheduler_selector import SchedulerSelector

        sel = SchedulerSelector(SWEEP_CSV)
        result = sel.select("llama3-8b", qps=1.0, p99_sla=50.0)
        assert result["meets_sla"] is True
        assert result["scheduler"] in {"orca", "sarathi", "vllm"}
        assert "reason" in result

    def test_select_tight_sla(self):
        from src.orchestration.scheduler_selector import SchedulerSelector

        sel = SchedulerSelector(SWEEP_CSV)
        # Very tight SLA — might not be achievable
        result = sel.select("llama3-8b", qps=20.0, p99_sla=0.01)
        assert result["meets_sla"] is False
        assert "WARNING" in result["reason"]

    def test_select_prefer_throughput(self):
        from src.orchestration.scheduler_selector import SchedulerSelector

        sel = SchedulerSelector(SWEEP_CSV)
        result = sel.select(
            "llama3-8b", qps=5.0, p99_sla=200.0, prefer_throughput=True
        )
        assert result["meets_sla"] is True
        # With generous SLA all schedulers qualify — should pick highest throughput
        assert result["predicted_throughput"] > 0

    def test_select_unknown_model(self):
        from src.orchestration.scheduler_selector import SchedulerSelector

        sel = SchedulerSelector(SWEEP_CSV)
        result = sel.select("nonexistent", qps=1.0, p99_sla=10.0)
        assert result["scheduler"] == "unknown"


# ---------------------------------------------------------------------------
# WorkloadProfiler
# ---------------------------------------------------------------------------


class TestWorkloadProfiler:
    def test_empty_profile(self):
        from src.orchestration.workload_profiler import WorkloadProfiler

        wp = WorkloadProfiler()
        p = wp.get_profile()
        assert p["qps"] == 0.0
        assert p["workload_type"] == "unknown"

    def test_conversational(self):
        from src.orchestration.workload_profiler import WorkloadProfiler

        wp = WorkloadProfiler(window_seconds=10.0)
        # Conversational: ~374 prefill / 44 decode → pd_ratio ~8.5
        for i in range(10):
            wp.record_request(float(i), prefill_tokens=374, decode_tokens=44)
        p = wp.get_profile()
        assert p["workload_type"] == "conversational"
        assert abs(p["pd_ratio"] - 374 / 44) < 0.01

    def test_code_gen(self):
        from src.orchestration.workload_profiler import WorkloadProfiler

        wp = WorkloadProfiler(window_seconds=10.0)
        # Code gen: high prefill, very low decode → pd_ratio >> 10
        for i in range(10):
            wp.record_request(float(i), prefill_tokens=500, decode_tokens=10)
        p = wp.get_profile()
        assert p["workload_type"] == "code_gen"

    def test_summarization(self):
        from src.orchestration.workload_profiler import WorkloadProfiler

        wp = WorkloadProfiler(window_seconds=10.0)
        for i in range(10):
            wp.record_request(float(i), prefill_tokens=3000, decode_tokens=50)
        p = wp.get_profile()
        assert p["workload_type"] == "summarization"

    def test_window_eviction(self):
        from src.orchestration.workload_profiler import WorkloadProfiler

        wp = WorkloadProfiler(window_seconds=5.0)
        # Record at t=0..9
        for i in range(10):
            wp.record_request(float(i), prefill_tokens=100, decode_tokens=50)
        # Only t=5..9 should remain (5 requests in window)
        p = wp.get_profile()
        assert p["qps"] > 0


# ---------------------------------------------------------------------------
# SLAMonitor
# ---------------------------------------------------------------------------


class TestSLAMonitor:
    def test_empty(self):
        from src.orchestration.sla_monitor import SLAMonitor

        m = SLAMonitor(p99_sla=10.0)
        stats = m.get_stats()
        assert stats["sla_ok"] is True
        assert stats["p99"] == 0.0

    def test_detects_violation(self):
        from src.orchestration.sla_monitor import SLAMonitor

        m = SLAMonitor(p99_sla=5.0, window_requests=100)
        # 99 good, 1 bad
        for _ in range(99):
            m.record_completion(2.0)
        m.record_completion(20.0)
        stats = m.get_stats()
        assert stats["p99"] == 20.0  # The single outlier is p99
        assert stats["sla_ok"] is False

    def test_sla_ok(self):
        from src.orchestration.sla_monitor import SLAMonitor

        m = SLAMonitor(p99_sla=10.0)
        for _ in range(100):
            m.record_completion(3.0)
        stats = m.get_stats()
        assert stats["sla_ok"] is True
        assert stats["p50"] == 3.0

    def test_should_rebalance(self):
        from src.orchestration.sla_monitor import SLAMonitor

        m = SLAMonitor(p99_sla=5.0)
        # p99 needs to exceed 1.2 * 5.0 = 6.0
        for _ in range(99):
            m.record_completion(1.0)
        m.record_completion(7.0)  # p99 = 7.0 > 6.0
        assert m.should_rebalance() is True

    def test_no_rebalance(self):
        from src.orchestration.sla_monitor import SLAMonitor

        m = SLAMonitor(p99_sla=10.0)
        for _ in range(100):
            m.record_completion(5.0)
        assert m.should_rebalance() is False


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


class TestOrchestrator:
    def test_initial_recommendation_switches(self):
        from src.orchestration.orchestrator import Orchestrator

        orch = Orchestrator("llama3-8b", SWEEP_CSV, p99_sla=50.0)
        # Feed some requests
        for i in range(20):
            orch.observe_request(float(i), prefill_tokens=374, decode_tokens=44)
        for i in range(20):
            orch.observe_completion(5.0)

        rec = orch.get_recommendation()
        assert rec["action"] == "switch"  # First call always switches
        assert rec["scheduler"] in {"orca", "sarathi", "vllm"}
        assert "workload_profile" in rec
        assert "sla_stats" in rec

    def test_keep_when_sla_ok(self):
        from src.orchestration.orchestrator import Orchestrator

        orch = Orchestrator("llama3-8b", SWEEP_CSV, p99_sla=200.0)
        for i in range(20):
            orch.observe_request(float(i), prefill_tokens=374, decode_tokens=44)
        for i in range(20):
            orch.observe_completion(3.0)

        # First call switches
        rec1 = orch.get_recommendation()
        assert rec1["action"] == "switch"

        # Second call — SLA satisfied, same scheduler → keep
        rec2 = orch.get_recommendation()
        assert rec2["action"] == "keep"

    def test_recommendation_includes_profile(self):
        from src.orchestration.orchestrator import Orchestrator

        orch = Orchestrator("llama3-8b", SWEEP_CSV, p99_sla=50.0)
        for i in range(10):
            orch.observe_request(float(i), prefill_tokens=374, decode_tokens=44)
            orch.observe_completion(4.0)

        rec = orch.get_recommendation()
        assert rec["workload_profile"]["workload_type"] == "conversational"
        assert rec["sla_stats"]["sla_ok"] is True

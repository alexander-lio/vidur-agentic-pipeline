"""
Integration test for the BatchEndEvent monkey-patch.

Verifies that the patched handle_event:
1. Faithfully replicates the original behavior (batch.on_batch_end, metrics, schedule event)
2. Correctly injects child requests for completed pipeline nodes
3. Respects fan-in (waits for all parents before triggering)

These tests mock the Vidur internals rather than running a full simulation.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch as mock_patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vidur"))

from vidur.entities import Batch, Request
from vidur.events.batch_end_event import BatchEndEvent
from vidur.types import EventType

from src.agentic.batch_end_event_patch import (
    patch_batch_end_event,
    unpatch_batch_end_event,
    _original_handle_event,
)
from src.agentic.pipeline import make_linear_chain, make_diamond, AgenticPipeline
from src.agentic.request_generator import (
    register_request_node,
    get_node_for_request,
    clear_registry,
)


@pytest.fixture(autouse=True)
def setup_and_teardown():
    """Patch before each test, unpatch and clear after."""
    clear_registry()
    AgenticPipeline.reset_id_counter()
    patch_batch_end_event()
    yield
    unpatch_batch_end_event()
    clear_registry()


def _make_mock_batch(requests, time):
    """Create a mock Batch whose completed_requests returns the given requests."""
    batch = MagicMock(spec=Batch)
    batch.id = 1
    batch.completed_requests = [r for r in requests if r.completed]
    batch.requests = requests
    return batch


def _make_mock_scheduler(replica_id=1):
    """Create a mock global scheduler."""
    scheduler = MagicMock()
    replica_scheduler = MagicMock()
    replica_scheduler.memory_usage_percent = 42
    scheduler.get_replica_scheduler.return_value = replica_scheduler
    return scheduler, replica_scheduler


def _make_completed_request(arrived_at, prefill, decode):
    """Create a Request and simulate it being completed."""
    req = Request(arrived_at=arrived_at, num_prefill_tokens=prefill, num_decode_tokens=decode)
    # Simulate the request being scheduled and completed
    req._scheduled = True
    req._completed = True
    req._completed_at = arrived_at + 1.0
    req._prefill_completed_at = arrived_at + 0.5
    req._num_processed_tokens = prefill + decode
    return req


class TestPatchFidelity:
    """Verify the patch replicates original BatchEndEvent behavior."""

    def test_calls_batch_on_batch_end(self):
        event = BatchEndEvent(time=10.0, replica_id=1, batch=MagicMock(spec=Batch))
        event._batch.completed_requests = []
        scheduler, _ = _make_mock_scheduler()
        metrics = MagicMock()

        event.handle_event(scheduler, metrics)
        event._batch.on_batch_end.assert_called_once_with(10.0)

    def test_calls_replica_scheduler_on_batch_end(self):
        event = BatchEndEvent(time=10.0, replica_id=1, batch=MagicMock(spec=Batch))
        event._batch.completed_requests = []
        scheduler, replica_sched = _make_mock_scheduler()
        metrics = MagicMock()

        event.handle_event(scheduler, metrics)
        scheduler.get_replica_scheduler.assert_called_once_with(1)
        replica_sched.on_batch_end.assert_called_once_with(event._batch)

    def test_calls_metrics_on_batch_end(self):
        event = BatchEndEvent(time=10.0, replica_id=1, batch=MagicMock(spec=Batch))
        event._batch.completed_requests = []
        scheduler, replica_sched = _make_mock_scheduler()
        replica_sched.memory_usage_percent = 55
        metrics = MagicMock()

        event.handle_event(scheduler, metrics)
        metrics.on_batch_end.assert_called_once_with(10.0, event._batch, 1, 55)

    def test_returns_replica_schedule_event(self):
        event = BatchEndEvent(time=10.0, replica_id=1, batch=MagicMock(spec=Batch))
        event._batch.completed_requests = []
        scheduler, _ = _make_mock_scheduler()
        metrics = MagicMock()

        new_events = event.handle_event(scheduler, metrics)
        # First event should always be a ReplicaScheduleEvent.
        # Note: Vidur's BaseEvent.event_type property is a no-op (returns None),
        # so we check _event_type directly.
        assert len(new_events) >= 1
        assert new_events[0]._event_type == EventType.REPLICA_SCHEDULE


class TestDependencyInjection:
    """Verify child request injection for agentic pipelines."""

    def test_non_pipeline_request_no_injection(self):
        """A request NOT in the registry should not trigger any child events."""
        req = _make_completed_request(0.0, 100, 50)
        batch = _make_mock_batch([req], time=1.0)
        event = BatchEndEvent(time=1.0, replica_id=1, batch=batch)
        scheduler, _ = _make_mock_scheduler()
        metrics = MagicMock()

        new_events = event.handle_event(scheduler, metrics)
        # Only the ReplicaScheduleEvent, no RequestArrivalEvents
        assert len(new_events) == 1

    def test_linear_chain_injects_child(self):
        """Completing the root of a linear chain should inject the next agent."""
        pipeline = make_linear_chain([
            ("planner", 500, 200),
            ("retriever", 800, 100),
            ("responder", 1200, 500),
        ])

        # Create and register the root request
        root_req = _make_completed_request(0.0, 500, 200)
        register_request_node(root_req, pipeline.nodes["planner"])
        pipeline.nodes["planner"].request = root_req

        batch = _make_mock_batch([root_req], time=1.0)
        event = BatchEndEvent(time=1.0, replica_id=1, batch=batch)
        scheduler, _ = _make_mock_scheduler()
        metrics = MagicMock()

        new_events = event.handle_event(scheduler, metrics)

        # Should have ReplicaScheduleEvent + 1 RequestArrivalEvent for "retriever"
        assert len(new_events) == 2
        arrival_event = new_events[1]
        assert arrival_event._event_type == EventType.REQUEST_ARRIVAL
        assert arrival_event._request.num_prefill_tokens == 800
        assert arrival_event._request.num_decode_tokens == 100
        assert arrival_event.time == 1.0

        # The retriever node should now have a request and be registered
        assert pipeline.nodes["retriever"].request is not None
        assert get_node_for_request(pipeline.nodes["retriever"].request.id) is pipeline.nodes["retriever"]

    def test_fan_in_waits_for_all_parents(self):
        """Diamond: sink should only be injected when BOTH branches complete."""
        pipeline = make_diamond(
            root=("root", 100, 50),
            branches=[("b1", 100, 50), ("b2", 100, 50)],
            sink=("sink", 200, 100),
        )

        # Complete root first — should inject b1 and b2
        root_req = _make_completed_request(0.0, 100, 50)
        register_request_node(root_req, pipeline.nodes["root"])
        pipeline.nodes["root"].request = root_req

        batch = _make_mock_batch([root_req], time=1.0)
        event = BatchEndEvent(time=1.0, replica_id=1, batch=batch)
        scheduler, _ = _make_mock_scheduler()
        metrics = MagicMock()

        new_events = event.handle_event(scheduler, metrics)
        # ReplicaScheduleEvent + RequestArrival for b1 + RequestArrival for b2
        assert len(new_events) == 3

        # Complete b1 — sink should NOT be injected (b2 still pending)
        b1_req = _make_completed_request(1.0, 100, 50)
        register_request_node(b1_req, pipeline.nodes["b1"])
        pipeline.nodes["b1"].request = b1_req

        batch2 = _make_mock_batch([b1_req], time=2.0)
        event2 = BatchEndEvent(time=2.0, replica_id=1, batch=batch2)

        new_events2 = event2.handle_event(scheduler, metrics)
        assert len(new_events2) == 1  # Only ReplicaScheduleEvent

        # Complete b2 — NOW sink should be injected
        b2_req = _make_completed_request(1.0, 100, 50)
        register_request_node(b2_req, pipeline.nodes["b2"])
        pipeline.nodes["b2"].request = b2_req

        batch3 = _make_mock_batch([b2_req], time=3.0)
        event3 = BatchEndEvent(time=3.0, replica_id=1, batch=batch3)

        new_events3 = event3.handle_event(scheduler, metrics)
        assert len(new_events3) == 2  # ReplicaScheduleEvent + sink RequestArrival
        sink_event = new_events3[1]
        assert sink_event._request.num_prefill_tokens == 200
        assert sink_event._request.num_decode_tokens == 100


class TestUnpatch:
    """Verify unpatching restores original behavior."""

    def test_unpatch_removes_injection(self):
        unpatch_batch_end_event()

        pipeline = make_linear_chain([("a", 100, 50), ("b", 200, 100)])
        req = _make_completed_request(0.0, 100, 50)
        register_request_node(req, pipeline.nodes["a"])

        batch = _make_mock_batch([req], time=1.0)
        event = BatchEndEvent(time=1.0, replica_id=1, batch=batch)
        scheduler, _ = _make_mock_scheduler()
        metrics = MagicMock()

        new_events = event.handle_event(scheduler, metrics)
        # Original only returns ReplicaScheduleEvent
        assert len(new_events) == 1

        # Re-patch for other tests (autouse fixture will also re-patch)
        patch_batch_end_event()

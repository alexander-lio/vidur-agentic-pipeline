"""
Pipeline-stage-aware priority scheduler patch.

Monkey-patches the Sarathi replica scheduler's on_schedule() method to reorder
the waiting queue before batching. Requests at later pipeline stages get higher
priority, derived from the WSJF (Weighted Shortest Job First) principle:

    weight_i ∝ service_time_i  (heavier stages benefit most from fast completion)

This means: Responder > Retriever > Planner.
Within the same stage, FIFO ordering is preserved.

The patch only reorders `_request_queue` — all batching, memory management, and
chunked-prefill logic remain unchanged.
"""

from __future__ import annotations

from vidur.scheduler.replica_scheduler.sarathi_replica_scheduler import (
    SarathiReplicaScheduler,
)

from src.agentic.request_generator import get_node_for_request

_original_on_schedule = None

# Stage priority: later stages get higher priority (lower sort key = scheduled first)
# Requests not in the agentic registry get default priority 0 (highest = scheduled first
# to avoid starving non-pipeline requests).
_STAGE_PRIORITY = {
    "responder": 0,   # highest priority — bottleneck, completing it finishes the pipeline
    "retriever": 1,
    "planner": 2,
}
_DEFAULT_PRIORITY = 3  # non-pipeline requests: lowest priority


def _get_request_priority(request) -> tuple:
    """Return a sort key for a request: (stage_priority, arrived_at).

    Lower values = higher priority.  Ties broken by arrival time (FIFO).
    """
    node = get_node_for_request(request.id)
    if node is None:
        return (_DEFAULT_PRIORITY, request.arrived_at)
    stage_name = node.agent_id.lower()
    priority = _STAGE_PRIORITY.get(stage_name, _DEFAULT_PRIORITY)
    return (priority, request.arrived_at)


def _patched_on_schedule(self):
    """Patched on_schedule: sort the request queue by pipeline stage priority,
    then delegate to the original scheduling logic."""
    # Sort waiting queue: later pipeline stages first, then FIFO within stage
    if self._request_queue:
        self._request_queue.sort(key=_get_request_priority)

    return _original_on_schedule(self)


def patch_priority_scheduler():
    """Install the priority-aware scheduling patch."""
    global _original_on_schedule
    if _original_on_schedule is not None:
        return  # already patched

    _original_on_schedule = SarathiReplicaScheduler.on_schedule
    SarathiReplicaScheduler.on_schedule = _patched_on_schedule


def unpatch_priority_scheduler():
    """Remove the priority scheduling patch, restoring FIFO ordering."""
    global _original_on_schedule
    if _original_on_schedule is None:
        return

    SarathiReplicaScheduler.on_schedule = _original_on_schedule
    _original_on_schedule = None

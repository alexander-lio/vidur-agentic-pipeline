"""
Patch for vidur/events/batch_end_event.py to support agentic pipeline dependencies.

When a request completes, if it belongs to an agentic pipeline, this patch checks
for downstream agent nodes. If all parents of a child node are complete (fan-in),
it creates a new Request and injects a RequestArrivalEvent into the event queue.

Usage:
    Call `patch_batch_end_event()` before running the simulation to monkey-patch
    the BatchEndEvent class. Call `unpatch_batch_end_event()` to restore original.

    from src.agentic.batch_end_event_patch import patch_batch_end_event
    patch_batch_end_event()
    # ... run simulation ...
"""

from __future__ import annotations

from typing import List

from vidur.entities import Request
from vidur.events.batch_end_event import BatchEndEvent
from vidur.events.request_arrival_event import RequestArrivalEvent
from vidur.logger import init_logger

from src.agentic.request_generator import get_node_for_request, register_request_node

logger = init_logger(__name__)

# Store original method for unpatching
_original_handle_event = BatchEndEvent.handle_event


def _patched_handle_event(self, scheduler, metrics_store) -> List:
    """Patched handle_event that injects downstream pipeline requests."""
    from vidur.events.replica_schedule_event import ReplicaScheduleEvent

    self._batch.on_batch_end(self.time)
    replica_scheduler = scheduler.get_replica_scheduler(self._replica_id)
    replica_scheduler.on_batch_end(self._batch)

    memory_usage_percent = replica_scheduler.memory_usage_percent
    metrics_store.on_batch_end(
        self.time, self._batch, self._replica_id, memory_usage_percent
    )

    new_events: list = [ReplicaScheduleEvent(self.time, self._replica_id)]

    # --- Agentic pipeline injection ---
    for request in self._batch.completed_requests:
        node = get_node_for_request(request.id)
        if node is None:
            continue  # Not part of an agentic pipeline

        node.completed = True
        pipeline = node.pipeline

        for child_id in node.children:
            child_node = pipeline.nodes[child_id]

            # Fan-in check: only trigger when ALL parents are done
            if not all(pipeline.nodes[pid].completed for pid in child_node.parents):
                logger.debug(
                    f"Pipeline {pipeline.pipeline_id}: child '{child_id}' waiting "
                    f"for more parents to complete"
                )
                continue

            # All parents done — create and enqueue child request
            child_request = Request(
                arrived_at=self.time,
                num_prefill_tokens=child_node.prefill_tokens,
                num_decode_tokens=child_node.decode_tokens,
            )
            child_node.request = child_request
            register_request_node(child_request, child_node)

            logger.debug(
                f"Pipeline {pipeline.pipeline_id}: injecting '{child_id}' "
                f"({child_node.prefill_tokens}/{child_node.decode_tokens} tokens) "
                f"at t={self.time:.3f}"
            )
            new_events.append(RequestArrivalEvent(self.time, child_request))

    return new_events


def patch_batch_end_event():
    """Monkey-patch BatchEndEvent to support agentic pipeline dependencies."""
    BatchEndEvent.handle_event = _patched_handle_event
    logger.info("BatchEndEvent patched for agentic pipeline support")


def unpatch_batch_end_event():
    """Restore the original BatchEndEvent.handle_event."""
    BatchEndEvent.handle_event = _original_handle_event
    logger.info("BatchEndEvent restored to original")

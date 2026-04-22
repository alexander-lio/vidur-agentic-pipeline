"""
AgenticRequestGenerator — generates pipeline DAGs and enqueues only root requests.

This replaces the standard SyntheticRequestGenerator for agentic pipeline experiments.
Only root agent requests are enqueued at startup with Poisson inter-arrival times.
Child agents are dynamically enqueued by the patched BatchEndEvent when their
parent requests complete.

This generator is NOT registered in Vidur's RequestGeneratorRegistry. Instead it
is used standalone by src.agentic.run_simulation, which builds root requests and
injects them into the simulator's event queue directly.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from vidur.entities import Request
from vidur.utils.random import set_seeds

from src.agentic.pipeline import AgenticPipeline, AgentNode, make_linear_chain


# Global registry mapping request IDs to their pipeline nodes, used by the
# patched BatchEndEvent to look up downstream dependencies.
_request_to_node: dict[int, AgentNode] = {}


def get_node_for_request(request_id: int) -> Optional[AgentNode]:
    """Look up the pipeline node for a completed request."""
    return _request_to_node.get(request_id)


def register_request_node(request: Request, node: AgentNode):
    """Register a request-to-node mapping (called for dynamically created requests too)."""
    _request_to_node[request.id] = node


def clear_registry():
    """Clear the global registry (for test isolation)."""
    _request_to_node.clear()


@dataclass
class AgenticRequestGeneratorConfig:
    """Configuration for the agentic request generator."""

    num_pipelines: int = 512
    qps: float = 2.0  # Pipeline arrivals per second (not individual requests)
    seed: int = 42

    # Pipeline topology factory. Default: 3-agent chain from Experiment 2.
    # Callers can override this with any Callable[[], AgenticPipeline].
    pipeline_factory: Optional[Callable[[], AgenticPipeline]] = None


def _default_3agent_chain() -> AgenticPipeline:
    """Experiment 2 default: Planner -> Retriever -> Responder."""
    return make_linear_chain([
        ("planner", 500, 200),
        ("retriever", 800, 100),
        ("responder", 1200, 500),
    ])


class AgenticRequestGenerator:
    """Generates agentic pipeline DAGs, enqueues only root agent requests.

    The generator:
    1. Creates N pipeline DAGs via the configured factory
    2. Assigns Poisson inter-arrival times between pipelines
    3. For each pipeline, creates Request objects only for root agents
    4. Attaches pipeline metadata so BatchEndEvent can trigger children

    Child requests are NOT created here — they are created dynamically
    by the patched BatchEndEvent when parent requests complete.
    """

    def __init__(self, config: AgenticRequestGeneratorConfig):
        self.config = config
        self._pipelines: list[AgenticPipeline] = []

    def _poisson_interval(self) -> float:
        """Generate a Poisson inter-arrival time."""
        u = random.random()
        # Avoid log(0)
        while u == 0.0:
            u = random.random()
        interval = -math.log(u) / self.config.qps
        # Cap at 3 std devs to avoid extreme outliers
        max_interval = 3.0 / self.config.qps
        return min(interval, max_interval)

    def generate_requests(self) -> List[Request]:
        """Generate root requests for all pipelines."""
        set_seeds(self.config.seed)
        clear_registry()
        AgenticPipeline.reset_id_counter()

        factory = self.config.pipeline_factory or _default_3agent_chain
        requests = []
        current_time = 0.0

        for _ in range(self.config.num_pipelines):
            pipeline = factory()
            self._pipelines.append(pipeline)

            # Create requests for root agents only
            for root_id in pipeline.root_ids:
                node = pipeline.nodes[root_id]
                request = Request(
                    arrived_at=current_time,
                    num_prefill_tokens=node.prefill_tokens,
                    num_decode_tokens=node.decode_tokens,
                )
                node.request = request
                register_request_node(request, node)
                requests.append(request)

            # Advance time for next pipeline arrival
            current_time += self._poisson_interval()

        # Sort by arrival time (should already be sorted for single-root pipelines)
        requests.sort(key=lambda r: r.arrived_at)
        return requests

    def generate(self) -> List[Request]:
        """Compatibility with Vidur's BaseRequestGenerator interface."""
        return self.generate_requests()

    @property
    def pipelines(self) -> list[AgenticPipeline]:
        return self._pipelines

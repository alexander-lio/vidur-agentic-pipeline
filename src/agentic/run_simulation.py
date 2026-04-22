"""
Entry point for running Vidur with the agentic pipeline extension.

This script:
1. Patches BatchEndEvent for dependency injection
2. Creates a standard Vidur SimulationConfig from CLI args
3. Builds a Simulator subclass that skips the default request generation
4. Populates the event queue with only root agent requests
5. Runs the simulation

Usage:
    cd vidur-agentic-pipeline
    PYTHONPATH="$PWD:$PWD/vidur" python -m src.agentic.run_simulation \
        --replica_config_model_name meta-llama/Meta-Llama-3-8B \
        --replica_config_device a100 \
        --replica_scheduler_config_type sarathi \
        --sarathi_scheduler_config_batch_size_cap 512 \
        --sarathi_scheduler_config_chunk_size 512 \
        --metrics_config_output_dir /path/to/output \
        --agentic_num_pipelines 512 \
        --agentic_qps 2.0 \
        --agentic_topology chain
"""

from __future__ import annotations

import sys
import argparse

# Ensure the project root and vidur submodule are on the path.
# These run before any vidur or src imports so the module is importable
# regardless of how/where the script is invoked.
from pathlib import Path

_project_root = str(Path(__file__).resolve().parents[2])
_vidur_root = str(Path(__file__).resolve().parents[2] / "vidur")
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)
if _vidur_root not in sys.path:
    sys.path.insert(0, _vidur_root)

from vidur.config import SimulationConfig
from vidur.events import RequestArrivalEvent
from vidur.logger import init_logger
from vidur.simulator import Simulator
from vidur.utils.random import set_seeds

from src.agentic.batch_end_event_patch import patch_batch_end_event
from src.agentic.pipeline import make_linear_chain, make_diamond
from src.agentic.request_generator import AgenticRequestGenerator, AgenticRequestGeneratorConfig

logger = init_logger(__name__)


TOPOLOGIES = {
    "chain": lambda: make_linear_chain([
        ("planner", 500, 200),
        ("retriever", 800, 100),
        ("responder", 1200, 500),
    ]),
    "diamond": lambda: make_diamond(
        root=("planner", 500, 200),
        branches=[
            ("search", 800, 100),
            ("memory", 600, 150),
        ],
        sink=("responder", 1200, 500),
    ),
}


class AgenticSimulator(Simulator):
    """Simulator subclass that skips the default request generation.

    Vidur's Simulator.__init__ calls _init_event_queue() which creates
    throwaway requests from whatever dummy config we had to pass.
    This subclass makes _init_event_queue a no-op so we can populate
    the queue ourselves with only root agent requests, avoiding wasted
    entity IDs and unnecessary work.
    """

    def _init_event_queue(self) -> None:
        # Intentionally empty — we populate the queue after construction.
        pass

    def add_request_events(self, requests) -> None:
        """Populate the event queue with RequestArrivalEvents for the given requests."""
        for request in requests:
            self._add_event(RequestArrivalEvent(request.arrived_at, request))


def main():
    # Parse our custom args before Vidur's config parsing
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--agentic_num_pipelines", type=int, default=512)
    pre_parser.add_argument("--agentic_qps", type=float, default=2.0)
    pre_parser.add_argument("--agentic_topology", choices=list(TOPOLOGIES.keys()), default="chain")
    pre_parser.add_argument("--agentic_seed", type=int, default=42)
    pre_parser.add_argument("--agentic_priority_scheduler", action="store_true", default=False)

    agentic_args, remaining = pre_parser.parse_known_args()

    # Temporarily replace sys.argv so Vidur's config parser sees only its own args
    original_argv = sys.argv
    sys.argv = [sys.argv[0]] + remaining

    # Create Vidur config from CLI args
    config = SimulationConfig.create_from_cli_args()
    set_seeds(config.seed)

    sys.argv = original_argv

    # Patch BatchEndEvent for dependency injection
    patch_batch_end_event()

    # Optionally patch the Sarathi scheduler for pipeline-stage priority
    if agentic_args.agentic_priority_scheduler:
        from src.queueing.priority_scheduler_patch import patch_priority_scheduler
        patch_priority_scheduler()
        logger.info("Priority scheduler patch enabled")

    # Create agentic request generator
    agentic_config = AgenticRequestGeneratorConfig(
        num_pipelines=agentic_args.agentic_num_pipelines,
        qps=agentic_args.agentic_qps,
        seed=agentic_args.agentic_seed,
        pipeline_factory=TOPOLOGIES[agentic_args.agentic_topology],
    )
    agentic_generator = AgenticRequestGenerator(agentic_config)
    root_requests = agentic_generator.generate()

    # Build the simulator — AgenticSimulator skips default request generation
    simulator = AgenticSimulator(config)
    simulator.add_request_events(root_requests)

    logger.info(
        f"Agentic simulation: {agentic_args.agentic_num_pipelines} pipelines, "
        f"topology={agentic_args.agentic_topology}, "
        f"QPS={agentic_args.agentic_qps}, "
        f"{len(root_requests)} root requests enqueued"
    )

    simulator.run()


if __name__ == "__main__":
    main()

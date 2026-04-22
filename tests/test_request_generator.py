"""Tests for the AgenticRequestGenerator."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vidur"))

from src.agentic.pipeline import AgenticPipeline, make_linear_chain, make_diamond
from src.agentic.request_generator import (
    AgenticRequestGenerator,
    AgenticRequestGeneratorConfig,
    get_node_for_request,
    clear_registry,
)


@pytest.fixture(autouse=True)
def cleanup():
    clear_registry()
    AgenticPipeline.reset_id_counter()
    yield
    clear_registry()


class TestAgenticRequestGenerator:
    def test_generates_correct_number_of_root_requests(self):
        config = AgenticRequestGeneratorConfig(
            num_pipelines=10,
            qps=2.0,
            pipeline_factory=lambda: make_linear_chain([
                ("a", 100, 50),
                ("b", 200, 100),
            ]),
        )
        gen = AgenticRequestGenerator(config)
        requests = gen.generate()

        # Linear chain has 1 root, so 10 pipelines = 10 root requests
        assert len(requests) == 10
        assert len(gen.pipelines) == 10

    def test_diamond_produces_one_root_per_pipeline(self):
        config = AgenticRequestGeneratorConfig(
            num_pipelines=5,
            qps=1.0,
            pipeline_factory=lambda: make_diamond(
                root=("planner", 100, 50),
                branches=[("b1", 100, 50), ("b2", 100, 50)],
                sink=("sink", 100, 50),
            ),
        )
        gen = AgenticRequestGenerator(config)
        requests = gen.generate()

        # Diamond has 1 root
        assert len(requests) == 5

    def test_requests_sorted_by_arrival(self):
        config = AgenticRequestGeneratorConfig(num_pipelines=20, qps=5.0)
        gen = AgenticRequestGenerator(config)
        requests = gen.generate()

        for i in range(1, len(requests)):
            assert requests[i].arrived_at >= requests[i - 1].arrived_at

    def test_request_node_registry(self):
        config = AgenticRequestGeneratorConfig(num_pipelines=3, qps=1.0)
        gen = AgenticRequestGenerator(config)
        requests = gen.generate()

        for req in requests:
            node = get_node_for_request(req.id)
            assert node is not None
            assert node.agent_id == "planner"  # Root of default 3-agent chain
            assert node.prefill_tokens == 500
            assert node.decode_tokens == 200

    def test_poisson_intervals_are_positive(self):
        config = AgenticRequestGeneratorConfig(num_pipelines=50, qps=10.0)
        gen = AgenticRequestGenerator(config)
        requests = gen.generate()

        for i in range(1, len(requests)):
            assert requests[i].arrived_at > requests[i - 1].arrived_at

    def test_reproducibility(self):
        config = AgenticRequestGeneratorConfig(num_pipelines=10, qps=2.0, seed=123)
        gen1 = AgenticRequestGenerator(config)
        requests1 = gen1.generate()

        config2 = AgenticRequestGeneratorConfig(num_pipelines=10, qps=2.0, seed=123)
        gen2 = AgenticRequestGenerator(config2)
        requests2 = gen2.generate()

        assert len(requests1) == len(requests2)
        for r1, r2 in zip(requests1, requests2):
            assert r1.arrived_at == r2.arrived_at
            assert r1.num_prefill_tokens == r2.num_prefill_tokens
            assert r1.num_decode_tokens == r2.num_decode_tokens

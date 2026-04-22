"""Tests for the agentic pipeline DAG data structures."""

import sys
from pathlib import Path

import pytest

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agentic.pipeline import (
    AgentNode,
    AgenticPipeline,
    make_linear_chain,
    make_fan_out,
    make_diamond,
)


@pytest.fixture(autouse=True)
def reset_ids():
    AgenticPipeline.reset_id_counter()
    yield


class TestAgentNode:
    def test_defaults(self):
        node = AgentNode(agent_id="test", prefill_tokens=100, decode_tokens=50)
        assert node.agent_id == "test"
        assert node.prefill_tokens == 100
        assert node.decode_tokens == 50
        assert node.children == []
        assert node.parents == []
        assert node.completed is False
        assert node.request is None


class TestLinearChain:
    def test_3_agent_chain(self):
        pipeline = make_linear_chain([
            ("planner", 500, 200),
            ("retriever", 800, 100),
            ("responder", 1200, 500),
        ])

        assert len(pipeline.nodes) == 3
        assert pipeline.root_ids == ["planner"]

        planner = pipeline.nodes["planner"]
        assert planner.children == ["retriever"]
        assert planner.parents == []

        retriever = pipeline.nodes["retriever"]
        assert retriever.children == ["responder"]
        assert retriever.parents == ["planner"]

        responder = pipeline.nodes["responder"]
        assert responder.children == []
        assert responder.parents == ["retriever"]

    def test_single_agent(self):
        pipeline = make_linear_chain([("solo", 100, 50)])
        assert len(pipeline.nodes) == 1
        assert pipeline.root_ids == ["solo"]

    def test_all_completed(self):
        pipeline = make_linear_chain([
            ("a", 100, 50),
            ("b", 100, 50),
        ])
        assert not pipeline.all_completed
        pipeline.nodes["a"].completed = True
        assert not pipeline.all_completed
        pipeline.nodes["b"].completed = True
        assert pipeline.all_completed

    def test_back_reference(self):
        pipeline = make_linear_chain([("a", 100, 50)])
        assert pipeline.nodes["a"].pipeline is pipeline


class TestFanOut:
    def test_fan_out(self):
        pipeline = make_fan_out(
            root=("planner", 500, 200),
            branches=[
                ("search", 800, 100),
                ("memory", 600, 150),
            ],
        )
        assert pipeline.root_ids == ["planner"]
        assert set(pipeline.nodes["planner"].children) == {"search", "memory"}
        assert pipeline.nodes["search"].parents == ["planner"]
        assert pipeline.nodes["memory"].parents == ["planner"]


class TestDiamond:
    def test_diamond(self):
        pipeline = make_diamond(
            root=("planner", 500, 200),
            branches=[
                ("search", 800, 100),
                ("memory", 600, 150),
            ],
            sink=("responder", 1200, 500),
        )
        assert pipeline.root_ids == ["planner"]
        assert len(pipeline.nodes) == 4

        responder = pipeline.nodes["responder"]
        assert set(responder.parents) == {"search", "memory"}
        assert responder.children == []

    def test_fan_in_logic(self):
        """Verify fan-in: sink should wait for all parents."""
        pipeline = make_diamond(
            root=("root", 100, 50),
            branches=[("b1", 100, 50), ("b2", 100, 50)],
            sink=("sink", 100, 50),
        )
        sink = pipeline.nodes["sink"]

        # Not all parents done
        pipeline.nodes["b1"].completed = True
        all_parents_done = all(
            pipeline.nodes[pid].completed for pid in sink.parents
        )
        assert not all_parents_done

        # Now all done
        pipeline.nodes["b2"].completed = True
        all_parents_done = all(
            pipeline.nodes[pid].completed for pid in sink.parents
        )
        assert all_parents_done


class TestValidation:
    def test_invalid_child_reference(self):
        with pytest.raises(AssertionError, match="unknown child"):
            AgenticPipeline({
                "a": AgentNode("a", 100, 50, children=["nonexistent"]),
            })

    def test_inconsistent_edges(self):
        with pytest.raises(AssertionError, match="Inconsistent edge"):
            AgenticPipeline({
                "a": AgentNode("a", 100, 50, children=["b"]),
                "b": AgentNode("b", 100, 50, parents=[]),  # Missing "a" as parent
            })

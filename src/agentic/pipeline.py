"""
DAG data structures for agentic pipelines.

An AgenticPipeline represents a multi-step LLM workflow where each node
(AgentNode) is a single LLM call with fixed token counts. Edges encode
dependencies: a child node is only dispatched after all its parents complete.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class AgentNode:
    """A single agent (LLM call) within a pipeline DAG."""

    agent_id: str
    prefill_tokens: int
    decode_tokens: int
    children: list[str] = field(default_factory=list)
    parents: list[str] = field(default_factory=list)

    # Filled at runtime
    pipeline: Optional[AgenticPipeline] = field(default=None, repr=False)
    request: object = field(default=None, repr=False)  # vidur Request once enqueued
    completed: bool = field(default=False)


class AgenticPipeline:
    """A DAG of AgentNodes representing one end-to-end agentic workflow."""

    _id_counter: int = 0

    def __init__(self, nodes: dict[str, AgentNode]):
        AgenticPipeline._id_counter += 1
        self.pipeline_id: int = AgenticPipeline._id_counter
        self.nodes: dict[str, AgentNode] = nodes

        # Wire back-references
        for node in self.nodes.values():
            node.pipeline = self

        # Root nodes have no parents
        self.root_ids: list[str] = [
            nid for nid, n in self.nodes.items() if len(n.parents) == 0
        ]

        self._validate()

    def _validate(self):
        """Basic DAG validation."""
        assert len(self.root_ids) > 0, "Pipeline has no root nodes"
        # Check all referenced children/parents exist
        for nid, node in self.nodes.items():
            for cid in node.children:
                assert cid in self.nodes, f"Node {nid} references unknown child {cid}"
            for pid in node.parents:
                assert pid in self.nodes, f"Node {nid} references unknown parent {pid}"
        # Check parent-child consistency
        for nid, node in self.nodes.items():
            for cid in node.children:
                assert nid in self.nodes[cid].parents, (
                    f"Inconsistent edge: {nid} lists {cid} as child, "
                    f"but {cid} does not list {nid} as parent"
                )

    @property
    def all_completed(self) -> bool:
        return all(n.completed for n in self.nodes.values())

    @staticmethod
    def reset_id_counter():
        AgenticPipeline._id_counter = 0


# --- Factory functions for common topologies ---


def make_linear_chain(
    stages: list[tuple[str, int, int]],
) -> AgenticPipeline:
    """Create a linear chain pipeline.

    Args:
        stages: List of (agent_id, prefill_tokens, decode_tokens) tuples
                in execution order.

    Example:
        make_linear_chain([
            ("planner",   500, 200),
            ("retriever", 800, 100),
            ("responder", 1200, 500),
        ])
    """
    nodes: dict[str, AgentNode] = {}
    for i, (agent_id, prefill, decode) in enumerate(stages):
        children = [stages[i + 1][0]] if i < len(stages) - 1 else []
        parents = [stages[i - 1][0]] if i > 0 else []
        nodes[agent_id] = AgentNode(
            agent_id=agent_id,
            prefill_tokens=prefill,
            decode_tokens=decode,
            children=children,
            parents=parents,
        )
    return AgenticPipeline(nodes)


def make_fan_out(
    root: tuple[str, int, int],
    branches: list[tuple[str, int, int]],
) -> AgenticPipeline:
    """Create a fan-out pipeline: root -> [branch1, branch2, ...].

    Args:
        root: (agent_id, prefill_tokens, decode_tokens) for the root node
        branches: List of (agent_id, prefill_tokens, decode_tokens) for branches
    """
    branch_ids = [b[0] for b in branches]
    nodes: dict[str, AgentNode] = {}
    nodes[root[0]] = AgentNode(
        agent_id=root[0],
        prefill_tokens=root[1],
        decode_tokens=root[2],
        children=branch_ids,
    )
    for agent_id, prefill, decode in branches:
        nodes[agent_id] = AgentNode(
            agent_id=agent_id,
            prefill_tokens=prefill,
            decode_tokens=decode,
            parents=[root[0]],
        )
    return AgenticPipeline(nodes)


def make_diamond(
    root: tuple[str, int, int],
    branches: list[tuple[str, int, int]],
    sink: tuple[str, int, int],
) -> AgenticPipeline:
    """Create a diamond pipeline: root -> [branches] -> sink.

    Args:
        root: (agent_id, prefill_tokens, decode_tokens)
        branches: List of (agent_id, prefill_tokens, decode_tokens)
        sink: (agent_id, prefill_tokens, decode_tokens)
    """
    branch_ids = [b[0] for b in branches]
    nodes: dict[str, AgentNode] = {}
    nodes[root[0]] = AgentNode(
        agent_id=root[0],
        prefill_tokens=root[1],
        decode_tokens=root[2],
        children=branch_ids,
    )
    for agent_id, prefill, decode in branches:
        nodes[agent_id] = AgentNode(
            agent_id=agent_id,
            prefill_tokens=prefill,
            decode_tokens=decode,
            parents=[root[0]],
            children=[sink[0]],
        )
    nodes[sink[0]] = AgentNode(
        agent_id=sink[0],
        prefill_tokens=sink[1],
        decode_tokens=sink[2],
        parents=branch_ids,
    )
    return AgenticPipeline(nodes)

"""Reward nodes: each outputs one weighted reward function for RL trainers.

A reward node is a transform -- it builds a small `Reward` object and the
trainer calls it. Wire up to three into a GRPO node; each is logged separately
as `reward/<name>`, which is how reward hacking becomes visible.
"""

from __future__ import annotations

from typing import ClassVar

from fresnel.graph.ports import ParamSpec, PortSpec, PortType
from fresnel.nodes.base import TransformNode
from fresnel.registry import register_node

_OUT: dict[str, PortSpec] = {
    "reward": PortSpec(PortType.REWARD, doc="Weighted reward function")
}


@register_node
class ExactMatchRewardNode(TransformNode):
    """Verifiable reward: 1 if the answer is exactly right."""

    type: ClassVar[str] = "rewards.exact_match"
    label: ClassVar[str] = "Correct Answer"
    category: ClassVar[str] = "Rewards"
    target: ClassVar[str] = "fresnel.rewards.exact_match"
    doc: ClassVar[str] = (
        "1 if the completion (up to the first newline) equals the answer. The RLVR reward."
    )
    outputs: ClassVar[dict[str, PortSpec]] = _OUT
    var_hint: ClassVar[str | None] = "correct"
    params: ClassVar[dict[str, ParamSpec]] = {"weight": ParamSpec("float", default=1.0)}


@register_node
class FormatRewardNode(TransformNode):
    """1 if the completion is well formed."""

    type: ClassVar[str] = "rewards.format_ok"
    label: ClassVar[str] = "Format"
    category: ClassVar[str] = "Rewards"
    target: ClassVar[str] = "fresnel.rewards.format_ok"
    doc: ClassVar[str] = "1 if the completion is digits followed by a newline."
    outputs: ClassVar[dict[str, PortSpec]] = _OUT
    var_hint: ClassVar[str | None] = "format_ok"
    params: ClassVar[dict[str, ParamSpec]] = {"weight": ParamSpec("float", default=0.2)}


@register_node
class BrevityRewardNode(TransformNode):
    """Length penalty -- deliberately exploitable, to demo reward hacking."""

    type: ClassVar[str] = "rewards.brevity"
    label: ClassVar[str] = "Brevity"
    category: ClassVar[str] = "Rewards"
    target: ClassVar[str] = "fresnel.rewards.brevity"
    doc: ClassVar[str] = (
        "1 for an answer no longer than the right one, falling to 0. An empty "
        "answer scores 1, so weighting this too high invites reward hacking."
    )
    outputs: ClassVar[dict[str, PortSpec]] = _OUT
    var_hint: ClassVar[str | None] = "brevity"
    params: ClassVar[dict[str, ParamSpec]] = {
        "weight": ParamSpec("float", default=0.1),
        "max_len": ParamSpec("int", default=8, min=1),
    }

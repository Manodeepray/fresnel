"""Training nodes -- the `ProcessNode`s.

A graph may hold several, chained `sft.model -> grpo.model -> dpo.model`; they
compile to stages that run one after another in one script and one run (see
`fresnel.lib.train.Pipeline`).

This is the node that justifies having a `ProcessNode` kind at all. Everything
else in the graph is a transform: it takes values and returns a value. Training
is not. It runs for hours, emits a stream of step events, and has to be
interruptible mid-flight. Modelling it as a plain DAG node would mean either
pretending a multi-hour process is a function call, or shrinking the graph to a
single training step and then fighting the abstraction for anything that spans
steps -- schedulers, checkpointing, cross-step analysis.
"""

from __future__ import annotations

from typing import ClassVar

from fresnel.graph.ports import ParamSpec, PortSpec, PortType
from fresnel.nodes.base import ProcessNode
from fresnel.registry import register_node


@register_node
class TrainLoopNode(ProcessNode):
    """Train a model, emitting a step stream and accepting control signals."""

    type: ClassVar[str] = "train.loop"
    label: ClassVar[str] = "Train"
    category: ClassVar[str] = "Training"
    target: ClassVar[str] = "fresnel.train.loop"
    doc: ClassVar[str] = (
        "Runs the training loop. Observers attached to its step stream fire "
        "every N steps; it polls for pause/resume at step boundaries only."
    )

    inputs: ClassVar[dict[str, PortSpec]] = {
        "model": PortSpec(PortType.MODEL, required=True),
        "dataset": PortSpec(PortType.DATASET, required=True),
    }

    outputs: ClassVar[dict[str, PortSpec]] = {
        "steps": PortSpec(
            PortType.STEP_STREAM, doc="Per-step events; observers subscribe here"
        ),
        "checkpoint": PortSpec(
            PortType.CHECKPOINT, required=False, doc="Final checkpoint"
        ),
        "model": PortSpec(
            PortType.MODEL,
            required=False,
            doc="The trained model; wire it into the next training stage",
        ),
    }

    # Readability only: `fresnel.train.loop(model, dataset, steps=2000)` reads
    # better than the same call with everything keyworded.
    positional: ClassVar[tuple[str, ...]] = ("model", "dataset")

    params: ClassVar[dict[str, ParamSpec]] = {
        "steps": ParamSpec("int", default=2000, min=1, doc="Total training steps"),
        "batch_size": ParamSpec("int", default=32, min=1),
        "lr": ParamSpec("float", default=3e-4, min=0.0, doc="Peak learning rate"),
        "weight_decay": ParamSpec("float", default=0.1, min=0.0),
        "grad_clip": ParamSpec(
            "float", default=1.0, min=0.0, doc="Max grad norm; 0 disables clipping"
        ),
        "warmup_steps": ParamSpec("int", default=100, min=0),
        "eval_every": ParamSpec(
            "int", default=250, min=0, doc="Validation interval; 0 disables"
        ),
        "checkpoint_every": ParamSpec(
            "int", default=500, min=0, doc="Periodic checkpoint interval; 0 disables"
        ),
        "seed": ParamSpec("int", default=1337),
        "device": ParamSpec(
            "device",
            default="inherit",
            doc="inherit = train where the model is; or force cpu, cuda:N, mps, auto",
        ),
        "compile": ParamSpec(
            "bool", default=False, doc="torch.compile the model (slow to warm up)"
        ),
    }


# Parameters every trainer shares, because they all run on the same `TrainLoop`.
_LOOP_PARAMS: dict[str, ParamSpec] = {
    "steps": ParamSpec("int", default=200, min=1, doc="Total optimizer steps"),
    "lr": ParamSpec("float", default=1e-4, min=0.0, doc="Peak learning rate"),
    "weight_decay": ParamSpec("float", default=0.0, min=0.0),
    "grad_clip": ParamSpec("float", default=1.0, min=0.0),
    "warmup_steps": ParamSpec("int", default=0, min=0),
    "eval_every": ParamSpec(
        "int", default=50, min=0, doc="Val loss + accuracy interval"
    ),
    "checkpoint_every": ParamSpec("int", default=100, min=0),
    "seed": ParamSpec("int", default=1337),
    "device": ParamSpec(
        "device",
        default="inherit",
        doc="inherit = train where the model is; or force cpu, cuda:N, mps, auto",
    ),
}

_STREAM_OUTPUTS: dict[str, PortSpec] = {
    "steps": PortSpec(
        PortType.STEP_STREAM, doc="Per-step events; observers subscribe here"
    ),
    "checkpoint": PortSpec(PortType.CHECKPOINT, required=False, doc="Final checkpoint"),
    "model": PortSpec(
        PortType.MODEL,
        required=False,
        doc="The trained model; wire it into the next training stage",
    ),
}


@register_node
class SFTNode(ProcessNode):
    """Supervised fine-tuning: next-token loss on the dataset's text."""

    type: ClassVar[str] = "train.sft"
    label: ClassVar[str] = "SFT"
    category: ClassVar[str] = "Training"
    target: ClassVar[str] = "fresnel.train.sft"
    doc: ClassVar[str] = (
        "Supervised fine-tuning (TRL SFTTrainer's objective): cross-entropy on "
        "the dataset's text. Usually the first stage before DPO or GRPO."
    )
    inputs: ClassVar[dict[str, PortSpec]] = {
        "model": PortSpec(PortType.MODEL, required=True),
        "dataset": PortSpec(PortType.DATASET, required=True),
    }
    outputs: ClassVar[dict[str, PortSpec]] = _STREAM_OUTPUTS
    positional: ClassVar[tuple[str, ...]] = ("model", "dataset")
    params: ClassVar[dict[str, ParamSpec]] = {
        **_LOOP_PARAMS,
        "lr": ParamSpec("float", default=3e-3, min=0.0, doc="Peak learning rate"),
        "batch_size": ParamSpec("int", default=64, min=1),
        "warmup_steps": ParamSpec("int", default=20, min=0),
    }


@register_node
class DPONode(ProcessNode):
    """Direct Preference Optimization against a frozen reference copy."""

    type: ClassVar[str] = "train.dpo"
    label: ClassVar[str] = "DPO"
    category: ClassVar[str] = "Training"
    target: ClassVar[str] = "fresnel.train.dpo"
    doc: ClassVar[str] = (
        "Learns from (prompt, chosen, rejected) pairs without a reward model. "
        "Watch rewards/margin and rewards/accuracy rise."
    )
    inputs: ClassVar[dict[str, PortSpec]] = {
        "model": PortSpec(PortType.MODEL, required=True),
        "dataset": PortSpec(
            PortType.DATASET, required=True, doc="Must provide preference pairs"
        ),
    }
    outputs: ClassVar[dict[str, PortSpec]] = _STREAM_OUTPUTS
    positional: ClassVar[tuple[str, ...]] = ("model", "dataset")
    params: ClassVar[dict[str, ParamSpec]] = {
        **_LOOP_PARAMS,
        "beta": ParamSpec(
            "float",
            default=0.1,
            min=0.0,
            doc="Strength of the pull toward the reference",
        ),
        "pairs_per_step": ParamSpec("int", default=16, min=1),
        "sample_every": ParamSpec(
            "int", default=10, min=0, doc="Log example pairs every N steps"
        ),
    }


@register_node
class GRPONode(ProcessNode):
    """Group Relative Policy Optimization (or RLOO) with pluggable rewards."""

    type: ClassVar[str] = "train.grpo"
    label: ClassVar[str] = "GRPO"
    category: ClassVar[str] = "Training"
    target: ClassVar[str] = "fresnel.train.grpo"
    doc: ClassVar[str] = (
        "Samples a group of completions per prompt, scores them with the wired "
        "reward functions, and reinforces the above-average ones. With a "
        "verifiable reward this is RLVR; advantage='rloo' gives RLOO."
    )
    inputs: ClassVar[dict[str, PortSpec]] = {
        "model": PortSpec(PortType.MODEL, required=True),
        "dataset": PortSpec(
            PortType.DATASET, required=True, doc="Must provide prompts"
        ),
        "reward": PortSpec(PortType.REWARD, required=True),
        "reward_2": PortSpec(PortType.REWARD, required=False),
        "reward_3": PortSpec(PortType.REWARD, required=False),
    }
    outputs: ClassVar[dict[str, PortSpec]] = _STREAM_OUTPUTS
    positional: ClassVar[tuple[str, ...]] = ("model", "dataset")
    params: ClassVar[dict[str, ParamSpec]] = {
        **_LOOP_PARAMS,
        "group_size": ParamSpec("int", default=8, min=2, doc="Completions per prompt"),
        "prompts_per_step": ParamSpec("int", default=4, min=1),
        "beta": ParamSpec(
            "float", default=0.04, min=0.0, doc="KL penalty to the reference"
        ),
        "temperature": ParamSpec("float", default=1.0, min=0.0),
        "advantage": ParamSpec("choice", default="group", choices=("group", "rloo")),
        "sample_every": ParamSpec(
            "int", default=10, min=0, doc="Log generations every N steps"
        ),
    }

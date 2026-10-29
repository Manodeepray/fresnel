"""The training node -- the one `ProcessNode` in v1.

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
            "choice", default="cpu", choices=("cpu", "cuda", "mps", "auto")
        ),
        "compile": ParamSpec(
            "bool", default=False, doc="torch.compile the model (slow to warm up)"
        ),
    }

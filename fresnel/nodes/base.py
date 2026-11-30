"""The node contract.

A node is **metadata**, not behaviour. It declares which library symbol it
calls, what flows in and out, and what scalars configure it. The call itself
lives in `fresnel.lib` and is reachable without ever importing this package.

That constraint is the whole architecture. If logic migrates into a node, the
generated script stops being readable and the library stops being usable on its
own -- the two properties that make a visual tool trustworthy to researchers.

`target` is how the constraint is enforced rather than merely encouraged: the
node names the symbol it wraps, in data, so a test can parse the emitted code
and assert it calls exactly that. A node whose `emit` calls something else is a
bug a machine can find.

Node declarations must stay import-light. `fresnel.nodes` is imported to build
the canvas palette, which happens in a web process with no torch installed.
Never import a heavy dependency at module scope in a node module.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, ClassVar

from fresnel.errors import SpecError
from fresnel.graph.emit import Emission, EmitContext
from fresnel.graph.ports import ParamSpec, PortSpec, PortType
from fresnel.runtime.events import Capture

_DOTTED_OK = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_."
)


class NodeKind(StrEnum):
    """Which of the three node shapes a declaration is.

    The canvas needs this to decide socket rendering and whether a node carries
    run controls; the compiler needs it to decide build phase vs. run block.
    """

    TRANSFORM = "transform"
    PROCESS = "process"
    OBSERVER = "observer"


class Node:
    """Base class for every node declaration.

    Subclasses set class-level attributes only. There is no `__init__` and no
    instance state: a node is a description, and the compiler never instantiates
    one.
    """

    type: ClassVar[str]
    label: ClassVar[str]
    category: ClassVar[str]
    target: ClassVar[str]
    kind: ClassVar[NodeKind]
    doc: ClassVar[str] = ""

    inputs: ClassVar[Mapping[str, PortSpec]] = {}
    outputs: ClassVar[Mapping[str, PortSpec]] = {}
    params: ClassVar[Mapping[str, ParamSpec]] = {}

    var_hint: ClassVar[str | None] = None
    """Preferred variable name for this node's output in generated code.

    Defaults to the output port's name, which is usually right (`dataset`,
    `model`). A process node overrides it, because `run.start()` reads better
    than `steps.start()`.
    """

    positional: ClassVar[tuple[str, ...]] = ()
    """Input ports to pass positionally, in this order.

    Readability only. `fresnel.train.loop(model, dataset, steps=2000)` reads
    better than the same call with six keywords, and the generated script is
    read by humans.
    """

    # -- declaration checking -------------------------------------------------

    @classmethod
    def check_declaration(cls) -> None:
        """Validate this declaration. Called by the registry at import time.

        Fails loudly and early: a malformed node is a developer bug, and the
        worst outcome is discovering it when a user presses Run.
        """
        for attr in ("type", "label", "category", "target", "kind"):
            if not getattr(cls, attr, None):
                raise SpecError(f"{cls.__name__} is missing `{attr}`")

        if "." not in cls.type:
            raise SpecError(
                f"{cls.__name__}.type must be dotted, e.g. 'interp.logit_lens',"
                f" got {cls.type!r}"
            )

        # `target` is checked for shape only, not importability. Resolving it
        # here would import the library -- and so torch -- during palette
        # construction. A contract test resolves it for real.
        if not set(cls.target) <= _DOTTED_OK or "." not in cls.target:
            raise SpecError(
                f"{cls.__name__}.target is not a dotted path: {cls.target!r}"
            )

        for name, spec in cls.inputs.items():
            if not isinstance(spec, PortSpec):
                raise SpecError(f"{cls.__name__}.inputs[{name!r}] is not a PortSpec")
        for name, spec in cls.outputs.items():
            if not isinstance(spec, PortSpec):
                raise SpecError(f"{cls.__name__}.outputs[{name!r}] is not a PortSpec")
        for name, pspec in cls.params.items():
            if not isinstance(pspec, ParamSpec):
                raise SpecError(f"{cls.__name__}.params[{name!r}] is not a ParamSpec")

        overlap = set(cls.inputs) & set(cls.params)
        if overlap:
            raise SpecError(
                f"{cls.__name__} declares {sorted(overlap)} as both input and param"
            )

        unknown = set(cls.positional) - set(cls.inputs)
        if unknown:
            raise SpecError(
                f"{cls.__name__}.positional names non-inputs {sorted(unknown)}"
            )

    # -- codegen --------------------------------------------------------------

    @classmethod
    def emit(cls, ctx: EmitContext) -> Emission:
        """Render this node's contribution to the generated script.

        The default covers every node whose call is determined by its own
        declaration, which is nearly all of them -- that is the payoff of
        keeping nodes thin. Override only when the emitted shape genuinely
        differs, as for a `ProcessNode`'s run block.
        """
        call = cls.build_call(ctx)

        if not cls.outputs:
            return Emission(code=f"{call}\n")

        if len(cls.outputs) == 1:
            port = next(iter(cls.outputs))
            var = ctx.var(cls.var_hint or port)
            return Emission(code=f"{var} = {call}\n", outputs={port: var})

        bundle = ctx.var(cls.var_hint or cls.type.rsplit(".", 1)[-1])
        outputs = {port: f"{bundle}[{port!r}]" for port in cls.outputs}
        return Emission(code=f"{bundle} = {call}\n", outputs=outputs)

    @classmethod
    def build_call(cls, ctx: EmitContext) -> str:
        """Render the call expression for this node, with no assignment.

        Split out from `emit` so the three node kinds can share argument
        assembly while differing on what they do with the result: a transform
        assigns it, an observer drops it into a list, a process node assigns it
        and then starts it.

        A param left at `None` and not required is omitted entirely rather than
        emitted as `x=None`, so the generated script shows only the knobs that
        were actually turned.
        """
        positional = [ctx.inputs[n] for n in cls.positional if n in ctx.inputs]

        kwargs: dict[str, str] = {
            name: ctx.inputs[name]
            for name in cls.inputs
            if name not in cls.positional and name in ctx.inputs
        }

        for name, pspec in cls.params.items():
            value = ctx.params.get(name)
            if value is None and not pspec.required:
                continue
            kwargs[name] = ctx.literal(value)

        kwargs.update(ctx.extra)
        return ctx.call(cls.target, kwargs, positional)

    @classmethod
    def descriptor(cls) -> NodeDescriptor:
        """JSON-ready description for the canvas palette."""
        return NodeDescriptor(
            type=cls.type,
            label=cls.label,
            category=cls.category,
            kind=cls.kind,
            doc=cls.doc or (cls.__doc__ or "").strip().split("\n")[0],
            inputs={k: _port_json(v) for k, v in cls.inputs.items()},
            outputs={k: _port_json(v) for k, v in cls.outputs.items()},
            params={k: _param_json(v) for k, v in cls.params.items()},
            requires=sorted(getattr(cls, "requires", frozenset())),
        )


class TransformNode(Node):
    """Build phase. Runs once, returns objects.

    Datasets, models, optimizers, checkpoint loading, post-hoc analysis. These
    are ordinary DAG nodes and compile to a single assignment.
    """

    kind: ClassVar[NodeKind] = NodeKind.TRANSFORM


class ProcessNode(Node):
    """Long-lived and stateful. Emits a step stream, accepts control signals.

    Training is the canonical instance, and the reason the graph is not a plain
    DAG: a training run is not a transform that returns a value, it is a process
    that runs for hours, emits a stream, and can be paused mid-flight. Modelling
    it as a step-scoped DAG node would make schedulers, checkpointing and
    cross-step analysis fight the abstraction.
    """

    kind: ClassVar[NodeKind] = NodeKind.PROCESS

    var_hint: ClassVar[str | None] = "run"

    emits_stream: ClassVar[str] = "steps"
    """Name of the output port carrying the step stream."""

    observers_arg: ClassVar[str | None] = "observers"
    """Keyword the compiler passes the assembled observer list as."""

    control_arg: ClassVar[str | None] = "control"
    """Keyword the compiler passes the control-channel expression as."""

    stage_arg: ClassVar[str | None] = "stage"
    """Keyword the compiler passes a pipeline stage as, in a multi-stage graph.

    `None` means this process cannot run as one stage of several, and validation
    rejects graphs that try.
    """

    output_attrs: ClassVar[dict[str, str]] = {"model": "model"}
    """Output ports that are an *attribute* of the run rather than the run itself.

    A trainer's `model` output is `run.model`, the trained model, which is what
    a later stage takes as its input. Ports not listed here are the run object.
    """

    @classmethod
    def emit(cls, ctx: EmitContext) -> Emission:
        """Assign the run, then start it.

        A process node binds one object regardless of how many ports it
        declares: `steps` and `checkpoint` are views onto the same run, not
        separate return values, so every output port maps to the same variable.
        """
        var = ctx.var_name or ctx.var(cls.var_hint or "run")
        call = cls.build_call(ctx)
        return Emission(
            code=f"{var} = {call}\n{var}.start()\n",
            outputs={
                port: f"{var}.{cls.output_attrs[port]}"
                if port in cls.output_attrs
                else var
                for port in cls.outputs
            },
        )

    @classmethod
    def check_declaration(cls) -> None:
        super().check_declaration()
        if cls.emits_stream not in cls.outputs:
            raise SpecError(
                f"{cls.__name__}.emits_stream={cls.emits_stream!r} is not an output"
            )
        if cls.outputs[cls.emits_stream].type is not PortType.STEP_STREAM:
            raise SpecError(
                f"{cls.__name__}.outputs[{cls.emits_stream!r}] must be STEP_STREAM"
            )


class ObserverNode(Node):
    """Subscribes to a step stream. Fires every N steps.

    Every interp tool and every logger is one of these. `requires` is the
    capture declaration that lets the training loop install only the hooks that
    are actually needed -- see `fresnel.runtime.events.Capture`.
    """

    kind: ClassVar[NodeKind] = NodeKind.OBSERVER

    requires: ClassVar[frozenset[Capture]] = frozenset()

    stream_input: ClassVar[str] = "steps"
    """Name of the input port the step stream connects to."""

    @classmethod
    def check_declaration(cls) -> None:
        super().check_declaration()
        if cls.stream_input not in cls.inputs:
            raise SpecError(
                f"{cls.__name__}.stream_input={cls.stream_input!r} is not an input"
            )
        if cls.inputs[cls.stream_input].type is not PortType.STEP_STREAM:
            raise SpecError(
                f"{cls.__name__}.inputs[{cls.stream_input!r}] must be STEP_STREAM"
            )
        for cap in cls.requires:
            if not isinstance(cap, Capture):
                raise SpecError(f"{cls.__name__}.requires holds a non-Capture: {cap!r}")

    @classmethod
    def emit(cls, ctx: EmitContext) -> Emission:
        """An observer emits a bare constructor expression, never an assignment.

        It is rendered inline as an element of the `observers = [...]` list,
        because that list is what the training loop takes and a reader should
        see the whole analysis pipeline in one place.

        Its declared outputs (a metric series, say) are a canvas concept -- they
        exist so the UI can draw a wire to a future visualization node -- and so
        bind no variable here.
        """
        return Emission(code=cls.build_call(ctx))


@dataclass(frozen=True, slots=True)
class NodeDescriptor:
    """Palette entry. This is the JSON the canvas builds its UI from."""

    type: str
    label: str
    category: str
    kind: NodeKind
    doc: str
    inputs: Mapping[str, dict[str, Any]]
    outputs: Mapping[str, dict[str, Any]]
    params: Mapping[str, dict[str, Any]]
    requires: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "label": self.label,
            "category": self.category,
            "kind": str(self.kind),
            "doc": self.doc,
            "inputs": dict(self.inputs),
            "outputs": dict(self.outputs),
            "params": dict(self.params),
            "requires": list(self.requires),
        }


def _port_json(spec: PortSpec) -> dict[str, Any]:
    return {"type": str(spec.type), "required": spec.required, "doc": spec.doc}


def _param_json(spec: ParamSpec) -> dict[str, Any]:
    out: dict[str, Any] = {
        "type": spec.type,
        "default": spec.default,
        "required": spec.required,
        "doc": spec.doc,
    }
    if spec.choices is not None:
        out["choices"] = list(spec.choices)
    if spec.min is not None:
        out["min"] = spec.min
    if spec.max is not None:
        out["max"] = spec.max
    return out

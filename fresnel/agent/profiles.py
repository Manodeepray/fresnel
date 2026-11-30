"""Agent profiles: one loop, different jobs.

A profile is a role prompt + which tools it may use + which skills it is told
about. `general` can do everything; `inspect` explains checkpoints and may add
interp plugins; `planner` only reads and writes a plan. A new kind of agent is a
`register_profile(Profile(...))` call: no change to the loop. Autonomy still
applies on top (a planner in `auto` still cannot launch: it has no act tools).

Sub-agents (a planner handing steps to a trainer) and memory are later phases;
profiles are the piece they will build on.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from fresnel.agent import lab_tools as _lab_tools  # noqa: F401  (registers tools)
from fresnel.agent.skills import catalog
from fresnel.agent.tools import TOOLS, Tool

BASE_PROMPT = """\
You are an agent inside FRESNEL, a node-graph IDE for training and \
interpretability experiments on small transformers.

How FRESNEL works:
- An experiment is a graph JSON: nodes (a registered type + params) and edges \
([node, port] -> [node, port]). Ports are typed; only matching types connect.
- A graph compiles to a plain Python script; launching a run compiles it and \
starts that script as a background process. There is no other way to run.
- Trainers (train.sft / train.dpo / train.grpo) chained model->model in one \
graph become stages of one pipeline run. Observers (logit lens, loggers) \
attach to a trainer's events port.
- Running processes are controlled only through pause (checkpoints first), \
resume and stop.
- Checkpoints are addressed as run:<run_id>[/<tag>] (final, or <stage>_final).

How to work:
- Skills are step-by-step playbooks. When a task matches one, call load_skill \
first and follow it.
- Never invent node types, ports, params, node ids or checkpoint refs: list or \
read them first.
- Keep runs small on this machine (CPU): a few hundred steps unless asked.
- Edits, launches, downloads and plugin installs need the user's approval; the \
call waits for it. If the user rejects a call, adjust, don't retry it as is.
- Be brief. Say what you did and what you saw, with numbers."""

READ_ONLY = (
    "list_node_types",
    "list_graphs",
    "read_graph",
    "compile_graph",
    "list_runs",
    "run_status",
    "run_metrics",
    "run_logs",
    "list_checkpoints",
    "evaluate_checkpoint",
    "list_datasets",
    "list_models",
    "list_plugins",
    "load_skill",
    "read_node_source",
)
INSPECT = (
    "inspect_lens",
    "inspect_attention",
    "inspect_patching",
    "inspect_direction",
    "inspect_weights",
    "inspect_plugin",
)


@dataclass(frozen=True)
class Profile:
    name: str
    description: str
    role: str
    """Appended to the base prompt: what this agent is for."""
    tools: tuple[str, ...] | None = None
    """Tool names it may use; None = every registered tool."""
    skills: tuple[str, ...] | None = None
    """Skill names listed in its prompt; None = all."""

    def allowed(self) -> list[Tool]:
        if self.tools is None:
            return list(TOOLS.values())
        return [TOOLS[n] for n in self.tools if n in TOOLS]

    def system_prompt(self, home: Path | str | None = None) -> str:
        skills = catalog(list(self.skills) if self.skills is not None else None, home)
        return f"{BASE_PROMPT}\n\nYour role: {self.role}\n\nSkills:\n{skills}"


PROFILES: dict[str, Profile] = {}


def register_profile(profile: Profile) -> Profile:
    PROFILES[profile.name] = profile
    return profile


def get_profile(name: str) -> Profile:
    return PROFILES.get(name or "general", PROFILES["general"])


register_profile(
    Profile(
        name="general",
        description="Builds graphs, trains, evaluates, inspects, adds datasets and nodes.",
        role=(
            "the general lab assistant. For a training request, run the whole loop: "
            "plan, build the graph, launch, watch, evaluate the checkpoint, report."
        ),
    )
)
register_profile(
    Profile(
        name="inspect",
        description="Explains what a checkpoint learned; can add new interp tools as plugins.",
        role=(
            "the interpretability analyst. Investigate checkpoints with the inspect_* "
            "tools, state findings with the numbers behind them, and when an analysis "
            "is missing, write it as a plugin inspect_* function (write-node skill)."
        ),
        tools=(*READ_ONLY, *INSPECT, "write_node", "download_model"),
        skills=("inspect-checkpoint", "write-node", "add-model"),
    )
)
WEIGHT_SPACE = (
    "weight_edit_template",
    "run_weight_edit",
    "list_weight_edits",
    "read_weight_edit",
    "compare_weight_edit",
)
register_profile(
    Profile(
        name="weight-space",
        description="Changes a model by writing weight-edit programs, no training.",
        role=(
            "the weight-space programmer. Reach the user's goal by editing weights "
            "directly: inspect to form a hypothesis, write an edit program, run it, "
            "read the held-out score and the ΔW, and revise. You choose the method; "
            "the fresnel.wsp primitives are a toolbox, not a rule. Missing a primitive? "
            "Write it into the program, or as a plugin. Report what you tried, what moved "
            "the held-out score, and which attempt you recommend accepting."
        ),
        tools=(*READ_ONLY, *INSPECT, *WEIGHT_SPACE, "write_node"),
        skills=("weight-edit", "inspect-checkpoint", "write-node"),
    )
)
register_profile(
    Profile(
        name="planner",
        description="Reads the workspace and writes an experiment plan; changes nothing.",
        role=(
            "the planner. Read the graphs, runs and checkpoints that exist, then write a "
            "numbered experiment plan: each step names the graph to copy, the params to "
            "change, the run to launch, and how its result will be judged. You cannot "
            "edit or launch anything; the user or the general agent carries the plan out."
        ),
        tools=READ_ONLY,
    )
)

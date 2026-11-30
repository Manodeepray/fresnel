"""Harness tools: evaluation, the Inspector views, datasets, plugins and skills.

Same rule as `tools.py`: every tool is a thin call into a public FRESNEL
function (`runtime.evaluation`, `fresnel.inspector`, `runtime.datasets`,
`runtime.plugins`, `agent.skills`), never logic of its own. Importing this
module registers the tools into the shared `TOOLS` table.

Inspector results are trimmed for the model (no full attention matrices or
singular-value lists): the numbers that support a claim, not the raw tensors.
The Inspector tab still shows the full views.
"""

from __future__ import annotations

import inspect as pyinspect
from typing import Any

from fresnel.agent.skills import all_skills
from fresnel.agent.tools import PRECHECKS, ToolError, Workspace, _int, _str, tool
from fresnel.errors import FresnelError
from fresnel.registry import get_node, has_node, load_builtin_nodes


def _arr(doc: str) -> dict[str, Any]:
    return {"type": "array", "items": {"type": "string"}, "description": doc}


def _guard(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Library errors (bad ref, bad prompt) become a message the model can fix."""
    try:
        return fn(*args, **kwargs)
    except (FresnelError, ValueError, FileNotFoundError, KeyError) as exc:
        raise ToolError(str(exc)) from exc


def _model(ws: Workspace, ref: str) -> Any:
    from fresnel.runtime.checkpoints import load_model

    return _guard(load_model, ref, "cpu", ws.home)


# -- skills ------------------------------------------------------------------


@tool(
    "load_skill",
    "Read a skill (a step-by-step playbook) by name. Skills are listed in the system prompt.",
    "read",
    name=_str("Skill name"),
)
def load_skill(ws: Workspace, name: str) -> str:
    skills = all_skills(ws.home)
    if name not in skills:
        raise ToolError(f"no skill {name!r}; have: {', '.join(sorted(skills))}")
    return skills[name].body


@tool(
    "read_node_source",
    "The Python source of a registered node type (to copy its shape for a new node).",
    "read",
    type=_str("Node type, e.g. data.char_dataset"),
)
def read_node_source(ws: Workspace, type: str) -> str:
    load_builtin_nodes()
    if not has_node(type):
        raise ToolError(f"unknown node type {type!r}; call list_node_types")
    return pyinspect.getsource(get_node(type))


# -- evaluation & checkpoints ----------------------------------------------------


@tool(
    "list_checkpoints", "Saved checkpoints, newest first (ref, run, trainer).", "read"
)
def list_checkpoints(ws: Workspace) -> list[dict[str, Any]]:
    from fresnel.runtime.checkpoints import list_checkpoints as ls

    return ls(ws.home)[:40]


@tool(
    "evaluate_checkpoint",
    "Evaluate a checkpoint on its run's data: val loss, held-out and train "
    "exact-match accuracy (task datasets), and sample answers. CPU, a few seconds.",
    "read",
    ref=_str("run:<run_id>[/<tag>], e.g. run:abc/final"),
    n_=_int("Problems per accuracy estimate (default 64, max 256)"),
)
def evaluate_checkpoint(ws: Workspace, ref: str, n: int = 64) -> dict[str, Any]:
    from fresnel.runtime.evaluation import evaluate_checkpoint as ev

    return _guard(ev, ref, n=max(8, min(int(n), 256)), home=ws.home)  # type: ignore[no-any-return]


# -- inspector views -------------------------------------------------------------


@tool(
    "inspect_lens",
    "Logit lens: each layer's top next-token guesses at every position.",
    "read",
    ref=_str("Checkpoint ref"),
    text=_str("Prompt, e.g. 12+07="),
)
def inspect_lens(ws: Workspace, ref: str, text: str) -> dict[str, Any]:
    import fresnel.inspector as insp

    out = _guard(insp.logit_lens, _model(ws, ref).model, text, top_k=3)
    return {k: out[k] for k in ("tokens", "layers", "top", "entropy") if k in out}


@tool(
    "inspect_attention",
    "Head-type scores (previous-token, first-token, induction) and labels per head.",
    "read",
    ref=_str("Checkpoint ref"),
    text=_str("Prompt"),
)
def inspect_attention(ws: Workspace, ref: str, text: str) -> dict[str, Any]:
    import fresnel.inspector as insp

    out = _guard(insp.attention, _model(ws, ref).model, text)
    out.pop("patterns", None)
    return out  # type: ignore[no-any-return]


@tool(
    "inspect_patching",
    "Activation patching clean -> corrupt: how much each layer/site restores the "
    "clean answer (1 = fully). Prompts must tokenize to the same length.",
    "read",
    ref=_str("Checkpoint ref"),
    clean=_str("Clean prompt, e.g. 12+07="),
    corrupt=_str("Corrupted prompt, e.g. 13+07="),
)
def inspect_patching(
    ws: Workspace, ref: str, clean: str, corrupt: str
) -> dict[str, Any]:
    import fresnel.inspector as insp

    return _guard(insp.activation_patching, _model(ws, ref).model, clean, corrupt)  # type: ignore[no-any-return]


@tool(
    "inspect_direction",
    "Difference-of-means concept direction between two prompt sets (>= 2 each): "
    "best layer, separation, and the weight columns that write it.",
    "read",
    ref=_str("Checkpoint ref"),
    positive=_arr("Prompts with the concept"),
    negative=_arr("Prompts without it"),
)
def inspect_direction(
    ws: Workspace, ref: str, positive: list[str], negative: list[str]
) -> dict[str, Any]:
    import fresnel.inspector as insp

    out = _guard(insp.find_direction, _model(ws, ref).model, positive, negative)
    out.pop("direction", None)
    return out  # type: ignore[no-any-return]


@tool(
    "inspect_weights",
    "Weight spectra per matrix (norms, stable rank, Hill alpha); with compare_to, "
    "how much each matrix changed between two checkpoints (dW).",
    "read",
    ref=_str("Checkpoint ref"),
    compare_to_=_str("Optional second checkpoint ref for dW"),
)
def inspect_weights(ws: Workspace, ref: str, compare_to: str = "") -> dict[str, Any]:
    import fresnel.inspector as insp

    a = _model(ws, ref).model
    if compare_to:
        out = _guard(insp.weight_diff, a, _model(ws, compare_to).model)
    else:
        out = _guard(insp.weight_stats, a)
    for row in out.get("matrices", []):
        row.pop("svals", None)
    return out  # type: ignore[no-any-return]


@tool(
    "inspect_plugin",
    "Run an installed plugin's inspect_* function on a checkpoint (see list_plugins).",
    "read",
    ref=_str("Checkpoint ref"),
    plugin=_str("Plugin name"),
    function=_str("inspect_* function name"),
    kwargs_={"type": "object", "description": "Extra keyword arguments"},
)
def inspect_plugin(
    ws: Workspace,
    ref: str,
    plugin: str,
    function: str,
    kwargs: dict[str, Any] | None = None,
) -> Any:
    from fresnel.runtime.plugins import enable, inspect_function

    enable(ws.home)
    fn = _guard(inspect_function, plugin, function)
    return _guard(fn, _model(ws, ref), **(kwargs or {}))


# -- datasets ----------------------------------------------------------------------


@tool("list_datasets", "Downloaded text datasets (name, absolute path, size).", "read")
def list_datasets(ws: Workspace) -> list[dict[str, Any]]:
    from fresnel.runtime.datasets import list_datasets as ls

    return ls(ws.home)


def _check_download(
    ws: Workspace, source: str, name: str, split: str = "train", column: str = "text"
) -> None:
    from fresnel.runtime.datasets import NAME

    if not NAME.match(name):
        raise ToolError("name must be letters, digits, '-' or '_' (max 64)")
    if not source.startswith(("https://", "http://", "hf:")):
        raise ToolError("source must be an http(s) URL or hf:<repo>[:<config>]")


@tool(
    "download_dataset",
    "Download a plain-text URL or a Hugging Face dataset (hf:<repo>[:<config>]) to "
    "<home>/datasets/<name>.txt (50 MB cap). Use the returned path in data.char_dataset.",
    "act",
    source=_str("https URL or hf:<repo>[:<config>]"),
    name=_str("Short name for the file"),
    split_=_str("HF split (default train)"),
    column_=_str("HF text column (default text)"),
)
def download_dataset(
    ws: Workspace, source: str, name: str, split: str = "train", column: str = "text"
) -> dict[str, Any]:
    from fresnel.runtime.datasets import download

    _check_download(ws, source, name)
    try:
        return download(source, name, split=split, column=column, home=ws.home)
    except OSError as exc:  # network errors
        raise ToolError(f"download failed: {exc}") from exc


# -- plugins -------------------------------------------------------------------


@tool(
    "list_plugins",
    "Installed plugins: their node types, inspect_* functions, and import errors.",
    "read",
)
def list_plugins(ws: Workspace) -> list[dict[str, Any]]:
    from fresnel.runtime.plugins import list_plugins as ls

    return ls(ws.home)


def _check_plugin(ws: Workspace, name: str, code: str, test_code: str = "") -> None:
    from fresnel.runtime.plugins import NAME

    if not NAME.match(name):
        raise ToolError("plugin name must be lower_snake_case, 2-41 characters")
    for label, src in (("code", code), ("test_code", test_code)):
        try:
            compile(src, f"<{label}>", "exec")
        except SyntaxError as exc:
            raise ToolError(f"{label} has a syntax error: {exc}") from exc
    if not test_code.strip():
        raise ToolError("include test_code: a pytest test that exercises the plugin")


@tool(
    "write_node",
    "Install a plugin module (new node types and/or inspect_* functions). It is "
    "imported and its test run in a separate process; installed only if both pass. "
    "Load the write-node skill first.",
    "act",
    name=_str("Plugin module name, lower_snake_case"),
    code=_str("The module source"),
    test_code=_str("pytest source; import the plugin as fresnel_plugins.<name>"),
)
def write_node(ws: Workspace, name: str, code: str, test_code: str) -> dict[str, Any]:
    from fresnel.runtime.plugins import install

    _check_plugin(ws, name, code, test_code)
    return _guard(install, name, code, test_code, home=ws.home)  # type: ignore[no-any-return]


PRECHECKS["download_dataset"] = _check_download
PRECHECKS["write_node"] = _check_plugin

"""Harness tools: evaluation, the Inspector views, datasets, plugins and skills.

Same rule as `tools.py`: every tool is a thin call into a public FRESNEL
function (`runtime.evaluation`, `fresnel.inspector`, `runtime.datasets`, `runtime.hfmodels`,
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


# -- models (Hugging Face Hub) ---------------------------------------------------


@tool(
    "list_models",
    "Downloaded Hugging Face models (repo, local path, size) and whether HF_TOKEN is set.",
    "read",
)
def list_models(ws: Workspace) -> dict[str, Any]:
    from fresnel.agent.providers import load_env
    from fresnel.runtime.hfmodels import hf_token
    from fresnel.runtime.hfmodels import list_models as ls

    load_env()
    return {"models": ls(ws.home), "hf_token_set": hf_token() is not None}


def _check_model(
    ws: Workspace, repo: str, revision: str = "main", max_mb: int = 2048
) -> None:
    from fresnel.runtime.hfmodels import MAX_MB, ModelDownloadError, _check_repo

    try:
        _check_repo(repo, revision or "main")
    except ModelDownloadError as exc:
        raise ToolError(str(exc)) from exc
    if not 1 <= int(max_mb) <= MAX_MB:
        raise ToolError(f"max_mb must be 1-{MAX_MB}")


@tool(
    "download_model",
    "Download a Hugging Face model repo (config, tokenizer, safetensors weights) to "
    "<home>/models/<org>__<name>/, using HF_TOKEN from .env for gated/private repos. "
    "Size is checked before downloading (default cap 2048 MB, max 4096).",
    "act",
    repo=_str("Hub repo id, e.g. openai-community/gpt2"),
    revision_=_str("Branch, tag or commit (default main)"),
    max_mb_=_int("Size cap in MB (default 2048, max 4096)"),
)
def download_model(
    ws: Workspace, repo: str, revision: str = "main", max_mb: int = 2048
) -> dict[str, Any]:
    from fresnel.agent.providers import load_env
    from fresnel.runtime.hfmodels import download

    _check_model(ws, repo, revision, max_mb)
    load_env()  # HF_TOKEN from .env
    try:
        out: dict[str, Any] = _guard(
            download,
            repo,
            revision=revision or "main",
            max_mb=int(max_mb),
            home=ws.home,
        )
        return out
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


# -- weight-space programming --------------------------------------------------


def _check_edit(ws: Workspace, base: str, code: str, **_: Any) -> None:
    try:
        compile(code, "<edit program>", "exec")
    except SyntaxError as exc:
        raise ToolError(f"program has a syntax error: {exc}") from exc
    if "def edit" not in code:
        raise ToolError("the program must define `def edit(ctx)`")
    if not base.startswith("run:"):
        raise ToolError("base must be a checkpoint ref, run:<id>[/<tag>]")


def _trim_edit(rec: dict[str, Any]) -> dict[str, Any]:
    """Scores and stats for the model, not every held-out row."""
    out = {k: v for k, v in rec.items() if k not in ("program",)}
    held = dict(out.get("heldout") or {})
    rows = held.pop("rows", [])
    held["examples_changed"] = [r for r in rows if r["base"] != r["edited"]][:8]
    out["heldout"] = held
    w = dict(out.get("weights") or {})
    w.pop("heatmap", None)
    out["weights"] = w
    return out


@tool(
    "weight_edit_template",
    "A starter edit program (def edit(ctx)) with the ctx API documented at the top. "
    "Load the weight-edit skill first.",
    "read",
    goal_=_str("What the edit should achieve, for the docstring"),
    layer_=_int("Layer the starter recipe edits"),
)
def weight_edit_template(ws: Workspace, goal: str = "", layer: int = 1) -> str:
    from fresnel.runtime.wsp import template

    return template(goal or "remove a failure mode", layer)


@tool(
    "run_weight_edit",
    "Run an edit program against a checkpoint: out of process, on a copy, under a "
    "forward-pass budget. Returns notes, ΔW stats and the held-out score "
    "(base vs edited). The base is never modified. Failures come back as results.",
    "act",
    base=_str("Checkpoint ref to edit, run:<id>[/<tag>]"),
    code=_str("Python source defining def edit(ctx)"),
    goal_=_str("One line: what this attempt is for"),
    budget_=_int("Forward-pass budget (default 4096)"),
    parent_=_str("The edit id this attempt revises, if any"),
)
def run_weight_edit(
    ws: Workspace,
    base: str,
    code: str,
    goal: str = "",
    budget: int = 4096,
    parent: str = "",
) -> dict[str, Any]:
    from fresnel.runtime.wsp import run_program

    rec = _guard(
        run_program,
        base,
        code,
        goal=goal,
        budget=int(budget),
        parent=parent or None,
        home=ws.home,
    )
    return _trim_edit(rec)


@tool(
    "list_weight_edits",
    "Every weight-edit attempt: base, goal, ok, held-out score.",
    "read",
)
def list_weight_edits(ws: Workspace) -> list[dict[str, Any]]:
    from fresnel.runtime.wsp import list_edits

    return [
        {
            "id": e["id"],
            "base": e["base"],
            "goal": e.get("goal", ""),
            "ok": e["ok"],
            "state": e.get("state"),
            "parent": e.get("parent"),
            "base_accuracy": e["heldout"].get("base_accuracy"),
            "edited_accuracy": e["heldout"].get("edited_accuracy"),
            "error": (e.get("result") or {}).get("error"),
        }
        for e in list_edits(ws.home)
    ]


@tool(
    "read_weight_edit",
    "One attempt in full: its program source, notes, report, ΔW stats, held-out score.",
    "read",
    id=_str("Edit id, wsp-<hex8>"),
)
def read_weight_edit(ws: Workspace, id: str) -> dict[str, Any]:
    from fresnel.runtime.wsp import read_edit

    rec = _guard(read_edit, id, ws.home)
    out = _trim_edit(rec)
    out["program"] = rec["program"]
    return out


@tool(
    "compare_weight_edit",
    "Base vs edited on one prompt: how far each layer's residual stream moved per "
    "token, and each position's top next token under both.",
    "read",
    id=_str("Edit id"),
    text=_str("Prompt"),
)
def compare_weight_edit(ws: Workspace, id: str, text: str) -> dict[str, Any]:
    from fresnel.runtime.wsp import compare

    return _guard(compare, id, text, "cpu", ws.home)  # type: ignore[no-any-return]


PRECHECKS["run_weight_edit"] = _check_edit
PRECHECKS["download_dataset"] = _check_download
PRECHECKS["write_node"] = _check_plugin
PRECHECKS["download_model"] = _check_model

"""Weight-space programming runtime: run edit programs, score them, keep them.

An **edit program** is a Python file with `def edit(ctx)` that changes
`ctx.model`'s weights (the agent writes it, or a person does in the
Weight-space tab). Nothing about *how* to edit is fixed here: rank-1
projections, head scaling, SVD truncation, steering into a bias — whatever the
program does is the edit. The runtime owns only what must be trustworthy:

- **Out of process.** `run_program` writes the program into a fresh edit dir
  and runs `python -m fresnel.runtime.wsp_worker` on it with a timeout. The
  base checkpoint is only read.
- **Budget.** Every forward pass (per sequence) is metered by the worker; the
  program is stopped when it runs out.
- **Held-out.** The program sees training-split examples only. After it
  exits, the parent scores base vs edited on the task's validation split.
- **Record.** ΔW is recovered by diffing the weights (so it is exact whatever
  the program did) and stored with its stats, the program, its notes and the
  score.

Each attempt is a run dir, `<home>/runs/wsp-<hex8>/`, so the Runs tab,
lineage (its `graph.json` loads the base via `models.from_checkpoint`), the
Inspector (`run:wsp-<hex8>/edited`) and `evaluate_checkpoint` all work on it
unchanged. Discard deletes the dir; accept marks it kept.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from fresnel.errors import FresnelError
from fresnel.runtime.checkpoints import checkpoint_path
from fresnel.runtime.control import home_dir

DEFAULT_BUDGET = 4096
MAX_BUDGET = 200_000
DEFAULT_TIMEOUT = 300
MAX_TIMEOUT = 1800
MAX_CODE = 100_000
N_EXAMPLES = 512
EDIT_ID = re.compile(r"^wsp-[0-9a-f]{8}$")
BLOCKS = 16
"""Column blocks per matrix in the ΔW heatmap."""


class WspError(FresnelError):
    """A bad edit request, or an edit id that does not exist."""


TEMPLATE = '''"""Edit program: {goal}

The harness calls edit(ctx) once, on a copy of the base model.
  ctx.model      the copy; change its weights in place
  ctx.base       the original (read only)
  ctx.examples   training-split {{"prompt", "answer"}} pairs (never held-out)
  ctx.answers(prompts, model=None)  greedy answers; metered
  ctx.adapter    fresnel.inspector adapter of ctx.model (write_matrices, run)
  ctx.note(text) / ctx.report[...]  shown with the result
Every forward pass costs budget; the harness stops the program at the limit.
fresnel.wsp has primitives (capture, contrast_direction, score_columns,
rank1_delta, apply_deltas); this starter is one recipe built from them.
"""

import torch

from fresnel import wsp


def edit(ctx):
    # 1. find where the base fails (training split only)
    sample = ctx.examples[:96]
    got = ctx.answers([e["prompt"] for e in sample], model=ctx.base)
    wrong = [e["prompt"] for e, g in zip(sample, got) if g != e["answer"]]
    right = [e["prompt"] for e, g in zip(sample, got) if g == e["answer"]]
    ctx.note(f"base: {{len(right)}}/{{len(sample)}} right on the probe sample")
    if len(wrong) < 2 or len(right) < 2:
        ctx.note("not enough failures (or successes) to contrast; no edit")
        return

    # 2. direction separating failures from successes, after layer LAYER
    LAYER, K, ALPHA = {layer}, 16, 1.0
    out = wsp.contrast_rank1(
        ctx.base,
        wrong[:32],
        right[:32],
        [{{"layer": LAYER, "matrix": "mlp_out", "k": K, "alpha": ALPHA}}],
    )

    # 3. apply the rank-1 delta to the copy
    params = dict(ctx.model.named_parameters())
    for name, dw in out["deltas"].items():
        params[name].add_(dw)
    step = out["steps"][0]
    ctx.note(f"layer {{LAYER}}: direction accuracy {{step['accuracy']}}, "
             f"top-{{K}} columns cover {{step['coverage']:.0%}} of the gap")
    ctx.report["columns"] = step["columns"]
'''


def template(goal: str = "remove a failure mode", layer: int = 1) -> str:
    return TEMPLATE.format(goal=goal.replace('"', "'")[:200], layer=int(layer))


def edits_dir(home: Path | str | None = None) -> Path:
    return home_dir(home) / "runs"


def _edit_root(edit_id: str, home: Path | str | None) -> Path:
    if not EDIT_ID.match(edit_id):
        raise WspError(f"not an edit id: {edit_id!r}")
    root = edits_dir(home) / edit_id
    if not (root / "wsp" / "edit.json").is_file():
        raise WspError(f"no edit {edit_id}")
    return root


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def _status(root: Path, status: str, message: str, **extra: Any) -> None:
    _write(
        root / "status.json",
        {
            "run_id": root.name,
            "status": status,
            "step": None,
            "total_steps": None,
            "loss": None,
            "message": message,
            "pid": None,
            "updated_at": time.time(),
            "kind": "wsp_edit",
            **extra,
        },
    )


def _examples(task: Any, n: int) -> tuple[list[dict[str, str]], int]:
    """Training-split prompts for the program, and the answer length."""
    problems = getattr(task, "train_problems", None)
    if not problems or not hasattr(task, "prompt_of"):
        return [], 8
    rows = [
        {"prompt": task.prompt_of(a, b), "answer": task.answer_of(a, b)}
        for a, b in problems[:n]
    ]
    return rows, int(getattr(task, "max_answer_len", 8))


def _diff(base_sd: dict[str, Any], edit_sd: dict[str, Any]) -> dict[str, Any]:
    """Exact ΔW of every changed tensor, plus the stats the UI shows."""
    import torch

    deltas: dict[str, torch.Tensor] = {}
    total = changed = 0
    for name, b in base_sd.items():
        if not torch.is_floating_point(b):
            continue
        total += b.numel()
        dw = edit_sd[name].float() - b.float()
        nz = int((dw != 0).sum())
        if nz:
            deltas[name] = dw
            changed += nz
    mats = []
    heat_rows: list[list[float]] = []
    heat_labels: list[str] = []
    per_layer: dict[int, float] = {}
    for name, dw in deltas.items():
        m = re.search(r"blocks\.(\d+)\.", name)
        layer = int(m.group(1)) if m else -1
        w = base_sd[name].float()
        fro = float(dw.norm())
        row: dict[str, Any] = {
            "name": name,
            "layer": layer,
            "shape": list(dw.shape),
            "dw_fro": round(fro, 6),
            "relative": round(fro / (float(w.norm()) + 1e-12), 6),
            "frac_changed": round(float((dw != 0).float().mean()), 6),
        }
        if dw.dim() == 2:
            s = torch.linalg.svdvals(dw)
            energy = float((s**2).sum()) + 1e-12
            row["rank"] = int((s > s[0] * 1e-5).sum()) if s.numel() and s[0] > 0 else 0
            row["rank1_energy"] = round(float(s[0] ** 2) / energy, 6)
            row["svals"] = [round(float(v), 6) for v in s[:6]]
            cols = dw.norm(dim=0)
            blocks = torch.tensor_split(cols, min(BLOCKS, cols.numel()))
            heat_rows.append([round(float(b.norm()), 6) for b in blocks])
            heat_labels.append(name.replace("blocks.", "L").replace(".weight", ""))
        mats.append(row)
        if layer >= 0:
            per_layer[layer] = per_layer.get(layer, 0.0) + fro**2
    n_layers = 1 + max(
        (int(m.group(1)) for k in base_sd if (m := re.search(r"blocks\.(\d+)\.", k))),
        default=-1,
    )
    width = max((len(r) for r in heat_rows), default=0)
    return {
        "deltas": deltas,
        "stats": {
            "n_params": total,
            "n_changed": changed,
            "frac_changed": round(changed / max(total, 1), 8),
            "matrices": mats,
            "per_layer": [
                round(per_layer.get(i, 0.0) ** 0.5, 6) for i in range(n_layers)
            ],
            "heatmap": {
                "rows": heat_labels,
                "data": [r + [0.0] * (width - len(r)) for r in heat_rows],
            },
        },
    }


def run_program(
    base: str,
    code: str,
    *,
    goal: str = "",
    budget: int = DEFAULT_BUDGET,
    timeout: int = DEFAULT_TIMEOUT,
    n_eval: int = 200,
    device: str = "cpu",
    author: str = "agent",
    parent: str | None = None,
    home: Path | str | None = None,
) -> dict[str, Any]:
    """Run one edit program against checkpoint `base` (`run:<id>[/<tag>]`).

    Always returns the edit's record (also when the program failed: then
    `status == "failed"` and `result.error` says why), so a caller can read
    the error and try again.
    """
    import torch

    from fresnel.lib.models import from_checkpoint
    from fresnel.lib.wsp import heldout_eval
    from fresnel.runtime.evaluation import _dataset_for

    if not code.strip() or len(code) > MAX_CODE:
        raise WspError(f"program must be 1..{MAX_CODE} characters")
    if "def edit" not in code:
        raise WspError("the program must define `def edit(ctx)`")
    budget = max(1, min(int(budget), MAX_BUDGET))
    timeout = max(5, min(int(timeout), MAX_TIMEOUT))
    if parent is not None:
        _edit_root(parent, home)
    base_path = checkpoint_path(base, home)
    base_dir = base_path.parent.parent
    base_ref = f"run:{base_dir.name}/{base_path.stem}"
    try:
        task = _dataset_for(base_dir)
    except FresnelError:
        task = None
    examples, answer_len = _examples(task, N_EXAMPLES)

    edit_id = f"wsp-{secrets.token_hex(4)}"
    root = edits_dir(home) / edit_id
    (root / "wsp").mkdir(parents=True)
    (root / "checkpoints").mkdir()
    (root / "wsp" / "program.py").write_text(code)
    try:
        base_graph = json.loads((base_dir / "graph.json").read_text())
    except (OSError, ValueError):
        base_graph = {}
    data_nodes = [
        n
        for n in base_graph.get("nodes", [])
        if str(n.get("type", "")).startswith("data.")
    ][:1]
    _write(
        root / "graph.json",
        {
            "version": 1,
            "name": f"wsp edit of {base_ref}" + (f": {goal}" if goal else ""),
            "nodes": [
                {
                    "id": "base",
                    "type": "models.from_checkpoint",
                    "params": {"path": base_ref},
                },
                *data_nodes,
            ],
            "edges": [],
        },
    )
    record: dict[str, Any] = {
        "id": edit_id,
        "base": base_ref,
        "goal": goal,
        "author": author,
        "parent": parent,
        "budget": budget,
        "created_at": time.time(),
        "state": "draft",
    }
    _write(root / "wsp" / "edit.json", record)
    _write(
        root / "wsp" / "job.json",
        {
            "base_path": str(base_path),
            "budget": budget,
            "device": device,
            "goal": goal,
            "examples": examples,
            "max_answer_len": answer_len,
        },
    )
    _status(root, "running", "edit program running", base=base_ref)

    env = {**os.environ, "FRESNEL_HOME": str(home_dir(home))}
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "fresnel.runtime.wsp_worker", str(root)],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )
        tail = (proc.stderr or "")[-2000:]
    except subprocess.TimeoutExpired:
        tail = ""
        _write(
            root / "wsp" / "result.json",
            {"ok": False, "kind": "timeout", "error": f"program exceeded {timeout}s"},
        )
    try:
        result = json.loads((root / "wsp" / "result.json").read_text())
    except (OSError, ValueError):
        result = {"ok": False, "kind": "crash", "error": "worker died", "stderr": tail}

    record["result"] = result
    if result.get("ok"):
        edited_path = root / "checkpoints" / "edited.pt"
        base_sd = torch.load(base_path, map_location="cpu", weights_only=False)["model"]
        edit_sd = torch.load(edited_path, map_location="cpu", weights_only=False)[
            "model"
        ]
        diff = _diff(base_sd, edit_sd)
        torch.save(diff["deltas"], root / "wsp" / "delta.pt")
        record["weights"] = diff["stats"]
        if task is not None and hasattr(task, "val_problems"):
            b = from_checkpoint(str(base_path), device=device)
            e = from_checkpoint(str(edited_path), device=device)
            record["heldout"] = heldout_eval(b, e, task, n=n_eval)
        else:
            record["heldout"] = {"available": False}
        _status(root, "finished", "edit ready", base=base_ref)
    else:
        _status(root, "failed", str(result.get("error", "failed"))[:300], base=base_ref)
    _write(root / "wsp" / "edit.json", record)
    return _summary(record, full=True)


def _summary(record: dict[str, Any], full: bool = False) -> dict[str, Any]:
    out = dict(record)
    held = dict(out.get("heldout") or {})
    if not full:
        held.pop("rows", None)
        w = dict(out.get("weights") or {})
        w.pop("heatmap", None)
        if w:
            w["matrices"] = [
                {k: v for k, v in m.items() if k != "svals"}
                for m in w.get("matrices", [])
            ]
        out["weights"] = w
    out["heldout"] = held
    out["ok"] = bool((out.get("result") or {}).get("ok"))
    return out


def list_edits(home: Path | str | None = None) -> list[dict[str, Any]]:
    """Every edit attempt, newest first, without heavy fields."""
    out = []
    for p in edits_dir(home).glob("wsp-*/wsp/edit.json"):
        try:
            out.append(_summary(json.loads(p.read_text())))
        except (OSError, ValueError):
            continue
    return sorted(out, key=lambda r: -float(r.get("created_at", 0)))


def read_edit(edit_id: str, home: Path | str | None = None) -> dict[str, Any]:
    root = _edit_root(edit_id, home)
    record = _summary(json.loads((root / "wsp" / "edit.json").read_text()), full=True)
    record["program"] = (root / "wsp" / "program.py").read_text()
    return record


def set_state(
    edit_id: str, state: str, home: Path | str | None = None
) -> dict[str, Any]:
    """`accepted` keeps the edit as a checkpoint to build on; `draft` undoes that."""
    if state not in ("accepted", "draft"):
        raise WspError("state must be accepted or draft")
    root = _edit_root(edit_id, home)
    record = json.loads((root / "wsp" / "edit.json").read_text())
    if state == "accepted" and not (record.get("result") or {}).get("ok"):
        raise WspError("a failed edit cannot be accepted")
    record["state"] = state
    _write(root / "wsp" / "edit.json", record)
    return _summary(record)


def discard(edit_id: str, home: Path | str | None = None) -> dict[str, Any]:
    """Delete the attempt's directory. The base checkpoint is not touched."""
    root = _edit_root(edit_id, home)
    shutil.rmtree(root)
    return {"discarded": edit_id}


def compare(
    edit_id: str, text: str, device: str = "cpu", home: Path | str | None = None
) -> dict[str, Any]:
    """Base vs edited on one prompt: per layer and token, how far the residual
    stream moved, and each position's top next token under both models."""
    import torch

    from fresnel.runtime.checkpoints import load_model

    record = read_edit(edit_id, home)
    if not record["ok"]:
        raise WspError(f"edit {edit_id} has no edited checkpoint")
    base = load_model(record["base"], device, home)
    edited = load_model(f"run:{edit_id}/edited", device, home)
    ids = base.encode(text)
    with torch.no_grad():
        cb, ce = base.run(ids), edited.run(ids)
        rb, re_ = cb.resid(), ce.resid()
        moved = [
            [round(float(v), 5) for v in (re_[i][0] - rb[i][0]).float().norm(dim=-1)]
            for i in range(1, len(rb))
        ]
        lb = base.model(ids)
        le = edited.model(ids)
        lb = lb[0] if isinstance(lb, tuple) else lb
        le = le[0] if isinstance(le, tuple) else le
    vocab = base.vocab or []
    tok = [vocab[int(i)] for i in ids[0]]

    def top(logits: Any) -> list[str]:
        return [vocab[int(i)] for i in logits[0].argmax(-1)]

    return {
        "tokens": tok,
        "layers": [f"L{i}" for i in range(len(moved))],
        "moved": moved,
        "base_next": top(lb),
        "edited_next": top(le),
    }

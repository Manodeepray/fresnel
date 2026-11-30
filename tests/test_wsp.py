"""Weight-space programming: toolbox math, the program harness, storage, API.

Tiny untrained NanoGPT checkpoints only; nothing here trains.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from fresnel import wsp
from fresnel.lib.models import NanoGPT
from fresnel.lib.tasks import arithmetic
from fresnel.runtime import wsp as rt

TASK = arithmetic(n_digits=2)


def _model(seed: int = 0) -> NanoGPT:
    torch.manual_seed(seed)
    m = NanoGPT(
        vocab_size=TASK.vocab_size,
        block_size=TASK.block_size,
        n_layer=2,
        n_head=2,
        d_model=32,
    ).eval()
    m.vocab = TASK.vocab  # type: ignore[assignment]
    return m


@pytest.fixture
def base(tmp_path: Path) -> str:
    """A finished run `base` with an arithmetic data node and a final checkpoint."""
    root = tmp_path / "runs" / "base"
    (root / "checkpoints").mkdir(parents=True)
    m = _model()
    torch.save(
        {"model": m.state_dict(), "model_config": m.config(), "vocab": TASK.vocab},
        root / "checkpoints" / "final.pt",
    )
    graph = {
        "name": "base",
        "nodes": [{"id": "d", "type": "data.arithmetic", "params": {"n_digits": 2}}],
        "edges": [],
    }
    (root / "graph.json").write_text(json.dumps(graph))
    (root / "status.json").write_text(json.dumps({"status": "finished"}))
    return "run:base/final"


POS = [TASK.prompt_of(a, b) for a, b in TASK.train_problems[:4]]
NEG = [TASK.prompt_of(a, b) for a, b in TASK.train_problems[4:8]]


# -- toolbox ---------------------------------------------------------------------


def test_rank1_delta_alpha1_removes_the_columns_component() -> None:
    m = _model()
    u = torch.nn.functional.normalize(torch.randn(32), dim=0)
    cols = [0, 5, 7]
    delta = wsp.rank1_delta(m, 1, "mlp_out", u, cols, alpha=1.0)
    ((name, dw),) = delta.items()
    assert name == "blocks.1.mlp.proj.weight"
    assert torch.linalg.matrix_rank(dw) == 1
    w = dict(m.named_parameters())["blocks.1.mlp.proj.weight"].detach()
    new = w + dw
    assert torch.allclose(u @ new[:, cols], torch.zeros(3), atol=1e-6)
    others = [j for j in range(w.shape[1]) if j not in cols]
    assert torch.equal(new[:, others], w[:, others])


def test_apply_deltas_copies_and_reverts() -> None:
    m = _model()
    before = {k: v.clone() for k, v in m.state_dict().items()}
    d = {"blocks.0.attn.proj.weight": torch.ones(32, 32)}
    e = wsp.apply_deltas(m, d)
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items())
    back = wsp.apply_deltas(e, d, sign=-1)
    assert torch.allclose(
        back.state_dict()["blocks.0.attn.proj.weight"],
        before["blocks.0.attn.proj.weight"],
        atol=1e-6,
    )


def test_budget_raises_before_the_pass() -> None:
    b = wsp.Budget(5)
    with pytest.raises(wsp.BudgetExceeded):
        wsp.capture(_model(), POS + NEG, [(0, "mlp_out")], budget=b)
    assert b.used == 5


def test_contrast_rank1_recipe() -> None:
    m = _model()
    out = wsp.contrast_rank1(m, POS, NEG, [{"layer": 1, "k": 4}])
    (step,) = out["steps"]
    assert len(step["columns"]) == 4 and 0 <= step["accuracy"] <= 1
    assert out["edited"] is not m


# -- harness -----------------------------------------------------------------------

SCALE = """
def edit(ctx):
    ctx.note("scaling one mlp")
    ctx.model.blocks[0].mlp.proj.weight.mul_(0.5)
    ctx.report["scaled"] = "blocks.0.mlp.proj"
"""


def test_program_runs_and_is_scored(tmp_path: Path, base: str) -> None:
    rec = rt.run_program(base, SCALE, goal="halve", home=tmp_path, n_eval=20)
    assert rec["ok"], rec["result"]
    assert rec["result"]["notes"] == ["scaling one mlp"]
    assert rec["result"]["report"]["scaled"] == "blocks.0.mlp.proj"
    (mat,) = rec["weights"]["matrices"]
    assert mat["name"] == "blocks.0.mlp.proj.weight" and mat["frac_changed"] == 1.0
    assert rec["heldout"]["available"] and rec["heldout"]["n"] == 20
    root = tmp_path / "runs" / rec["id"]
    assert (root / "checkpoints" / "edited.pt").is_file()
    assert json.loads((root / "status.json").read_text())["status"] == "finished"
    # the base is never touched
    sd = torch.load(tmp_path / "runs/base/checkpoints/final.pt", weights_only=False)[
        "model"
    ]
    assert torch.equal(
        sd["blocks.0.mlp.proj.weight"],
        _model().state_dict()["blocks.0.mlp.proj.weight"],
    )
    # it is a run like any other: lineage + loadable as a checkpoint
    from fresnel.runtime.checkpoints import load_model
    from fresnel.runtime.compare import parent_of

    graph = json.loads((root / "graph.json").read_text())
    assert parent_of(graph, None, tmp_path) == "base"
    assert load_model(f"run:{rec['id']}/edited", "cpu", tmp_path).n_layers == 2


def test_program_sees_no_heldout_problems(tmp_path: Path, base: str) -> None:
    rec = rt.run_program(
        base,
        "def edit(ctx):\n    ctx.report['prompts'] = [e['prompt'] for e in ctx.examples]\n",
        home=tmp_path,
    )
    held = {TASK.prompt_of(a, b) for a, b in TASK.val_problems}
    assert rec["result"]["report"]["prompts"]
    assert not held & set(rec["result"]["report"]["prompts"])


def test_budget_and_errors_are_reported_not_raised(tmp_path: Path, base: str) -> None:
    greedy = "def edit(ctx):\n    ctx.answers([e['prompt'] for e in ctx.examples])\n"
    rec = rt.run_program(base, greedy, budget=10, home=tmp_path)
    assert not rec["ok"] and rec["result"]["kind"] == "budget"
    assert rec["result"]["passes"] <= 10
    bad = rt.run_program(base, "def edit(ctx):\n    1/0\n", home=tmp_path)
    assert not bad["ok"] and "ZeroDivisionError" in bad["result"]["error"]
    with pytest.raises(rt.WspError, match="accepted"):
        rt.set_state(bad["id"], "accepted", tmp_path)
    with pytest.raises(rt.WspError):
        rt.run_program(base, "print('no entry point')", home=tmp_path)


def test_template_runs_list_accept_compare_discard(tmp_path: Path, base: str) -> None:
    rec = rt.run_program(base, rt.template(), home=tmp_path, n_eval=10)
    assert rec["ok"], rec["result"]
    assert [e["id"] for e in rt.list_edits(tmp_path)] == [rec["id"]]
    assert rt.set_state(rec["id"], "accepted", tmp_path)["state"] == "accepted"
    if rec["weights"][
        "matrices"
    ]:  # an untrained model may give no failures to contrast
        assert rec["weights"]["matrices"][0]["rank"] == 1
    cmp = rt.compare(rec["id"], "12+34=", home=tmp_path)
    assert len(cmp["moved"]) == 2 and len(cmp["tokens"]) == 6
    assert rt.read_edit(rec["id"], tmp_path)["program"].startswith('"""Edit program')
    rt.discard(rec["id"], tmp_path)
    assert rt.list_edits(tmp_path) == []
    assert (tmp_path / "runs/base/checkpoints/final.pt").is_file()
    with pytest.raises(rt.WspError):
        rt.discard("../base", tmp_path)


def test_api(tmp_path: Path, base: str, monkeypatch: Any) -> None:
    from fastapi.testclient import TestClient

    from api.main import app
    from fresnel.runtime import control

    monkeypatch.setattr(control, "FRESNEL_HOME", tmp_path)
    c = TestClient(app)
    assert "def edit" in c.get("/wsp/template").json()["code"]
    r = c.post("/wsp/edits", json={"base": base, "code": SCALE, "n_eval": 8})
    assert r.status_code == 200, r.text
    eid = r.json()["id"]
    assert c.get("/wsp/edits").json()[0]["id"] == eid
    assert c.get(f"/wsp/edits/{eid}").json()["program"] == SCALE
    assert (
        c.post(f"/wsp/edits/{eid}/compare", json={"text": "12+34="}).status_code == 200
    )
    assert (
        c.patch(f"/wsp/edits/{eid}", json={"state": "accepted"}).json()["state"]
        == "accepted"
    )
    assert c.delete(f"/wsp/edits/{eid}").status_code == 200
    assert c.get(f"/wsp/edits/{eid}").status_code == 404
    assert (
        c.post("/wsp/edits", json={"base": "/etc/passwd", "code": SCALE}).status_code
        == 422
    )


def test_agent_tools(tmp_path: Path, base: str) -> None:
    from fresnel.agent.profiles import get_profile
    from fresnel.agent.tools import TOOLS, ToolError, Workspace, precheck

    ws = Workspace(tmp_path)
    assert TOOLS["run_weight_edit"].risk == "act"
    assert "run_weight_edit" in get_profile("weight-space").tools  # type: ignore[operator]
    with pytest.raises(ToolError, match="def edit"):
        precheck(ws, "run_weight_edit", {"base": base, "code": "x = 1"})
    code = TOOLS["weight_edit_template"].call(ws, {"goal": "fix carries"})
    out = TOOLS["run_weight_edit"].call(ws, {"base": base, "code": code})
    assert "rows" not in out["heldout"] and "program" not in out
    listed = TOOLS["list_weight_edits"].call(ws, {})
    assert listed[0]["id"] == out["id"]
    full = TOOLS["read_weight_edit"].call(ws, {"id": out["id"]})
    assert full["program"] == code

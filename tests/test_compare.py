"""Runs tab backend: summaries, lineage, and param diffs (torch-free)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fresnel.runtime.compare import diff_params, parent_of, summarize_runs


def _run(
    home: Path,
    rid: str,
    nodes: list[dict[str, Any]],
    *,
    final_at: float | None = None,
    started: float = 0.0,
) -> None:
    root = home / "runs" / rid
    (root / "checkpoints").mkdir(parents=True)
    graph = root / "graph.json"
    graph.write_text(json.dumps({"id": "g", "name": rid, "nodes": nodes, "edges": []}))
    os.utime(graph, (started, started))
    (root / "status.json").write_text(
        json.dumps(
            {"status": "finished", "step": 10, "total_steps": 10, "updated_at": started}
        )
    )
    if final_at is not None:
        ck = root / "checkpoints" / "final.pt"
        ck.write_bytes(b"")
        os.utime(ck, (final_at, final_at))


SFT = [
    {"id": "t", "type": "train.sft", "params": {"lr": 0.003}},
    {"id": "m", "type": "models.nano_gpt", "params": {}},
]


def test_latest_ref_resolves_to_the_run_that_existed_at_launch(tmp_path: Path) -> None:
    _run(tmp_path, "sft-old", SFT, final_at=100, started=50)
    grpo = [
        {
            "id": "m",
            "type": "models.from_checkpoint",
            "params": {"path": "run:latest-sft"},
        },
        {"id": "t", "type": "train.grpo", "params": {}},
    ]
    _run(tmp_path, "grpo", grpo, started=200)
    _run(
        tmp_path, "sft-new", SFT, final_at=300, started=250
    )  # newer, after grpo started
    graph = json.loads((tmp_path / "runs/grpo/graph.json").read_text())
    assert parent_of(graph, 200, tmp_path) == "sft-old"


def test_explicit_ref_and_plain_path(tmp_path: Path) -> None:
    g1 = {
        "nodes": [
            {"type": "models.from_checkpoint", "params": {"path": "run:abc/step200"}}
        ]
    }
    g2 = {
        "nodes": [
            {
                "type": "models.from_checkpoint",
                "params": {"path": "/x/runs/xyz/checkpoints/final.pt"},
            }
        ]
    }
    assert parent_of(g1, None, tmp_path) == "abc"
    assert parent_of(g2, None, tmp_path) == "xyz"


def test_summaries_without_metrics_db(tmp_path: Path) -> None:
    _run(tmp_path, "a", SFT, final_at=10, started=5)
    [row] = summarize_runs(tmp_path, db=None)
    assert row["trainer"] == "train.sft"
    assert row["model"] == "models.nano_gpt"
    assert row["parent"] is None and row["metrics"] == {}


def test_diff_shows_only_changed_params(tmp_path: Path) -> None:
    _run(tmp_path, "a", SFT)
    b = [
        {"id": "t", "type": "train.sft", "params": {"lr": 0.001}},
        {"id": "m", "type": "models.nano_gpt", "params": {}},
    ]
    _run(tmp_path, "b", b)
    d = diff_params(["a", "b"], tmp_path)
    assert d["rows"] == [{"key": "t.lr", "values": [0.003, 0.001]}]
    assert d["same"] == 2

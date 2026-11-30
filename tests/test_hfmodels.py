"""Hugging Face model downloads: file selection, size cap, token, CLI. No network."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from fresnel.agent.tools import TOOLS, ToolError, Workspace, precheck
from fresnel.cli import main
from fresnel.runtime import hfmodels

GPT2_FILES = {
    "config.json": 665,
    "generation_config.json": 124,
    "merges.txt": 456_318,
    "vocab.json": 1_042_301,
    "tokenizer.json": 1_355_256,
    "tokenizer_config.json": 26,
    "model.safetensors": 548_105_171,
    "pytorch_model.bin": 548_118_077,
    "tf_model.h5": 497_933_648,
    "flax_model.msgpack": 497_764_120,
    "rust_model.ot": 702_517_648,
    "64-8bits.tflite": 125_162_496,
    "onnx/decoder_model.onnx": 653_665_000,
    "onnx/config.json": 879,
    "README.md": 8_000,
}


@pytest.fixture
def fake_hub(monkeypatch: Any) -> dict[str, Any]:
    """Hub metadata from a dict; the "download" writes the requested files."""
    calls: dict[str, Any] = {"files": dict(GPT2_FILES)}

    def remote(repo: str, revision: str, token: str | None) -> dict[str, int]:
        calls["token"] = token
        return dict(calls["files"])

    def snapshot(
        repo: str, revision: str, files: list[str], dest: Path, token: str | None
    ) -> None:
        calls["downloaded"] = files
        for f in files:
            (dest / f).write_text("{}" if f.endswith(".json") else "x")

    monkeypatch.setattr(hfmodels, "_remote_files", remote)
    monkeypatch.setattr(hfmodels, "_snapshot", snapshot)
    for var in hfmodels.TOKEN_VARS:
        monkeypatch.delenv(var, raising=False)
    return calls


def test_pick_files_takes_one_weight_copy_and_tokenizer() -> None:
    picked = set(hfmodels.pick_files(GPT2_FILES))
    assert picked == {
        "config.json",
        "generation_config.json",
        "merges.txt",
        "vocab.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors",
    }
    no_st = {k: v for k, v in GPT2_FILES.items() if k != "model.safetensors"}
    assert "pytorch_model.bin" in hfmodels.pick_files(no_st)


def test_download_writes_and_lists(tmp_path: Path, fake_hub: Any) -> None:
    out = hfmodels.download("openai-community/gpt2", home=tmp_path)
    assert Path(out["path"]) == tmp_path / "models" / "openai-community__gpt2"
    assert "model.safetensors" in fake_hub["downloaded"]
    assert "tf_model.h5" not in fake_hub["downloaded"]
    assert out["authenticated"] is False
    listed = hfmodels.list_models(tmp_path)
    assert [m["repo"] for m in listed] == ["openai-community/gpt2"]


def test_size_cap_checked_before_download(tmp_path: Path, fake_hub: Any) -> None:
    with pytest.raises(hfmodels.ModelDownloadError, match="over the 100 MB cap"):
        hfmodels.download("openai-community/gpt2", max_mb=100, home=tmp_path)
    assert "downloaded" not in fake_hub
    assert not (tmp_path / "models").exists()


def test_token_from_env_is_used_never_returned(
    tmp_path: Path, fake_hub: Any, monkeypatch: Any
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_secret123")
    out = hfmodels.download("openai-community/gpt2", home=tmp_path)
    assert fake_hub["token"] == "hf_secret123"
    assert out["authenticated"] is True
    assert "hf_secret123" not in json.dumps(out)
    meta = (Path(out["path"]) / hfmodels.META).read_text()
    assert "hf_secret123" not in meta


@pytest.mark.parametrize(
    "repo", ["../etc", "a/b/c", "", "/abs", "org/..", "x y", "org/name;rm"]
)
def test_bad_repo_ids_refused(tmp_path: Path, fake_hub: Any, repo: str) -> None:
    with pytest.raises(hfmodels.ModelDownloadError):
        hfmodels.download(repo, home=tmp_path)


def test_repo_without_weights_refused(tmp_path: Path, fake_hub: Any) -> None:
    fake_hub["files"] = {"config.json": 10, "README.md": 10}
    with pytest.raises(hfmodels.ModelDownloadError, match="no top-level"):
        hfmodels.download("org/empty", home=tmp_path)


def test_agent_tools(tmp_path: Path, fake_hub: Any) -> None:
    ws = Workspace(tmp_path)
    assert TOOLS["download_model"].risk == "act"
    assert TOOLS["list_models"].risk == "read"
    with pytest.raises(ToolError, match="repo"):
        precheck(ws, "download_model", {"repo": "../x"})
    with pytest.raises(ToolError, match="max_mb"):
        precheck(ws, "download_model", {"repo": "org/m", "max_mb": 99999})
    out = TOOLS["download_model"].call(ws, {"repo": "openai-community/gpt2"})
    assert out["files"]
    listed = TOOLS["list_models"].call(ws, {})
    assert listed["models"][0]["repo"] == "openai-community/gpt2"
    assert listed["hf_token_set"] in (True, False)


def test_cli_download_and_list(
    tmp_path: Path, fake_hub: Any, capsys: Any, monkeypatch: Any
) -> None:
    from fresnel.runtime import datasets

    assert (
        main(["--home", str(tmp_path), "download", "model", "openai-community/gpt2"])
        == 0
    )
    assert main(["--home", str(tmp_path), "models"]) == 0
    assert "openai-community/gpt2" in capsys.readouterr().out
    monkeypatch.setattr(datasets, "_fetch_url", lambda url, cap: "hello world " * 50)
    args = [
        "--home",
        str(tmp_path),
        "download",
        "dataset",
        "https://x.org/a.txt",
        "tiny",
    ]
    assert main(args) == 0
    assert main(["--home", str(tmp_path), "datasets"]) == 0
    assert "tiny" in capsys.readouterr().out
    assert main(["--home", str(tmp_path), "download", "model", "../bad"]) == 1

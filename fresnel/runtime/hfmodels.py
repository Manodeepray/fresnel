"""Hugging Face models on disk under `<FRESNEL_HOME>/models/`, for later inspection.

`download` fetches one model repo with `huggingface_hub` (optional `hf` extra),
authenticated by `HF_TOKEN` when set (gated models such as Llama need it), and
refuses anything over a size cap. It downloads only what loading needs:

- top-level config / tokenizer files (`*.json`, `*.txt`, `*.model`, ...),
- the weights: `*.safetensors` when the repo has them, else `*.bin`,

so a repo that also ships TF, Flax, ONNX or GGUF copies costs one copy, not five.
The size is checked from Hub metadata *before* anything is written.

Downloads are network access, so the agent's tool for this is approval-gated
(risk ``act``), like `datasets.download`. The token is read from the
environment and never returned, logged or put in an error message.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from fresnel.errors import FresnelError
from fresnel.runtime.control import home_dir

REPO = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,95}(/[A-Za-z0-9][A-Za-z0-9_.\-]{0,95})?$"
)
REVISION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-/]{0,99}$")
MAX_MB = 4096
"""Hard ceiling (4 GB: GPT-2 XL / ~1B params in fp32). Callers may ask for less."""
DEFAULT_MB = 2048
TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN")
META = "fresnel_source.json"
_EXTRA = (".json", ".txt", ".model", ".tiktoken", ".py")
"""Non-weight files kept: configs, tokenizers, and remote-code modules (which
transformers only runs with an explicit trust_remote_code)."""


class ModelDownloadError(FresnelError):
    """A bad repo id, a missing/gated repo, or an oversize download."""


def model_dir(home: Path | str | None = None) -> Path:
    return home_dir(home) / "models"


def hf_token() -> str | None:
    """The Hugging Face token from the environment (.env is loaded by the caller)."""
    for var in TOKEN_VARS:
        value = os.environ.get(var, "").strip().strip("'\"")
        if value:
            return value
    return None


def _check_repo(repo: str, revision: str) -> None:
    if not REPO.match(repo) or ".." in repo:
        raise ModelDownloadError(
            "repo must look like <org>/<name>, e.g. openai-community/gpt2"
        )
    if not REVISION.match(revision) or ".." in revision:
        raise ModelDownloadError("revision must be a branch, tag or commit hash")


def local_name(repo: str) -> str:
    """`openai-community/gpt2` -> `openai-community__gpt2` (one directory level)."""
    return repo.replace("/", "__")


def pick_files(files: dict[str, int]) -> dict[str, int]:
    """The subset of `{filename: bytes}` worth downloading (see module docstring)."""
    top = {f: s for f, s in files.items() if "/" not in f}
    safetensors = {f: s for f, s in top.items() if f.endswith(".safetensors")}
    weights = safetensors or {
        f: s for f, s in top.items() if f.endswith(".bin") and "pytorch_model" in f
    }
    extra = {
        f: s for f, s in top.items() if f.endswith(_EXTRA) or f.startswith("tokenizer")
    }
    extra.pop("training_args.bin", None)
    return {**extra, **weights}


def _hub() -> Any:
    try:
        import huggingface_hub
    except ImportError as exc:
        raise ModelDownloadError(
            "model downloads need `pip install huggingface_hub` (in the hf extra)"
        ) from exc
    return huggingface_hub


def _remote_files(repo: str, revision: str, token: str | None) -> dict[str, int]:
    """`{filename: bytes}` for the repo at `revision`, from Hub metadata."""
    hub = _hub()
    from huggingface_hub.utils import (
        GatedRepoError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
    )

    try:
        info = hub.HfApi().model_info(
            repo, revision=revision, files_metadata=True, token=token
        )
    except GatedRepoError as exc:
        raise ModelDownloadError(
            f"{repo} is gated: accept its licence on huggingface.co and set "
            "HF_TOKEN in .env (then restart fresnel serve)"
        ) from exc
    except RepositoryNotFoundError as exc:
        hint = "" if token else " (private? set HF_TOKEN in .env)"
        raise ModelDownloadError(f"no model repo {repo!r} on the Hub{hint}") from exc
    except RevisionNotFoundError as exc:
        raise ModelDownloadError(f"{repo} has no revision {revision!r}") from exc
    return {s.rfilename: int(s.size or 0) for s in info.siblings or []}


def _snapshot(
    repo: str, revision: str, files: list[str], dest: Path, token: str | None
) -> None:
    _hub().snapshot_download(
        repo,
        revision=revision,
        allow_patterns=files,
        local_dir=str(dest),
        token=token,
    )


def _size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def list_models(home: Path | str | None = None) -> list[dict[str, Any]]:
    """Downloaded models: repo, local path, size on disk."""
    root = model_dir(home)
    out = []
    for d in sorted(root.iterdir()) if root.is_dir() else []:
        if not (d / "config.json").is_file():
            continue
        try:
            meta = json.loads((d / META).read_text())
        except (OSError, ValueError):
            meta = {}
        out.append(
            {
                "repo": meta.get("repo", d.name.replace("__", "/")),
                "revision": meta.get("revision", ""),
                "path": str(d),
                "bytes": _size(d),
            }
        )
    return out


def download(
    repo: str,
    *,
    revision: str = "main",
    max_mb: int = DEFAULT_MB,
    home: Path | str | None = None,
) -> dict[str, Any]:
    """Download `repo` into `<home>/models/<org>__<name>/` and return its path."""
    _check_repo(repo, revision)
    token = hf_token()
    cap = max(1, min(int(max_mb), MAX_MB)) * 2**20
    files = pick_files(_remote_files(repo, revision, token))
    if not any(f.endswith((".safetensors", ".bin")) for f in files):
        raise ModelDownloadError(
            f"{repo} has no top-level safetensors or pytorch_model*.bin weights"
        )
    total = sum(files.values())
    if total > cap:
        raise ModelDownloadError(
            f"{repo} is {total / 2**20:.0f} MB, over the {cap // 2**20} MB cap "
            f"(max_mb up to {MAX_MB})"
        )
    dest = model_dir(home) / local_name(repo)
    dest.mkdir(parents=True, exist_ok=True)
    _snapshot(repo, revision, sorted(files), dest, token)
    (dest / META).write_text(
        json.dumps({"repo": repo, "revision": revision, "files": sorted(files)})
    )
    return {
        "repo": repo,
        "revision": revision,
        "path": str(dest),
        "files": sorted(files),
        "bytes": _size(dest),
        "authenticated": token is not None,
    }

"""Datasets on disk under `<FRESNEL_HOME>/datasets/`, ready for `data.char_dataset`.

`download` fetches a plain-text URL (stdlib, no extra dependency) or a Hugging
Face dataset (`hf:<repo>[:<config>]`, needs the optional `datasets` package),
writes UTF-8 text, and refuses anything over a size cap. Downloads are network
access, so the agent's tool for this is approval-gated (risk ``act``).
"""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path
from typing import Any

from fresnel.errors import FresnelError
from fresnel.runtime.control import home_dir

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,63}$")
MAX_MB = 50


class DatasetError(FresnelError):
    """A bad dataset name, source, or an oversize download."""


def dataset_dir(home: Path | str | None = None) -> Path:
    return home_dir(home) / "datasets"


def list_datasets(home: Path | str | None = None) -> list[dict[str, Any]]:
    root = dataset_dir(home)
    return (
        [
            {"name": p.stem, "path": str(p), "bytes": p.stat().st_size}
            for p in sorted(root.glob("*.txt"))
        ]
        if root.is_dir()
        else []
    )


def _fetch_url(url: str, cap: int) -> str:
    if not url.startswith(("https://", "http://")):
        raise DatasetError("only http(s) URLs or hf:<repo> sources are supported")
    req = urllib.request.Request(url, headers={"User-Agent": "fresnel"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read(cap + 1)
    if len(data) > cap:
        raise DatasetError(f"source is larger than the {cap // 2**20} MB cap")
    return str(data.decode("utf-8", errors="replace"))


def _fetch_hf(spec: str, split: str, column: str, cap: int) -> str:
    try:
        import datasets  # type: ignore[import-not-found]
    except ImportError as exc:
        raise DatasetError("hf: sources need `pip install datasets`") from exc
    repo, _, config = spec.partition(":")
    ds = datasets.load_dataset(repo, config or None, split=split, streaming=True)
    parts: list[str] = []
    size = 0
    for row in ds:
        if column not in row:
            raise DatasetError(f"no column {column!r}; columns: {sorted(row)}")
        text = str(row[column])
        size += len(text.encode()) + 1
        if size > cap:
            break  # truncate at the cap rather than fail: a sample is the point
        parts.append(text)
    return "\n".join(parts)


def download(
    source: str,
    name: str,
    *,
    split: str = "train",
    column: str = "text",
    max_mb: int = MAX_MB,
    home: Path | str | None = None,
) -> dict[str, Any]:
    """Fetch `source` into `<home>/datasets/<name>.txt` and return its path."""
    if not NAME.match(name):
        raise DatasetError("name must be letters, digits, '-' or '_' (max 64)")
    cap = min(max_mb, MAX_MB) * 2**20
    if source.startswith("hf:"):
        text = _fetch_hf(source[3:], split, column, cap)
    else:
        text = _fetch_url(source, cap)
    if not text.strip():
        raise DatasetError("the source produced no text")
    root = dataset_dir(home)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{name}.txt"
    path.write_text(text, encoding="utf-8")
    return {
        "name": name,
        "path": str(path),
        "bytes": path.stat().st_size,
        "chars": len(text),
        "distinct_chars": len(set(text)),
        "preview": text[:200],
    }

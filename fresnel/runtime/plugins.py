"""User plugins: new nodes and interp functions without forking FRESNEL.

A plugin is one module, `<FRESNEL_HOME>/plugins/fresnel_plugins/<name>.py`:

- library functions (the real work, usable from plain Python),
- `@register_node` declarations whose `target` is `fresnel_plugins.<name>.<fn>`,
- optionally `inspect_<view>(model, **kwargs) -> dict` functions, which the
  Inspector agent can call on any checkpoint.

`install` is how a plugin arrives (the agent's `write_node` tool uses it). It
never imports untested code into this process: the module and its test run
first in a **separate Python process** from a staging copy, and only a module
that imports, registers valid nodes with resolvable targets, and passes its test
is copied into place and loaded. See docs/plugins.md.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from fresnel.errors import FresnelError
from fresnel.registry import (
    PLUGIN_PACKAGE,
    all_nodes,
    load_plugins,
    plugin_errors,
    reload_plugin,
    unload_plugin,
)
from fresnel.runtime.control import home_dir

NAME = re.compile(r"^[a-z][a-z0-9_]{1,40}$")
TEST_TIMEOUT = 180


class PluginError(FresnelError):
    """A plugin failed its checks; nothing was installed."""


def plugin_dir(home: Path | str | None = None) -> Path:
    return home_dir(home) / "plugins"


def enable(home: Path | str | None = None) -> list[str]:
    """Load the home's plugins into the registry. Safe to call repeatedly."""
    return load_plugins(plugin_dir(home))


def pythonpath(home: Path | str | None = None) -> str:
    """PYTHONPATH for a run, so a compiled script can import its plugins."""
    parts = [str(plugin_dir(home).resolve())]
    if os.environ.get("PYTHONPATH"):
        parts.append(os.environ["PYTHONPATH"])
    return os.pathsep.join(parts)


def _meta_path(name: str, home: Path | str | None) -> Path:
    return plugin_dir(home) / "meta" / f"{name}.json"


def _meta(name: str, home: Path | str | None) -> dict[str, Any]:
    try:
        return dict(json.loads(_meta_path(name, home).read_text()))
    except (OSError, ValueError):
        return {}


def read_plugin(name: str, home: Path | str | None = None) -> dict[str, Any]:
    """An installed plugin's source, its test, and who installed it."""
    if not NAME.match(name):
        raise PluginError("plugin name must be lower_snake_case, 2-41 characters")
    root = plugin_dir(home)
    path = root / PLUGIN_PACKAGE / f"{name}.py"
    if not path.is_file():
        raise PluginError(f"no plugin {name!r}")
    test = root / "tests" / f"test_{name}.py"
    return {
        "name": name,
        "code": path.read_text(),
        "test_code": test.read_text() if test.is_file() else "",
        "path": str(path),
        **_meta(name, home),
    }


def template(name: str = "my_node") -> dict[str, str]:
    """A working starter plugin + test, for people writing a node by hand."""
    if not NAME.match(name):
        raise PluginError("plugin name must be lower_snake_case, 2-41 characters")
    title = name.replace("_", " ").title()
    cls = title.replace(" ", "")
    code = f'''"""{title}: a FRESNEL plugin node. Edit, then "test & install"."""

from __future__ import annotations

from typing import Any, ClassVar

from fresnel.graph.ports import ParamSpec, PortSpec, PortType
from fresnel.nodes.base import TransformNode
from fresnel.registry import register_node


# 1. The library function: the real work, usable from plain Python.
def {name}(path: str, repeat: int = 1, block_size: int = 128, device: str = "inherit") -> Any:
    """Char dataset over `path`, its text repeated `repeat` times."""
    from pathlib import Path

    from fresnel.data import char_dataset

    src = Path(path)
    out = src.with_name(src.stem + ".{name}.txt")
    out.write_text(src.read_text(encoding="utf-8") * repeat, encoding="utf-8")
    return char_dataset(out, block_size=block_size, device=device)


# 2. The node: thin metadata saying "call that function, with these ports".
@register_node
class {cls}(TransformNode):
    """{title}."""

    type: ClassVar[str] = "plugin.{name}"
    label: ClassVar[str] = "{title}"
    category: ClassVar[str] = "Data"
    target: ClassVar[str] = "fresnel_plugins.{name}.{name}"
    doc: ClassVar[str] = "Char dataset over a repeated copy of a text file."
    outputs: ClassVar[dict[str, PortSpec]] = {{
        "dataset": PortSpec(PortType.DATASET, doc="Tokenized character dataset"),
    }}
    params: ClassVar[dict[str, ParamSpec]] = {{
        "path": ParamSpec("path", required=True, doc="Path to a UTF-8 text file"),
        "repeat": ParamSpec("int", default=1, min=1, max=100),
        "block_size": ParamSpec("int", default=128, min=8, max=4096),
        "device": ParamSpec("device", default="inherit"),
    }}


# 3. Optional: inspect_* functions run on any checkpoint (the agent can call them).
def inspect_resid_norms(model: Any, text: str = "12+07=") -> dict[str, Any]:
    """Residual-stream norm after each layer at the last position."""
    cache = model.run(model.encode(text))
    return {{"norms": [float(h[0, -1].norm()) for h in cache.resid()]}}
'''
    test = f"""from fresnel_plugins.{name} import {name}


def test_{name}(tmp_path):
    p = tmp_path / "t.txt"
    p.write_text("hello world " * 20)
    ds = {name}(str(p), repeat=2, block_size=8)
    assert "h" in ds.stoi
"""
    return {"name": name, "code": code, "test_code": test}


def list_plugins(home: Path | str | None = None) -> list[dict[str, Any]]:
    """Installed plugin modules, their nodes and inspect functions, and errors."""
    enable(home)
    package = plugin_dir(home) / PLUGIN_PACKAGE
    errors = plugin_errors()
    out = []
    for path in sorted(package.glob("*.py")) if package.is_dir() else []:
        module = f"{PLUGIN_PACKAGE}.{path.stem}"
        loaded = sys.modules.get(module)
        out.append(
            {
                "name": path.stem,
                "module": module,
                "nodes": sorted(
                    t for t, c in all_nodes().items() if c.__module__ == module
                ),
                "inspect_functions": sorted(
                    n
                    for n in dir(loaded)
                    if n.startswith("inspect_") and callable(getattr(loaded, n))
                )
                if loaded
                else [],
                "error": errors.get(module),
                "author": _meta(path.stem, home).get("author", "agent"),
                "installed_at": _meta(path.stem, home).get("installed_at"),
            }
        )
    return out


_CHECK = """
import importlib, inspect, json, sys
from fresnel.registry import all_nodes, load_builtin_nodes
load_builtin_nodes()
module_name = sys.argv[1]
mod = importlib.import_module(module_name)
problems, nodes = [], []
for type_name, cls in sorted(all_nodes().items()):
    if cls.__module__ != module_name:
        continue
    nodes.append(type_name)
    if not cls.target.startswith(module_name + "."):
        problems.append(f"{type_name}: target {cls.target!r} must be a function in {module_name}")
        continue
    owner, attr = cls.target.rsplit(".", 1)
    if not callable(getattr(importlib.import_module(owner), attr, None)):
        problems.append(f"{type_name}: target {cls.target!r} does not exist")
    try:
        json.dumps(cls.descriptor().to_dict())
    except Exception as exc:
        problems.append(f"{type_name}: descriptor: {exc}")
views = [n for n, f in vars(mod).items() if n.startswith("inspect_") and callable(f)]
if not nodes and not views:
    problems.append("the module registers no nodes and defines no inspect_* functions")
print("@@RESULT@@" + json.dumps({"nodes": nodes, "inspect_functions": views, "problems": problems}))
"""


def _run(
    cmd: list[str], cwd: Path, extra_path: list[Path]
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [*(str(p) for p in extra_path), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        return subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=TEST_TIMEOUT,
        )
    except subprocess.TimeoutExpired as exc:
        raise PluginError(
            f"timed out after {TEST_TIMEOUT}s: {' '.join(cmd[:4])}"
        ) from exc


def _tail(text: str, n: int = 3000) -> str:
    return text if len(text) <= n else "…" + text[-n:]


def install(
    name: str,
    code: str,
    test_code: str = "",
    home: Path | str | None = None,
    author: str = "agent",
) -> dict[str, Any]:
    """Check a plugin out of process; install and load it only if it passes.

    `author` ("agent" or "user") is recorded next to it, so the palette can
    show which nodes the agent wrote."""
    if not NAME.match(name):
        raise PluginError("plugin name must be lower_snake_case, 2-41 characters")
    module = f"{PLUGIN_PACKAGE}.{name}"
    root = plugin_dir(home)
    staging = root / ".staging" / f"{name}-{uuid.uuid4().hex[:6]}"
    (staging / PLUGIN_PACKAGE).mkdir(parents=True)
    try:
        (staging / PLUGIN_PACKAGE / f"{name}.py").write_text(code)
        # Staging first on the path, so it shadows an installed older version.
        path = [staging, root]
        check = _run([sys.executable, "-c", _CHECK, module], staging, path)
        marker = check.stdout.rfind("@@RESULT@@")
        if check.returncode != 0 or marker < 0:
            raise PluginError(
                "the module failed to import:\n" + _tail(check.stderr or check.stdout)
            )
        report = json.loads(check.stdout[marker + len("@@RESULT@@") :])
        if report["problems"]:
            raise PluginError("; ".join(report["problems"]))

        test_output = ""
        if test_code.strip():
            test_file = staging / f"test_{name}.py"
            test_file.write_text(test_code)
            tests = _run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "-p",
                    "no:cacheprovider",
                    test_file.name,
                ],
                staging,
                path,
            )
            test_output = _tail(tests.stdout + tests.stderr, 2000)
            if tests.returncode != 0:
                raise PluginError("the test failed:\n" + test_output)

        target = root / PLUGIN_PACKAGE / f"{name}.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        replaced = target.exists()
        tmp = target.with_suffix(".py.tmp")
        tmp.write_text(code)
        tmp.replace(target)
        if test_code.strip():
            (root / "tests").mkdir(exist_ok=True)
            (root / "tests" / f"test_{name}.py").write_text(test_code)
        meta = _meta_path(name, home)
        meta.parent.mkdir(exist_ok=True)
        meta.write_text(
            json.dumps({"author": author, "installed_at": time.time()}, indent=1)
        )
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    load_plugins(root)
    unload_plugin(module)  # so renamed or dropped node types disappear
    reload_plugin(module)
    return {
        "module": module,
        "path": str(target),
        "replaced": replaced,
        "nodes": report["nodes"],
        "inspect_functions": report["inspect_functions"],
        "test_output": test_output,
    }


def remove(name: str, home: Path | str | None = None) -> dict[str, Any]:
    """Delete an installed plugin (module, saved test, meta) and unregister it.

    Graphs that use its node types stop validating; nothing else changes."""
    if not NAME.match(name):
        raise PluginError("plugin name must be lower_snake_case, 2-41 characters")
    root = plugin_dir(home)
    path = root / PLUGIN_PACKAGE / f"{name}.py"
    if not path.is_file():
        raise PluginError(f"no plugin {name!r}")
    path.unlink()
    (root / "tests" / f"test_{name}.py").unlink(missing_ok=True)
    _meta_path(name, home).unlink(missing_ok=True)
    return {"removed": name, "nodes": unload_plugin(f"{PLUGIN_PACKAGE}.{name}")}


def inspect_function(module_name: str, function: str) -> Any:
    """An installed plugin's `inspect_*` function, for the Inspector agent."""
    if not NAME.match(module_name) or not function.startswith("inspect_"):
        raise PluginError("expected a plugin name and an inspect_* function")
    module = sys.modules.get(f"{PLUGIN_PACKAGE}.{module_name}")
    fn = getattr(module, function, None) if module else None
    if not callable(fn):
        raise PluginError(f"no function {function} in plugin {module_name}")
    return fn

"""Command-line interface.

The CLI exists so the whole product works without the canvas. That is a design
constraint rather than a convenience: if the UI were the only way to drive a
run, the library would quietly become an implementation detail of a web app, and
the first researcher on a cluster with no browser would be stuck.

    fresnel nodes                      # the palette, as the canvas sees it
    fresnel compile graph.json         # print the generated script
    fresnel run graph.json             # compile and launch, detached
    fresnel runs                       # every run on disk
    fresnel status <run_id>
    fresnel pause <run_id>             # checkpoints, then holds
    fresnel resume <run_id>
    fresnel stop <run_id>
    fresnel logs <run_id> -f
    fresnel eject <run_id>             # the script that actually ran
    fresnel serve [--host H --port P]  # API + built UI in one process
    fresnel download dataset <url|hf:repo> <name>   # -> <home>/datasets/<name>.txt
    fresnel download model <org/name>  # -> <home>/models/<org>__<name>/ (HF_TOKEN)
    fresnel datasets | models          # what is on disk
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

from fresnel.errors import FresnelError
from fresnel.graph.schema import Graph
from fresnel.graph.validate import validate
from fresnel.runtime.control import ControlCommand, ControlFile, RunDirs, list_runs
from fresnel.runtime.launch import is_alive, launch


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 1
    try:
        from fresnel.runtime.plugins import enable

        enable(args.home)  # user plugin nodes are part of the palette
        return int(args.func(args) or 0)
    except FresnelError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fresnel",
        description="A visual IDE for training and interpretability experiments.",
    )
    parser.add_argument("--home", help="Run directory root (default: .fresnel)")
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("nodes", help="List the node palette")
    p.add_argument("--json", action="store_true", help="Emit raw JSON")
    p.set_defaults(func=cmd_nodes)

    p = sub.add_parser("validate", help="Check a graph without compiling it")
    p.add_argument("graph")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("compile", help="Compile a graph to Python")
    p.add_argument("graph")
    p.add_argument("-o", "--output", help="Write here instead of stdout")
    p.add_argument(
        "--no-control",
        action="store_true",
        help="Omit the pause/resume channel (for a standalone script)",
    )
    p.set_defaults(func=cmd_compile)

    p = sub.add_parser("run", help="Compile a graph and launch it")
    p.add_argument("graph")
    p.add_argument("--run-id", help="Use this run id instead of generating one")
    p.add_argument("-f", "--follow", action="store_true", help="Tail the log")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("runs", help="List runs")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_runs)

    p = sub.add_parser("status", help="Show one run's status")
    p.add_argument("run_id")
    p.set_defaults(func=cmd_status)

    for name, command, helptext in (
        ("pause", ControlCommand.PAUSE_SAFE, "Checkpoint and hold at the next step"),
        ("resume", ControlCommand.RESUME, "Resume a paused run"),
        ("stop", ControlCommand.STOP, "Checkpoint and exit cleanly"),
        ("checkpoint", ControlCommand.CHECKPOINT, "Checkpoint and keep running"),
    ):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("run_id")
        p.set_defaults(func=_make_control_cmd(command))

    p = sub.add_parser("logs", help="Show a run's output")
    p.add_argument("run_id")
    p.add_argument("-f", "--follow", action="store_true")
    p.add_argument("-n", "--lines", type=int, default=40)
    p.set_defaults(func=cmd_logs)

    p = sub.add_parser("eject", help="Print the script a run actually executed")
    p.add_argument("run_id")
    p.set_defaults(func=cmd_eject)

    p = sub.add_parser("serve", help="Serve the API and the built UI on one port")
    p.add_argument(
        "--host", default="127.0.0.1", help="Bind address (default: loopback only)"
    )
    p.add_argument("--port", type=int, default=8000)
    p.add_argument(
        "--token",
        help="Require this token. Generated automatically when --host is not loopback.",
    )
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("download", help="Download a dataset or a Hugging Face model")
    dl = p.add_subparsers(dest="kind", required=True)
    q = dl.add_parser(
        "dataset", help="Plain-text URL or hf:<repo>[:<config>] -> datasets/<name>.txt"
    )
    q.add_argument("source", help="https URL or hf:<repo>[:<config>]")
    q.add_argument("name", help="Short name for the file")
    q.add_argument("--split", default="train", help="HF split (default train)")
    q.add_argument("--column", default="text", help="HF text column (default text)")
    q.add_argument("--max-mb", type=int, default=50, help="Size cap (max 50)")
    q.set_defaults(func=cmd_download_dataset)
    q = dl.add_parser("model", help="Hugging Face model repo -> models/<org>__<name>/")
    q.add_argument("repo", help="e.g. openai-community/gpt2")
    q.add_argument("--revision", default="main", help="Branch, tag or commit")
    q.add_argument("--max-mb", type=int, default=2048, help="Size cap (max 4096)")
    q.set_defaults(func=cmd_download_model)

    p = sub.add_parser("datasets", help="List downloaded datasets")
    p.set_defaults(func=cmd_datasets)
    p = sub.add_parser("models", help="List downloaded Hugging Face models")
    p.set_defaults(func=cmd_models)

    return parser


# -- commands ----------------------------------------------------------------


def cmd_nodes(args: argparse.Namespace) -> int:
    from fresnel.registry import palette

    groups = palette()
    if args.json:
        print(json.dumps(groups, indent=2))
        return 0

    for category, nodes in groups.items():
        print(f"\n{category}")
        for node in nodes:
            ports_in = ", ".join(node["inputs"]) or "-"
            ports_out = ", ".join(node["outputs"]) or "-"
            print(f"  {node['type']:<24} {node['label']}")
            print(f"      {ports_in}  ->  {ports_out}   [{node['kind']}]")
            if node["requires"]:
                print(f"      captures: {', '.join(node['requires'])}")
    print()
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    graph = Graph.load(args.graph)
    problems = validate(graph, strict=False)
    if not problems:
        print(f"ok: {graph.name or graph.id} ({len(graph.nodes)} nodes)")
        return 0
    for problem in problems:
        print(f"  {problem}", file=sys.stderr)
    print(f"{len(problems)} problem(s)", file=sys.stderr)
    return 1


def cmd_compile(args: argparse.Namespace) -> int:
    from fresnel.graph.compile import compile_graph

    graph = Graph.load(args.graph)
    source = compile_graph(graph, control=not args.no_control)
    if args.output:
        Path(args.output).write_text(source, encoding="utf-8")
        print(f"wrote {args.output}")
    else:
        print(source, end="")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    graph = Graph.load(args.graph)
    run = launch(graph, run_id=args.run_id, home=args.home)
    print(f"run {run.run_id} started (pid {run.pid})")
    print(f"  dir    {run.dirs.root}")
    print(f"  script {run.script}")
    print(f"  pause  fresnel pause {run.run_id}")
    if args.follow:
        _tail(
            run.dirs.stdout, follow=True, lines=-1, done=_run_ended(run.dirs, run.pid)
        )
    return 0


def cmd_runs(args: argparse.Namespace) -> int:
    runs = list_runs(args.home)
    if args.json:
        print(json.dumps(runs, indent=2))
        return 0
    if not runs:
        print("no runs yet")
        return 0

    print(f"{'RUN ID':<22} {'STATUS':<10} {'STEP':>12}  {'LOSS':>8}  ALIVE")
    for entry in runs:
        step = entry.get("step")
        total = entry.get("total_steps")
        progress = f"{step}/{total}" if step and total else str(step or "-")
        loss = entry.get("loss")
        pid = entry.get("pid") or 0
        print(
            f"{entry['run_id']:<22} {entry.get('status', '?')!s:<10} "
            f"{progress:>12}  {loss if loss is None else f'{loss:8.4f}'}  "
            f"{'yes' if is_alive(int(pid)) else 'no'}"
        )
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    control = ControlFile(run_id=args.run_id, home=args.home)
    print(json.dumps(control.read_status(), indent=2))
    return 0


def _make_control_cmd(command: ControlCommand) -> object:
    def run(args: argparse.Namespace) -> int:
        control = ControlFile(run_id=args.run_id, home=args.home)
        control.send(command)
        print(f"sent {command} to {args.run_id}")
        # Commands are picked up at step boundaries, so the effect is not
        # instant. Saying so prevents "nothing happened" confusion.
        print("(applied at the next step boundary)")
        return 0

    return run


def cmd_logs(args: argparse.Namespace) -> int:
    dirs = RunDirs.for_run(args.run_id, args.home)
    pid = ControlFile(run_id=args.run_id, home=args.home).read_status().get("pid")
    _tail(
        dirs.stdout,
        follow=args.follow,
        lines=args.lines,
        done=_run_ended(dirs, pid if isinstance(pid, int) else None),
    )
    return 0


def cmd_eject(args: argparse.Namespace) -> int:
    dirs = RunDirs.for_run(args.run_id, args.home)
    if not dirs.script.is_file():
        print(f"no script for run {args.run_id}", file=sys.stderr)
        return 1
    print(dirs.script.read_text(encoding="utf-8"), end="")
    return 0


_ENDED = {"stopped", "finished", "failed"}


def _run_ended(dirs: RunDirs, pid: int | None) -> Callable[[], bool]:
    """A check for "this run will write no more output": its status is
    terminal, or its process is gone (a crash before it could say so)."""

    def ended() -> bool:
        try:
            status = json.loads(dirs.status.read_text(encoding="utf-8")).get("status")
        except (OSError, ValueError):
            status = None
        if status in _ENDED:
            return True
        return pid is not None and not is_alive(pid)

    return ended


def _tail(
    path: Path,
    *,
    follow: bool,
    lines: int,
    done: Callable[[], bool] | None = None,
) -> None:
    """Print a log. `lines=-1` prints all of it; with `follow`, keep printing
    until `done()` says the run has ended (or Ctrl-C)."""
    # A just-launched run may not have created its log yet.
    deadline = time.monotonic() + (5.0 if follow else 0.0)
    while not path.is_file() and time.monotonic() < deadline:
        time.sleep(0.1)
    if not path.is_file():
        print(f"no log at {path}", file=sys.stderr)
        return

    with path.open(encoding="utf-8", errors="replace") as fh:
        if lines < 0:
            print(fh.read(), end="")
        elif lines:
            for line in fh.readlines()[-lines:]:
                print(line, end="")
        else:
            fh.seek(0, 2)

        if not follow:
            return
        try:
            while True:
                line = fh.readline()
                if line:
                    print(line, end="", flush=True)
                elif done is not None and done():
                    print(
                        fh.read(), end="", flush=True
                    )  # anything written at the very end
                    return
                else:
                    time.sleep(0.2)
        except KeyboardInterrupt:
            print()


def _load_env() -> None:
    """Read .env (HF_TOKEN) the same way the server does; optional dependency."""
    try:
        from fresnel.agent.providers import load_env
    except ImportError:
        return
    load_env()


def cmd_download_dataset(args: argparse.Namespace) -> int:
    from fresnel.runtime.datasets import download

    _load_env()
    out = download(
        args.source,
        args.name,
        split=args.split,
        column=args.column,
        max_mb=args.max_mb,
        home=args.home,
    )
    print(
        f"{out['path']}  ({out['bytes']:,} bytes, {out['distinct_chars']} distinct chars)"
    )
    print("use it as the `path` param of a data.char_dataset node")
    return 0


def cmd_download_model(args: argparse.Namespace) -> int:
    from fresnel.runtime.hfmodels import download

    _load_env()
    print(f"downloading {args.repo}@{args.revision} ...", file=sys.stderr)
    out = download(
        args.repo, revision=args.revision, max_mb=args.max_mb, home=args.home
    )
    auth = "with HF_TOKEN" if out["authenticated"] else "anonymously"
    print(
        f"{out['path']}  ({out['bytes'] / 2**20:.0f} MB, {len(out['files'])} files, {auth})"
    )
    return 0


def cmd_datasets(args: argparse.Namespace) -> int:
    from fresnel.runtime.datasets import list_datasets

    rows = list_datasets(args.home)
    for d in rows:
        print(f"{d['name']:<24} {d['bytes']:>12,}  {d['path']}")
    if not rows:
        print("no datasets yet: fresnel download dataset <url|hf:repo> <name>")
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    from fresnel.runtime.hfmodels import list_models

    rows = list_models(args.home)
    for m in rows:
        print(f"{m['repo']:<40} {m['bytes'] / 2**20:>8.0f} MB  {m['path']}")
    if not rows:
        print("no models yet: fresnel download model <org/name>")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    # The CLI is an entry point, like the API, so reaching up to `api/` here
    # does not break the library's downward layering. Imported lazily: the
    # server needs the [api] extra, nothing else in the CLI does.
    if args.home:
        import os

        from fresnel.runtime import control

        home = Path(args.home).resolve()
        os.environ["FRESNEL_HOME"] = str(home)
        control.FRESNEL_HOME = home  # before api/ binds it
    try:
        from api.serve import serve
    except ImportError as exc:
        print(
            f"error: cannot start the server ({exc}). Run from the repo root with "
            'the [api] extra installed: pip install -e ".[all]"',
            file=sys.stderr,
        )
        return 1
    serve(host=args.host, port=args.port, token=args.token)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

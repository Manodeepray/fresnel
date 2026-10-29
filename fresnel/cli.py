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
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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
        _tail(run.dirs.stdout, follow=True, lines=0)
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
    _tail(dirs.stdout, follow=args.follow, lines=args.lines)
    return 0


def cmd_eject(args: argparse.Namespace) -> int:
    dirs = RunDirs.for_run(args.run_id, args.home)
    if not dirs.script.is_file():
        print(f"no script for run {args.run_id}", file=sys.stderr)
        return 1
    print(dirs.script.read_text(encoding="utf-8"), end="")
    return 0


def _tail(path: Path, *, follow: bool, lines: int) -> None:
    if not path.is_file():
        print(f"no log at {path}", file=sys.stderr)
        return

    with path.open(encoding="utf-8", errors="replace") as fh:
        if lines:
            existing = fh.readlines()
            for line in existing[-lines:]:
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
                else:
                    time.sleep(0.2)
        except KeyboardInterrupt:
            print()


if __name__ == "__main__":
    raise SystemExit(main())

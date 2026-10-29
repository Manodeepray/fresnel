# FRESNEL

A visual IDE for training and interpretability experiments.

Wire an experiment together on a node canvas, run it, watch it live, pause it
mid-training, inspect the model, resume — and at any point eject a plain Python
script that does exactly the same thing.

> **Status: pre-alpha.** Phase 0 (the graph/node contract) is in progress.
> Nothing works yet. See [`ROADMAP.md`](ROADMAP.md).

## Why

Interpretability research today means gluing TransformerLens, custom PyTorch
hooks, and ad-hoc plotting together in a notebook, then throwing it away. The
analysis is usually post-hoc, so you learn what your model did long after you
could have done anything about it.

FRESNEL makes those experiments something you can see, wire up, and run — while
keeping a hard escape hatch to ordinary Python, because a visual tool you can't
leave is a visual tool researchers won't adopt.

## Design

Three decisions shape everything else:

- **Nodes are thin metadata wrappers over real library functions.** `import
  fresnel` is a complete product; the canvas is optional. Adding a new interp
  method is one library function plus a small declaration.
- **The graph compiles to readable Python, and codegen is the only execution
  path.** Pressing Run compiles a script and launches it. A UI run and a script
  run cannot diverge, because they are the same run. "Eject" just shows you the
  file that already ran.
- **Training is a long-lived streaming node**, not a DAG step. It emits a step
  event stream and accepts control signals. Interp tools subscribe to that
  stream and declare what they need to capture, so a run with no observers pays
  no overhead.

Full contract: [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

pytest
ruff check fresnel tests
ruff format fresnel tests
mypy
```

## Repository

| Path | |
|---|---|
| `fresnel/` | the library — `graph/` (ports, schema, codegen), `nodes/`, `runtime/`, `lib/` |
| `tests/` | test suite; the contract tests are executable spec |
| `ui/` | React + React Flow canvas (Phase 2) |
| `examples/` | runnable example scripts |
| `mockui/` | static HTML prototype — the visual target |
| `reference/` | background specs and superseded code. Reference, not a plan. |

## License

MIT

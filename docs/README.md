# FRESNEL docs

One file per part of the system. Each one says **what the part is**, **why it
exists**, **how it works** (with `path:line` pointers into the code), **how to
rebuild it from scratch**, and **how to extend it**. Each ends with a
`## Your notes` section that is yours: Claude never edits it.

Line numbers drift as code changes. If a pointer is off by a few lines, search
for the named function; the doc is updated in the same change as the code.

## Reading order

Read top to bottom the first time; each doc assumes the ones above it.

| # | Doc | Covers |
|---|---|---|
| 0 | [install.md](install.md) | What to install (Python, Node, extras, GPU torch) and how to start it |
| 0b | [remote.md](remote.md) | Backend on a GPU machine, UI in your laptop browser (SSH tunnel, `fresnel serve`, tokens) |
| 1 | [overview.md](overview.md) | The whole system on one page: layers, the run path, the one rule that holds it together |
| 2 | [library.md](library.md) | `fresnel/lib`: models, datasets, the arithmetic task, rewards, the train loop |
| 3 | [objectives.md](objectives.md) | The Objective protocol: SFT, DPO, GRPO, and **how to add your own** (distillation, papers) |
| 4 | [nodes-and-codegen.md](nodes-and-codegen.md) | Ports, nodes, the registry, graph JSON, validation, graph → Python |
| 5 | [runtime.md](runtime.md) | Launching a run, the control file (pause/resume/stop), observers, DuckDB storage |
| 6 | [api.md](api.md) | The FastAPI shell: every endpoint and what it reads |
| 7 | [ui-canvas.md](ui-canvas.md) | The UI shell, tab registry, Canvas tab, run panel, run controls, eject |
| 8 | [training-tab.md](training-tab.md) | Training tab: metrics, health alerts, checkpoints, rewards, generations, dataset |
| 9 | [inspector.md](inspector.md) | Inspector tab and views 1–5 (lens, attention, patching, directions, weights) |
| 10 | [runs-tab.md](runs-tab.md) | Runs tab: run table, filter, tags/notes/archive/delete, CSV export, overlays, config diff, lineage |
| 11 | [placeholder-tabs.md](placeholder-tabs.md) | Weight-space tab (placeholder) and how to add a tab |
| 13 | [agent.md](agent.md) | Agent tab: tools, autonomy levels, the loop, sessions, providers (OpenRouter / OpenAI / Azure) the model picker, profiles (general / inspect / planner) and skills |
| 14 | [plugins.md](plugins.md) | Plugins: new nodes and `inspect_*` analyses in `<home>/plugins/`, tested out of process before install |
| 15 | [downloads.md](downloads.md) | Datasets and Hugging Face models: `fresnel download …` by hand, `download_*` agent tools, `HF_TOKEN` |
| 16 | [weight-space.md](weight-space.md) | Weight-space programming: edit programs (`def edit(ctx)`) run out of process under a budget, ΔW, held-out score, the tab, the `weight-space` agent |
| 12 | [device.md](device.md) | Per-node device (`cpu`, `cuda:N`, `inherit`, …), the server device list, Inspector device |

## Quick start

```bash
pip install -e ".[dev,all]"
fresnel run examples/graphs/arith_sft.json     # ~1 min on CPU
fresnel run examples/graphs/arith_grpo.json    # starts from the SFT run above
uvicorn api.main:app --port 8000 &             # run from the repo root
cd ui && npm run dev                           # http://localhost:5173
```

Run the API from the same directory you launch runs from. Metrics live in
`.fresnel/runs.duckdb` (relative to the FRESNEL home, see runtime.md).

## Your notes


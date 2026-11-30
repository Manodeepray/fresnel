# Installing FRESNEL

## What you need

| Thing | Version | Why |
|---|---|---|
| Python | ≥ 3.11 | the library, runtime, API |
| Node.js + npm | ≥ 20 (tested on 22) | only for the UI (`ui/`) |
| git | any | cloning |
| GPU | optional | NVIDIA + CUDA-enabled PyTorch for `device="cuda"`; Apple `mps` also works. CPU is the default. |

## Python side

```bash
git clone <repo> fresnel && cd fresnel
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all,dev]"
```

Or, equivalently, with the pinned-floor list at the repo root:
`pip install -r requirements.txt && pip install -e . --no-deps`.
`requirements.txt` mirrors `.[all,dev]`; change both together.

Extras (`pyproject.toml`), if you want less than `all`:

| Extra | Installs | Needed for |
|---|---|---|
| *(none)* | nothing | graph/node contract, `fresnel validate`, `fresnel compile` |
| `train` | torch ≥ 2.2 | running anything, Inspector |
| `storage` | duckdb ≥ 1.0 | metrics (`DuckDB Log` node), Training/Runs tab charts |
| `api` | fastapi, uvicorn, websockets | the UI's backend |
| `wandb` | wandb | the W&B logger node |
| `hf` | transformers ≥ 4.44 | Hugging Face models (GPT-2 etc.) in the Inspector |
| `dev` | pytest, httpx, ruff, mypy | tests and checks (httpx: FastAPI TestClient) |

**GPU:** `pip install torch` from PyPI ships CUDA builds on Linux. If
`python -c "import torch; print(torch.cuda.is_available())"` prints `False` on a
GPU box, install the wheel that matches your CUDA from pytorch.org first, then
`pip install -e ".[all,dev]"`.

Check it: `pytest -q` (should all pass on CPU) and `fresnel nodes`.

## If pip backtracks (downloads many versions of one package)

The ranges in `pyproject.toml` / `requirements.txt` are minimums, so on a new
machine pip may try many versions looking for a set that fits. Use the lock
file instead: exact versions that pass the whole suite on Python 3.12.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install torch --index-url https://download.pytorch.org/whl/cu124   # or .../whl/cpu
pip install -r requirements.lock
pip install -e . --no-deps
```

Use Python 3.12 if you can. On an older Python, the newest releases don't
install, and pip backtracks. A plain `pip install torch` on Linux also pulls
about 3 GB of `nvidia-*` CUDA libraries; that is large, not broken.

## UI side

```bash
cd ui && npm install
```

## Run

```bash
# one process: API + built UI (build once: cd ui && npm run build)
fresnel serve                 # open http://localhost:8000

# or, while developing the UI (hot reload):
uvicorn api.main:app --reload --port 8000     # terminal 1, from the repo root
cd ui && npm run dev                          # terminal 2, open http://localhost:5173
```

On a remote GPU machine, see [remote.md](remote.md).

Headless, no UI: `fresnel run examples/graphs/arith_sft.json`.

## Where things go

- `.fresnel/runs/<id>/`: per-run script, checkpoints, artifacts, logs.
- `.fresnel/graphs/`: graphs saved from the canvas.
- `.fresnel/runs.duckdb`: metrics.
- Set `FRESNEL_HOME=/some/path` (or `--home`) to put all of it elsewhere.

## Your notes


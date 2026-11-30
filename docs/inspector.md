# Inspector tab: views 1–5 (`fresnel/lib/inspector/`, `api/inspector.py`, `ui/src/inspector/`)

## What it is

Open a **checkpoint**, not a live run, and look inside it. Pick a checkpoint
(from any run, including a paused one) and a view:

| # | View | Question it answers | Library |
|---|---|---|---|
| 1 | **lens** | Where in depth does the prediction form? (logit lens + tuned lens) | `lens.py`: `logit_lens :91`, `tuned_lens :99`, `fit_tuned_lens :109` |
| 2 | **attention** | What does each head look at? Previous-token, sink, and induction heads are labelled automatically | `attention.py`: `attention :72`, `head_scores :27` |
| 3 | **patching** | Which activation *causes* the answer? (clean vs. corrupt prompt, per layer × position or per head) | `patching.py`: `activation_patching :32` |
| 4 | **directions** | Is a concept linearly readable, and where? (difference-of-means probe per layer; export as `.pt`) | `directions.py`: `find_direction :52`, `locate_direction :104`, `export_direction :139` |
| 5 | **weights** | What do the matrices look like, and how did they change between two checkpoints? (norms, stable rank, spectrum, heavy-tail α, ΔW rank-1 energy) | `weights.py`: `weight_stats :49`, `weight_diff :75`, `hill_alpha :31` |

Each module's docstring explains the method and cites the paper.

## Why

The Training tab tells you *that* something changed; the Inspector tells you
*what* and *where*. Views 3 and 4 point you at the layer, position, or
direction to edit, which leads into weight-space programming (Phase 9).
Inspecting a paused run's `paused.pt` is a key workflow: pause → look → resume.

## How it works

1. **Model adapter** (`fresnel/lib/inspector/model.py`). `load(ref)` (`:191`)
   resolves `run:<id>/<tag>` refs and loads the checkpoint. `adapt(model)`
   (`:178`) wraps it in an adapter (`NanoGPTAdapter`, `:58`) that exposes one
   interface: `run_with_cache` → `Cache` (`:41`: `resid_pre`, `attn_out`,
   `mlp_out`, `pattern`, `z`), plus final norm, unembed, and `encode`/`decode`.
   Views only use the adapter, so supporting a new architecture means writing
   one adapter.
2. **Views** are plain functions that return JSON-ready dicts. They are usable
   from Python: `from fresnel.inspector import logit_lens`.
3. **API** (`api/inspector.py`): `GET /inspector/checkpoints` lists every
   `.pt`. `POST /inspector/<view>` loads the model and calls the function.
   Listing, ref checking and the model cache live in
   `fresnel/runtime/checkpoints.py` (`list_checkpoints` `:40`,
   `checkpoint_path` `:59`, `load_model` `:72`), shared with the agent's
   `inspect_*` tools. Only `run:` refs are accepted, never raw paths.
4. **UI** (`ui/src/tabs/InspectorTab.tsx` + `ui/src/inspector/*View.tsx`):
   checkpoint picker plus view tabs from `VIEWS` in `ui/src/inspector/views.ts`.
   Heatmaps and bars come from `ui/src/components/ui.tsx` (`Heatmap :121`,
   `Bars :202`, `TokenRow :261`).

All of this runs on CPU in well under a second for the example models.

## How to rebuild it

1. The adapter and `Cache` (one forward pass with hooks).
2. The logit lens: `unembed(ln_f(resid[l]))` for each layer; then a heatmap.
3. Attention patterns from the cache; then the three head-type scores.
4. Patching: a loop of forwards with one activation overwritten.
5. Directions: mean(pos) − mean(neg) per layer, then threshold accuracy.
6. Weights: `torch.linalg.svdvals`, then the stats.

## How to extend it

**Add a view (6, 7, …):**
1. `fresnel/lib/inspector/<view>.py`: a function `(model, ...) -> dict`, with a test in `tests/test_inspector.py`.
2. Re-export it from `fresnel/inspector.py`.
3. `api/inspector.py`: a `POST /inspector/<view>` with a pydantic request model.
4. `ui/src/inspector/<View>View.tsx` + one entry in `VIEWS` (`views.ts`). No other file changes.

**Add an architecture:** subclass the adapter, then `register_adapter(cls)` (`model.py:173`).

## Added 2026-11-30 (evening): device and side-by-side

- **Device picker ("on").** `ui/src/components/DeviceSelect.tsx` is filled
  from `/system/devices`. It sets `inspectorDevice.current` in
  `ui/src/api/client.ts`, which `ipost` merges into every `/inspector/*` body,
  so no view changed. The server checks the value (`api/inspector.py:64`) and
  caches models per (checkpoint, mtime, device). See [device.md](device.md).
- **"vs": compare two checkpoints.** Picking a second checkpoint renders the
  current view twice in a two-column grid, for example the lens before and after
  DPO. Each side keeps its own inputs, so retype the prompt on the right. The
  weights view also has its own built-in ΔW comparison.
- **Arriving from Training.** A checkpoint button there opens this tab with
  that checkpoint preselected (`useNavStore` intent).
- Not yet: Hugging Face GPT-2 adapter. It needs `transformers`, which is not
  installed; installing it is a networked step, so it waits for a yes.

## Your notes


# The library (`fresnel/lib/`)

## What it is

The real code. Everything else (nodes, codegen, API, UI) is a way to call it.
You can use it from a plain script with no UI:

```python
import fresnel
task  = fresnel.data.arithmetic(n_digits=2)
model = fresnel.models.nano_gpt(task, n_layer=2, d_model=64, device="cpu")
run   = fresnel.train.sft(model, task, steps=600, lr=3e-3,
                          observers=[fresnel.logging.DuckDBLogger()])
run.start()
```

## Why it is separate

Nodes are thin metadata wrappers over library functions. If logic lived inside
nodes, generated scripts would be unreadable and the library unusable without
the UI. `lib/` imports nothing above it.

## Parts and how they work

| File | What | Key pointers |
|---|---|---|
| `models.py` | `NanoGPT`, a small GPT (attention + MLP blocks) with `generate()`; `nano_gpt()` factory; `from_checkpoint()`; `resolve_device()` | `NanoGPT` `fresnel/lib/models.py:106`, `resolve_device` `:222`, `nano_gpt` `:233`, `from_checkpoint` `:268` |
| `data.py` | `CharDataset`: character-level LM over a text file (tiny Shakespeare style) | `fresnel/lib/data.py:16`, `char_dataset` `:104` |
| `tasks.py` | `ArithmeticTask`: `aa+bb=` → sum + `\n`, held-out val split **by problem**, so accuracy measures arithmetic, not memorization. Provides `batch()` (SFT), `prompts()` (GRPO), `pairs()` (DPO), `preview()` (Training tab) | `fresnel/lib/tasks.py:31`, `pairs` `:113`, `preview` `:128` |
| `rewards.py` | `Reward(name, fn, weight)` and built-ins: `exact_match`, `format_ok`, `brevity` (deliberately hackable), `custom` | `fresnel/lib/rewards.py:24` |
| `objectives.py` | What one training step computes: `LanguageModeling`, `DPO`, `GRPO`. See objectives.md | `fresnel/lib/objectives.py:45` |
| `train.py` | `TrainLoop`: owns optimizer, LR schedule, control, checkpoints, eval, observers. `sft()`, `dpo()`, `grpo()` wrap it with the right objective | `TrainLoop` `fresnel/lib/train.py:50`, `_handle_control` `:241`, `start` `:315`, `sft` `:575` |
| `logit_lens.py` | `LogitLens` observer for live training: decodes each layer's residual through the unembedding every N steps | `fresnel/lib/logit_lens.py:35` |
| `logging.py` | `DuckDBLogger`, `WandBLogger` observers | `fresnel/lib/logging.py:23`, `:72` |
| `inspector/` | Offline analysis of a checkpoint (views 1–5). See inspector.md | |

### The train loop, step by step (`TrainLoop.start`, `fresnel/lib/train.py:315`)

1. Write `status.json` = running; call each observer's `on_run_start`.
2. For each step:
   - `_handle_control()` (`:241`) polls `control.json`. On `pause_safe` it
     **checkpoints first** (`paused.pt`), writes status paused, and blocks in
     `wait_while_paused` until resume or stop. On `stop` it ends the loop
     (final checkpoint follows). On `checkpoint` it saves `step<N>.pt`.
   - Set the LR (linear warmup, then cosine).
   - `objective.step(model, step)` (`:406`) returns a loss plus metrics.
   - Backward, clip, optimizer step.
   - `host.dispatch(...)` (`:448`): observers that fire this step get a
     `StepContext`; their returned metrics merge into the event.
   - Every `eval_every`: `val_loss`, and `val_accuracy` for tasks.
   - Every `checkpoint_every`: `step<N>.pt`.
3. Save `final.pt`, write status finished/stopped, `on_run_end`.

Checkpoints hold model state, model config, optimizer state, step, and the
dataset vocab, so the Inspector can load them without the dataset.

## How to rebuild it

1. A model with `forward(idx) -> logits` and `layer_modules()`.
2. A dataset with `batch(batch_size, split)` returning `(x, y)` token tensors.
3. A loop: forward, loss, backward, step. Then add `NullControl` / `ControlFile`
   polling, then checkpointing, then observers.
4. Split "what a step computes" out into an Objective so DPO/GRPO reuse the loop.

## How to extend it

- **New model**: a factory returning an `nn.Module`; add an inspector adapter
  (`fresnel/lib/inspector/model.py:173` `register_adapter`) if views should work on it.
- **New dataset / task**: implement the methods the objectives you want call
  (`batch` for SFT, `prompts` for GRPO, `pairs` for DPO).
- **New reward**: `fresnel.rewards.custom("name", fn, weight)` or a new
  built-in plus a node in `fresnel/nodes/rewards.py`.
- **New trainer**: an Objective (objectives.md), not a new loop.

Re-export new public names through the façade (`fresnel/train.py` etc.).

## Your notes


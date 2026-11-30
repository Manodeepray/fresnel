# Objectives: SFT, DPO, GRPO, and adding your own

## What it is

An **Objective** decides what one training step computes. The `TrainLoop` owns
everything else (control, checkpoints, observers, eval, LR). So a new training
method from a paper is one class, not a fork of the loop.

```python
class Objective(Protocol):                       # fresnel/lib/objectives.py:45
    name: str
    def bind(self, model, dataset, device) -> None: ...   # once, before step 1
    def step(self, model, step) -> ObjectiveOutput: ...   # loss + metrics (+ samples)
    def describe(self) -> dict: ...                       # goes into run config
```

`ObjectiveOutput` (`:38`) carries `loss` (a tensor with grad), `metrics`
(scalars → DuckDB → charts), and optional `samples` (rows → Training tab's
generations table).

## The three built in

| Objective | Pointer | Step computes | Logs |
|---|---|---|---|
| `LanguageModeling` (SFT) | `fresnel/lib/objectives.py:140` | next-token cross-entropy on a batch | `loss` |
| `DPO` | `:167` | `-logsigmoid(β·[(πc−refc) − (πr−refr)])` against a frozen reference copy made in `bind` | `rewards/chosen`, `rewards/rejected`, `rewards/margin`, `rewards/accuracy`, `logps/*`, sample pairs |
| `GRPO` (and RLOO) | `:266` | sample a group of completions per prompt, score with rewards, advantage = reward − group mean (/std), policy-gradient loss + β·KL (k3) to a frozen reference | `reward/mean`, `reward/std`, `reward/<name>` per reward fn, `kl`, `entropy`, `completion_len`, `frac_zero_std_groups`, sample groups |

Shared helpers: `token_logprobs` (`:68`), `completion_mask` (`:80`), `sample`
(`:88`), `task_accuracy` (`:114`).

**Why one curve per reward function?** Reward hacking is visible only when
the components diverge. `brevity` is deliberately exploitable, so you can
watch the model learn to answer short instead of right.

## The pipeline

**In one graph (since 2026-11-30).** Wire `sft.model → grpo.model → dpo.model`
(`examples/graphs/arith_pipeline.json`). The stages run back to back as **one
run**. `Pipeline` (`fresnel/lib/train.py:52`) holds what they share:

- **Control:** pause and stop work in any stage, and a stopped stage skips the
  rest.
- **Global step:** stage two starts at stage one's last step + 1.
- **Observer lifetime:** `begin` runs before the first stage and `finish` after
  the last, so a W&B logger stays one W&B run.
- **Status file:** it carries `stage`, `stage_step` / `stage_steps` (the
  counter within the running stage) and `stages[]` (name, objective, start/end
  step, steps, status), written via `TrainLoop._write_status` (`:451`).
- **Planned lengths:** the compiler passes `steps=[600, 150, 150]`, so
  `total_steps` is the whole run (900) from step 1, and stages not yet started
  are listed as `pending`. After a stop, they become `skipped`
  (`Pipeline.remaining_after`, `:113`). A hand-written `Pipeline` without
  `steps` still works; its total then grows as each stage starts.

`TrainLoop(stage=...)` keeps two step counters in `_loop` (`:593`):

- `local` drives the stage's own schedule: lr warmup and decay,
  `objective.step`, `eval_every` and `checkpoint_every`.
- `step` is the global step that everything outside sees: events, status,
  checkpoint labels and observer `every`.

Checkpoints are `sft_step000200.pt`, `sft_final.pt`, `grpo_…`, and after the
last stage the run-level `final.pt`. Only the last stage (or a stop) writes
`finished`/`stopped`. `start()` (`:460`) holds this logic. The console line
reads `step 650/900 | grpo 50/150 | loss …`.

**Across graphs** (still works). A graph can load its model with
`models.from_checkpoint(path="run:latest-sft")`. That resolves to the newest run
with a `train.sft` node; for a pipeline run it resolves to that run's
`sft_final.pt`, not the post-DPO `final.pt` (`resolve_run_ref`,
`fresnel/runtime/control.py:336`). The Runs tab shows this as lineage and lists
a pipeline's trainers as `train.sft → train.grpo → …`.

## How to add your own objective (the Phase 4b recipe)

Example: **logit distillation** (Hinton et al. 2015) from a teacher checkpoint.

1. **Library**: add a class in `fresnel/lib/objectives.py`:

   ```python
   class Distill:
       name = "distill"
       def __init__(self, teacher, alpha=0.5, temperature=2.0, batch_size=32): ...
       def bind(self, model, dataset, device):
           self.teacher = self.teacher.to(device).eval().requires_grad_(False)
           self.dataset, self.device = dataset, device
       def step(self, model, step):
           x, y = self.dataset.batch(self.batch_size, split="train")
           s, t = model(x), self.teacher(x)
           T = self.temperature
           kd = F.kl_div(F.log_softmax(s / T, -1), F.softmax(t / T, -1),
                         reduction="batchmean") * T * T
           ce = F.cross_entropy(s.flatten(0, 1), y.flatten())
           loss = self.alpha * kd + (1 - self.alpha) * ce
           return ObjectiveOutput(loss, {"kd": kd.item(), "ce": ce.item()})
       def describe(self): return {"objective": "distill", "alpha": self.alpha, "T": self.temperature}
   ```

2. **Factory** in `fresnel/lib/train.py` next to `sft` (`:575`):
   `def distill(model, dataset, teacher, *, alpha, temperature, **kw) -> TrainLoop`,
   and re-export it from `fresnel/train.py`.
3. **Node** in `fresnel/nodes/train.py`: a `ProcessNode` with `target =
   "fresnel.train.distill"`, inputs `model`, `teacher` (both `MODEL`), and `dataset`,
   params `alpha` and `temperature`, outputs `steps`/`checkpoint`. Copy `SFTNode` (`:103`).
4. **Test** in `tests/test_objectives.py`: a 3-step CPU run whose loss is finite
   and decreases on a fixed batch. `test_contract.py` checks the node for free.
5. **Docs**: a row in the table above.

The Training tab charts any new metric keys automatically (grouped by prefix).

### Other methods that fit the same slot

- **Self-distillation / Born-Again**: teacher = a frozen copy of an earlier
  checkpoint of the same run (`run:<id>/step400`), or an EMA of the student
  updated in `step`.
- **Context distillation**: teacher sees `system prompt + x`, student sees `x`;
  KD on the shared suffix positions.
- **On-policy distillation / GKD**: sample from the student (reuse `sample`),
  score the samples with the teacher's logprobs, minimize reverse KL.
- **Representation distillation**: match hidden states at chosen layers (use
  the inspector adapter's cache); ties into Inspector view 4 and weight-space work.

ROADMAP.md "Phase 4b" lists the build order and the done-when.

## Your notes


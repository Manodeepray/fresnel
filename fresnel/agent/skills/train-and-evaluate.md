---
name: train-and-evaluate
description: Train a model end to end and report how good it is (plan, build, launch, watch, evaluate, report).
---
1. **Plan.** Say in one or two lines what you will train, on what data, for how
   many steps, and how you will judge it (held-out accuracy for arithmetic,
   val loss for text). Keep CPU runs small: <= 500 steps, d_model <= 128.
2. **Build.** `list_graphs` and start from the closest example with
   `edit_graph(copy_from=...)` (arith_sft, arith_dpo, arith_grpo, arith_pipeline,
   nanogpt_logit_lens). `read_graph` before editing; never guess node ids.
   `compile_graph` must return no problems.
3. **Launch.** `launch_run(graph_id)`. The user approves every launch.
4. **Watch.** `run_status` and `run_metrics` every few calls. If loss is NaN or
   rising for a long time, `control_run(pause)` (checkpoints first) and report.
   Use `run_logs` when a run failed.
5. **Evaluate.** When status is finished, `list_checkpoints`, then
   `evaluate_checkpoint(run:<id>/final)`. Compare against the run it started
   from (for DPO/GRPO, the SFT checkpoint) by evaluating that too.
6. **Report.** A short table: run id, steps, val loss, val accuracy, two or
   three sample answers, and one sentence on what to try next.

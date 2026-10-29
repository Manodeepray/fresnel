# 08 · Unified Analysis Interface

> **Status:** Draft v0.1 · Iterable
> **Dependencies:** All modules (§01–§07)
> **Consumed by:** Users, framework integrations, [09-explainability-export.md](./09-explainability-export.md)

---

## Purpose

A single, consistent API for all interpretability operations. Maximum 3–5 lines of code to enable full tracking; same interface for all model types and training frameworks.

---

## 8.1 Core API Design

### Minimal setup (3 lines)
```python
from proceduralinterp import InterpretabilityTracker

tracker = InterpretabilityTracker(model, config="safety_default")
trainer.add_callback(tracker.as_callback())  # plug into any training loop
```

### Full configuration
```python
tracker = InterpretabilityTracker(
    model=model,
    modules=[
        EntropyTracker(layers="all", freq=10),
        LogitLensDecoder(layers="all", every_n_steps=100),
        GradientFlowMonitor(alert_threshold=50),
        LLMJudge(criteria="safety_default", every_n_steps=500),
        TemporalSAE(target_layer=12, checkpoints=[1000, 5000, 10000]),
        CircuitBreaker(rules="default"),
    ],
    logger=ProceduralLogger(backend="wandb", path="run_042"),
    run_config=RunConfig(name="run_042", tags=["baseline"]),
)
```

---

## 8.2 Framework Integration

### HuggingFace Trainer
```python
from transformers import Trainer

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    callbacks=[tracker.as_hf_callback()],
)
trainer.train()
```

### PyTorch Lightning
```python
class MyLightningModule(pl.LightningModule):
    def __init__(self):
        self.tracker = InterpretabilityTracker(self, config="default")

    def on_train_batch_end(self, outputs, batch, batch_idx):
        self.tracker.step(loss=outputs["loss"])
```

### Custom Training Loop
```python
for step, batch in enumerate(dataloader):
    optimizer.zero_grad()
    loss = model(batch)
    loss.backward()
    optimizer.step()

    tracker.step(step=step, loss=loss.item())  # that's it

tracker.finalize()
```

### Reinforcement Learning (PPO/DPO)
```python
tracker = InterpretabilityTracker(
    model=policy_model,
    training_mode="rl",
    judge_evaluates="policy_output",   # judge evaluates actions, not text
    episode_callback=tracker.on_episode_end,
)

for episode in training_episodes:
    actions, rewards = rollout(env, policy)
    tracker.on_episode_end(actions=actions, rewards=rewards, step=episode)
```

---

## 8.3 Query Interface

Inspect logged data programmatically during or after training:

```python
# Time-series queries
entropy_series = tracker.query(
    metric="entropy",
    layer=12,
    step_range=(0, 10000),
)

# Point-in-time queries
snapshot = tracker.get_snapshot(step=5000)

# Comparative queries
comparison = tracker.compare_steps(step_a=2000, step_b=8000, metric="logit_lens_top1")

# Alert history
alerts = tracker.get_alerts(severity="critical", since_step=0)

# Feature history
feature_history = tracker.get_feature_timeline(
    layer=12, step_range=(0, 100000)
)
```

---

## 8.4 Composable Module Protocol

Any analysis module implements:

```python
class InterpModule(Protocol):
    def on_step_begin(self, step: int, inputs: Any) -> None: ...
    def on_forward(self, step: int, module: nn.Module, input: Any, output: Any) -> None: ...
    def on_backward(self, step: int, module: nn.Module, grad: Any) -> None: ...
    def on_step_end(self, step: int, loss: float) -> Dict[str, Any]: ...  # returns metrics
    def on_checkpoint(self, step: int, model: nn.Module) -> None: ...
    def finalize(self) -> Summary: ...
```

This lets users write custom analysis modules:
```python
class MyCustomTracker(InterpModule):
    def on_step_end(self, step, loss):
        return {"my_metric": compute_my_metric(loss)}

tracker.add_module(MyCustomTracker())
```

---

## 8.5 Configuration Presets

Ready-to-use configs for common use cases:

| Preset | Modules enabled | Overhead |
|--------|----------------|----------|
| `"minimal"` | EntropyTracker + GradientFlow | <1% |
| `"safety_default"` | + LLMJudge(safety) + CircuitBreaker | ~3% |
| `"research"` | All modules, dense logging | ~8% |
| `"production"` | LLMJudge + anomaly detection only | <2% |
| `"circuit_discovery"` | + TemporalSAE + CircuitTracker | ~10% |

---

## 8.6 CLI Interface

```bash
# Start a monitored training run
proceduralinterp train --config run_042.yaml --preset safety_default

# Query a completed run
proceduralinterp query --run run_042 --metric entropy --layer 12

# Generate report
proceduralinterp report --run run_042 --format pdf

# Compare runs
proceduralinterp compare run_042 run_043 --metric circuit_formation

# Launch dashboard
proceduralinterp dashboard --run run_042 --port 8080
```

---

## 8.7 Event System

Modules communicate via events (not direct calls):

```python
# Publish
tracker.emit("entropy_collapse", layer=12, value=0.8, step=5000)

# Subscribe
@tracker.on("entropy_collapse")
def handle_collapse(event):
    intervention_system.handle(event)
    logger.snapshot(event.step)
```

---

## Open Questions

- [ ] Should `InterpretabilityTracker` be a context manager for cleaner scoping?
- [ ] Thread safety: are module updates safe under DDP multi-GPU?
- [ ] Config validation: catch bad module combinations at startup?
- [ ] Should presets be versioned so configs are reproducible across releases?
- [ ] How to expose tracker state to the user mid-training (web dashboard)?

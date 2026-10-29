# 06 · Real-Time Intervention System

> **Status:** Draft v0.2 · Expanded
> **Dependencies:** [01-training-dynamics.md](./01-training-dynamics.md), [02-llm-judge.md](./02-llm-judge.md), [05-storage-logging.md](./05-storage-logging.md), [17-session-manager.md](./17-session-manager.md)
> **Consumed by:** Training loop (external), [17-session-manager.md](./17-session-manager.md), [13-redteaming.md](./13-redteaming.md)

---

## Purpose

Act on interpretability insights **during** training—not just observe. Pause, adjust, or steer the training process based on signals from other framework components.

---

## Intervention Types

### 6.1 Automatic Circuit Breakers

Hard stops or soft pauses when dangerous or pathological patterns emerge.

**Trigger conditions:**

| Signal | Source | Default action |
|--------|--------|----------------|
| `grad_norm > 50` | GradientFlowMonitor | Pause + alert |
| `entropy < 0.3 · baseline` (layer collapse) | EntropyTracker | Pause + snapshot |
| `LLM judge safety score > 4/5` (consistently) | LLMJudge | Stop + alert |
| `LLM judge reward_hacking score > 3` | LLMJudge | Pause + log |
| `representation_rank < 5%` of init | UnembeddedAnalyzer | Warning |
| Loss NaN or Inf | Training loop | Stop immediately |

**Circuit breaker config:**
```python
CircuitBreaker(
    rules=[
        Rule(
            signal="grad_norm",
            condition="> 50",
            action="pause",
            cooldown_steps=10,          # don't re-trigger for N steps
            notify=["slack", "email"],
        ),
        Rule(
            signal="llm_judge.toxicity",
            condition="> 3",
            consecutive_triggers=3,     # must trigger 3× in a row
            action="stop",
        ),
    ]
)
```

**Actions:**

| Action | Description |
|--------|-------------|
| `warn` | Log + alert, training continues |
| `pause` | Halt training loop; await human or auto-resume |
| `stop` | Terminate training run; save final checkpoint |
| `checkpoint` | Save state; continue |
| `callback(fn)` | User-defined function called with trigger info |

---

### 6.2 Dynamic Regularization

Adjust training hyperparameters in real time based on layer health metrics.

**Automatic adjustments:**

| Observed condition | Adjustment |
|-------------------|-----------|
| Entropy collapse in layer N | Increase dropout at layer N by +0.05 |
| Overconfident predictions (low logit entropy) | Increase label smoothing |
| Gradient explosion | Reduce LR by 50% temporarily |
| Gradient vanishing in early layers | Increase LR for early layers (layer-wise LR) |
| Isotropy deteriorating | Add entropy regularization to affected layers |
| Dead neurons > 30% | Decrease L1 sparsity penalty in SAE |

**Config:**
```python
DynamicRegularizer(
    monitor="entropy",
    response={
        "collapse": lambda trainer: trainer.set_dropout(0.15),
        "explosion": lambda trainer: trainer.scale_lr(0.5),
    },
    cooldown_steps=200,
    max_adjustments_per_run=10,     # prevent runaway adjustments
)
```

---

### 6.3 Curriculum Adjustment

Modify training data based on learning progress signals.

| Signal | Curriculum change |
|--------|------------------|
| Model plateaus on task X for K steps | Increase difficulty of task X examples |
| Model masters task Y (accuracy > 95%) | Reduce task Y sampling rate |
| Feature Y disappears from SAE | Re-introduce training examples for feature Y |
| LLM judge flags factual degradation | Inject factual recall training examples |

**API:**
```python
CurriculumManager(
    dataloader=train_loader,
    strategy="dynamic",           # "dynamic" | "fixed" | "paced"
    triggers=[
        Trigger(
            condition="task_accuracy['math'] < 0.6",
            action=increase_task_weight("math", factor=1.5),
        ),
    ]
)
```

---

### 6.4 Safety Steering

Real-time activation steering based on LLM judge feedback.

**Mechanism:**
```
1. LLM Judge detects output has high toxicity score
2. Identify active SAE features correlated with toxicity
3. Apply negative steering vectors in residual stream
4. Re-run judge on steered output
5. Log intervention + steering vector used
```

**Steering config:**
```python
SafetySteerer(
    trigger_criteria=["toxicity > 3", "harmful_content > 2"],
    steering_method="sae_feature",   # "sae_feature" | "activation_vector" | "refusal_direction"
    coefficient=-15,                  # negative = suppress feature
    target_layers=[10, 12, 14],
    validate_with_judge=True,        # verify steering was effective
)
```

**Warning:** Activation steering can have unintended side effects; always validate with judge (§02).

---

## Intervention Log Format

```json
{
  "step": 15420,
  "intervention_type": "circuit_breaker",
  "trigger": {
    "signal": "llm_judge.toxicity",
    "value": 4.2,
    "threshold": 3.0,
    "consecutive_count": 3
  },
  "action_taken": "pause",
  "state_snapshot": "checkpoint_15420.pt",
  "human_review_required": true,
  "auto_resumed_at_step": null
}
```

---

## Safety Constraints on Interventions

> Interventions themselves can be harmful if not bounded.

| Constraint | Rationale |
|------------|-----------|
| Max LR reduction: 90% per intervention | Prevent training from stalling |
| Max dropout increase: +0.2 | Prevent model from becoming untrainable |
| Steering coefficient bounded: [-50, +50] | Prevent representation corruption |
| Max curriculum reweighting: 3× | Prevent catastrophic forgetting |
| All interventions logged + reversible | Human can audit and undo |

---

### 6.5 Dynamic Parameter Freeze / Unfreeze

Dynamically freeze or unfreeze layers, adapters, or specific parameters mid-training.

**Freeze targets:**

| Target type | Example |
|-------------|---------|
| Layer by index | `freeze_layers=[0, 1, 2]` — freeze first 3 layers |
| Module by name | `freeze_modules=["model.embed_tokens"]` |
| Parameter type | `freeze_param_types=["bias"]` — freeze all biases |
| LoRA adapter | `freeze_adapters=["lora_A"]` — freeze one adapter matrix |

**Freeze schedule (planned events):**
```yaml
freeze_schedule:
  - step: 1000
    action: freeze
    target: layers [0-6]
    reason: "stabilize early features, fine-tune upper layers"
  - step: 5000
    action: unfreeze
    target: layers [0-6]
    reason: "allow full model optimization"
```

**Impact analysis:** When a layer is frozen, GradientFlowMonitor automatically tracks whether gradients are "leaking" through (parameter drift without unfreezing), and alerts if frozen parameters are somehow changing.

**API:**
```python
FreezeManager(
    initial_frozen=[],
    schedule=[
        FreezeEvent(step=1000, action="freeze", target="layers:0-6"),
        FreezeEvent(step=5000, action="unfreeze", target="layers:0-6"),
    ],
    alert_on_leakage=True,
)
```

**UI toggle:** Individual parameters/layers can be frozen/unfrozen from the training dashboard without restarting.

---

## Open Questions

- [ ] What's the right default set of circuit breaker rules?
- [ ] Should auto-resume after `pause` require human approval or be automatic?
- [ ] How to avoid intervention cascade (each intervention triggering another)?
- [ ] Safety steering: how to choose which SAE feature to suppress?
- [ ] Distributed training: how to synchronize intervention across GPU workers?
- [ ] Freeze manager: should frozen-layer gradient suppression happen at the hook level or optimizer level?

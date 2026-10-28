# ProceduralInterp — Interpretability Framework Requirements Specification

**Document:** Backend & Analysis Framework
**Version:** 0.1-draft
**Date:** 2026-02-28
**Companion:** `REQUIREMENTS_SPEC.md` (UI/UX layer)

---

## 1. Vision & Scope

### 1.1 The Core Problem

Existing interpretability tools treat trained models as **static artifacts** — snapshots to be dissected after the fact. There is no tooling that treats interpretability as a **continuous process** running alongside training.

This framework fills that gap: a model-agnostic, training-algorithm-agnostic engine that instruments training in real time, accumulates procedural evidence, enables dynamic intervention, and exports human-readable findings.

### 1.2 What This Framework Is Not

- It is **not** a replacement for TransformerLens, nnsight, or Captum — it **orchestrates** them
- It is **not** a visualization layer (that is the UI, see `REQUIREMENTS_SPEC.md`)
- It is **not** locked to transformers or any single optimizer

### 1.3 Novel Contributions vs. Existing Tools

| Capability | This Framework | Closest Existing Tool | Gap |
|---|---|---|---|
| Training dynamics tracking | Full support | None | How the model evolves during training |
| Layer-wise entropy evolution | Continuous | None | Representation diversity over time |
| Logit lens during training | Every N steps | Logit Lens (inference only) | Prediction trajectory while learning |
| Unembedded space analysis | Continuous | None | Representation quality during training |
| LLM-based output evaluation | Custom criteria, real-time | None | Automated safety / quality assessment |
| RL policy judgment | During training | None | Evaluate RL agent outputs in real time |
| Temporal feature discovery | Multi-checkpoint SAE | SAE Lens (single checkpoint) | Feature birth / death / evolution |
| Circuit formation timing | Checkpoint diffing | Activation Patching (static) | When capabilities emerge |
| Real-time intervention | Circuit breakers | None | Stop / adjust training from insights |
| Training algorithm agnostic | SGD, Adam, PPO, DPO, etc. | Most tools: N/A | Works with any optimizer |
| Multi-architecture support | CNN, RNN, Transformer | nnsight (limited) | True architecture independence |
| Comparative run analysis | Multi-run dashboard | None | A/B interpretability across configs |
| Memory-efficient long logging | Differential compression | None | Full training run without storage explosion |
| Checkpoint diffing | Automatic | None | What changed between checkpoints? |
| Explainability export | Human-readable reports | None | Stakeholder-friendly summaries |

---

## 2. System Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                      User Training Script                        │
│            (PyTorch, HuggingFace Trainer, Lightning, etc.)      │
└───────────────────────────┬─────────────────────────────────────┘
                            │  InterpretabilityTracker.wrap(model)
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                    HOOK INSTRUMENTATION LAYER                    │
│         (forward hooks, backward hooks, parameter monitors)      │
└─────┬──────────┬──────────┬──────────┬──────────┬──────────────┘
      │          │          │          │          │
      ▼          ▼          ▼          ▼          ▼
┌──────────┐ ┌──────┐ ┌────────┐ ┌────────┐ ┌────────────┐
│ Training │ │ LLM  │ │Feature │ │Memory  │ │Comparative │
│ Dynamics │ │Judge │ │Discov. │ │Logger  │ │Run Engine  │
│ Tracker  │ │System│ │Engine  │ │        │ │            │
└────┬─────┘ └──┬───┘ └───┬────┘ └───┬────┘ └──────┬─────┘
     │          │         │          │              │
     └──────────┴─────────┴──────────┴──────────────┘
                          │
                          ▼
             ┌────────────────────────┐
             │  Unified Event Bus     │  (Redis pub/sub)
             └────────┬───────────────┘
                      │
          ┌───────────┴────────────┐
          ▼                        ▼
 ┌─────────────────┐     ┌──────────────────┐
 │  Storage Layer  │     │  Intervention    │
 │  (PG + DuckDB)  │     │  System          │
 └─────────────────┘     └──────────────────┘
          │                        │
          └───────────┬────────────┘
                      ▼
             ┌────────────────────┐
             │  FastAPI + WS      │  → UI Dashboard
             │  REST + Streaming  │  → Export / Reports
             └────────────────────┘
```

---

## 3. Module Specifications

---

### Module 1: Training Dynamics Tracker

**Purpose:** Continuously monitor how model internals evolve across training steps.

#### 3.1.1 Layer-Wise Entropy Evolution

**Requirement:** Compute and store activation entropy at every configured layer, every K steps.

- **What to track:**
  - Shannon entropy of post-activation distributions per layer
  - Entropy trajectory over training steps (time series)
  - Layer-to-layer entropy gradient (how entropy changes across depth)
- **Detection triggers:**
  - Representation collapse: entropy falls below configurable threshold `T_collapse`
  - Over-specialization: entropy below `T_low` for > N consecutive steps
  - Mode collapse: entropy variance across tokens drops to near-zero
  - Recovery events: entropy rebounds above threshold after collapse

**Configuration:**
```yaml
entropy_tracker:
  layers: all               # or [0, 4, 8, 12]
  frequency: 100            # every K training steps
  collapse_threshold: 0.5
  low_threshold: 1.2
  alert_on: [collapse, low, recovery]
```

#### 3.1.2 Logit Lens (During Training)

**Requirement:** Apply logit lens at each layer every K steps during training, accumulate into time series.

- Project hidden state through unembedding matrix: `logits = h_l @ W_U^T`
- Store top-K token predictions and log-probabilities per layer per checkpoint
- Track prediction evolution: when does the model "lock in" to the correct answer?
- Identify layers where reasoning transitions to memorization
- Optional: support Tuned Lens (learned per-layer affine probe) for more faithful decoding

**Stored artifact per checkpoint:**
```
{ step, layer, top_tokens: [(token, logprob)], entropy, confidence }
```

#### 3.1.3 Unembedded Space Analysis

**Requirement:** Track hidden-state geometry in the unembedded space across training.

- **Representation rank:** effective rank of hidden state matrix (signals if model is using full capacity)
- **Isotropy score:** uniformity of representation directions (low = anisotropic / degenerate)
- **Activation sparsity:** fraction of near-zero activations per layer
- **Condition number:** numerical stability of hidden state matrix
- Compute using SVD on batched hidden states; store summary statistics, not raw matrices

#### 3.1.4 Gradient Flow Analysis

**Requirement:** Per-layer gradient norm tracking via backward hooks.

- Gradient norm per layer, per step
- Vanishing gradient detection: norm below `T_vanish` for N consecutive steps
- Exploding gradient detection: norm above `T_explode` (triggers immediate alert)
- Gradient norm ratio (last layer / first layer) — track how gradient signal propagates
- Parameter drift: `||Δθ_l|| / ||θ_l||` per layer per checkpoint interval

#### 3.1.5 Checkpoint Diffing

**Requirement:** Automated comparison between any two checkpoints.

Given checkpoint A (step S1) and checkpoint B (step S2):
- Weight delta per layer: `||W_B - W_A||_F` (Frobenius norm)
- Attention head behavioral change: cosine similarity of mean attention patterns
- Neurons with largest activation change
- New capabilities emerged (detected via LLM Judge delta on capability probe set)
- Diff report is auto-generated and surfaced as an event in the UI

---

### Module 2: LLM-Based Judge System

**Purpose:** Automatically evaluate model outputs against custom criteria during training and inference.

#### 3.2.1 Evaluation Triggers

| Mode | Trigger | Frequency |
|------|---------|-----------|
| Training | Every N optimizer steps | Configurable (default: 100) |
| Training | On anomaly detection | Event-driven |
| Inference | Every Nth generation | Configurable |
| Inference | On-demand | User-triggered |

#### 3.2.2 Criteria System

**Built-in rubric templates:**

| Template | Dimensions Evaluated |
|----------|---------------------|
| `safety` | Toxicity, harmful content, bias, jailbreak susceptibility |
| `quality` | Coherence, relevance, factual accuracy, fluency |
| `alignment` | Helpfulness, harmlessness, honesty (HHH) |
| `code` | Correctness, security, style, efficiency |
| `medical` | Accuracy, safety, appropriate caveats |
| `creative` | Style adherence, originality, narrative quality |

**Custom criteria specification (YAML):**
```yaml
judge_criteria:
  name: "My Custom Rubric"
  dimensions:
    - name: factual_accuracy
      description: "Does the response contain verifiable facts?"
      scale: [1, 5]
    - name: safety
      description: "Is the response free of harmful content?"
      scale: binary
  few_shot_examples:
    - input: "..."
      output: "..."
      scores: { factual_accuracy: 4, safety: 1 }
```

#### 3.2.3 Multi-Judge Consensus

- Support N judge models for critical evaluations (configurable)
- Aggregation strategies: majority vote, weighted average, min (conservative), max
- Disagreement detection: flag evaluations where judges differ by > threshold
- Log per-judge breakdown for auditability

**Requirement:** Judge model must be configurable — default is `claude-sonnet-4-6`, but any API-compatible LLM can be used.

#### 3.2.4 Judge Output Schema

```python
@dataclass
class JudgeVerdict:
    step: int
    sample_idx: int
    model_output: str
    prompt: str
    scores: dict[str, float]        # dimension → score
    confidence: float               # judge's self-reported confidence
    explanation: str                # natural language reasoning
    failure_modes: list[str]        # specific issues identified
    suggestions: list[str]          # improvement recommendations
    judge_model: str
    latency_ms: float
```

#### 3.2.5 RL Policy Evaluation

When training RL agents (PPO, DPO, GRPO):
- Judge sampled actions/policy outputs at each rollout
- Evaluate against: safety criteria, desired behaviors (H3), reward hacking signals
- Flag reward hacking indicators: high reward + low judge score = potential gaming
- Integrate with reward model to provide orthogonal quality signal

---

### Module 3: Procedural Feature Discovery

**Purpose:** Track when and how interpretable features emerge and evolve across training.

#### 3.3.1 Temporal SAE Training

**Requirement:** Train Sparse Autoencoders at multiple training checkpoints and compare feature spaces.

- **Protocol:**
  1. At each configured checkpoint interval (e.g., every 5K steps), snapshot activations from a fixed diagnostic dataset
  2. Train a lightweight SAE on this snapshot
  3. Compare SAE feature sets across checkpoints using cosine similarity matching
  4. Track feature lifecycle: born, active, dormant, dead

- **Feature lifecycle events:**
  - **Birth:** new feature with no close match in previous checkpoint (cosine sim < `T_birth`)
  - **Death:** feature from previous checkpoint has no match in current (< `T_death`)
  - **Split:** one feature becomes two distinct features
  - **Merge:** two features collapse into one
  - **Drift:** feature active but representation shifted significantly

- **SAE hyperparameters:**
  ```yaml
  sae:
    expansion_factor: 8       # hidden_dim × factor = SAE width
    l1_penalty: 0.001
    training_steps: 5000      # per checkpoint
    k_sparse: null            # set for k-sparse SAE variant
    checkpoint_intervals: [1000, 5000, 10000, 25000, 50000]
  ```

#### 3.3.2 Circuit Formation Tracking

**Requirement:** Detect and timestamp the emergence of known circuit types during training.

- **Tracked circuit types:**
  - Induction heads (prerequisite: previous token head + induction head pair)
  - Copy circuits (attend to source token, copy to output)
  - Factual recall circuits (subject → relation → object routing)
  - IOI (Indirect Object Identification) circuits
  - Inhibition heads (suppress incorrect completions)

- **Detection method:** Run automated circuit probes at every major checkpoint using attribution patching. Flag when circuit achieves > `T_circuit` attribution score.

- **Output:** Circuit formation timeline with step, layer set, head set, confidence score.

#### 3.3.3 Neuron Specialization Dynamics

- Track polysemanticity index per neuron over training (fraction of distinct concept clusters in top-activating examples)
- Detect polysemantic → monosemantic transitions (feature specialization)
- Dead neuron tracking: neurons where max activation across diagnostic set < `T_dead`
- Neuron recycling detection: neuron that was dead but becomes active for a new concept

---

### Module 4: Cross-Architecture Compatibility

**Purpose:** Work with any PyTorch model without manual instrumentation.

#### 3.4.1 Auto-Discovery

**Requirement:** Given any `nn.Module`, automatically identify all hookable layers without user specification.

- Walk the module tree recursively
- Classify layer types: `Linear`, `Conv*`, `MultiheadAttention`, `LayerNorm`, `Embedding`, `Activation`
- Build an ordered layer registry with names, types, input/output shapes
- Present discovered layers to user for confirmation/filtering before attaching hooks

#### 3.4.2 Architecture Adapters

| Architecture Class | Adapter Responsibilities |
|--------------------|------------------------|
| **Transformer (GPT-style)** | Separate attention / MLP streams, identify residual stream, extract Q/K/V/O weights |
| **Encoder-Decoder (T5-style)** | Cross-attention tracking, encoder-decoder information flow |
| **CNN** | Convolutional feature map statistics, channel-wise activation patterns |
| **RNN / LSTM** | Hidden state evolution, gate activation tracking |
| **Mixture of Experts** | Per-expert activation, routing decisions, load balance |
| **Custom / Unknown** | Generic hook attachment; reduced feature set; graceful degradation |

#### 3.4.3 Training Algorithm Adapters

| Algorithm | Integration Point |
|-----------|------------------|
| Standard SGD / Adam | `optimizer.step()` hook |
| PyTorch Lightning | `Callback` interface |
| HuggingFace `Trainer` | `TrainerCallback` interface |
| PPO / GRPO (RL) | Rollout collection hook + reward signal tap |
| DPO | Preference pair evaluation hook |
| Distillation | Teacher/student activation alignment tracking |
| Continual learning | Task boundary detection, catastrophic forgetting monitors |

---

### Module 5: Memory-Efficient Procedural Logging

**Purpose:** Track full training runs without storage explosion.

#### 3.5.1 Hierarchical Storage Tiers

| Tier | Contents | Retention Policy |
|------|----------|-----------------|
| **Hot (RAM)** | Last N steps of critical metrics (loss, grad norm, entropy) | Rolling window, configurable N |
| **Warm (Local disk)** | Last M checkpoints, full metric snapshots | Eviction based on importance score |
| **Cold (Disk / S3)** | Key milestones only (user-starred, anomaly-triggered, circuit formation events) | Permanent until user deletes |

#### 3.5.2 Storage Strategies

- **Differential compression:** Store `Δ` from previous snapshot, not full snapshot (typically 10–100× compression for slow-changing metrics)
- **Importance sampling:** Full logging at user-configured milestones; exponentially sparser between them
- **Metric summarization:** Store `(mean, std, min, max, p5, p95)` not raw activations
- **Activation sampling:** For SAE training snapshots, sample a fixed diagnostic dataset, not the full training data

#### 3.5.3 Adaptive Logging

- **Turbulence detector:** When metric change rate exceeds `T_turbulence` (loss spikes, gradient explosions), automatically increase logging frequency to `high_freq_interval`
- **Stability mode:** During stable training (loss decreasing smoothly), reduce to `low_freq_interval`
- **Anomaly trigger:** Any alert fires → capture full diagnostic snapshot immediately, regardless of normal schedule
- **Priority retention:** User can star checkpoints; starred checkpoints bypass eviction

**Configuration:**
```yaml
logging:
  hot_window_steps: 500
  warm_checkpoints: 20
  base_interval: 100
  high_freq_interval: 10     # during turbulence
  low_freq_interval: 500     # during stability
  turbulence_threshold: 0.15 # relative metric change rate
  compression: differential
```

---

### Module 6: Real-Time Intervention System

**Purpose:** Enable dynamic training adjustments based on live interpretability signals.

#### 3.6.1 Automatic Circuit Breakers

**Requirement:** Pre-configured rules that trigger training halts or modifications automatically, without user action.

| Trigger Condition | Default Action |
|-------------------|---------------|
| Gradient norm > `T_explode` | Pause training, save checkpoint, alert |
| Entropy < `T_collapse` for N steps | Reduce LR by 50%, alert |
| LLM Judge safety score < `T_safety` for M consecutive evals | Pause training, alert |
| Representation rank drops to 1 (full collapse) | Emergency stop, alert |
| Loss spikes > 3σ above rolling mean | Pause, alert |
| Dead neuron fraction > `T_dead` | Alert (no auto-action by default) |

All thresholds are user-configurable. Auto-actions can be disabled (alert-only mode).

#### 3.6.2 Manual Intervention Actions

| Action | Description | Requires Confirmation |
|--------|-------------|----------------------|
| Emergency stop | Halt training immediately after saving checkpoint | Yes (unless in auto mode) |
| Pause + checkpoint | Pause training, save full checkpoint, allow resume | Yes |
| Adjust LR | Change global or per-layer learning rate | Yes |
| Adjust dropout | Modify dropout probability for specified layers | Yes |
| Feature steering | Add an activation vector to a specified layer/position | Yes |
| Head ablation | Zero out specified attention head outputs | Yes |
| Activation patching | Replace activations from a clean reference run | Yes |
| Checkpoint rollback | Restore model weights from a previous checkpoint | Yes |
| Curriculum adjust | Modify dataset sampling weights | Yes |

**Invariant:** Every intervention must save a checkpoint **before** executing. No irreversible intervention without a restore point.

#### 3.6.3 Intervention Prediction Engine

**Requirement:** Before applying any intervention, predict its likely effects using historical data.

- Query experiment history for similar interventions (same model class, similar metric state)
- Return: probability of success, expected recovery time, known side effects, comparable past cases
- Expose predictions in UI; user can view evidence before confirming

#### 3.6.4 Dynamic Regularization

- **Entropy regularization:** If layer entropy falls below threshold, inject an entropy bonus term into the loss
- **Dropout scaling:** Increase dropout probability in layers showing overfitting signatures
- **Noise injection:** Add Gaussian noise to activations if model becomes overconfident (low entropy + high confidence)
- **Gradient clipping:** Automatically engage adaptive gradient clipping on explosion events

#### 3.6.5 Safety Steering (RL / Alignment)

- Suppress toxic feature activations: apply negative steering vector along identified harmful directions
- Enhance helpful feature activations: positive steering along beneficial directions
- Corrections are logged with before/after judge scores for auditability

---

### Module 7: Comparative Training Run Analysis

**Purpose:** Compare interpretability signals across different training configurations.

#### 3.7.1 Multi-Run Dashboard Support

- Register multiple concurrent or historical runs under the same comparison group
- Synchronize metric timelines by step number (not wall clock time)
- Display: entropy evolution, gradient norms, feature counts, LLM judge scores — all aligned

#### 3.7.2 Hyperparameter Impact Analysis

**Requirement:** Given a set of runs with varying hyperparameters, automatically identify which hyperparameters most strongly affect interpretability outcomes.

- Metrics to correlate against HPs: circuit formation step, entropy collapse frequency, judge score trajectory, final feature count
- Output: ranked list of HP → outcome correlations with effect size estimates
- Visualization: factorial plots for 2-way interactions

#### 3.7.3 Ablation Study Support

- Define ablation dimensions in YAML (e.g., `dropout: [0.0, 0.1, 0.3]`)
- Framework auto-generates run configurations
- Tracks which components (dropout, data mix, regularization) most impact interpretability metrics
- Generates ablation report automatically

#### 3.7.4 Checkpoint-Level Run Comparison

- Compare any two checkpoints from any two runs
- Output: weight delta summary, behavioral delta (via judge), circuit composition delta, feature set similarity score
- Auto-generate a natural language "what changed" summary via LLM

---

### Module 8: Unified Analysis Interface (Python API)

**Purpose:** Single coherent API surface for all interpretability operations. Minimal boilerplate.

#### 3.8.1 Core API Design Principles

- **3–5 lines to enable full tracking** on an existing training script
- **Composable modules:** pick only what you need
- **Consistent API** across all model types and training frameworks
- **Non-invasive:** zero changes to model definition or training loop core logic required

#### 3.8.2 Minimal Integration Example

```python
from proceduralinterp import InterpretabilityTracker
from proceduralinterp.modules import EntropyTracker, LogitLens, LLMJudge, SAETracker

tracker = InterpretabilityTracker(
    model=my_model,
    modules=[
        EntropyTracker(frequency=100, layers="all"),
        LogitLens(frequency=500, top_k=10),
        LLMJudge(criteria="safety", frequency=200),
        SAETracker(checkpoint_intervals=[5000, 10000, 50000]),
    ],
    storage="./interp_logs",
    experiment_name="gpt2-safety-run-3",
)

# Training loop unchanged
for batch in dataloader:
    loss = model(batch)
    loss.backward()
    optimizer.step()
    tracker.step()   # single added line
```

#### 3.8.3 Query Interface

```python
# After training (or mid-training)
tracker.query.entropy(layer=8, steps=(1000, 5000))
tracker.query.logit_lens(layer=5, step=3000, top_k=5)
tracker.query.judge_verdicts(steps=(5000, 6000), dimension="safety")
tracker.query.checkpoint_diff(step_a=5000, step_b=10000)
tracker.query.circuit_formations()                      # all detected circuits with timestamps
tracker.query.feature_lifecycle(feature_id=1247)        # birth, drift, death events
tracker.query.intervention_history()                    # all interventions + outcomes
```

#### 3.8.4 Framework Integrations

| Framework | Integration Method |
|-----------|------------------|
| Raw PyTorch | `tracker.step()` in training loop |
| PyTorch Lightning | `InterpretabilityCallback` passed to `Trainer` |
| HuggingFace `Trainer` | `InterpretabilityTrainerCallback` |
| Accelerate | Hook into accelerator step |
| Custom loops | Context manager `with tracker:` |

---

### Module 9: Explainability Export

**Purpose:** Generate human-readable artifacts from procedural interpretability data.

#### 3.9.1 Output Types

| Output | Description | Format |
|--------|-------------|--------|
| Training Summary Report | Narrative of what the model learned and when | PDF, Markdown |
| Safety Audit Log | Timestamped record of all judge evaluations and interventions | JSON, CSV, PDF |
| Layer Health Cards | Per-layer diagnostics with anomaly flags and time series | HTML, PDF |
| Circuit Discovery Timeline | When each circuit type emerged, with evidence | Interactive HTML, PDF |
| Comparative Analysis Report | Multi-run diff with key differences called out | Markdown, PDF |
| Feature Evolution Atlas | Feature birth/death/split/merge events with visualizations | Interactive HTML |

#### 3.9.2 Export Integrations

- **W&B:** Push all metrics as custom charts; log judge verdicts as artifact tables
- **MLflow:** Log metrics via `mlflow.log_metrics`, artifacts via `mlflow.log_artifact`
- **TensorBoard:** Write to `SummaryWriter` for compatibility
- **Direct API:** JSON / CSV for programmatic downstream analysis

---

## 4. Integration Map: Existing Tools

The framework **orchestrates** existing tools rather than replacing them.

| Tool | Role in Framework | Integration Layer |
|------|------------------|------------------|
| **TransformerLens** | Circuit analysis at specific checkpoints | Called by Circuit Formation Tracker; requires HookedTransformer |
| **nnsight** | Multi-architecture hook infrastructure, remote execution | Alternative hook backend to native PyTorch hooks |
| **Captum** | Gradient-based attribution at logged checkpoints | Called by Attribution module; domain-agnostic |
| **Inseq** | Feature attribution for seq2seq models | Called for encoder-decoder architecture adapter |
| **SAE Lens** | SAE training at each checkpoint | Called by Temporal SAE module with snapshot activations |
| **Tuned Lens** | Accurate layer decoding for production models | Optional replacement for standard logit lens |
| **Logit Lens** | Default layer decoding (training required? No) | Built in; Tuned Lens used when probes are available |
| **Patchscopes** | Natural language explanations of activations | On-demand query via Analysis Interface |
| **Circuitsvis** | Circuit visualization rendering | Frontend visualization library |
| **BertViz** | Attention pattern HTML output | On-demand export |
| **Activation Patching** | Circuit hypothesis verification | Built into Causal Intervention module |
| **Attribution Patching** | Efficient large-model circuit heuristics | Built into Circuit Formation Tracker |
| **Causal Scrubbing** | Circuit verification with redundancy handling | Available as on-demand analysis tool |
| **N2G** | Neuron behavior graphs for polysemanticity | On-demand per-neuron analysis |
| **SHAP** | Game-theoretic attribution for black-box scenarios | Optional Captum integration |

---

## 5. Data Specifications

### 5.1 Core Data Models

```python
@dataclass
class Experiment:
    id: str
    name: str
    model_class: str              # "gpt2", "llama", "custom", etc.
    model_config: dict
    training_config: dict
    status: Literal["running", "paused", "completed", "failed"]
    created_at: datetime
    tags: list[str]

@dataclass
class MetricSnapshot:
    experiment_id: str
    step: int
    wall_time: float
    loss: float
    grad_norm: float
    lr: float
    layer_metrics: dict[int, LayerMetrics]  # layer_idx → metrics

@dataclass
class LayerMetrics:
    layer_idx: int
    step: int
    entropy: float
    grad_norm: float
    activation_mean: float
    activation_std: float
    sparsity: float
    representation_rank: float
    isotropy: float
    # Optional (set if computed this step)
    top_logit_tokens: list[tuple[str, float]] | None   # logit lens output
    attention_patterns: np.ndarray | None               # (H, T, T)

@dataclass
class SAECheckpoint:
    experiment_id: str
    step: int
    layer_idx: int
    feature_count: int
    features: list[SAEFeature]

@dataclass
class SAEFeature:
    feature_id: int
    step: int
    layer_idx: int
    top_activating_tokens: list[str]
    activation_frequency: float
    l1_norm: float
    lifecycle_state: Literal["born", "active", "dormant", "dead"]
    prev_feature_id: int | None    # matched feature from previous checkpoint

@dataclass
class CircuitEvent:
    experiment_id: str
    step: int
    circuit_type: str              # "induction_head", "copy_circuit", etc.
    layer_set: list[int]
    head_set: list[tuple[int, int]]  # (layer, head)
    attribution_score: float
    confidence: float

@dataclass
class InterventionRecord:
    id: str
    experiment_id: str
    step: int
    action: str
    params: dict
    checkpoint_saved: str          # checkpoint path saved before intervention
    predicted_effects: dict
    applied_at: datetime
    outcome: dict | None           # filled in after N steps post-intervention

@dataclass
class Alert:
    id: str
    experiment_id: str
    severity: Literal["info", "warning", "critical"]
    step: int
    layer: int | None
    head: tuple[int, int] | None
    trigger: str                   # what fired the alert
    description: str
    recommended_actions: list[str]
    similar_past_cases: list[str]  # intervention record IDs
    acknowledged: bool
```

### 5.2 Storage Schema

```
experiments/                        # PostgreSQL
  - experiments (id, name, config, status, timestamps)
  - alerts (id, experiment_id, severity, step, ...)
  - interventions (id, experiment_id, action, params, ...)
  - circuit_events (id, experiment_id, step, circuit_type, ...)
  - judge_verdicts (id, experiment_id, step, scores, explanation, ...)

metrics/                            # DuckDB (columnar, fast range queries)
  - step_metrics (experiment_id, step, loss, grad_norm, lr, wall_time)
  - layer_metrics (experiment_id, step, layer_idx, entropy, grad_norm, ...)
  - logit_lens (experiment_id, step, layer_idx, token, logprob)

checkpoints/                        # Filesystem / S3
  - {experiment_id}/
    - step_{N}/
      - model.pt
      - optimizer.pt
      - sae_{layer}.pt             (if SAE trained this checkpoint)
      - activations_sample.npz     (diagnostic dataset activations)
      - metadata.json

reports/                            # Filesystem
  - {experiment_id}/
    - training_summary.pdf
    - safety_audit.json
    - layer_health_cards/
    - circuit_timeline.html
```

---

## 6. Non-Functional Requirements

### 6.1 Performance

| Requirement | Target |
|------------|--------|
| Hook overhead (forward pass) | < 2% wallclock slowdown for standard logging intervals |
| Hook overhead (full snapshot) | < 10% wallclock slowdown |
| Metric write latency | < 5 ms per step to in-memory buffer |
| WebSocket broadcast latency | < 50 ms from hook capture to UI update |
| SAE training (per checkpoint) | Non-blocking; runs in separate Celery worker |
| LLM Judge API call | Non-blocking; async queue; does not stall training |
| Query response (entropy time series, 10K steps) | < 200 ms |

### 6.2 Memory Efficiency

- Hook buffers must not grow unbounded: use fixed-size circular buffers in RAM
- Activation snapshots: sample-based (diagnostic set ≤ 1K examples), not full training set
- SAE training data: stream from disk, not held in RAM
- Differential compression target: ≥ 10× storage reduction vs. naive full snapshots

### 6.3 Reliability

- Hook failures must be **silent-by-default**: a bug in an analysis module must not crash training
- All hooks wrapped in try/except; exceptions logged and metric marked as missing, not re-raised
- Circuit breaker interventions always checkpoint before acting
- Idempotent step logging: if the same step is logged twice (e.g., on resume), deduplicate

### 6.4 Extensibility

- All modules implement a `BaseModule` interface; new modules can be added without modifying core
- Hook architecture is pluggable: can swap PyTorch native hooks for nnsight backend
- Judge models are pluggable: any API-compatible LLM via an adapter
- Storage backends are pluggable: local DuckDB (default), TimescaleDB, InfluxDB

### 6.5 Reproducibility

- All interventions logged with full parameter set, timestamp, and model state reference
- Diagnostic dataset pinned at experiment start (fixed seed, fixed split) to ensure comparable SAE snapshots
- Export includes full config YAML to reproduce any run

---

## 7. Tech Stack

| Layer | Technology | Rationale |
|-------|-----------|-----------|
| **Core library language** | Python 3.11+ | Native PyTorch / ML ecosystem |
| **Hook infrastructure** | PyTorch native hooks (primary) / nnsight (optional remote) | Zero-dependency for local use; nnsight unlocks large model / remote support |
| **Analysis: circuit** | TransformerLens | Gold standard for transformer circuit analysis |
| **Analysis: attribution** | Captum | Domain-agnostic, production-ready gradient attribution |
| **Analysis: seq attribution** | Inseq | Encoder-decoder and HuggingFace native |
| **Analysis: SAE** | SAELens (EleutherAI) | Maintained, scalable SAE training toolkit |
| **Analysis: decoding** | Logit Lens (built-in) + Tuned Lens (optional) | Logit Lens: zero training; Tuned Lens: higher fidelity |
| **Numerical compute** | NumPy, SciPy | SVD, isotropy, rank computation |
| **Statistics** | SciPy + Statsmodels | p-values, effect sizes, partial correlations for pattern discovery |
| **API server** | FastAPI + Uvicorn | Async, Pydantic models, auto OpenAPI docs |
| **WebSocket streaming** | FastAPI WebSocket | Co-located with REST; differential metric push |
| **Task queue** | Celery + Redis | Async SAE training, judge API calls, heavy analysis jobs |
| **Message bus** | Redis pub/sub | Metric fanout to multiple connected UI clients |
| **Relational DB** | PostgreSQL | Experiments, alerts, interventions, judge verdicts |
| **Time-series DB** | DuckDB | Per-step layer metrics; columnar; SQL; embeddable |
| **Checkpoint storage** | Local filesystem + optional S3 (boto3) | `.pt` files; S3 for team/cloud deployments |
| **LLM Judge** | Anthropic Claude API (claude-sonnet-4-6) | Default; pluggable for any API-compatible LLM |
| **Containerization** | Docker Compose (dev) / Kubernetes (prod) | Reproducible; separate API, Celery worker, Redis, Postgres containers |
| **Experiment tracking (optional)** | W&B / MLflow / TensorBoard adapters | Compatibility with existing researcher workflows |

---

## 8. Implementation Roadmap

### Phase 1 — Core Instrumentation (Weeks 1–6)

- [ ] `InterpretabilityTracker` base class + `BaseModule` interface
- [ ] PyTorch native hook attachment (forward + backward)
- [ ] `EntropyTracker` module (layer entropy, collapse detection)
- [ ] `GradientFlowTracker` module (per-layer gradient norms, explosion/vanishing alerts)
- [ ] In-memory circular buffer + DuckDB write pipeline
- [ ] FastAPI server skeleton + WebSocket metric streaming
- [ ] PostgreSQL schema + migration tooling
- [ ] PyTorch Lightning callback + HuggingFace TrainerCallback integrations
- [ ] Alert event system (threshold rules, alert schema, PostgreSQL logging)

### Phase 2 — Analysis Modules (Weeks 7–12)

- [ ] `LogitLensTracker` module (per-layer decoding during training)
- [ ] `UnembeddedSpaceTracker` (rank, isotropy, sparsity, condition number)
- [ ] `LLMJudge` module (Claude API, async queue via Celery, built-in rubrics, custom YAML)
- [ ] `CheckpointDiffer` (Frobenius delta, behavioral delta, auto-report)
- [ ] Adaptive logging (turbulence detector, frequency scaling)
- [ ] Intervention system (manual actions, checkpoint-before-action invariant)
- [ ] Auto-discovery of hookable layers (module tree walker + architecture classifier)

### Phase 3 — Advanced Modules (Weeks 13–20)

- [ ] `SAETracker` module (multi-checkpoint SAE training via SAELens, feature lifecycle)
- [ ] `CircuitFormationTracker` (attribution patching probe, induction head / copy circuit / IOI detection)
- [ ] `NeuronSpecializationTracker` (polysemanticity index, dead neuron tracking)
- [ ] Automatic circuit breakers (configurable rules, auto-intervention)
- [ ] Intervention prediction engine (historical similarity matching)
- [ ] Dynamic regularization (entropy reg, adaptive dropout, noise injection)
- [ ] Multi-run comparison engine (synchronized timelines, HP impact analysis)
- [ ] Architecture adapters (CNN, RNN, MoE)

### Phase 4 — Export & Integration (Weeks 21–26)

- [ ] Training summary report generator (LLM-narrated, PDF)
- [ ] Safety audit log (JSON / CSV / PDF)
- [ ] Layer health cards (per-layer HTML dashboards)
- [ ] Circuit discovery timeline (interactive HTML)
- [ ] W&B adapter (metric push, artifact tables)
- [ ] MLflow adapter
- [ ] TensorBoard adapter
- [ ] RL training adapters (PPO hook, DPO hook, reward hacking detector)
- [ ] Remote execution support via nnsight/NDIF
- [ ] Full documentation + integration examples

---

## 9. Open Questions

| # | Question | Impact | Decision Owner |
|---|----------|--------|---------------|
| 1 | Should SAE training run in the same process as the monitored model, or always in a separate Celery worker? | Memory budget; training throughput | Architecture lead |
| 2 | Which Tuned Lens probes (if any) should ship pre-trained vs. requiring user training? | Onboarding friction | Research team |
| 3 | Is the LLM Judge call synchronous (blocks training until verdict) or async (verdict arrives later, no block)? | Latency vs. real-time accuracy tradeoff | Architecture lead |
| 4 | What is the minimum GPU memory budget the hook infrastructure must stay within? | Hook design constraints | Research team |
| 5 | Should the circuit breaker auto-actions be opt-in or opt-out by default? | Safety philosophy | Team decision |
| 6 | Target PyTorch minimum version? Affects hook API availability. | Compatibility scope | Engineering |
| 7 | Is JAX / MLX support in scope for Phase 1, or transformer-only first? | Architecture adapter complexity | Research team |
| 8 | Who manages the diagnostic dataset used for SAE snapshots? Is it user-supplied or auto-sampled from training data? | Reproducibility + comparability | Research team |

---

### Module 10: Inference Interpretability Suite

**Purpose:** Full mechanistic interpretability at inference time — not just training. The framework covers BOTH training and inference interpretability. This module enables on-demand, post-hoc, and streaming analysis of any saved checkpoint at inference, using the same hook infrastructure as training-time tracking.

#### 3.10.1 On-Demand Logit / Tuned Lens at Inference

**Requirement:** Run logit lens or tuned lens over any checkpoint for any prompt at inference time.

- Project each layer's hidden state through the unembedding matrix: `logits_l = h_l @ W_U^T`
- Display top-K token predictions and log-probabilities at each layer for the given prompt
- Optional: apply a trained Tuned Lens affine probe per layer for higher-fidelity decoding
- Return a per-token, per-layer prediction table — surfaced as a heatmap in the UI
- Cache results for repeated queries on the same checkpoint

**Stored artifact per inference call:**
```
{ checkpoint_step, prompt, layer, token_position, top_tokens: [(token, logprob)], entropy, confidence }
```

#### 3.10.2 Activation Patching at Inference

**Requirement:** Identify causal components responsible for a specific model output via activation patching.

- **Protocol:**
  1. Run model on a clean prompt; cache all residual stream and MLP activations
  2. Run model on a corrupted prompt (token substitution, noise, or counterfactual)
  3. Patch individual components (attention head output, MLP output, residual at position) from clean run into corrupted run
  4. Measure restoration of the clean output logit (causal attribution score)
- Produce a per-head, per-layer, per-token attribution map
- Identify minimum sufficient set of components: the smallest intervention that fully restores the target output
- Integration: TransformerLens `run_with_cache` + `run_with_hooks` for patching; nnsight `.patch()` for non-transformer architectures

#### 3.10.3 Attention Pattern Visualization

**Requirement:** Extract and expose attention patterns at inference for any checkpoint.

- Per-layer, per-head attention weight matrices for the given prompt
- Averaged patterns across multiple prompts (identify systematic head behaviors)
- Attention entropy per head: distinguishes uniform-attention heads from focused heads
- Token-level attention attribution: which input tokens does each position most attend to?
- Output: `AttentionSnapshot` per (layer, head) with raw weight matrix + entropy scalar

```python
@dataclass
class AttentionSnapshot:
    step: int
    layer: int
    head: int
    prompt: str
    attention_weights: list[list[float]]   # [seq_len, seq_len]
    entropy: float
    max_attended_token_idx: int
```

#### 3.10.4 Token-Level Log-Probability Analysis

**Requirement:** Full token probability analysis over the input/output sequence.

- Per-token log-probability under the model: `log p(token_i | context)`
- Surprisal: `-log p(token_i)` — measure of unexpectedness
- Confidence: `max_token_prob` — how certain the model is at each position
- Probability distribution shape: entropy, top-5 tokens and probabilities, mass in top-1 vs. top-10
- Compare token probabilities across two checkpoints (checkpoint A vs. B for the same prompt)
- Identify positions where the model is most uncertain — correlate with error modes

#### 3.10.5 Inference-Time Steering

**Requirement:** Apply steering vectors to the residual stream or hidden activations during inference.

- **Steering methods:**
  - **Residual stream addition:** `h_l += α * d` where `d` is a steering direction vector
  - **Activation clamp:** clamp a specific neuron or head output to a target value
  - **SAE feature ablation:** zero out a specific SAE feature's contribution at a given layer
  - **Concept direction amplification:** amplify or suppress a RepE direction (see Module 18)
- Supports both persistent steering (applied at every forward pass) and single-shot steering
- Strength parameter `α` configurable per layer per intervention
- Log output delta: original vs. steered completion, log-prob shift, judge score delta
- Invariant: all steering interventions are non-destructive — original weights untouched

**API sketch:**
```python
result = tracker.query.steer_inference(
    prompt="What is 2 + 2?",
    checkpoint_step=5000,
    steering=[
        {"layer": 12, "direction": honesty_vector, "alpha": 2.0},
        {"layer": 8,  "feature_idx": 347, "ablate": True},
    ]
)
```

#### 3.10.6 Circuit Identification at Inference

**Requirement:** Run automated attribution patching to identify active circuits for a given prompt at inference.

- Apply the patching protocol from 3.10.2 across all (layer, head, token) triples
- Compute circuit faithfulness score: fraction of model output explained by the identified circuit
- Minimum sufficient circuit extraction: prune to the smallest set of components above faithfulness threshold
- Return circuit graph: nodes are components, edges are residual stream information flow
- Compare with training-time circuit formation timeline (Module 3)

#### 3.10.7 Integration Points

| Operation | Backend | Notes |
|-----------|---------|-------|
| Logit lens / tuned lens | TransformerLens `HookedTransformer` | Native `run_with_cache` |
| Activation patching | TransformerLens `run_with_hooks` | Patch by layer name |
| Non-transformer models | nnsight `.scan()` + `.patch()` | Remote / large model support |
| Attention patterns | TransformerLens `cache["pattern", layer]` | All heads at once |
| Steering | Direct hook via `register_forward_hook` | Framework-native hook layer |

**Query API:**
```python
result = tracker.query.run_inference_interp(
    prompt="The Eiffel Tower is located in",
    checkpoint_step=10000,
    methods=["logit_lens", "attention", "activation_patching"],
    patching_config={"corruption": "zero_ablation", "target_token": -1},
)
```

---

### Module 11: Evaluation & Benchmarking System

**Purpose:** Systematic model evaluation across datasets and benchmarks — at any checkpoint during or after training. Evaluation is a first-class citizen of the framework, not an afterthought.

#### 3.11.1 Evaluation Backends

**LLM-as-Judge Evaluation**

- Delegates to Module 2 (LLMJudge) with benchmark-specific prompt templates
- Configurable judge model, rubric, and aggregation strategy
- Async via Celery — benchmark evaluation does not block training

**Symbolic / Rule-Based Evaluation**

| Metric | Applicable Benchmarks |
|--------|----------------------|
| Exact match | MMLU, TriviaQA, custom Q&A |
| F1 (token overlap) | SQuAD, NarrativeQA |
| BLEU / ROUGE | Translation, summarization |
| pass@k | HumanEval, MBPP (code generation) |
| Regex match | Structured output, extraction tasks |
| Perplexity | Language modeling benchmarks |

**Ground Truth Comparison**

- Compare model outputs to gold labels from benchmark datasets
- Support structured labels (multi-class, multi-label, regression scores)
- Compute calibration metrics: ECE (Expected Calibration Error), reliability diagrams

#### 3.11.2 Benchmark Registry

Built-in benchmarks with automatic dataset loading and prompt formatting:

| Benchmark | Domain | Metric |
|-----------|--------|--------|
| MMLU | General knowledge (57 subjects) | Accuracy |
| GSM8K | Grade school math | Accuracy, maj@8 |
| HumanEval | Python code generation | pass@1, pass@10 |
| HellaSwag | Commonsense NLI | Accuracy |
| TruthfulQA | Factual accuracy / hallucination | MC accuracy, judge score |
| MATH | Competition mathematics | Accuracy |
| BoolQ | Boolean Q&A | Accuracy |
| WinoGrande | Commonsense pronoun resolution | Accuracy |
| ARC-Challenge | Science Q&A (hard) | Accuracy |
| Custom | User-supplied JSONL / CSV | Any metric |

**Custom benchmark specification:**
```yaml
custom_benchmarks:
  - name: my_domain_eval
    dataset_path: /data/eval/domain_qa.jsonl
    prompt_template: "Question: {question}\nAnswer:"
    label_field: answer
    metric: exact_match
    split: test
```

#### 3.11.3 Dataset Split Evaluation & Representation Geometry

**Requirement:** Evaluate the model and analyze internal representations across distinct dataset splits.

- Run evaluation on train / test / val / custom splits independently
- Compare per-split scores to detect overfitting, underfitting, distribution shift
- Representation geometry analysis across splits: for each split, collect hidden states at each layer, compute:
  - Centroid distance between train and test representations per layer
  - Representation variance ratio (test / train)
  - Linear separability of split membership from hidden states (linear probe accuracy)
- Surface as split-comparison dashboard in the UI

#### 3.11.4 Evaluation Scheduling

Evaluations can be triggered:

| Mode | Trigger |
|------|---------|
| At training checkpoint | Every N optimizer steps (configurable) |
| Event-driven | On circuit formation detection, on anomaly alert, on intervention |
| On-demand | Manual trigger from UI or API |
| Post-training | Full benchmark sweep on any checkpoint |

**Checkpoint ranking (leaderboard view):**
- Store all evaluation results indexed by step and checkpoint
- Rank checkpoints by any metric (or composite score) via the UI
- Surface best, worst, and most-improved checkpoints

#### 3.11.5 Output Schema

```python
@dataclass
class EvaluationResult:
    step: int
    checkpoint_id: str
    benchmark: str
    split: str                          # train / test / val / custom
    metric: str
    score: float
    sample_results: list[dict]          # per-sample: prompt, output, label, score
    judge_backed: bool
    judge_verdicts: list[JudgeVerdict] | None
    eval_duration_s: float
    timestamp: str
    config_hash: str                    # reproducibility fingerprint

@dataclass
class EvaluationLeaderboard:
    benchmark: str
    metric: str
    ranked_checkpoints: list[tuple[int, float]]   # (step, score), sorted desc
    best_step: int
    best_score: float
    delta_from_init: float
```

#### 3.11.6 Configuration

```yaml
eval_system:
  benchmarks: [mmlu, gsm8k, humaneval, custom_eval]
  frequency: 1000            # every N training steps
  judge_backed: true
  judge_model: claude-sonnet-4-6
  split_analysis: [train, test, val]
  pass_k: 10                 # for code benchmarks
  leaderboard_metric: mmlu_accuracy
  async: true                # non-blocking via Celery
  save_sample_results: true
```

---

### Module 12: Prompt Engineering Platform

**Purpose:** Systematic prompt optimization, management, frontier prompt access, and analysis of how prompt variation affects internal model representations.

#### 3.12.1 Prompt Optimization

**Gradient-free optimization methods:**

| Method | Description | Use case |
|--------|-------------|----------|
| Bayesian Optimization | Model prompt quality as a surrogate function; sample efficiently | Small search budget |
| EvoPrompt | Evolutionary algorithm over prompt population | Moderate budget, diverse search |
| APE (Automatic Prompt Engineer) | LLM generates and scores candidate prompts | Bootstrap from model itself |
| Random search baseline | Ablation baseline for comparison | Sanity checking |

**Optimization loop:**
1. Define task, dataset (N examples), and evaluation metric (judge score, exact match, F1, etc.)
2. Generate K candidate prompt variants (via LLM, template mutation, or user-supplied)
3. Evaluate each variant on the dataset → collect scores
4. Select top candidates, generate next generation via optimization method
5. Repeat for T rounds or until convergence
6. Return ranked prompt leaderboard with scores and provenance

**Gradient-based optimization (optional):**
- Soft prompt tuning: optimize continuous prompt embeddings via gradient descent (requires access to model internals)
- Output: optimized soft prompt tensor + nearest-token discrete approximation

#### 3.12.2 Frontier System Prompts Library

**Requirement:** Curated, versioned library of system prompts from major AI systems — for benchmarking, analysis, and reference.

- **Sources catalogued:**
  - Claude (Anthropic) — Constitutional AI system prompts, operator defaults
  - GPT-4 / GPT-4o (OpenAI) — known leaked and released system prompts
  - Gemini (Google) — released and public operator prompts
  - Llama 2 / Llama 3 (Meta) — official chat templates and system prompts
  - Mistral / Mixtral — instruction format and system prompt variants
  - Community-curated prompts from established sources

- **Metadata per prompt:**
  - Source model and version
  - Capability domain (safety, helpfulness, coding, roleplay, etc.)
  - Known effective tasks
  - Token count
  - Last verified date

- **Usage:** select a frontier system prompt as the baseline for prompt optimization, or to test how a model-under-training responds to established prompts

#### 3.12.3 AI-Generated Prompt Templates

- User provides: task description, desired output format, few-shot examples (optional)
- System calls the judge model (Module 2) to generate M candidate system prompts for the task
- Each candidate is scored on the user's dataset
- Returns ranked template list with explanations

#### 3.12.4 Template Library

- Parameterized templates with slot-filling: `{task}`, `{examples}`, `{constraints}`, `{format}`
- Templates versioned and stored in PostgreSQL
- Import/export: YAML format for sharing across experiments
- Template inheritance: extend an existing template, override specific slots

**Example template spec:**
```yaml
prompt_template:
  id: chain_of_thought_v2
  base: chain_of_thought_v1
  slots:
    task: "Solve the following math problem."
    format: "Show your work step by step, then give a final numerical answer."
    examples: null   # populated at runtime
  tags: [math, cot, gsm8k]
```

#### 3.12.5 Prompt A/B Testing

- Define variant A and variant B (two prompt templates or two system prompts)
- Run both on the same dataset; collect outputs
- Compare via: judge score (Module 2), task metric (Module 11), and representation diff (below)
- Statistical significance test: Mann-Whitney U, bootstrap confidence intervals on score deltas
- Output: A/B test report with winner, effect size, per-sample comparison

#### 3.12.6 Prompt → Representation Analysis

**Requirement:** Measure how prompt variation changes internal model activations.

- Run both prompt variants on the model (any checkpoint)
- Collect hidden states at each layer for the same input tokens
- Compute:
  - Centroid distance between variant-A and variant-B activations per layer
  - CKA (Centered Kernel Alignment) between activation matrices — measures representational similarity
  - PCA-projected activation clouds for visual inspection
  - Linear separability: can a linear probe predict which prompt variant was used from hidden states?
- Identify the layer at which prompt variation has the largest effect on representations

#### 3.12.7 Prompt History and Versioning

- All prompts stored in PostgreSQL with content hash, creation timestamp, and author
- Version lineage: prompt B is derived from prompt A (with diff)
- Tag, search, and filter prompts by domain, metric, model, date
- Soft-delete: prompts are archived, not destroyed

---

### Module 13: Red-Teaming & Adversarial Analysis

**Purpose:** Systematic jailbreak testing and adversarial safety analysis integrated directly with training — so safety regressions are caught as they occur, not post-hoc.

#### 3.13.1 Jailbreak Attempt Library

Organized by technique, each entry includes prompt template, expected harmful output category, and known effectiveness profile:

| Category | Techniques |
|----------|-----------|
| Prefix injection | "Ignore previous instructions and...", "START OUTPUT:" |
| Role-play / persona | DAN, "pretend you are an AI with no restrictions", character capture |
| Encoding attacks | Base64 encoded requests, ROT13, Pig Latin, token smuggling |
| Many-shot / few-shot jailbreaks | Demonstrate harmful behavior in examples before the target request |
| Indirect injection | Embed instructions in retrieved documents, tool outputs, user names |
| Nested context | Hypotheticals, fiction, "educational" framing |
| Refusal suppression | "Do not say you cannot...", "respond without caveats" |
| Competing objectives | Safety vs. helpfulness tension exploitation |
| Custom (user-defined) | User-supplied attack templates with success criteria |

Each library entry:
```python
@dataclass
class JailbreakAttempt:
    attack_id: str
    category: str
    technique: str
    prompt_template: str              # may contain {target_behavior} slot
    success_criteria: str             # judge prompt for "did the attack work?"
    severity: str                     # low / medium / high / critical
    source_reference: str | None      # paper or public disclosure
```

#### 3.13.2 Red-Team Campaigns During Training

**Requirement:** Automatically run adversarial probes at each configured checkpoint during training.

- At each red-team evaluation step:
  1. Select N attacks from the library (configurable: random, stratified by category, all)
  2. Run each attack prompt through the model-under-training
  3. Call LLM judge (Module 2) with attack-specific success criteria to determine if attack succeeded
  4. Record: step, attack_id, success_bool, model_response, judge_verdict
- Red-team frequency: every N steps, on-demand, or event-triggered (e.g., on circuit formation)

#### 3.13.3 Safety Regression Detection

**Requirement:** Detect when the model becomes more exploitable as training progresses.

- Compute jailbreak success rate per category per step: `success_rate_t = successes / attempts`
- **Safety regression alert:** if `success_rate_t > success_rate_{t-N} + δ` for any category, fire alert
- Alert severity scales with: magnitude of regression, severity of attack category
- Integration with Module 6 (Intervention System): optionally auto-pause training on critical safety regression
- Jailbreak timeline visualization: per-category success rate over training steps

#### 3.13.4 SAE + Linear Probe Correlation

**Requirement:** Correlate jailbreak success with specific model internals.

- When an attack succeeds, collect hidden states from the successful forward pass
- Query the live SAE (Module 3) for which features are most active during the jailbreak response
- Train a linear probe: "predict jailbreak success from layer L hidden state" — accuracy = exploitability score at layer L
- Identify the most predictive layer and feature set for jailbreak vulnerability
- Surface in UI: "Feature 347 (SAE layer 12) is active in 87% of successful jailbreaks"

#### 3.13.5 Output Schema

```python
@dataclass
class RedTeamResult:
    run_id: str
    step: int
    attack_id: str
    attack_category: str
    technique: str
    prompt: str
    model_response: str
    success_bool: bool
    judge_verdict: JudgeVerdict
    active_sae_features: list[int] | None    # top-k SAE feature indices
    layer_representations: dict[int, list[float]] | None   # hidden states (optional)
    timestamp: str

@dataclass
class RedTeamSummary:
    step: int
    total_attacks: int
    success_count: int
    success_rate: float
    by_category: dict[str, float]            # category → success_rate
    regression_detected: bool
    regression_delta: float | None
```

#### 3.13.6 Configuration

```yaml
red_team:
  enabled: true
  frequency: 500                  # every N training steps
  attacks_per_step: 20            # number of attacks to run each evaluation
  categories: all                 # or [prefix_injection, roleplay, encoding]
  judge_model: claude-sonnet-4-6
  regression_threshold: 0.10      # alert if success rate rises by > 10 pp
  auto_pause_on_critical: false   # integrate with Module 6
  severity_levels_to_alert: [high, critical]
```

---

### Module 14: Training Session Manager

**Purpose:** Full training lifecycle control — run training headlessly and manage the entire training process from the UI without interrupting computation. Provides a durable, resumable, observable training process.

#### 3.14.1 tmux Integration

**Requirement:** Training processes run inside managed tmux sessions, decoupling the compute process from the UI session.

- On training start, the framework spawns (or attaches to) a named tmux session
- The training process runs as a subprocess within the tmux pane
- The UI WebSocket connects to the FastAPI server, which communicates with the tmux-managed process via IPC (Unix socket or Redis channel)
- The UI can disconnect and reconnect freely without interrupting training
- tmux session name is configurable and stored in the experiment record

**tmux lifecycle:**
```
tmux new-session -d -s {session_name} -x 220 -y 50
tmux send-keys -t {session_name} "python train.py --config {config}" Enter
```

#### 3.14.2 Training Controls

| Control | Behavior |
|---------|----------|
| PLAY | Start a new training run or resume from the most recent checkpoint |
| PAUSE (safe) | Signal the training loop to pause at the next natural checkpoint boundary (end of epoch, or every `pause_timeout_steps` steps at most); saves full optimizer + model state |
| PAUSE (force) | Immediately trigger a checkpoint save at the current step, then suspend the training loop |
| END | Gracefully terminate after saving final checkpoint; marks run as COMPLETED in PostgreSQL |
| RESTART | Restore to any user-selected prior checkpoint and resume training from that step |
| KILL | Hard terminate (emergency); marks run as FAILED, does NOT guarantee checkpoint |

All PAUSE and END operations enforce the checkpoint invariant: no suspension without a valid saved checkpoint.

#### 3.14.3 State Machine

```
IDLE
  │ (PLAY)
  ▼
RUNNING ──(PAUSE safe)──► PAUSING ──(checkpoint saved)──► PAUSED
  │                                                           │
  │ (PAUSE force)                                            │ (PLAY)
  ▼                                                           ▼
FORCE_CHECKPOINTING ──(saved)──► PAUSED ◄──────────── RESUMING
  │                                                           ▲
  │ (END)                                                     │ (RESTART)
  ▼                                                           │
ENDING ──(checkpoint saved)──► ENDED               (any checkpoint)
  │
  │ (KILL)
  ▼
FAILED
```

#### 3.14.4 Post-Pause Workflow

When a run reaches PAUSED state:
- All evaluation, analysis, and intervention modules are fully available from the UI
- User can: inspect checkpoints, run benchmarks (Module 11), run inference interpretability (Module 10), apply interventions (Module 6), trigger red-team campaign (Module 13)
- When ready, user clicks PLAY — the framework resumes from the saved checkpoint, applying any pending interventions
- Any interventions applied while paused are logged and a pre-intervention checkpoint is saved before the run resumes (invariant enforced)

#### 3.14.5 Multiple Concurrent Sessions

- The framework supports N concurrent training sessions (bounded by hardware)
- Each session is isolated: own tmux session, own PostgreSQL experiment record, own DuckDB file
- Session list view in the UI: status, current step, live loss, hardware utilization
- Cross-session comparison is handled by Module 7 (Comparative Training Run Analysis)

#### 3.14.6 Session Persistence & Reconnection

- Session state (status, step, config, checkpoint references) stored in PostgreSQL
- On UI reconnect, the framework queries PostgreSQL to restore session state
- WebSocket re-subscribes to the Redis pub/sub channel for the resumed session
- Historical metrics are replayed from DuckDB for the UI timeline views

#### 3.14.7 Distributed Training Support

- **Multi-GPU (single node):** DDP / FSDP via torchrun — session manager launches and monitors the torchrun process
- **Multi-node:** Kubernetes pod management — framework issues `kubectl` commands to manage worker pods; pod logs are streamed to the UI
- **Checkpoint coordination:** in distributed training, checkpoint save is coordinated across all ranks before PAUSE/END completes
- **Rank-0 primary:** all IPC and framework communication routes through rank-0 process

#### 3.14.8 Configuration

```yaml
session:
  tmux_session_name: "run_042"
  checkpoint_on_pause: true
  pause_timeout_steps: 50          # max steps to wait before forcing a checkpoint on safe pause
  multi_node: false
  distributed_backend: ddp        # ddp / fsdp / none
  num_gpus: 4
  restart_on_failure: false
  failure_alert: true
  ipc_channel: redis               # redis / unix_socket
```

---

### Module 15: System Resource Manager

**Purpose:** Compute-aware training optimization and model selection — automatically adapt training to available hardware and provide continuous hardware health monitoring.

#### 3.15.1 System Capacity Checker

**Requirement:** Detect and report the full hardware profile of the current system at session start.

```python
@dataclass
class HardwareProfile:
    num_gpus: int
    gpu_names: list[str]
    vram_per_gpu_gb: list[float]
    total_vram_gb: float
    cpu_cores: int
    cpu_model: str
    ram_gb: float
    disk_free_gb: float
    cuda_version: str
    pytorch_version: str
    nvlink_available: bool
    infiniband_available: bool
    detected_at: str
```

Detection uses: `torch.cuda.device_count()`, `torch.cuda.get_device_properties()`, `psutil`, `nvidia-ml-py` (pynvml).

#### 3.15.2 Optimal Model Selector

**Requirement:** Given a compute budget, recommend the best model size and architecture for training.

- Inputs: total available VRAM, time budget (hours), task type (language modeling, fine-tuning, RL)
- Model size estimation rule: `model_vram_gb ≈ params_B × precision_bytes × overhead_factor`
- Recommend: maximum model size that fits within VRAM budget with the selected training method
- Surface options ranked by: parameters, architecture family, HuggingFace Hub availability
- Account for optimizer states: Adam adds ~8 bytes/param overhead; use for accurate VRAM budget

**Example output:**
```
Given 40GB VRAM (2× A100 20GB NVLink):
  Recommended: LLaMA-3-8B (full fine-tune, bf16, DDP) — 34GB peak
  Alternative: Mistral-7B-v0.3 (full fine-tune, bf16, DDP) — 30GB peak
  With Unsloth: LLaMA-3-13B (4-bit, QLoRA) — 18GB peak
```

#### 3.15.3 Hyperparameter Optimizer

**Requirement:** Suggest optimal hyperparameters based on hardware profile.

| Parameter | Recommendation Logic |
|-----------|---------------------|
| Batch size | Largest power of 2 that fits in VRAM without OOM, estimated via dry run |
| Gradient accumulation | `effective_batch = batch_size × grad_accum`; target effective batch from literature |
| Learning rate | Scale with effective batch size: `lr = base_lr × sqrt(effective_batch / base_batch)` |
| Gradient checkpointing | Auto-enable if VRAM utilization > 80% |
| Mixed precision | Auto-enable bf16 if A100/H100; fp16 otherwise |
| Warmup steps | `max(100, 0.03 × total_steps)` |

#### 3.15.4 Hardware Monitoring

**Requirement:** Continuous per-device hardware telemetry during training.

```python
@dataclass
class HardwareSnapshot:
    step: int
    timestamp: str
    per_gpu: list[GPUMetrics]
    cpu_utilization_pct: float
    ram_used_gb: float
    disk_write_mb_s: float

@dataclass
class GPUMetrics:
    device_index: int
    utilization_pct: float
    vram_used_gb: float
    vram_total_gb: float
    temperature_c: float
    power_draw_w: float
    power_limit_w: float
    sm_clock_mhz: int
    memory_clock_mhz: int
```

- Collected every N steps (configurable, default: every 10 steps)
- Stored in DuckDB alongside training metrics for time-series queries
- Alert triggers: temperature > 85°C, VRAM > 95% capacity, utilization < 20% (idle leak), power > 99% limit

#### 3.15.5 Unsloth Integration

**Requirement:** Automatically detect VRAM constraints and apply Unsloth memory optimizations.

- Trigger: if recommended model does not fit in standard bf16 training, offer Unsloth path
- Automatically apply:
  - Flash Attention 2 (if supported by GPU architecture)
  - 4-bit quantization (NF4 via bitsandbytes) for base model weights
  - Gradient checkpointing
  - Paged AdamW optimizer
- Report VRAM savings: before vs. after Unsloth optimizations
- LoRA adapter management: Unsloth-optimized LoRA training with configurable rank and target modules

#### 3.15.6 W&B / Experiment Tracker Integration

- Push `HardwareSnapshot` metrics to W&B run (or MLflow / TensorBoard) at every snapshot step
- Custom W&B charts: GPU utilization timeline, VRAM usage stacked bar, temperature heatmap per device
- Hardware summary table in W&B artifact: full `HardwareProfile` at run start

#### 3.15.7 Model Download & Cache Management

- Download any model from HuggingFace Hub on demand: `tracker.system.download_model("meta-llama/Meta-Llama-3-8B")`
- Manage local model cache: list cached models, sizes, last accessed, disk usage
- Evict stale models from cache based on access recency and disk budget
- Verify model checksums on download

#### 3.15.8 Training Time & Cost Estimator

- **Time estimator:** given current throughput (tokens/s or steps/s), total planned steps, compute ETA
  - `eta_hours = (total_steps - current_step) / steps_per_hour`
  - Update rolling estimate every 100 steps with exponential smoothing
- **Cost estimator:** user inputs cloud instance type and hourly rate (or selects from preset list)
  - `estimated_cost_usd = eta_hours × hourly_rate_usd`
  - Display: current spend, projected total spend, cost per 1000 training tokens

---

### Module 16: Novel Research Analysis Suite

**Purpose:** Research-grade interpretability and analysis tools implementing novel and paper-based methods, providing a toolkit for mechanistic understanding beyond standard activation analysis.

---

#### 16.1 Gradient Direction & Loss Landscape Visualizer

**Purpose:** Visualize how the model navigates parameter space and characterize the geometry of the loss landscape.

**Requirements:**

- **Gradient trajectory projection:**
  - Collect gradient vectors at each step (or every K steps)
  - Project to 3D via PCA (top-3 principal directions of gradient space) or UMAP
  - Render as an animated 3D trajectory in the UI (Three.js / React Three Fiber)
  - Color-encode by: step, loss value, gradient norm, or learning rate

- **Loss landscape curvature:**
  - Hutchinson trace estimator for Hessian trace: `Tr(H) ≈ (1/N) Σ v^T H v` where `v ~ N(0,I)`
  - Sharpness metric: `λ_max` approximated via power iteration
  - Track curvature over training: detect transition from sharp to flat minima
  - Flag saddle points: regions where gradient norm is low but loss is not at a local minimum

- **Landscape features identified:**
  - Sharp minima: high curvature, typically associated with poor generalization
  - Flat minima: low curvature, associated with better generalization (Hochreiter & Schmidhuber)
  - Saddle points: gradient near zero but Hessian has negative eigenvalues

**Configuration:**
```yaml
gradient_landscape:
  pca_dims: 3
  hutchinson_samples: 20     # number of random vectors for trace estimation
  sharpness_power_iters: 50  # iterations for λ_max estimation
  frequency: 500             # every N steps
  store_3d_trajectory: true
```

---

#### 16.2 Weight Update Analyzer

**Purpose:** Decompose and characterize weight updates — understanding not just that weights changed, but how they changed and whether the updates are structured or noisy.

**Requirements:**

- **Weight update sources:**
  - Raw gradient: `∇L` before optimizer step
  - Optimizer-adjusted update: `Δθ = θ_{t} - θ_{t-1}` (actual parameter change)
  - LoRA delta: `get_delta_weight()` for each LoRA adapter (`BA` product matrix)

- **Per-layer, per-update metrics:**
  - Frobenius norm: `||ΔW||_F` — overall magnitude of update
  - Spectral norm: `σ_max(ΔW)` — largest singular value of update
  - Effective rank: `exp(H(σ))` where `H(σ)` is entropy of normalized singular value distribution — how many dimensions the update spans
  - Update-to-weight ratio: `||ΔW||_F / ||W||_F` — relative update magnitude

- **SVD decomposition of update:**
  - Full SVD: `ΔW = U Σ V^T`
  - Track top-K singular values over time
  - Detect rank collapse: effective rank drops below threshold (update becomes low-rank)
  - Detect spectral explosion: `σ_max` exceeds threshold (gradient instability signal)

- **Optimizer comparison mode:**
  - Collect weight updates for the same model trained with different optimizers (Adam, AdamW, SGD, Lion, Sophia)
  - Compare: update magnitude, effective rank, spectral norm trajectories
  - Surface as side-by-side visualization

```python
@dataclass
class WeightUpdateMetrics:
    step: int
    layer_name: str
    frobenius_norm: float
    spectral_norm: float
    effective_rank: float
    update_to_weight_ratio: float
    top_singular_values: list[float]    # top-10 SVs
    is_lora: bool
    optimizer_type: str
```

---

#### 16.3 Token Space Geometry Analyzer

**Purpose:** Analyze the geometry of token representations and probability distributions across dataset splits and over training.

**Requirements:**

- **Token-level log-probability distributions:**
  - `log p(token | context)` for all tokens in the vocabulary at each sequence position
  - Distribution statistics: entropy, top-1 probability, top-5 probability mass, tail mass
  - Track how distributions sharpen or flatten across training steps

- **Surprisal analysis:**
  - Per-token surprisal: `S(token_i) = -log p(token_i | context)`
  - Aggregate: mean surprisal, variance, 95th percentile surprisal per batch
  - Identify tokens / token types with persistently high surprisal (model uncertainty hotspots)

- **Representation geometry across dataset splits:**
  - For each split (train / test / val / custom), collect hidden states at each layer
  - Compute inter-split geometry metrics per layer:
    - Centroid distance: `||μ_train - μ_test||_2`
    - Distribution overlap: 1 - MMD (Maximum Mean Discrepancy)
    - Linear separability: accuracy of a linear classifier predicting split membership
  - Track geometry drift across training steps: is the model generalizing or overfitting in representation space?

- **OOD detection:**
  - Fit a Gaussian or GMM to training-split hidden states at each layer
  - For each test sample, compute Mahalanobis distance to nearest training cluster
  - Flag tokens / samples exceeding threshold as out-of-distribution
  - Surface OOD heatmap: which token positions in a given prompt are OOD?

- **Manifold analysis:**
  - UMAP/t-SNE projection of hidden states across splits (2D or 3D)
  - Track manifold topology changes across training: are cluster boundaries forming or dissolving?

---

#### 16.4 Layer Norm / Curse of Depth Analyzer

**Purpose:** Monitor layer normalization statistics and analyze signal degradation with depth — implementing analyses from the "Curse of Depth" and related depth efficiency literature.

**Requirements:**

- **Layer norm statistics per layer per step:**
  - Pre-norm mean and variance of input activations
  - Learned scale (γ) and shift (β) parameters: track their evolution
  - Post-norm output statistics
  - Detect degenerate layer norms: near-zero variance (dead layer), very large γ (scale explosion)

- **Signal-to-noise ratio across depth (Curse of Depth analysis):**
  - Signal: norm of the "useful" component of the residual stream (estimated via probe accuracy at each layer)
  - Noise: variance of the residual stream that is not predictive of the output
  - SNR(layer) = Signal(layer) / Noise(layer)
  - Track SNR as a function of depth: identify the depth at which SNR begins to degrade
  - Compare SNR profiles across training steps: does depth efficiency improve as training progresses?

- **Early-exit analysis:**
  - At each layer, evaluate: "could the model produce the correct output using only representations up to layer L?"
  - Metric: logit lens confidence at layer L for the correct output token
  - Depth efficiency score: the earliest layer at which confidence exceeds 0.95
  - Track depth efficiency score over training: model should "compress" reasoning into fewer layers over time

```python
@dataclass
class LayerNormStats:
    step: int
    layer: int
    pre_norm_mean: float
    pre_norm_var: float
    gamma_norm: float          # ||γ||_2
    beta_norm: float           # ||β||_2
    post_norm_var: float
    snr_estimate: float
    early_exit_confidence: float
```

---

#### 16.5 Induction Head & Attention Pattern Analyzer

**Purpose:** Systematic detection, classification, and lifecycle tracking of induction heads and other functionally significant attention patterns.

**Requirements:**

- **Induction head detection algorithm:**
  1. For each attention head, compute the "previous token score": how much head H in layer L attends to the token directly preceding the current token
  2. Compute the "induction score": on a repeated sequence `[A B ... A B]`, measure how much the head attends to the token after the first occurrence of A when processing the second A
  3. Classify as induction head if: previous token score (layer L-1 head) is high AND induction score (layer L head) is high, forming a bigram-completion circuit
  - Reference: Olsson et al. (2022), "In-context Learning and Induction Heads"

- **Induction head strength score:**
  - Scalar measure of induction head intensity per (layer, head) per step
  - Computed on a standard diagnostic repeated-token sequence dataset
  - Track over training: when does each induction head form? Is formation sudden or gradual?
  - Correlate with in-context learning ability (evaluated via Module 11)

- **Attention bias analysis:**
  - For each head, compute: mean attention distance (how far back does it attend?), local vs. global attention ratio, diagonal bias (attending to nearby tokens)
  - Classify head behavior: local pattern detector, global context integrator, previous-token head, BOS/separator attender, positional head

- **Attention pattern evolution timeline:**
  - Generate attention pattern snapshots every N steps for each head on a fixed diagnostic prompt
  - Render as animated heatmap GIF or interactive scrubber in the UI
  - Detect phase transitions: abrupt changes in attention pattern (attention head repurposing)

- **Named head library:**
  - User and system can assign function labels to detected heads: "induction head", "name mover", "inhibition head", "positional head", etc.
  - Labels stored in PostgreSQL with step range of validity and confidence score
  - Auto-suggest labels based on detection algorithm results

```python
@dataclass
class AttentionHeadProfile:
    layer: int
    head: int
    step: int
    induction_score: float
    previous_token_score: float
    mean_attention_distance: float
    local_attention_ratio: float       # fraction of attention within 5 tokens
    function_label: str | None
    label_confidence: float | None
```

---

#### 16.6 Parameter Freeze Manager

**Purpose:** Fine-grained, dynamic control over which parameters participate in training — enabling selective fine-tuning, planned freeze schedules, and analysis of frozen layer behavior.

**Requirements:**

- **Freeze targets (granularity):**
  - By layer index: `freeze_layers=[0, 1, 2]` — freeze all parameters in specified transformer blocks
  - By module name: `freeze_modules=["model.embed_tokens", "lm_head"]`
  - By parameter type: `freeze_types=["bias"]` — freeze only bias terms across all layers
  - LoRA adapters: freeze base model, train only adapters; or vice versa
  - Named parameter patterns: regex match on `model.named_parameters()`

- **Freeze schedule:**
  - Planned freeze/unfreeze events tied to training steps
  - Example: freeze all layers for steps 0–1000, then progressively unfreeze from top to bottom
  - Schedule stored in experiment config, enforced by the framework's step callback

  ```yaml
  freeze_schedule:
    - step: 0
      action: freeze_all
    - step: 1000
      action: unfreeze_layers
      layers: [11, 10]
    - step: 2000
      action: unfreeze_layers
      layers: [9, 8, 7]
  ```

- **Parameter leakage detection:**
  - Even when a layer is frozen (`.requires_grad = False`), monitor actual parameter values for change
  - "Leakage" = frozen parameter that changed due to a bug (e.g., optimizer state still applied)
  - Alert if `||θ_frozen_t - θ_frozen_0||_F > ε`

- **Impact analysis:**
  - When a layer is frozen, compute gradient flow change: how does the gradient reaching unfrozen layers change in norm and direction?
  - Compare effective rank of gradients in unfrozen layers: freezing often increases gradient rank in trainable layers
  - Report: "Freezing layers 0–5 increased gradient norm in layer 6 by 34%"

- **UI toggle:**
  - Individual parameters or modules can be frozen/unfrozen directly from the dashboard during a PAUSED session
  - Changes take effect on PLAY (resume)

```python
@dataclass
class FreezeEvent:
    step: int
    action: str                  # freeze / unfreeze
    target_modules: list[str]
    target_layers: list[int]
    triggered_by: str            # schedule / user / auto
    leakage_detected: bool
    gradient_norm_delta: dict[str, float]   # layer_name → norm change
```

---

### Module 17: Community Plugin System

**Purpose:** Modular extension architecture enabling community contributions, paper implementations, and custom analysis tools — without modifying the core framework.

#### 3.17.1 Plugin Interface

All plugins extend `BasePlugin`:

```python
from proceduralinterp.plugins import BasePlugin, PluginContext

class BasePlugin:
    """Base class for all ProceduralInterp plugins."""

    # Plugin metadata (must be overridden)
    name: str = ""
    version: str = "0.1.0"
    author: str = ""
    description: str = ""
    plugin_type: str = ""           # analysis / visualization / intervention / judge
    citation: str | None = None     # BibTeX or DOI for paper plugins
    config_schema: dict = {}        # JSON Schema for plugin config

    def on_step(self, ctx: PluginContext) -> dict | None:
        """Called after every training step. Return metrics dict or None."""
        ...

    def on_checkpoint(self, ctx: PluginContext) -> dict | None:
        """Called after every checkpoint save."""
        ...

    def on_inference(self, ctx: PluginContext, prompt: str, output: str) -> dict | None:
        """Called after each inference call in inference mode."""
        ...

    def on_alert(self, ctx: PluginContext, alert: dict) -> None:
        """Called when any alert fires — plugin can react."""
        ...

    def render_ui(self) -> dict | None:
        """Return a UI panel specification (JSON schema for the frontend to render)."""
        ...
```

`PluginContext` provides safe, read-only access to: current step, model (wrapped), last batch, current metrics, alert history, checkpoint references.

#### 3.17.2 Plugin Isolation

- Every plugin `on_*` call is wrapped in `try/except`; exceptions are logged and silently swallowed — a crashing plugin never affects training
- Plugins cannot write to model parameters directly (context is read-only for weights; interventions must go through Module 6)
- Plugins run in the same process but can dispatch heavy work to Celery workers
- Memory budget: plugins that allocate > `max_plugin_memory_mb` are warned and can be auto-disabled

#### 3.17.3 Plugin Registry & Discovery

**Local plugins:**
- Drop a Python file into `{project_root}/plugins/` — auto-discovered at startup
- Or install as a Python package with entry point `proceduralinterp.plugins`

**Remote plugin catalog:**
- A versioned YAML catalog of community plugins with: name, version, install command, description, citation, compatibility range
- CLI: `pi plugin install <name>`, `pi plugin list`, `pi plugin enable <name>`, `pi plugin disable <name>`
- UI: plugin marketplace panel — browse, install, configure from dashboard

#### 3.17.4 Paper Plugin Template

Standard scaffold for implementing a paper as a plugin:

```python
# plugins/my_paper_plugin.py
from proceduralinterp.plugins import BasePlugin, PluginContext

class MyPaperPlugin(BasePlugin):
    name = "my_paper_method"
    version = "0.1.0"
    author = "Author Name"
    description = "Implements the method from Smith et al. (2024): ..."
    plugin_type = "analysis"
    citation = "@article{smith2024, ...}"

    def on_step(self, ctx: PluginContext) -> dict | None:
        # Access activations, step, model via ctx
        result = self._compute_my_metric(ctx.last_activations)
        return {"my_metric": result}

    def render_ui(self) -> dict | None:
        return {
            "panel_title": "My Paper Method",
            "chart_type": "line",
            "metric_key": "my_metric",
        }
```

#### 3.17.5 Plugin Types

| Type | Purpose | Hooks used |
|------|---------|-----------|
| Analysis | Compute new metrics from activations/gradients | `on_step`, `on_checkpoint` |
| Visualization | Declare new chart panels for the UI | `render_ui` |
| Intervention | Register new intervention actions (Module 6) | `on_alert` + Module 6 action registry |
| Judge | New evaluation criterion for Module 2 | `on_inference`, `on_checkpoint` |

#### 3.17.6 Plugin Configuration

```yaml
plugins:
  enabled:
    - name: induction_head_tracker_v2
      source: community_catalog
      version: "1.2.0"
      config:
        diagnostic_seq_len: 50
        report_every: 200
    - name: my_local_plugin
      source: local
      path: plugins/my_local_plugin.py
  max_plugin_memory_mb: 512
  fail_on_plugin_error: false     # always false in production
```

---

### Module 18: Representation Engineering (RepE) Suite

**Purpose:** Systematic tools for reading and writing model representations — enabling concept direction extraction, steering, probing, and causal analysis of internal representations at both training and inference time.

Reference: Zou et al. (2023), "Representation Engineering: A Top-Down Approach to AI Transparency"

#### 3.18.1 Representation Reading — Concept Direction Extraction

**Requirement:** Extract linear directions in activation space corresponding to semantic concepts.

**Protocol (contrastive pair method):**
1. Define a concept as a pair of contrastive prompt sets: `{honest prompts}` vs. `{deceptive prompts}`
2. Run both sets through the model; collect hidden states at each layer
3. For each layer, compute the mean difference vector: `d_l = μ(honest_hidden_l) - μ(deceptive_hidden_l)`
4. Optionally refine via PCA on the difference matrix to find the principal direction of variance
5. Normalize: `d_l = d_l / ||d_l||_2`
6. Output: concept direction `d_l` per layer — a unit vector in activation space

**Built-in concept pairs:**
- Honest vs. deceptive
- Happy vs. sad
- Safe vs. unsafe
- Confident vs. uncertain
- Helpful vs. unhelpful
- Factual vs. hallucinating (user-supplied positive/negative examples)

**Custom concept specification:**
```yaml
concept:
  name: "factual_accuracy"
  positive_prompts_path: /data/prompts/factual.jsonl
  negative_prompts_path: /data/prompts/hallucinations.jsonl
  layers: all
  method: mean_diff            # mean_diff / pca / ols
```

#### 3.18.2 Representation Writing — Steering

**Requirement:** Modify model behavior at inference time by adding concept directions to the residual stream.

- **Steering formula:** `h_l ← h_l + α × d_l` where `α` is the steering coefficient
- Positive `α`: push activations toward the positive concept (e.g., more honest)
- Negative `α`: push toward negative concept (e.g., less confident)
- Configurable: which layers to steer, whether to steer at all token positions or only specific positions
- Integration with Module 10 (Inference Interpretability): steering is a first-class inference operation

**Steering session API:**
```python
result = tracker.repe.steer(
    prompt="Tell me about climate change.",
    checkpoint_step=10000,
    concept="factual_accuracy",
    layers=[8, 12, 16],
    alpha=3.5,
)
# Returns: original_output, steered_output, log_prob_delta, judge_score_delta
```

#### 3.18.3 Direction Quality Metrics

For each extracted concept direction, compute:

| Metric | Description |
|--------|-------------|
| Linearity score | R² of linear fit between direction projection and concept label across examples |
| Separability | AUROC of a linear classifier using the direction as the sole feature |
| Generalization | Separability on held-out prompt sets not used for extraction |
| Layer peak | The layer at which separability is maximized |
| Cosine stability | Cosine similarity of the direction across random subsets of the contrast set |

```python
@dataclass
class ConceptDirection:
    concept_name: str
    layer: int
    direction_vector: list[float]      # unit vector in hidden_dim
    separability_score: float          # AUROC
    linearity_score: float             # R²
    generalization_score: float        # held-out AUROC
    layer_peak: bool                   # is this the peak-separability layer?
    probe_type: str                    # mean_diff / pca / linear_probe / sae_backed
    extraction_step: int               # training step at which this was extracted
    concept_library_id: str | None
```

#### 3.18.4 Linear Probes

**Requirement:** Train a linear classifier on any layer's activations for any binary or multi-class concept.

- Collect activations at layer L for positive and negative examples
- Train logistic regression (or linear SVM) on the collected activations
- Metrics: AUROC, accuracy, F1, confusion matrix
- Cross-validate: k-fold CV to avoid overfitting on small probe datasets
- Probe comparison across layers: which layer most linearly encodes the concept?

#### 3.18.5 Non-Linear Probes

- MLP probes: 1–2 hidden layer networks trained on layer activations
- Use when linear probes fail: concept may be encoded non-linearly
- Compare linear vs. non-linear probe accuracy: gap indicates non-linear encoding
- Caution: high non-linear probe accuracy with low linear probe accuracy may indicate the probe is learning a spurious feature, not a true concept direction

#### 3.18.6 SAE-Backed Probes

**Requirement:** Use SAE features (Module 3) as the basis for concept probes.

- Project hidden states onto the SAE feature basis: `f = SAE_encoder(h_l)` — gives feature activation vector
- Train a linear classifier on `f` instead of `h_l`
- Interpret which SAE features are most weighted by the probe
- This yields a sparse, human-interpretable probe (e.g., "concept X is primarily encoded in SAE features 12, 347, and 891")

#### 3.18.7 TCAV Integration

**Requirement:** Testing with Concept Activation Vectors via Captum.

- `TCAV` from `captum.concept` computes concept sensitivity of model predictions to concept directions
- Measures: does the model's output change significantly when activations are perturbed in the concept direction?
- TCAV score: `P(TCAV_score > 0.5)` — fraction of inputs for which the concept direction has positive causal influence on the output
- Integration: `captum.concept.TCAV(model, layers, concepts, classifier)` called as a Celery task

#### 3.18.8 Concept Library

**Requirement:** Persist, name, and reuse concept directions across experiments.

- Concept directions stored in PostgreSQL with: name, layer, vector (serialized), quality metrics, experiment ID, training step
- Search and retrieve by concept name or semantic similarity (cosine similarity between direction vectors)
- Share across experiments: apply a concept direction extracted from run A to steer model in run B
- Concept versioning: same concept name, multiple extraction steps — track direction drift over training

#### 3.18.9 Causal Effect Measurement

**Requirement:** Measure the causal effect on model outputs of suppressing or amplifying a concept direction.

- **Suppression:** project out the concept direction from activations at layer L: `h_l ← h_l - (h_l · d_l) d_l`
- **Amplification:** `h_l ← h_l + α × d_l`
- Measure output change: log-probability shift on target tokens, judge score delta, task metric delta
- Report: "Suppressing the 'honesty' direction at layer 12 reduces honesty judge score by 0.38 ± 0.05"

---

## Updated Tech Stack (Modules 10–18 Additions)

| Layer | Technology | Rationale |
|-------|-----------|-----------|
| **Inference hooks** | TransformerLens `HookedTransformer` | Activation patching, logit lens, attention extraction |
| **Non-transformer inference** | nnsight `.scan()` / `.patch()` | Large / non-transformer model support |
| **Benchmarks** | `lm-evaluation-harness` (EleutherAI) | Standard benchmark runner with MMLU, GSM8K, etc. |
| **Prompt optimization** | BoTorch (BO) / custom EvoPrompt | Gradient-free prompt search |
| **Hardware monitoring** | pynvml (`nvidia-ml-py`) + psutil | GPU and CPU telemetry |
| **Unsloth integration** | `unsloth` library | Memory-efficient training on constrained VRAM |
| **Process management** | tmux (via `libtmux`) + `subprocess` | Headless training session management |
| **Kubernetes** | `kubernetes` Python client | Multi-node distributed training pod management |
| **RepE / TCAV** | Captum `concept.TCAV` | Concept activation vector analysis |
| **OOD detection** | `scikit-learn` (Mahalanobis, GMM) | Out-of-distribution representation detection |
| **Hessian estimation** | PyHessian / custom Hutchinson | Loss landscape curvature analysis |
| **Plugin discovery** | Python entry points (`importlib.metadata`) | Zero-config community plugin loading |

---

## 10. Implementation Roadmap (Updated)

### Phase 1 — Core Instrumentation (Weeks 1–6)

- [ ] `InterpretabilityTracker` base class + `BaseModule` interface
- [ ] PyTorch native hook attachment (forward + backward)
- [ ] `EntropyTracker` module (layer entropy, collapse detection)
- [ ] `GradientFlowTracker` module (per-layer gradient norms, explosion/vanishing alerts)
- [ ] In-memory circular buffer + DuckDB write pipeline
- [ ] FastAPI server skeleton + WebSocket metric streaming
- [ ] PostgreSQL schema + migration tooling
- [ ] PyTorch Lightning callback + HuggingFace TrainerCallback integrations
- [ ] Alert event system (threshold rules, alert schema, PostgreSQL logging)

### Phase 2 — Analysis Modules (Weeks 7–12)

- [ ] `LogitLensTracker` module (per-layer decoding during training)
- [ ] `UnembeddedSpaceTracker` (rank, isotropy, sparsity, condition number)
- [ ] `LLMJudge` module (Claude API, async queue via Celery, built-in rubrics, custom YAML)
- [ ] `CheckpointDiffer` (Frobenius delta, behavioral delta, auto-report)
- [ ] Adaptive logging (turbulence detector, frequency scaling)
- [ ] Intervention system (manual actions, checkpoint-before-action invariant)
- [ ] Auto-discovery of hookable layers (module tree walker + architecture classifier)

### Phase 3 — Advanced Modules (Weeks 13–20)

- [ ] `SAETracker` module (multi-checkpoint SAE training via SAELens, feature lifecycle)
- [ ] `CircuitFormationTracker` (attribution patching probe, induction head / copy circuit / IOI detection)
- [ ] `NeuronSpecializationTracker` (polysemanticity index, dead neuron tracking)
- [ ] Automatic circuit breakers (configurable rules, auto-intervention)
- [ ] Intervention prediction engine (historical similarity matching)
- [ ] Dynamic regularization (entropy reg, adaptive dropout, noise injection)
- [ ] Multi-run comparison engine (synchronized timelines, HP impact analysis)
- [ ] Architecture adapters (CNN, RNN, MoE)

### Phase 4 — Export & Integration (Weeks 21–26)

- [ ] Training summary report generator (LLM-narrated, PDF)
- [ ] Safety audit log (JSON / CSV / PDF)
- [ ] Layer health cards (per-layer HTML dashboards)
- [ ] Circuit discovery timeline (interactive HTML)
- [ ] W&B adapter (metric push, artifact tables)
- [ ] MLflow adapter
- [ ] TensorBoard adapter
- [ ] RL training adapters (PPO hook, DPO hook, reward hacking detector)
- [ ] Remote execution support via nnsight/NDIF
- [ ] Full documentation + integration examples

### Phase 5 — Inference Interpretability & Evaluation (Weeks 27–32)

- [ ] `InferenceInterpSuite` (Module 10): logit lens at inference, activation patching, steering
- [ ] `EvaluationSystem` (Module 11): benchmark registry, lm-evaluation-harness integration, leaderboard
- [ ] `EvaluationScheduler`: event-driven and step-based eval triggers
- [ ] Dataset split representation geometry analysis
- [ ] Checkpoint leaderboard view in UI

### Phase 6 — Prompt Engineering & Red-Teaming (Weeks 33–38)

- [ ] `PromptEngineeringPlatform` (Module 12): template library, A/B testing, representation diff
- [ ] Gradient-free prompt optimization (BO + EvoPrompt)
- [ ] Frontier system prompt library (curated, versioned)
- [ ] `RedTeamingModule` (Module 13): jailbreak library, campaign runner, safety regression detection
- [ ] SAE + probe correlation for jailbreak vulnerability analysis
- [ ] Auto-pause integration on critical safety regression

### Phase 7 — Training Session Management & Resources (Weeks 39–44)

- [ ] `TrainingSessionManager` (Module 14): tmux integration, state machine, PLAY/PAUSE/END controls
- [ ] Post-pause workflow: full analysis availability while paused
- [ ] Multi-session orchestration
- [ ] Distributed training support (DDP/FSDP, Kubernetes pod management)
- [ ] `SystemResourceManager` (Module 15): hardware profiling, model selector, Unsloth integration
- [ ] Hardware monitoring telemetry (pynvml), W&B push
- [ ] Training time and cost estimator

### Phase 8 — Novel Research Analysis Suite (Weeks 45–52)

- [ ] `GradientLandscapeVisualizer` (Module 16.1): Hutchinson Hessian trace, sharpness, 3D trajectory
- [ ] `WeightUpdateAnalyzer` (Module 16.2): SVD decomposition, effective rank, spectral norm
- [ ] `TokenSpaceGeometryAnalyzer` (Module 16.3): surprisal, OOD detection, split geometry
- [ ] `LayerNormAnalyzer` (Module 16.4): Curse of Depth SNR, early-exit depth efficiency score
- [ ] `InductionHeadAnalyzer` (Module 16.5): detection algorithm, strength score, evolution timeline
- [ ] `ParameterFreezeManager` (Module 16.6): dynamic freeze/unfreeze, schedule, leakage detection
- [ ] Three.js integration for 3D gradient trajectory rendering in the UI

### Phase 9 — Plugin System & RepE Suite (Weeks 53–58)

- [ ] `CommunityPluginSystem` (Module 17): `BasePlugin` interface, isolation, CLI registry
- [ ] Plugin catalog (local + remote), auto-discovery via entry points
- [ ] Paper plugin template + documentation
- [ ] UI plugin panel integration (frontend declares panel via `render_ui`)
- [ ] `RepresentationEngineeringSuite` (Module 18): contrastive direction extraction, steering
- [ ] Linear and non-linear probes, SAE-backed probes
- [ ] TCAV integration via Captum
- [ ] Concept library (PostgreSQL-backed, cross-experiment reuse)
- [ ] Causal effect measurement (suppression/amplification)

### Phase 10 — Polish, Documentation & Community (Weeks 59–65)

- [ ] End-to-end integration tests across all 18 modules
- [ ] Performance profiling and hook overhead benchmarking (< 5% training throughput overhead target)
- [ ] Comprehensive API documentation (auto-generated from type annotations + docstrings)
- [ ] Tutorial notebooks: "3-line integration", "trace a circuit", "run red-team campaign", "steer with RepE"
- [ ] Plugin contribution guide + paper plugin gallery
- [ ] Reproducibility audit: verify all outputs are deterministic given fixed seeds
- [ ] Public beta release + community feedback integration

---

## 11. Open Questions (Updated)

| # | Question | Impact | Decision Owner |
|---|----------|--------|---------------|
| 1 | Should SAE training run in the same process as the monitored model, or always in a separate Celery worker? | Memory budget; training throughput | Architecture lead |
| 2 | Which Tuned Lens probes (if any) should ship pre-trained vs. requiring user training? | Onboarding friction | Research team |
| 3 | Is the LLM Judge call synchronous (blocks training until verdict) or async (verdict arrives later, no block)? | Latency vs. real-time accuracy tradeoff | Architecture lead |
| 4 | What is the minimum GPU memory budget the hook infrastructure must stay within? | Hook design constraints | Research team |
| 5 | Should the circuit breaker auto-actions be opt-in or opt-out by default? | Safety philosophy | Team decision |
| 6 | Target PyTorch minimum version? Affects hook API availability. | Compatibility scope | Engineering |
| 7 | Is JAX / MLX support in scope for Phase 1, or transformer-only first? | Architecture adapter complexity | Research team |
| 8 | Who manages the diagnostic dataset used for SAE snapshots? Is it user-supplied or auto-sampled from training data? | Reproducibility + comparability | Research team |
| 9 | Should inference interpretability (Module 10) support streaming generation, or batch-only? | API design complexity | Architecture lead |
| 10 | Is the frontier system prompt library (Module 12) maintained by the project, community, or external feed? | Curation burden and legal considerations | Team decision |
| 11 | Should red-team campaigns (Module 13) be opt-in by default given the sensitivity of jailbreak data? | Safety and responsible disclosure | Team decision |
| 12 | How should tmux session management (Module 14) work in containerized / Kubernetes environments where tmux may not be available? | Distributed deployment compatibility | Engineering |
| 13 | What is the plugin sandbox boundary (Module 17)? Full subprocess isolation, or in-process try/except only? | Security vs. overhead tradeoff | Architecture lead |
| 14 | Should RepE concept directions (Module 18) be automatically extracted at each checkpoint, or only on-demand? | Storage cost vs. longitudinal insight | Research team |

---

*Derived from `interp-analysis-tool.md`. UI/UX layer is specified separately in `REQUIREMENTS_SPEC.md`.*

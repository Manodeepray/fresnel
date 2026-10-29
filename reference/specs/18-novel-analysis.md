# 18 · Novel Research Analysis Suite

> **Status:** Draft v0.1 · Iterable
> **Dependencies:** [01-training-dynamics.md](./01-training-dynamics.md), [03-feature-discovery.md](./03-feature-discovery.md), [04-architecture-support.md](./04-architecture-support.md), [05-storage-logging.md](./05-storage-logging.md)
> **Consumed by:** [07-comparative-analysis.md](./07-comparative-analysis.md), [09-explainability-export.md](./09-explainability-export.md), [19-plugin-system.md](./19-plugin-system.md)

---

## Purpose

Implement research-grade interpretability tools that go beyond standard activation monitoring. Each sub-module implements a specific published method or novel analysis technique that is high-value but not yet standard in existing toolkits. These tools are designed to run both during training (continuous monitoring) and on-demand at any checkpoint (via Module 14).

---

## Sub-Components

### 18.1 Gradient Direction & Loss Landscape Visualizer

Visualize the geometry of the loss landscape and the trajectory of gradient updates in parameter space.

**Loss landscape visualization:**
- Random direction method (Goodfellow et al.): perturb weights in two random directions, plot loss surface
- PCA direction method: use the top-2 PCA directions of the gradient history as axes
- Sharpness estimation via Hutchinson trace estimator (approximates `Tr(H)` without materializing the full Hessian)

**Hutchinson trace estimator:**
```
For k probe vectors v ~ Rademacher(−1, +1):
    Hv = grad(grad(L) · v, params)   [Hessian-vector product, O(1 backward pass)]
    Tr(H) ≈ (1/k) Σ vᵀ Hv

Interpretation:
    High Tr(H) → sharp minimum → sensitive to perturbation, less generalizable
    Low Tr(H) → flat minimum  → robust, more generalizable
```

**Gradient trajectory:**
```
Store unit-normalized gradient direction ĝₜ = gₜ / ||gₜ|| every K steps
Compute PCA of trajectory matrix G ∈ R^{n_steps × n_params}
Project trajectory onto top-2 PCA components → 2D path plot
Annotate: circuit formation events, learning rate changes, pause/resume points
```

**3D interactive plot** (Three.js / Plotly backend):
- X, Y axes: two random or PCA directions in weight space
- Z axis: loss value
- Trajectory overlay: training path projected onto loss surface

**API sketch:**
```python
landscape = NovelAnalysis.loss_landscape(
    model=checkpoint.load("step_10000"),
    loss_fn=train_loss,
    data_batch=sample_batch,
    method="pca",              # "random" | "pca" | "hutchinson_sharpness"
    resolution=40,             # grid size per axis
    hutchinson_k=20,           # number of probe vectors for trace estimate
    plot_3d=True,
)
# landscape.sharpness          → float (Tr(H) estimate)
# landscape.plot_3d()          → interactive Three.js render in dashboard
# landscape.trajectory_plot()  → 2D PCA projection of gradient path
```

**Config:**
```yaml
loss_landscape:
  enabled: true
  method: pca
  run_every_n_steps: 5000
  hutchinson_k: 20
  resolution: 30
  plot_trajectory: true
  annotate_events: [circuit_formation, lr_change, pause]
```

**Signals:**

| Signal | Threshold | Meaning |
|--------|-----------|---------|
| Sharpness increase > 2× in 1K steps | Warning | Loss landscape sharpening; at risk for grokking reversal or generalization drop |
| Gradient trajectory curvature > P95 | Info | High instability window |
| Sharpness post-intervention > pre | Alert | Intervention made landscape sharper |

---

### 18.2 Weight Update Analyzer

Decompose per-layer weight updates using SVD to understand how much information is being added to each weight matrix and in which directions.

**Per-step ΔW analysis:**
```
ΔW = W(t+1) - W(t)    [weight change matrix, shape: d_out × d_in]

SVD:  ΔW = U Σ Vᵀ

Key quantities:
    effective_rank  = exp(H(σ))           where σ = normalized singular values
    spectral_norm   = σ_max               largest singular value
    frobenius_norm  = ||ΔW||_F = √(Σ σᵢ²)
    variance_ratio  = σᵢ² / Σ σⱼ²        fraction of variance in each direction
```

**LoRA support:**
```python
# For LoRA adapters, extract the low-rank delta directly
if is_lora_layer(layer):
    delta_W = layer.lora_B @ layer.lora_A   # exact delta, no subtraction needed
```

**Metrics tracked over time:**

| Metric | What it reveals |
|--------|----------------|
| `effective_rank` per layer | Is the layer learning low-rank or full-rank updates? |
| `spectral_norm` per layer | Are updates explosive in a single direction? |
| `frobenius_norm` per layer | Overall magnitude of update |
| `top_singular_direction` stability | Is the model updating consistently or oscillating? |
| `optimizer_comparison` | Compare Adam vs. SGD vs. AdaFactor update spectra |

**Dataclass:**
```python
@dataclass
class WeightUpdateMetrics:
    step: int
    layer: str
    effective_rank: float
    spectral_norm: float
    frobenius_norm: float
    top_singular_values: List[float]   # top-10
    top_left_singular_vecs: Tensor     # U[:, :5]
    top_right_singular_vecs: Tensor    # V[:, :5]
    is_lora: bool
    lora_rank: int | None
```

**API sketch:**
```python
weight_analyzer = NovelAnalysis.weight_update_analyzer(
    layers="all",
    freq=100,                  # compute every N steps
    top_k_singular=10,         # keep top-K singular values
    track_direction_stability=True,
    compare_optimizers=None,   # or list of optimizer names for multi-run comparison
)
tracker.add_module(weight_analyzer)
```

---

### 18.3 Token Space Geometry Analyzer

Study how the model's internal geometry relates to the token-level properties of the input — and how this geometry shifts across training splits and over training steps.

**Per-token-per-layer metrics:**

| Metric | Description |
|--------|-------------|
| `surprisal` | `−log p(token \| context)` at each layer |
| `layer_entropy` | Uncertainty of distribution at this layer |
| `information_gain` | KL divergence between adjacent layers: `KL(p_layer ‖ p_{layer+1})` |
| `ood_score` | Mahalanobis distance of token's hidden state from training distribution centroid |

**Inter-split distributional shift:**

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| `frechet_distance` | Fréchet distance between Gaussian fits | Global distribution shift |
| `mmd` | Maximum Mean Discrepancy with RBF kernel | Distribution difference without Gaussian assumption |
| `centroid_distance` | L2 distance between split centroids | Mean shift |
| `linear_separability` | Probe accuracy at classifying train vs. test | Memorization indicator |

**OOD detection:**
```python
# Mahalanobis distance from training distribution
mu_train = mean(activations_train, dim=0)          # centroid
Sigma_train = covariance(activations_train)         # covariance matrix
Sigma_inv = inv(Sigma_train + eps * I)             # regularized inverse

def mahalanobis(h: Tensor) -> float:
    diff = h - mu_train
    return sqrt(diff.T @ Sigma_inv @ diff)

# Flag as OOD if distance > threshold (calibrated on validation set)
```

**Geometry evolution over training:**
- Track centroid movement of key token categories (nouns, verbs, named entities, function words) as training progresses
- Detect representation phase transitions: discontinuous jumps in centroid distance across steps

**API sketch:**
```python
geometry = NovelAnalysis.token_geometry(
    layers=[-1, -4, -8, -16],
    metrics=["surprisal", "ood_score", "frechet_distance"],
    splits={"train": train_set, "test": test_set, "ood": ood_set},
    track_token_categories=["named_entity", "verb", "function_word"],
    n_samples=500,
)
tracker.add_module(geometry)
# geometry.ood_timeline()              → OOD score over training steps
# geometry.split_geometry_heatmap()   → split separability per layer
```

---

### 18.4 Layer Norm / Curse of Depth Analyzer

Implements the "Curse of Depth" analysis (Sun et al., 2024): quantify how much each layer contributes to model behavior, and detect layers that are near-redundant.

**Layer contribution score:**
```
For each layer n:
    1. Run model normally; record output logits L_full
    2. Run model with layer n bypassed (output = input, skipping sublayer)
    3. contribution_score(n) = KL(L_full ‖ L_bypassed) / Σ KL(L_full ‖ L_k_bypassed)

High score → layer is essential
Low score  → layer is near-redundant (curse of depth candidate)
```

**Depth-wise signal/noise analysis:**

| Metric | Formula | Description |
|--------|---------|-------------|
| `snr` | `mean(|h|) / std(h)` | Signal-to-noise ratio of activations |
| `residual_fraction` | `||Δh||_F / ||h||_F` | How much does the layer change the residual? |
| `layer_norm_scale` | mean of learned γ (scale) parameter | Amplitude of normalization |
| `layer_norm_shift` | mean of learned β (shift) parameter | Bias of normalization |
| `early_exit_accuracy` | Classifier accuracy at layer N | How capable is the model at depth N? |

**Redundant layer alerts:**

| Condition | Alert | Suggested action |
|-----------|-------|-----------------|
| `contribution_score < 0.01` | Warning | Layer is near-redundant; pruning candidate |
| `snr < 0.5` | Info | High noise relative to signal in this layer |
| `residual_fraction < 0.001` | Warning | Layer is a near-identity function |
| 3+ consecutive redundant layers | Critical | Severe curse of depth; consider depth reduction |

**Dataclass:**
```python
@dataclass
class LayerNormStats:
    step: int
    layer: int
    contribution_score: float
    snr: float
    residual_fraction: float
    layer_norm_gamma_mean: float
    layer_norm_beta_mean: float
    early_exit_accuracy: float | None
    is_redundant: bool
```

**API sketch:**
```python
curse_analyzer = NovelAnalysis.curse_of_depth(
    freq=1000,
    bypass_method="zero_output",    # "zero_output" | "identity" | "mean_output"
    alert_threshold=0.01,           # contribution score below this → redundant
    early_exit_probe=True,          # train linear probe per layer for early-exit accuracy
)
tracker.add_module(curse_analyzer)
# curse_analyzer.contribution_heatmap()  → layer × step heatmap in dashboard
# curse_analyzer.redundant_layers()      → List[int] at any step
```

---

### 18.5 Induction Head & Attention Pattern Analyzer

Detect and track induction heads (Olsson et al., 2022) and other functionally defined head types as they form and evolve during training.

**Induction head detection algorithm (Olsson et al.):**
```
Diagnostic prompt: [A] [B] ... [A]   (token A appears twice)

Induction head score at position i = attention weight of token[i] to token[i - offset]
where offset = distance to previous occurrence of token[i-1]

Formal:
    score(h) = mean over sequences of: attn_weight[h, last_A_pos, prev_B_pos]

Head is induction if score > 0.4 (empirical threshold)
```

**Head function taxonomy (extended):**

| Type | Detection signal | Functional role |
|------|-----------------|----------------|
| `induction` | score > 0.4 on A B A diagnostic | In-context copying and learning |
| `previous_token` | peak attn at i−1 | Bigram dependency |
| `diagonal` | peak attn on diagonal band | Local smoothing |
| `sink` | >50% attn to BOS/pad token | Attention sink, noise absorber |
| `name_mover` | high attn to named entity tokens | Factual recall relay |
| `copy_suppressor` | attn to same-token earlier in context + suppresses copying | De-duplication |
| `negative_head` | DLA shows consistent negative contribution | Output suppression |
| `q_composition` | Q input comes primarily from previous layer's attn output | Circuit composition |
| `k_composition` | K input comes primarily from previous layer's attn output | Circuit composition |

**Head formation timeline:**
```
For each checkpoint (every 500 steps during early training):
    1. Run induction diagnostic prompts
    2. Compute head score per (layer, head)
    3. Record: (step, layer, head, score, type)
    4. Detect crystallization: score crosses threshold for first time
    5. Detect dissolution: score drops below threshold after crystallization
```

**Named head library:**
```python
# Discovered heads are named and registered
head_library = {
    ("run_042", 1, 4): HeadProfile(
        run_id="run_042",
        layer=1, head=4,
        type="induction",
        crystallized_at_step=8500,
        score=0.91,
        diagnostic_attn_map=tensor(...),
        note="Classic induction head; first to form in this run",
    ),
}
```

**Dataclass:**
```python
@dataclass
class AttentionHeadProfile:
    run_id: str
    layer: int
    head: int
    type: str                        # from taxonomy above
    induction_score: float
    previous_token_score: float
    entropy: float
    crystallized_at_step: int | None
    dissolved_at_step: int | None
    current_score: float
    diagnostic_attn_map: Tensor      # (seq, seq) from diagnostic prompt
```

**API sketch:**
```python
head_tracker = NovelAnalysis.induction_head_tracker(
    diagnostic_prompts="auto",       # use built-in A B A prompts
    freq=500,
    score_threshold=0.4,
    classify_all_heads=True,
    persist_head_library=True,       # save to PostgreSQL
)
tracker.add_module(head_tracker)

# At any point:
head_tracker.formation_timeline()    # step × (layer, head) crystallization chart
head_tracker.current_taxonomy()      # Dict[(layer, head), str]
head_tracker.find(type="induction")  # List[AttentionHeadProfile]
```

---

### 18.6 Dynamic Parameter Freeze Manager

Selectively freeze subsets of model parameters during training, analyze the impact on learning dynamics, and schedule freeze/unfreeze events.

**Freeze targets:**

| Target type | Example | Description |
|-------------|---------|-------------|
| `layer_index` | `layers=[0, 1, 2]` | Freeze all params in specified layers |
| `module_name` | `modules=["model.embed_tokens"]` | Freeze by exact module name or prefix |
| `param_type` | `types=["LayerNorm", "bias"]` | Freeze all params of a given type |
| `adapter_name` | `adapters=["lora_A", "lora_B"]` | Freeze or unfreeze LoRA adapter layers only |
| `gradient_criterion` | `freeze_if=lambda g: g.norm() < 1e-5` | Freeze based on gradient magnitude |

**Freeze schedule:**
```yaml
freeze_schedule:
  - at_step: 0
    action: freeze
    target: [layers=[0, 1, 2, 3]]
    reason: "Freeze early layers; they converge first"
  - at_step: 10000
    action: unfreeze
    target: [layers=[0, 1]]
    reason: "Allow early layers to adapt after induction heads form"
  - at_step: 25000
    action: freeze
    target: [param_type=LayerNorm]
    reason: "Stabilize normalization statistics"
```

**Impact analysis:**
```
After each freeze/unfreeze event:
    1. Track gradient flow change: which downstream layers change gradient norms?
    2. Track loss trajectory: does loss rate slow down?
    3. Track feature drift: do frozen layer representations change? (they should not)
    4. Alert if: frozen layer's parameters are inadvertently modified (gradient leakage)
```

**Gradient leakage detection:**
```python
# Verify no gradient flows into frozen parameters
for name, param in model.named_parameters():
    if name in frozen_params:
        if param.grad is not None and param.grad.norm() > 1e-9:
            alert(f"Gradient leakage detected in frozen param: {name}")
```

**UI toggle:**
- Per-layer freeze toggle in the dashboard layer panel
- Freeze schedule timeline: visual Gantt chart of freeze intervals per layer/module
- Real-time gradient flow overlay: shows which layers are receiving gradient after freeze events

**Dataclass:**
```python
@dataclass
class FreezeEvent:
    step: int
    action: str               # "freeze" | "unfreeze"
    target_params: List[str]  # list of parameter names affected
    reason: str | None
    grad_norm_before: Dict[str, float]   # downstream gradient norms before
    grad_norm_after: Dict[str, float]    # downstream gradient norms after
    loss_rate_change: float              # Δ(loss/step) after event
```

**API sketch:**
```python
freeze_manager = NovelAnalysis.parameter_freeze_manager(
    schedule="configs/freeze_schedule.yaml",
    detect_leakage=True,
    impact_analysis=True,
    ui_toggle=True,                # expose toggle in dashboard
)
tracker.add_module(freeze_manager)

# Manual freeze at runtime
freeze_manager.freeze(layers=[0, 1, 2], reason="Post-induction stability")
freeze_manager.unfreeze(layers=[0, 1])
freeze_manager.status()    # → Dict[layer, bool] frozen/unfrozen
```

---

## Data Flow

```
Training Step (every K steps, or on checkpoint)
        │
        ├── 18.1 LossLandscapeVisualizer
        │       ├── [every 5K steps] Perturb weights, compute loss surface
        │       ├── Hutchinson trace (1 backward pass per probe vector)
        │       └── Store: sharpness scalar, trajectory point
        │
        ├── 18.2 WeightUpdateAnalyzer
        │       ├── Compute ΔW = W(t) - W(t-1) per layer
        │       ├── SVD of ΔW → effective rank, spectral norm
        │       └── Store: WeightUpdateMetrics per layer
        │
        ├── 18.3 TokenGeometryAnalyzer
        │       ├── Forward pass on diagnostic batch
        │       ├── Extract hidden states at target layers
        │       ├── Compute surprisal, OOD, inter-split geometry
        │       └── Store: geometry metrics per layer
        │
        ├── 18.4 CurseOfDepthAnalyzer
        │       ├── [every 1K steps] Run with each layer bypassed
        │       ├── Compute contribution scores
        │       └── Alert if redundant layers detected
        │
        ├── 18.5 InductionHeadTracker
        │       ├── [every 500 steps early; every 2K steps later]
        │       ├── Run A B A diagnostic prompts
        │       ├── Score all heads; classify taxonomy
        │       └── Record crystallization / dissolution events
        │
        └── 18.6 ParameterFreezeManager
                ├── [every step] Check freeze schedule
                ├── Apply freeze/unfreeze if at trigger step
                ├── [every step] Verify no gradient leakage
                └── [after events] Run impact analysis
```

---

## Storage Budget (Estimates)

| Component | Per step | Per 1K steps | Per 100K steps |
|-----------|---------|--------------|----------------|
| Loss landscape (sharpness scalar only) | — | ~4 B (scalar) | ~50 KB (every 5K) |
| Loss landscape (full surface) | — | ~200 KB | ~2 MB (every 5K) |
| Weight update metrics (48 layers) | ~10 KB | ~10 MB | — (every 100) |
| Token geometry metrics | ~20 KB | — | ~1 MB (every 1K) |
| Curse of depth scores (48 layers × scalar) | — | ~2 KB | ~200 KB (every 1K) |
| Head profiles (576 heads × profile) | — | — | ~5 MB (every 500 steps) |
| Freeze events (sparse) | ~1 KB per event | — | ~50 KB (10–20 events typical) |

> Total estimate: ~15–30 MB for all novel analysis artifacts in a full 100K-step run (excluding full loss surfaces)

---

## Open Questions

- [ ] Loss landscape: full surface computation requires many forward passes; at what model size does it become infeasible, and what is the fallback (sharpness-only)?
- [ ] Hutchinson trace: how many probe vectors are needed for a reliable estimate? (Typically 20–50; variance is high at low k.)
- [ ] Weight update SVD: computing full SVD for every large weight matrix (d_out=32768 for MLP) is expensive — use truncated SVD (top-K only) or randomized SVD?
- [ ] Token geometry OOD: covariance matrix inversion for high-dimensional hidden states requires regularization; what epsilon value is appropriate?
- [ ] Curse of depth bypass: should bypassing a layer use zero output, identity (skip connection), or mean activation from the dataset? Each has different semantic implications.
- [ ] Induction head threshold 0.4: this is empirical from Olsson et al. on GPT-2; does it generalize to other architectures (Mamba, Mistral sliding window, GQA)?
- [ ] Parameter freeze leakage: gradient checkpointing can unexpectedly recompute frozen layers; how to verify correctness under gradient checkpointing?
- [ ] Should 18.5 (induction head tracker) share diagnostic prompts with §03 (circuit formation tracker) or maintain separate prompts for independence?

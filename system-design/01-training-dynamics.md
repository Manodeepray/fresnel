# 01 · Training Dynamics Tracker

> **Status:** Draft v0.2 · Expanded
> **Dependencies:** [04-architecture-support.md](./04-architecture-support.md), [05-storage-logging.md](./05-storage-logging.md)
> **Consumed by:** [06-intervention-system.md](./06-intervention-system.md), [07-comparative-analysis.md](./07-comparative-analysis.md)
> **Extended by:** [18-novel-analysis.md](./18-novel-analysis.md) — advanced weight update analyzer, gradient 3D viz, token geometry, layer norm/curse of depth, induction head analysis

---

## Purpose

Continuously monitor how every layer evolves **during** training. Catch representation collapse, gradient pathology, and emergent capabilities as they happen—not in a post-mortem.

---

## Sub-Components

### 1.1 Entropy Tracker

Track Shannon entropy of activations at each layer across training steps.

**Metrics collected (per layer, per step):**
- `activation_entropy` — diversity of hidden state values
- `entropy_trajectory` — rolling mean + std over last K steps
- `collapse_score` — how close entropy is to theoretical minimum

**Signals / Alerts:**
| Signal | Threshold (configurable) | Meaning |
|--------|--------------------------|---------|
| Entropy drop > 30% in 100 steps | Warning | Representation collapse starting |
| Entropy < 0.5 · baseline | Critical | Mode collapse, stop or adjust |
| Entropy plateau for 1000+ steps | Info | Layer has stabilized |

**API sketch:**
```python
EntropyTracker(
    layers=["all"],          # or list of layer names
    freq=10,                 # log every N steps
    alert_threshold=0.3,     # fractional drop triggers alert
    window=100,              # rolling window for smoothing
)
```

**Open questions:**
- [ ] Which entropy definition is best? (Shannon, Rényi, differential entropy)
- [ ] Per-token vs per-batch entropy aggregation?
- [ ] How to normalize across different layer widths?

---

### 1.2 Logit Lens Decoder (Per Layer)

Apply the model's own unembedding matrix to intermediate hidden states at each logged step.

**What it tracks:**
- Top-K predicted tokens at each layer, at each logged step
- Prediction confidence evolution (`softmax_entropy` of top logits)
- When the model "locks in" to the correct answer (layer × step heatmap)
- Cross-lingual pivot points for multilingual models

**Implementation notes:**
```
logits_at_layer_n = hidden_state @ W_U.T + b_U
prediction = argmax(softmax(logits_at_layer_n))
```

**Known limitations:**
- Biased toward frequent vocabulary items (OPT, BLOOM suffer most)
- Use TunedLens as drop-in upgrade for production models (see §10)
- Representation drift can make early layers misleading

**API sketch:**
```python
LogitLensDecoder(
    layers="all",
    every_n_steps=100,
    top_k=5,
    use_tuned_lens=False,    # upgrade to TunedLens if trained
)
```

---

### 1.3 Unembedded Space Analyzer

Study hidden state geometry before the final projection:

| Metric | Method | What it reveals |
|--------|--------|-----------------|
| **Representation rank** | Effective rank of activation matrix | Is model using its full capacity? |
| **Isotropy** | Average cosine similarity across random pairs | Are representations evenly distributed? |
| **Sparsity** | Fraction of near-zero activations | L0 proxy; feature compression quality |
| **Condition number** | Ratio of largest/smallest singular values | Numerical stability risk |

**API sketch:**
```python
UnembeddedAnalyzer(
    layers=[-1, -4, -8],     # analyze last N layers
    freq=500,
    rank_method="stable",    # "full" | "stable" | "approximate"
)
```

---

### 1.4 Gradient Flow Monitor

Per-layer gradient statistics captured at each backward pass:

| Metric | Alert condition |
|--------|----------------|
| `grad_norm` per layer | > 10 (exploding) or < 1e-7 (vanishing) |
| `grad_norm_ratio` (layer N / layer 0) | > 100 or < 0.01 |
| `update_norm / param_norm` | > 0.1 (too large updates) |
| Layer-wise gradient SNR | < 1 (noise dominates signal) |

**Gradient flow visualization:**
- Heatmap: layer (x) × step (y) → gradient norm (color)
- Sorted bar chart per step: which layers are learning fastest?

---

### 1.5 Parameter Drift Tracker

Which layers change most across training?

```
drift(layer, t0, t1) = ||W(t1) - W(t0)||_F / ||W(t0)||_F
```

**Use cases:**
- Detect over-specialization (layer stops changing = frozen)
- Find "learning phases" — which layers update in which order?
- Identify parameter churn (oscillating weights)

---

### 1.6 Checkpoint Diffing

Automated comparison between consecutive checkpoints:

**Per-checkpoint diff reports:**
- [ ] Which attention heads changed pattern most?
- [ ] Which neurons crossed an activation threshold (dead/alive transition)?
- [ ] What new top-K vocabulary predictions appeared?
- [ ] Which circuits (as graphs) gained/lost edges?

**Diff format (JSON):**
```json
{
  "step_from": 5000,
  "step_to": 6000,
  "changed_heads": [{"layer": 8, "head": 3, "delta_entropy": -0.42}],
  "neuron_transitions": [{"layer": 12, "neuron": 841, "from": "dead", "to": "active"}],
  "new_predictions": {"layer_10_top1": "dog"},
  "summary": "Induction head L8H3 crystallized; 3 neurons became active in L12"
}
```

---

## Data Flow

```
Training Step
    │
    ├── Forward Pass
    │       └── Hook captures: hidden states at each layer
    │
    ├── Backward Pass
    │       └── Hook captures: gradients at each layer
    │
    └── Post-Step
            ├── EntropyTracker.update()
            ├── LogitLensDecoder.decode()  [if step % freq == 0]
            ├── GradientFlowMonitor.log()
            └── ParameterDrift.compute()  [if checkpoint step]
```

---

## Storage Budget (Estimates)

| Component | Per step | Per 1K steps | Per 100K steps |
|-----------|---------|--------------|----------------|
| Entropy (scalar per layer × 48 layers) | ~384 B | ~384 KB | ~38 MB |
| Logit Lens (top-5 × 48 layers) | ~1.5 KB | ~1.5 MB | — (every 100) |
| Gradient norms (scalar per layer) | ~384 B | ~384 KB | ~38 MB |
| Param drift (scalar per layer) | — | — | ~500 KB (checkpoints) |

> Total estimate: ~100–200 MB for a full 100K-step run (text scalars only)

---

---

### 1.7 Cross-references to Novel Analysis Suite (§18)

The following deeper analyses live in [18-novel-analysis.md](./18-novel-analysis.md) to keep this file focused:

| Analysis | Location | Summary |
|----------|----------|---------|
| Gradient direction 3D visualization | §18.1 | Loss landscape curvature, gradient trajectory in param space |
| Weight update analyzer (SVD, rank, LoRA Δ) | §18.2 | Per-layer ΔW decomposition |
| Token space geometry | §18.3 | Surprisal, inter-split distributional shift |
| Layer norm / Curse of Depth | §18.4 | Depth-wise SNR, redundant layer detection |
| Induction head detection + timeline | §18.5 | Olsson algorithm, head function taxonomy |

These are intentionally separated to prevent this file from becoming unmanageably large.

---

## Open Questions

- [ ] Should entropy use input activations, output activations, or both?
- [ ] For gradient flow: capture `grad.data` or `grad.detach()`?
- [ ] Logit lens: apply to ALL tokens in sequence or just final position?
- [ ] Checkpoint diff threshold: what delta is "significant"?
- [ ] How to handle weight sharing (embeddings vs unembedding)?
- [ ] Gradient direction visualization: which projection method (PCA/UMAP/filter normalization) is most stable?

# 03 · Procedural Feature Discovery

> **Status:** Draft v0.1 · Iterable
> **Dependencies:** SAE Lens, TransformerLens, [01-training-dynamics.md](./01-training-dynamics.md)
> **Consumed by:** [07-comparative-analysis.md](./07-comparative-analysis.md), [09-explainability-export.md](./09-explainability-export.md)

---

## Purpose

Track **when** and **how** interpretable features emerge, merge, split, and die during training. Standard SAEs give you a snapshot; this gives you the full movie.

---

## Sub-Components

### 3.1 Temporal SAE Training

Train sparse autoencoders at multiple training checkpoints to capture feature evolution.

**Checkpoint schedule (recommended):**
```
Steps:  100 → 500 → 1K → 2K → 5K → 10K → 25K → 50K → 100K
```

**Per-checkpoint SAE:**
```python
TemporalSAE(
    target_layer=12,
    checkpoints="auto",          # follows importance-sampling schedule
    sae_width=8192,              # wider than model hidden dim for superposition
    sparsity_coeff=0.001,        # L1 penalty
    train_steps=5000,            # steps to train SAE on frozen checkpoint activations
)
```

**What we track across time:**

| Event | Detection method |
|-------|-----------------|
| **Feature birth** | Feature first activates on >1% of tokens |
| **Feature death** | Activation rate drops to near zero (< 0.01%) |
| **Feature split** | One feature at t0 maps to 2+ features at t1 |
| **Feature merge** | 2+ features at t0 collapse into 1 at t1 |
| **Polysemantic → monosemantic** | Feature entropy decreases; activation cluster tightens |

**Cross-checkpoint feature matching:**
```
Matching strategy: Maximum cosine similarity between decoder vectors
Threshold: 0.85 cosine similarity → "same feature"
Below 0.5 with no match → "new feature born"
Match found but source gone → "feature split/renamed"
```

---

### 3.2 Circuit Formation Tracker

Monitor how computational circuits crystallize during training.

**Key circuits to track:**

| Circuit | Detection signal | Typical formation step range |
|---------|-----------------|------------------------------|
| Induction heads | (prev_tok, curr_tok) attention pattern | Steps 2K–10K |
| Factual recall | DLA to subject-entity layers | Steps 10K–50K |
| Negative heads | Copy-suppression attention pattern | Steps 5K–20K |
| Name-mover heads | High attention to named entities | Steps 10K–40K |

**Circuit detection algorithm:**
```
1. At each checkpoint, run activation patching on diagnostic prompts
2. Identify components with high causal effect on target behavior
3. Compare component set to previous checkpoint
4. Compute "circuit crystallization score" = 1 - Jaccard distance between sets
```

**Circuit emergence timeline (output format):**
```json
{
  "step": 8500,
  "circuit": "induction_head",
  "layer": 1,
  "head": 4,
  "confidence": 0.94,
  "triggering_prompt": "...A B ... A",
  "note": "Head L1H4 formed induction pattern — copy-boost δlogit +3.2"
}
```

---

### 3.3 Neuron Specialization Dynamics

Track individual neuron lifecycle during training.

**States:**
```
DORMANT → ACTIVATING → POLYSEMANTIC → MONOSEMANTIC
                    ↘               ↗
                     DEAD (never recovers)
```

**Per-neuron metrics:**
- `activation_rate` — fraction of forward passes that activate neuron
- `top_activating_tokens` — most frequent tokens that maximally activate neuron
- `activation_entropy` — how diverse are the activating inputs?
- `max_activation` — peak activation value (drift indicates feature change)

**Polysemanticity score:**
```python
# Superposition metric: are activating inputs semantically diverse?
polysemanticity = entropy(token_cluster_distribution)
# Low entropy → monosemantic (good for interpretability)
# High entropy → polysemantic (harder to interpret)
```

**Dead neuron detection:**
```python
# Neuron is dead if:
activation_rate < 0.001 for last 1000 steps
# Recovery detection:
if previously_dead and activation_rate > 0.01: → "neuron recycled"
```

---

### 3.4 Feature Steering Integration

Discovered features can be used directly for steering (CRL-style):

```python
# After feature discovery, steer using top features
steering_vec = sae.decoder[:, feature_id]   # feature direction in residual stream
model.apply_steering(
    layer=12,
    direction=steering_vec,
    coefficient=+20,    # amplify feature
    token_range=(5, -1),
)
```

**Safety note:** Steering should be validated against LLM Judge (§02) before deployment.

---

## Data Model

```
FeatureSnapshot
├── checkpoint_step: int
├── layer: int
├── feature_id: int
├── decoder_vector: Tensor[d_model]
├── activation_rate: float
├── top_tokens: List[str]
├── semantic_label: str | None        # from automated interpretability
├── polysemanticity_score: float
└── matched_previous_id: int | None   # cross-checkpoint alignment

CircuitEvent
├── step: int
├── circuit_name: str
├── components: List[AttentionHead | MLP]
├── confidence: float
├── causal_effect: float
└── formation_status: "forming" | "crystallized" | "dissolving"
```

---

## Storage Budget

| Artifact | Size per checkpoint |
|----------|--------------------:|
| SAE decoder weights (8192 features × 768 dim) | ~24 MB |
| Feature activation stats | ~500 KB |
| Circuit event log | ~50 KB |
| Neuron lifecycle table | ~200 KB |

> With 9 checkpoints: ~220 MB total for feature discovery artifacts

---

## Open Questions

- [ ] How to scale SAE training to large models (70B+) without GPU cluster?
- [ ] Cross-checkpoint feature matching: cosine sim sufficient or need OT?
- [ ] How to automatically generate semantic labels for discovered features?
- [ ] What's the minimum number of checkpoints for reliable temporal tracking?
- [ ] Should we train a separate SAE per layer or share encoder across layers?

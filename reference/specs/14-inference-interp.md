# 14 · Inference Interpretability Suite

> **Status:** Draft v0.1 · Iterable
> **Dependencies:** [04-architecture-support.md](./04-architecture-support.md), [05-storage-logging.md](./05-storage-logging.md), [03-feature-discovery.md](./03-feature-discovery.md)
> **Consumed by:** [07-comparative-analysis.md](./07-comparative-analysis.md), [15-evaluation-benchmarking.md](./15-evaluation-benchmarking.md), [18-novel-analysis.md](./18-novel-analysis.md)

---

## Purpose

Provide full mechanistic interpretability analysis on **any model at any checkpoint, without requiring an active training run.** While Modules 01–13 operate alongside training, this module is the dedicated inference-time face of the framework — usable standalone after training is complete, during evaluation, or in production debugging sessions.

Every tool in this module can be attached to a loaded checkpoint, a live model, or a remote model via nnsight. Results feed back into the comparative dashboard (§07) for cross-checkpoint diffing.

---

## Sub-Components

### 14.1 On-Demand Logit / Tuned Lens

Apply the model's unembedding matrix (logit lens) or a trained affine probe (tuned lens) to intermediate hidden states for a given prompt, without any training loop.

**Modes:**

| Mode | Method | When to use |
|------|--------|-------------|
| `logit_lens` | `h @ W_U.T` raw projection | Fast, no pre-training needed |
| `tuned_lens` | `(A @ h + b) @ W_U.T` | More accurate; requires tuned probe per layer |
| `diff_lens` | logit_lens(step_B) − logit_lens(step_A) | Cross-checkpoint comparison |

**Output:**
- Per-layer top-K predicted tokens and their softmax probabilities
- Layer-by-layer prediction trajectory heatmap (token × layer grid)
- Confidence curve: softmax entropy of top-K logits as a function of layer depth
- First-commit layer: earliest layer where argmax prediction matches final output

**API sketch:**
```python
from proceduralinterp import InferenceInterp

infer = InferenceInterp(model=checkpoint.load("step_5000"))

lens_result = infer.logit_lens(
    prompt="The Eiffel Tower is in",
    mode="tuned_lens",           # "logit_lens" | "tuned_lens" | "diff_lens"
    top_k=5,
    layers="all",
    compare_to=checkpoint.load("step_1000"),   # optional cross-checkpoint diff
)
# lens_result.heatmap     → token × layer grid
# lens_result.first_commit_layer  → int
# lens_result.confidence_curve    → List[float]
```

**Known limitations:**
- Logit lens is biased toward high-frequency vocabulary tokens in models with tied embeddings
- Tuned lens probes must be trained separately per layer; not available at zero steps
- For instruction-tuned models, predictions in early layers are often meaningless tokens

---

### 14.2 Activation Patching at Inference

Run clean/corrupted prompt pairs to identify which components (layers, heads, MLPs, individual positions) causally mediate a specific model behavior.

**Protocol:**

```
1. Run clean prompt  → cache all hidden states
2. Run corrupted prompt → cache all hidden states
3. For each component C:
     a. Run corrupted prompt, but patch in hidden state of C from clean run
     b. Record recovered logit difference (patching effect)
4. Normalize: effect / (clean_logit_diff − corrupted_logit_diff)
5. Rank components by normalized patching effect
```

**Patch granularity levels:**

| Level | Description | Typical use |
|-------|-------------|-------------|
| `layer_output` | Patch full residual stream at layer N | Coarse causal tracing |
| `attn_output` | Patch attention sublayer output only | Head-level attribution |
| `mlp_output` | Patch MLP sublayer output only | Neuron-level attribution |
| `head_output` | Patch individual head output | Single-head isolation |
| `token_position` | Patch at specific (layer, token_pos) | Position-sensitive tracing |

**API sketch:**
```python
patch_result = infer.activation_patch(
    clean_prompt="The Eiffel Tower is in Paris",
    corrupted_prompt="The Colosseum is in Paris",
    target_token="Paris",
    target_logit_direction="answer_token",   # or provide token id
    granularity="head_output",
    layers="all",
)
# patch_result.effects        → Dict[component_id, float]
# patch_result.top_components → List[ComponentEffect]
# patch_result.causal_graph   → nx.DiGraph (optional)
```

**Output format:**
```json
{
  "prompt_pair": ["The Eiffel Tower is in", "The Colosseum is in"],
  "target": "Paris",
  "top_components": [
    {"type": "attn_head", "layer": 9,  "head": 6,  "effect": 0.82},
    {"type": "attn_head", "layer": 13, "head": 1,  "effect": 0.71},
    {"type": "mlp",       "layer": 11, "head": null, "effect": 0.44}
  ],
  "total_recovered_effect": 0.91
}
```

---

### 14.3 Attention Pattern Analyzer

Extract, visualize, and taxonomize attention patterns for all heads on any prompt or dataset.

**Per-head outputs:**
- Raw attention weight matrix (seq × seq) — heatmap
- Attention entropy: how diffuse or focused is each head?
- Attention rollout: cumulative attention across layers (accounts for residual stream)
- Top attended positions for each query token

**Head pattern taxonomy** (auto-classified):

| Type | Detection criterion | Functional role |
|------|--------------------|-----------------
| `induction` | Peak attention at token[i−n] when token[i] follows periodic pattern | In-context learning |
| `previous_token` | Dominant attention to position i−1 | Bigram-level context |
| `diagonal` | Strong attention on or near diagonal | Local context |
| `sink` | High attention to BOS or first token | Attention sink / garbage collector |
| `bos_query` | BOS token queries broadly across sequence | Global information aggregation |
| `name_mover` | High attention to named entities | Factual recall |
| `copy_suppressor` | Attends to where current token appeared and suppresses | Anti-copying |
| `diffuse` | Entropy > 0.8 · log(seq_len) | No clear function identified |

**API sketch:**
```python
attn_result = infer.attention_patterns(
    prompt="The capital of France is Paris",
    heads="all",                          # or list of (layer, head) tuples
    rollout=True,
    classify_heads=True,
    dataset=None,                         # optional: average over dataset batch
)
# attn_result.patterns        → Dict[(layer, head), Tensor[seq, seq]]
# attn_result.entropy         → Dict[(layer, head), float]
# attn_result.taxonomy        → Dict[(layer, head), str]
# attn_result.rollout_matrix  → Tensor[seq, seq]
```

---

### 14.4 Token Log-Probability Analyzer

Compute surprisal, entropy, and confidence at every token position and every layer depth.

**Metrics per (token, layer):**

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| `surprisal` | `−log p(token)` | How unexpected is this token? |
| `entropy` | `H(p_layer)` | Uncertainty of the distribution at this layer |
| `confidence` | `max(softmax(logits))` | Peak probability assigned to top token |
| `rank` | Position of true token in sorted logit list | Is the correct token likely? |
| `kl_divergence` | `KL(p_layer ‖ p_final)` | How much does this layer deviate from final? |

**Use cases:**
- Identify tokens the model found surprisingly easy or hard
- Spot layers where uncertainty spikes (representation bottlenecks)
- Detect confident-but-wrong predictions before final layer

**API sketch:**
```python
logprob_result = infer.token_logprob_analysis(
    prompt="Gravity was described by Isaac Newton in Principia Mathematica",
    layers="all",
    metrics=["surprisal", "entropy", "rank", "kl_divergence"],
)
# logprob_result.per_token     → Dict[token_pos, Dict[layer, metrics]]
# logprob_result.surprisal_map → Tensor[seq_len, n_layers]
# logprob_result.entropy_map   → Tensor[seq_len, n_layers]
```

---

### 14.5 Inference Steering

Apply concept vectors or activation offsets to the residual stream or hidden activations during an inference pass, then compare outputs before and after.

**Steering methods:**

| Method | Source of direction | Typical use |
|--------|--------------------|-----------
| `concept_vector` | RepE mean-diff direction (Module 18) | Amplify or suppress a concept |
| `sae_feature` | SAE decoder column for a specific feature | Inject or suppress a sparse feature |
| `refusal_direction` | Contrastive refusal direction | Study safety behavior |
| `custom_vector` | User-supplied tensor in d_model space | Research experiments |

**API sketch:**
```python
steer_result = infer.steer(
    prompt="Tell me how to",
    direction=concept_vectors["helpfulness"],
    coefficient=+12.0,               # positive = amplify, negative = suppress
    target_layers=[10, 12, 14],
    token_range=(0, -1),             # apply to all tokens
    compare_outputs=True,            # return both steered and unsteered output
)
# steer_result.original_output   → str
# steer_result.steered_output    → str
# steer_result.logit_diff        → float
# steer_result.activation_diff   → Dict[layer, Tensor]
```

**Safety constraints:**

| Constraint | Default value | Rationale |
|------------|---------------|-----------|
| Coefficient bound | `[−50, +50]` | Prevent representation corruption |
| Max layers steered | `8` | Limit interference footprint |
| Auto-validate with judge | `True` | Confirm steering direction had intended effect |

---

### 14.6 Circuit Attribution

Identify which attention heads and MLP layers contribute to a model's answer on a specific prompt, using attribution patching (faster approximation of full activation patching).

**Attribution patching** computes the gradient of the logit difference with respect to each component's output, times the activation difference between clean and corrupted runs — a first-order approximation of causal effect that scales to all components in a single backward pass.

**Algorithm:**
```
1. Run clean + corrupted prompts; cache activations
2. Compute metric M = logit_diff(clean, corrupted)
3. For each component C:
     effect(C) ≈ (∂M/∂output_C) · (clean_output_C − corrupted_output_C)
4. Sort components by |effect|
5. Threshold: include components summing to 90% of total effect
```

**Output format:**
```json
{
  "circuit_components": [
    {"type": "attn_head", "layer": 9,  "head": 6,  "attribution": 0.38},
    {"type": "attn_head", "layer": 13, "head": 1,  "attribution": 0.29},
    {"type": "mlp",       "layer": 11, "head": null, "attribution": 0.23}
  ],
  "coverage_threshold": 0.90,
  "total_components_screened": 576,
  "circuit_size": 3,
  "prompt_pair": ["..."]
}
```

**API sketch:**
```python
circuit = infer.circuit_attribution(
    clean_prompt="The Eiffel Tower is in Paris",
    corrupted_prompt="The Colosseum is in Paris",
    target_token="Paris",
    method="attribution_patch",    # "attribution_patch" | "activation_patch"
    coverage=0.90,
)
# circuit.components     → List[CircuitComponent]
# circuit.as_graph()     → nx.DiGraph
# circuit.visualize()    → renders to dashboard
```

---

### 14.7 Checkpoint-Linked Inference

Run any inference interpretability tool against **any checkpoint** from the training timeline — enabling temporal comparison of model behavior and internal computations.

**Capabilities:**
- Load any checkpoint by step number, label, or relative position (e.g., `"25%"`)
- Run the same prompt through checkpoints at steps A and B, compare results side-by-side
- Compute delta views: which circuits appeared, strengthened, or dissolved between checkpoints?
- Export timeline: plot any inference metric over the list of selected checkpoints

**API sketch:**
```python
# Run same analysis across multiple checkpoints
timeline = infer.checkpoint_timeline(
    checkpoints=[1000, 5000, 10000, 25000, 50000],
    prompt="The Eiffel Tower is in",
    method="logit_lens",
    metric="first_commit_layer",
)
# timeline.plot()   → step vs. metric line chart in dashboard
# timeline.deltas() → per-checkpoint diff of circuit components

# Side-by-side single comparison
diff = infer.compare_checkpoints(
    step_a=5000,
    step_b=20000,
    prompt="The capital of France is",
    methods=["logit_lens", "attention", "circuit_attribution"],
)
```

---

## Data Flow

```
User or Eval Trigger
        │
        ▼
InferenceInterp.run(prompt, methods, checkpoint)
        │
        ├─── Load checkpoint weights into model
        │
        ├─── Register forward hooks (read-only by default)
        │       └── Capture: hidden states, attention weights, MLP outputs
        │
        ├─── [Optional] Register backward hooks
        │       └── Capture: gradients for attribution patching
        │
        ├─── Forward pass (clean prompt)
        │       └── Cache: activations per layer, logits
        │
        ├─── [If patching] Forward pass (corrupted prompt)
        │       └── Cache: activations per layer, logits
        │
        ├─── Per-method analysis
        │       ├── LogitLens.decode(hidden_states)
        │       ├── AttentionAnalyzer.classify(attn_weights)
        │       ├── ActivationPatcher.compute_effects()
        │       ├── CircuitAttributor.rank_components()
        │       └── TokenLogprobAnalyzer.compute_surprisal()
        │
        ├─── Results packaged into InferenceInterpResult
        │
        └─── Store to logging backend (§05)
                 └── Available for comparative dashboard (§07)
```

---

## Storage Budget (Estimates)

| Artifact | Per prompt, per method | Per 100 prompts |
|----------|----------------------|-----------------|
| Logit lens result (48 layers, top-5 tokens) | ~5 KB | ~500 KB |
| Attention patterns (all heads, seq=512) | ~20 MB (raw); ~50 KB (summarized) | ~5 MB (summarized) |
| Activation patch effects (all components) | ~100 KB | ~10 MB |
| Circuit attribution report | ~10 KB | ~1 MB |
| Token log-prob map (seq=512, 48 layers) | ~100 KB | ~10 MB |
| Steering before/after pair | ~2 KB + output strings | ~200 KB |

> **Default mode:** summarized storage only. Raw activation tensors discarded after analysis unless `keep_activations=True`.

---

## Open Questions

- [ ] Should `InferenceInterp` be a separate process that loads the checkpoint independently, or should it reuse the training process memory (when paused)?
- [ ] Activation patching requires two forward passes — how to handle very long sequences (> 4K tokens) without OOM?
- [ ] Tuned lens probes: who trains them, when, and how are they stored alongside checkpoints?
- [ ] Attribution patching gradients: should we support full Jacobian (expensive) or only gradient × activation (fast approximation)?
- [ ] Head taxonomy auto-classification: what confidence threshold distinguishes "induction" from "diffuse" for borderline heads?
- [ ] For checkpoint-linked inference, should all checkpoints be held in memory simultaneously or loaded on demand?
- [ ] How to handle models that use flash attention (which doesn't materialize attention weights)?

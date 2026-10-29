# 10 · Integration Matrix — Existing Tools

> **Status:** Draft v0.1 · Iterable
> **Dependencies:** All external libraries listed below

---

## Philosophy

This framework **extends and integrates** existing tools, not replaces them. Each external tool does something best-in-class; the framework orchestrates them into a unified procedural pipeline.

---

## 10.1 Core Integrations

### TransformerLens
- **Used for:** Detailed circuit analysis at specific checkpoints; direct logit attribution; induction head detection
- **When:** On-demand deep dives at key milestone checkpoints; circuit hypothesis verification
- **Integration point:** `CircuitTracker` calls TransformerLens at checkpoint steps
- **Limitation:** GPT-like architectures only; not training-time (post-hoc)

```python
# Framework calls TransformerLens internally
circuit_tracker = CircuitTracker(backend="transformer_lens")
```

### nnsight
- **Used for:** Universal hook infrastructure; multi-architecture support; remote execution on NDIF
- **When:** Every step (hook capture); large model analysis without local GPU
- **Integration point:** `UniversalHookSystem` wraps nnsight tracing model
- **Limitation:** Some architectures need custom config; remote execution adds latency

```python
hook_system = UniversalHookSystem(backend="nnsight", remote=False)
```

### SAE Lens
- **Used for:** Sparse autoencoder training at checkpoints; feature extraction; feature steering
- **When:** Periodic checkpoints in `TemporalSAE`; post-hoc feature analysis
- **Integration point:** `TemporalSAE` trains SAE Lens models at each checkpoint
- **Limitation:** Requires separate training pass; not real-time

### Logit Lens / Tuned Lens
- **Used for:** Layer-wise prediction decoding; "what does the model believe at layer N?"
- **When:** Every N steps in `LogitLensDecoder`
- **Integration point:** `LogitLensDecoder` uses logit lens by default; upgrades to Tuned Lens if weights available
- **Limitation:** Biased for standard logit lens; Tuned Lens requires per-model training

### Captum
- **Used for:** Attribution methods (IG, LRP, SHAP) at logged checkpoints; TCAV for concept analysis
- **When:** On-demand attribution queries; post-hoc analysis
- **Integration point:** `AttributionAnalyzer` wraps Captum methods

### Activation Patching
- **Used for:** Circuit verification; causal tracing; confirming circuit hypotheses from temporal data
- **When:** Post-hoc, after circuits are hypothesized from temporal analysis
- **Integration point:** `CircuitVerifier.patch()` implements activation patching

### BertViz
- **Used for:** Visual attention analysis at specific checkpoints
- **When:** On-demand, checkpoint review
- **Integration point:** `AttentionVisualizer` delegates to BertViz for HTML output

### Neuron2Graph (N2G)
- **Used for:** Building searchable graph representations of neuron behavior
- **When:** Periodically (same schedule as TemporalSAE)
- **Integration point:** `NeuronGraphTracker` calls N2G at milestone checkpoints

### CRL (Control Reinforcement Learning)
- **Used for:** Adaptive SAE feature steering after discovery; task-specific reward-based feature selection
- **When:** Post-discovery; deployment-time steering
- **Integration point:** `SafetySteerer` can use CRL policies

---

## 10.2 Full Integration Table

| Tool | Framework Layer | Integration Mode | Frequency | Primary Use |
|------|----------------|-----------------|-----------|-------------|
| **TransformerLens** | CircuitTracker | Library call | Checkpoint | Circuit discovery, DLA |
| **nnsight** | HookSystem | Core dependency | Every step | Hook infrastructure |
| **SAE Lens** | TemporalSAE | Library call | Checkpoint | Feature extraction |
| **Logit Lens** | LogitLensDecoder | Algorithm | Every N steps | Layer decoding |
| **Tuned Lens** | LogitLensDecoder | Optional upgrade | Every N steps | Improved layer decoding |
| **Captum** | AttributionAnalyzer | Library call | On-demand | Attribution |
| **Inseq** | SeqAttributionModule | Library call | On-demand | Seq2seq attribution |
| **Activation Patching** | CircuitVerifier | Algorithm | On-demand | Causal verification |
| **Attribution Patching** | CircuitVerifier | Algorithm | On-demand | Scalable patching |
| **Causal Scrubbing** | CircuitVerifier | Algorithm | On-demand | Circuit validation |
| **BertViz** | AttentionVisualizer | Library call | On-demand | Visualization |
| **Circuitsvis** | CircuitVisualizer | Library call | On-demand | Circuit viz |
| **Neuron2Graph** | NeuronGraphTracker | Library call | Checkpoint | Neuron graphs |
| **CRL** | SafetySteerer | Library call | Deployment | Feature steering |
| **Patchscopes** | ActivationExplainer | Algorithm | On-demand | NL explanations |
| **SHAP** | AttributionAnalyzer | Library call | On-demand | Stakeholder explainability |

---

## 10.3 Novel Contributions (No Existing Equivalent)

These are **only** in this framework:

1. **Temporal training dynamics tracking** — metrics across entire training, not just snapshots
2. **LLM-based evaluation during training** — judge outputs in real time
3. **Temporal SAE** — feature birth/death/evolution across checkpoints
4. **Real-time intervention system** — act on interpretability signals during training
5. **Checkpoint diffing** — automated "what changed?" between consecutive checkpoints
6. **Comparative multi-run analysis** — A/B test interpretability across configs
7. **Training-algorithm-agnostic design** — RL, distillation, continual learning all supported
8. **Memory-efficient procedural logging** — differential compression + importance sampling
9. **Unified composable API** — single interface for all tools above
10. **Explainability export with LLM narratives** — human-readable procedural summaries

---

## 10.4 Dependency Management

```toml
# pyproject.toml (suggested)
[project.dependencies]
# Core (required)
nnsight = ">=0.3"
torch = ">=2.0"

[project.optional-dependencies]
transformers = ["transformer_lens>=1.18", "tuned_lens>=0.2"]
sae = ["sae_lens>=3.0"]
attribution = ["captum>=0.6", "inseq>=0.5"]
visualization = ["bertviz>=1.4", "circuitsvis>=1.4"]
causal = ["causal-learn>=0.1.3", "dowhy>=0.11"]
all = ["transformer_lens", "sae_lens", "captum", "bertviz", "causal-learn", ...]
```

---

## Open Questions

- [ ] Which tools require GPU for their operations?
- [ ] Are there licensing conflicts between any of the dependencies?
- [ ] nnsight API stability: how often does it break backward compat?
- [ ] Should we maintain local forks of critical tools for stability?
- [ ] How to gracefully degrade when an optional dependency is not installed?

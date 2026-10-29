# 13 · Technology Stack

> **Status:** Draft v0.1 · Iterable
> **See also:** [10-integration-matrix.md](./10-integration-matrix.md), [12-roadmap.md](./12-roadmap.md)

---

## Stack Selector

| Your use case | Recommended stack |
|---------------|------------------|
| Safety-critical training | Stack 1 (Full Procedural) |
| Mechanistic circuit research | Stack 2 |
| Production ML debugging | Stack 3 |
| Large model (no local GPU) | Stack 4 |
| Safety / alignment research | Stack 5 |
| Multi-architecture research | Stack 6 |
| RL / RLHF / DPO training | Stack 7 |
| Desktop application deployment | Stack 8 |
| Headless / server / HPC | Stack 9 |

---

## Stack 1 · Full Procedural Interpretability (Core)

> **Best for:** Safety-critical training, alignment research, understanding learning dynamics

| Layer | Technology | Role |
|-------|-----------|------|
| **Hook system** | nnsight | Multi-architecture activation/gradient capture |
| **Layer analysis** | Custom (this framework) | Entropy tracking, logit lens, grad flow |
| **Judge** | Anthropic API (Claude) | Safety, quality, alignment evaluation |
| **Feature discovery** | SAE Lens | Sparse autoencoder training at checkpoints |
| **Storage** | Custom + zstd | Differential compression, hierarchical retention |
| **Intervention** | Custom | Circuit breakers, dynamic regularization |
| **Visualization** | Plotly + custom HTML | Live dashboards |
| **Export** | W&B / MLflow | Experiment tracking integration |

**Minimal dependencies:**
```toml
nnsight>=0.3, torch>=2.0, sae-lens>=3.0, anthropic>=0.25, plotly>=5.0, zstandard>=0.22
```

---

## Stack 2 · Mechanistic Interpretability Research

> **Best for:** Circuit discovery, causal tracing, academic mechanistic analysis

| Component | Technology |
|-----------|-----------|
| **Core analysis** | TransformerLens (circuit discovery, DLA, attention patterns) |
| **Feature extraction** | SAE Lens (monosemantic feature decomposition) |
| **Visualization** | Circuitsvis (circuit graphs), BertViz (attention) |
| **Causal verification** | Activation Patching (via TransformerLens) |
| **Scaling** | Attribution Patching (heuristic large-scale) |
| **Validation** | Causal Scrubbing (circuit verification) |
| **Procedural extension** | Track circuit formation timing at checkpoints |

```toml
transformer_lens>=1.18, sae_lens>=3.0, circuitsvis>=1.4, bertviz>=1.4
```

---

## Stack 3 · Production ML Debugging

> **Best for:** Production model debugging, attribution analysis, diverse model types

| Component | Technology |
|-----------|-----------|
| **Attribution** | Captum (IG, LRP, GradCAM, TCAV) |
| **Sequence models** | Inseq (encoder-decoder and decoder-only) |
| **Stakeholder explainability** | SHAP (game-theoretic, any black-box model) |
| **Attention debugging** | BertViz (quick visual checks) |
| **Continuous monitoring** | LLM Judge (§02) — every N inferences |
| **Intervention** | Activation steering on judge feedback |

```toml
captum>=0.6, inseq>=0.5, shap>=0.42, bertviz>=1.4, anthropic>=0.25
```

---

## Stack 4 · Large Model Research (No GPU)

> **Best for:** Researchers without GPU; remote inference on 70B+ models

| Component | Technology |
|-----------|-----------|
| **Access** | nnsight + NDIF (hosted remote execution) |
| **Efficiency** | Attribution Patching (2 forward + 1 backward vs N forward) |
| **Decoding** | Logit Lens + Tuned Lens (layer-wise predictions) |
| **Scaling** | Automated Interpretability (GPT-4 explaining neurons) |
| **Procedural extension** | Periodic checkpoint downloads + offline analysis |

```toml
nnsight>=0.3, tuned_lens>=0.2, anthropic>=0.25
```

---

## Stack 5 · Safety & Alignment Research

> **Best for:** RLHF safety, dangerous capability detection, alignment auditing

| Component | Technology |
|-----------|-----------|
| **Feature discovery** | SAE Lens (find safety-relevant features) |
| **Steering** | CRL (RL-based adaptive feature manipulation) |
| **Verification** | Activation Patching (confirm safety feature circuits) |
| **Explanation** | Patchscopes (NL explanation of activations) |
| **Automated labeling** | Automated Interpretability (label features at scale) |
| **Procedural** | Full training dynamics + LLM safety judge + circuit breakers |

```toml
sae_lens>=3.0, transformer_lens>=1.18, anthropic>=0.25, causal-learn>=0.1.3
```

---

## Stack 6 · Multi-Architecture Research

> **Best for:** CNN / RNN / MoE / hybrid model analysis; cross-architecture comparisons

| Component | Technology |
|-----------|-----------|
| **Hooks** | nnsight (true architecture agnosticism) |
| **Layer analysis** | Custom adapters (§04): CNN, RNN, Transformer |
| **Entropy** | Architecture-agnostic entropy tracker |
| **Attribution** | Captum (works with any PyTorch model) |
| **Comparison** | Comparative run dashboard (§07) across architectures |

```toml
nnsight>=0.3, captum>=0.6, scikit-learn>=1.3, umap-learn>=0.5
```

---

## Stack 7 · RL / RLHF / DPO Training

> **Best for:** Reinforcement learning from human feedback; reward hacking detection; alignment training

| Component | Technology |
|-----------|-----------|
| **Policy hooks** | nnsight on policy model |
| **Output evaluation** | LLM Judge (evaluates sampled actions/policies) |
| **Reward analysis** | Custom reward signal tracker |
| **Gradient monitoring** | GradientFlowMonitor (PPO has complex gradient flow) |
| **Intervention** | Circuit breakers on reward hacking signals |
| **Comparison** | Compare safety metrics across RLHF vs DPO runs |

```toml
nnsight>=0.3, anthropic>=0.25, trl>=0.7 (for RL training)
```

---

## Stack 8 · Desktop Application

> **Best for:** Researchers who want a standalone GUI app without running a separate server; local single-machine deployments

| Layer | Technology | Role |
|-------|-----------|------|
| **Desktop shell** | Pywebview (recommended) | Python-native desktop window embedding the React frontend |
| **Alternatives** | Electron / Tauri | Electron for mature ecosystem; Tauri for minimal bundle size |
| **Backend** | FastAPI + Uvicorn | Embedded in the desktop process; no external server needed |
| **Frontend** | React 19 + Vite (bundled) | Served locally from the desktop app; no browser required |
| **IPC** | HTTP (localhost) | Frontend talks to embedded FastAPI via localhost:port |
| **Packaging** | PyInstaller / cx_Freeze | Bundle Python + frontend into a single distributable |

```toml
pywebview>=5.0, fastapi>=0.110, uvicorn>=0.29
```

See [Desktop App Shell Comparison](#desktop-app-shell-comparison) for shell selection guidance.

---

## Stack 9 · Headless / Server / HPC

> **Best for:** Remote server training, HPC cluster jobs, CI pipelines, fully automated runs with no UI

| Layer | Technology | Role |
|-------|-----------|------|
| **Session persistence** | tmux + libtmux | Keep training alive across SSH disconnects; pause/play/restart |
| **Process management** | libtmux Python API | Programmatic session control without manual tmux commands |
| **Cloud / multi-node** | Kubernetes (k8s Python client) | Orchestrate multi-node training jobs; scale resource allocation |
| **API control** | FastAPI REST endpoints | Remote control of training, interventions, and data export |
| **Logging** | DuckDB + structured JSON | Headless-friendly; no GUI dependencies in the logging path |
| **Alerts** | Slack / email webhooks | Push-based notifications; no polling UI required |
| **UI dependencies** | None | All operations run without any display or browser |

```toml
libtmux>=0.25, kubernetes>=29.0, fastapi>=0.110, duckdb>=0.10
```

---

## Common Core Dependencies

```toml
[all stacks]
torch>=2.0
numpy>=1.24
scipy>=1.11
pandas>=2.0

[visualization]
plotly>=5.18
matplotlib>=3.7
seaborn>=0.13

[causal analysis]
causal-learn>=0.1.3
dowhy>=0.11
statsmodels>=0.14
pyHessian>=1.0

[storage]
zstandard>=0.22
h5py>=3.9

[desktop]
pywebview>=5.0

[session_management]
libtmux>=0.25
kubernetes>=29.0

[evaluation]
lm-eval>=0.4   # EleutherAI lm-evaluation-harness

[hardware]
pynvml>=11.0
psutil>=5.9

[training_efficiency]
unsloth>=2024.0
```

---

## Decision: LLM Judge Provider

| Provider | Strengths | When to use |
|----------|-----------|-------------|
| Anthropic (Claude) | Best reasoning; nuanced safety; structured output | Default recommendation |
| OpenAI (GPT-4o) | Strong for code; reliable structured output | Code-focused training |
| Local (vLLM + Llama) | Free; no API cost; offline | Privacy-sensitive; budget-constrained |
| Multi-provider | Highest confidence via consensus | Safety-critical decisions |
| trakio | Experiment tracker with built-in LLM annotation | When using trakio as primary experiment tracker |

---

## Desktop App Shell Comparison

> Relevant for Stack 8 and Phase 8 desktop app deliverable. Choose one shell to commit to; mixing is not recommended.

| Shell | Pros | Cons | Recommendation |
|-------|------|------|----------------|
| **Pywebview** | Python-native; lightweight; no Node.js runtime required; simple API; easy to bundle with PyInstaller | Less mature ecosystem; fewer community resources; limited native OS integration | **Recommended** — best fit for a Python ML tool |
| **Electron** | Most mature desktop framework; enormous ecosystem; excellent DevTools; battle-tested in VS Code, Slack | Very heavy (full Chromium bundled); Node.js dependency; large binary size (> 150 MB) | If the team has strong JS/Node.js experience |
| **Tauri** | Very lightweight bundle (Rust + system WebView); fast startup; no Chromium bundled | Rust learning curve; younger ecosystem; some WebView inconsistencies across OS | Good alternative if bundle size is a hard constraint |

---

## Open Questions

- [ ] Should the framework be opinionated (prescribe a stack) or fully modular (let user mix anything)?
- [ ] Is `torch.compile` compatibility required from day 1?
- [ ] Should we support JAX / Flax models? (nnsight is PyTorch-only)
- [ ] Local judge model: minimum hardware spec? (7B quantized on 24 GB VRAM?)
- [ ] Package name: `proceduralinterp` vs `interptrack` vs `lenslab`?
- [ ] Desktop app shell: Pywebview is recommended but should the decision be locked in at Phase 8 kickoff?
- [ ] Headless mode: should there be a TUI (terminal UI via rich / textual) as an intermediate between full GUI and pure headless?

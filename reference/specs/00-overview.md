# 00 · Overview — Unified Procedural Interpretability Framework

> **Status:** Draft v0.2 · In Progress
> **Last updated:** 2026-03-02
> **Sections:** 19 · [Jump to Progress Tracker ↓](#progress-tracker)

---

## Vision

A **model-agnostic, training-algorithm-agnostic framework** that moves interpretability from static post-hoc analysis to **continuous procedural monitoring** across the entire model lifecycle—from initialization through training to deployment. Scope covers both **training AND inference interpretability**.

```
Static tools ask:    "What did the model learn?"
This framework asks: "How did it learn it, when, and why — and how does it behave at inference?"
```

The framework treats interpretability as a **first-class concern during training and inference**, not an afterthought. Every gradient step is an opportunity to observe, record, and if needed, correct the model's internal development. At inference time, the same tooling enables activation patching, logit lens analysis, and representation steering without retraining.

---

## Core Philosophy

| Principle | Description | Why it matters |
|-----------|-------------|----------------|
| **Procedural** | Interpretability runs continuously during training, not just after | Catch problems while they're still fixable |
| **Composable** | Mix-and-match analysis modules; no monolithic coupling | Use what you need; skip what you don't |
| **Algorithm-Agnostic** | SGD, Adam, PPO, DPO, distillation—all supported | Works across modern training paradigms |
| **Architecture-Agnostic** | Transformers, CNNs, RNNs, MoE, custom PyTorch | Not locked to GPT-style models |
| **Minimal Overhead** | Target <5% training slowdown; differential compression | Doesn't punish you for using it |
| **Actionable** | Not just observe—intervene in real time when needed | Interpretability with teeth |
| **Unified** | Single API for all tools, all model types | No framework hopping |
| **Headless-capable** | All operations run without UI; tmux keeps training alive | Works on remote servers, HPC clusters, and batch jobs |
| **Dual-mode** | Training AND inference interpretability — not just training | Understand the model before, during, and after training |
| **UI-tiered** | Clean / Moderate / Advanced complexity tiers for different users | Researchers and practitioners get the right interface depth |

---

## Key Differentiators vs Existing Tools

| Capability | This Framework | Closest Existing Tool | Gap |
|------------|---------------|-----------------------|-----|
| Track metrics across full training | ✅ | ❌ None | No tool tracks dynamics over time |
| LLM-based output evaluation during training | ✅ | ❌ None | All eval happens post-hoc today |
| Temporal SAE — feature birth/death tracking | ✅ | SAE Lens (single checkpoint) | Can't see when features emerge |
| Real-time training intervention | ✅ | ❌ None | No circuit breakers exist |
| Automatic checkpoint diffing | ✅ | ❌ None | Manual comparisons only |
| Multi-run comparative dashboard | ✅ | ❌ None | No cross-run interpretability view |
| RL / DPO / distillation support | ✅ | Most tools: N/A | Locked to supervised training |
| True architecture independence | ✅ | nnsight (partial) | Most tools are transformer-only |
| Memory-efficient long-run logging | ✅ | ❌ None | Raw logging is intractable |
| LLM-generated narrative reports | ✅ | ❌ None | Reports are manual today |
| Inference interpretability (no retraining) | ✅ | TransformerLens (post-hoc only) | No unified training+inference tool |
| Integrated evaluation & benchmarking | ✅ | lm-eval (standalone) | Not wired into training loop |
| Prompt engineering & optimization platform | ✅ | ❌ None | No interp-aware prompt optimizer |
| Red-teaming & adversarial campaign runner | ✅ | ❌ None | No checkpoint-level attack campaigns |
| Training session manager (pause/play/restart) | ✅ | ❌ None | Training runs are fire-and-forget |
| System resource management (GPU/CPU/RAM) | ✅ | ❌ None | No interp-aware hardware governor |
| Community plugin marketplace | ✅ | ❌ None | No extensible plugin ecosystem |
| RepE (representation engineering) suite | ✅ | RepE paper code (no framework) | No integrated RepE in any tool |

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│              MODEL TRAINING PROCESS  ·  INFERENCE SESSION        │
│        (any optimizer · any architecture · any task)             │
└──────────────────────────────┬──────────────────────────────────┘
                               │ hooks
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│            UNIFIED INTERPRETABILITY FRAMEWORK                    │
│                                                                   │
│  ┌─ Layer 1: Universal Hook System ──────────────────────────┐  │
│  │  Auto-discover layers · capture activations & gradients   │  │
│  │  Architecture-agnostic · built on nnsight                 │  │
│  └────────────────────────────┬──────────────────────────────┘  │
│                               │                                   │
│  ┌─ Layer 2: Analysis Modules (Composable) ──────────────────┐  │
│  │  EntropyTracker · LogitLensDecoder · GradientFlowMonitor  │  │
│  │  UnembeddedAnalyzer · ParameterDriftTracker               │  │
│  │  CheckpointDiffer · TemporalSAE · CircuitFormationTracker │  │
│  │  InferenceInterp · RepE Suite · Novel Analysis Suite      │  │
│  └────────────────────────────┬──────────────────────────────┘  │
│                               │                                   │
│  ┌─ Layer 3: LLM Judge System ───────────────────────────────┐  │
│  │  Safety · Quality · Alignment · Custom criteria           │  │
│  │  Multi-judge consensus · Async evaluation · Audit trail   │  │
│  └────────────────────────────┬──────────────────────────────┘  │
│                               │                                   │
│  ┌─ Layer 4: Storage & Logging ──────────────────────────────┐  │
│  │  Differential compression · Importance sampling           │  │
│  │  3-tier hierarchy (RAM → Disk → Archive)                  │  │
│  └────────────────────────────┬──────────────────────────────┘  │
│                               │                                   │
│  ┌─ Layer 5: Intervention System ────────────────────────────┐  │
│  │  Circuit breakers · Dynamic regularization                │  │
│  │  Curriculum adjustment · Safety steering                  │  │
│  └────────────────────────────┬──────────────────────────────┘  │
│                               │                                   │
│  ┌─ Layer 6: Analysis & Visualization ───────────────────────┐  │
│  │  Comparative dashboards · Pattern mining · Causal graphs  │  │
│  │  Explainability reports · W&B / MLflow / TensorBoard      │  │
│  └────────────────────────────┬──────────────────────────────┘  │
│                               │                                   │
│  ┌─ Layer 7: Evaluation & Benchmarking ──────────────────────┐  │
│  │  MMLU · GSM8K · HumanEval · custom benchmark suites       │  │
│  │  Prompt engineering platform · Red-teaming campaigns      │  │
│  └────────────────────────────┬──────────────────────────────┘  │
│                               │                                   │
│  ┌─ Layer 8: Session Manager ────────────────────────────────┐  │
│  │  tmux-based session persistence · pause / play / restart  │  │
│  │  System resource monitor · Hardware profiling             │  │
│  └────────────────────────────┬──────────────────────────────┘  │
│                               │                                   │
│  ┌─ Layer 9: Plugin System ──────────────────────────────────┐  │
│  │  Community plugin marketplace · Paper replication templates│  │
│  │  Plugin SDK · Sandboxed execution                         │  │
│  └───────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Section Summaries

### [01 · Training Dynamics Tracker](./01-training-dynamics.md)
Continuously monitors per-layer evolution during training. Tracks **activation entropy** (detects representation collapse), **logit lens decoding** (what does each layer "predict" at each step), **unembedded space geometry** (rank, isotropy, sparsity), **gradient flow** (vanishing/exploding detection per layer), **parameter drift** (which layers change most), and **checkpoint diffing** (automated what-changed reports between consecutive saves).

**Key deliverable:** A layer × step heatmap of any metric; anomaly alerts with sketch annotations.

---

### [02 · LLM Judge System](./02-llm-judge.md)
Uses one or more LLMs to **automatically evaluate model outputs** against configurable criteria—during training and inference. Supports built-in rubrics (`safety_default`, `quality_default`, `alignment_3h`) and custom YAML/JSON criteria with few-shot examples. Multi-judge consensus via majority vote, weighted average, or unanimity. Output is structured JSON with scores, rationales, and improvement suggestions.

**Key deliverable:** Safety audit log; real-time score timeline; configurable alert thresholds.

---

### [03 · Procedural Feature Discovery](./03-feature-discovery.md)
Trains sparse autoencoders at **multiple training checkpoints** to capture the full feature lifecycle. Detects feature **birth, death, splitting, and merging** across time. Tracks individual neuron specialization (polysemantic → monosemantic transitions, dead neuron recycling). Identifies when specific circuits (induction heads, factual recall, name movers) crystallize.

**Key deliverable:** Feature birth/death timeline; circuit formation event log with confidence scores.

---

### [04 · Cross-Architecture Support](./04-architecture-support.md)
Works with **any PyTorch model**—not just transformers. Auto-discovers hookable layers via module type classification. Provides architecture-specific adapters (Transformer, CNN, RNN) with graceful degradation for unsupported ops. Enables remote execution on large models via NDIF without local GPU.

**Key deliverable:** Universal hook system; auto-discovered layer map; feature support matrix per architecture.

---

### [05 · Memory-Efficient Logging](./05-storage-logging.md)
Targets **<1 GB storage for a full 100K-step training run** via: differential compression (store deltas, not full state), importance sampling (dense logging during rapid change, sparse during stability), metric summarization (statistics not raw tensors, ~21,000× compression), and a 3-tier retention hierarchy (RAM for last 100 steps, disk for last 1K, archive for milestones).

**Key deliverable:** Pluggable storage backends (local, S3, W&B, MLflow); adaptive logging rate triggers.

---

### [06 · Real-Time Intervention System](./06-intervention-system.md)
Acts on interpretability signals **during** training. Circuit breakers can pause or stop a run when dangerous patterns emerge (gradient explosion, entropy collapse, judge safety score threshold). Dynamic regularization auto-adjusts dropout, LR, and weight decay per layer health. Safety steering suppresses toxic feature activations via SAE-guided activation patching. All interventions are logged and bounded by safety constraints.

**Key deliverable:** Configurable rule-based circuit breakers; intervention audit log; human-in-the-loop approval flow.

---

### [07 · Comparative Run Analysis](./07-comparative-analysis.md)
Compares interpretability metrics across **N parallel or sequential training runs**. Quantifies hyperparameter impact (does LR affect induction head formation timing?). Provides rigorous A/B testing with non-parametric stats, effect sizes, and multiple-testing correction. Automates ablation study tables. Mines frequent patterns and sequences across runs.

**Key deliverable:** Multi-run metric overlay charts; ablation summary tables; LLM-generated comparison narratives.

---

### [08 · Unified Analysis Interface](./08-unified-interface.md)
A single, consistent API requiring **3–5 lines of code** to enable full tracking. Integrates with HuggingFace Trainer, PyTorch Lightning, and custom loops. All modules implement a common protocol (`on_step_begin`, `on_forward`, `on_backward`, `on_step_end`, `on_checkpoint`), allowing user-defined custom modules. Includes a CLI, composable presets, and a publish/subscribe event system for inter-module communication.

**Key deliverable:** `InterpretabilityTracker` class; 5 preset configs; HF/Lightning callbacks.

---

### [09 · Explainability Export](./09-explainability-export.md)
Transforms raw logs into human-readable artifacts: **Training Summary Reports** (auto-generated markdown/PDF), **Safety Audit Logs** (structured JSON + timestamped record), **Layer Health Cards** (per-layer diagnostics with anomaly flags), **Circuit Discovery Timelines** (interactive HTML), and **Comparative Analysis Reports**. LLM-generated narrative summaries explain quantitative findings in plain language for different audiences (researcher, safety team, ML engineer).

**Key deliverable:** 7 output formats; W&B/MLflow/TensorBoard export; model card generator.

---

### [10 · Integration Matrix](./10-integration-matrix.md)
Maps every major existing interpretability tool to its role within the framework. TransformerLens for circuit analysis at checkpoints; nnsight as the core hook infrastructure; SAE Lens for temporal feature extraction; Captum for attribution; BertViz for visualization; CRL for adaptive steering. Defines dependency tiers (required vs optional) and graceful degradation when a tool is absent.

**Key deliverable:** Full integration table; novel contributions list (10 capabilities no existing tool provides); `pyproject.toml` dependency spec.

---

### [11 · Pattern Correlation & Causality](./11-pattern-correlation.md)
Moves from observation → correlation → causation → understanding. Implements a **4-stage hybrid pipeline**: (1) exhaustive mathematical discovery (cross-correlation, Granger causality, mutual information), (2) statistical filtering (Bonferroni correction, effect sizes), (3) AI interpretation (LLM clusters findings and generates mechanistic hypotheses), (4) causal validation (ablation experiments, activation patching). Includes a decision tree for choosing the right method by pattern type.

**Key deliverable:** Correlation matrix; discovered sequence patterns; causal DAG export.

---

### [12 · Implementation Roadmap](./12-roadmap.md)
10 phases across 18 months: Foundation → Core Modules → LLM Judge → Temporal Features → Intervention → Comparative Analysis → Production Hardening → Extended Analysis Modules → Platform Features → Community & Ecosystem. Each phase has explicit deliverables with checkboxes and measurable validation criteria. Five milestone releases: Alpha (Phase 2), Beta (Phase 4), RC (Phase 6), v1.0 (Phase 7), v2.0 (Phase 10).

**Key deliverable:** Checkbox-driven phase plan; validation criteria per phase; milestone release schedule.

---

### [13 · Technology Stack](./13-tech-stack.md)
Nine pre-configured stacks mapped to use cases: Full Procedural (safety-critical), Mechanistic (circuit research), Production Debugging, Large Model (no GPU), Safety/Alignment, Multi-Architecture, RL/RLHF, Desktop App, and Headless/Server. Each stack lists exact library versions, roles, and hardware requirements. Includes decision tables for LLM judge provider and desktop app shell selection.

**Key deliverable:** 9 stack configs with pinned dependencies; use-case selector table; desktop shell comparison.

---

### [14 · Inference Interpretability](./14-inference-interp.md)
Applies the full interpretability toolkit to **deployed model inference** without retraining. Modules: `LogitLens` (layer-wise predictions on arbitrary prompts), `ActivationPatcher` (causal tracing at inference), `AttentionAnalyzer` (attention pattern visualization per query), `InferenceSteerer` (real-time activation steering during generation). Shares the same hook infrastructure as training-time analysis.

**Key deliverable:** `InferenceInterp` session class; prompt-level activation explorer; steering API for inference.

---

### [15 · Evaluation & Benchmarking](./15-evaluation.md)
Integrates **standardized benchmark evaluation** directly into the training loop and checkpoint analysis pipeline. Supports MMLU, GSM8K, HumanEval, TruthfulQA, and custom task suites via EleutherAI lm-evaluation-harness. Benchmark runs are scheduled at configurable checkpoint intervals and results are stored alongside interpretability metrics for correlation analysis.

**Key deliverable:** `BenchmarkRunner` class; benchmark-vs-training-step plots; automatic capability regression alerts.

---

### [16 · Prompt Engineering Platform](./16-prompt-engineering.md)
An interp-aware **prompt optimization and management** platform. Tracks which prompt formulations activate which internal representations. Includes a frontier prompt library, template management, and an LLM-assisted optimizer that iterates prompts against user-specified criteria. Pairs with the LLM Judge to score prompt effectiveness.

**Key deliverable:** Prompt optimizer with interpretability feedback; frontier prompt library; template CRUD API.

---

### [17 · Red-Teaming & Adversarial Analysis](./17-red-teaming.md)
Systematic **adversarial probing** of model checkpoints across training. Maintains a jailbreak and adversarial prompt library. Runs automated red-team campaigns on each checkpoint to track how safety-relevant capabilities evolve during training. Outputs per-checkpoint vulnerability timelines and flags regressions.

**Key deliverable:** `RedTeamCampaign` runner; jailbreak library; per-checkpoint vulnerability dashboard.

---

### [18 · Training Session Manager](./18-session-manager.md)
Manages **long-running training sessions** with reliability and control. Uses tmux (via libtmux) to keep training alive across SSH disconnects. Exposes pause / play / restart controls that integrate with the Intervention System. Tracks session metadata (start time, GPU hours, cost estimate) and supports graceful checkpoint-on-pause.

**Key deliverable:** `SessionManager` class; tmux integration; pause/play/restart API; session metadata dashboard.

---

### [19 · System Resource Manager](./19-resource-manager.md)
Monitors and governs **hardware resource usage** during training. Tracks GPU utilization, memory, CPU, and I/O in real time via pynvml and psutil. Integrates with unsloth for training efficiency optimization. Alerts when resource thresholds are exceeded and can trigger interventions (e.g., reduce batch size, pause data prefetch). Supports multi-GPU and multi-node visibility.

**Key deliverable:** `ResourceMonitor` module; GPU/CPU/RAM dashboard panel; unsloth integration guide.

---

## Minimal Example (Target API)

```python
from proceduralinterp import InterpretabilityTracker
from proceduralinterp.modules import (
    EntropyTracker, LogitLensDecoder,
    LLMJudge, CircuitBreaker,
    RepEProbe, BenchmarkRunner,
)
from proceduralinterp.session import SessionManager
from proceduralinterp.inference import InferenceInterp

# Session manager keeps training alive across SSH disconnects (tmux)
session = SessionManager(run_id="run_042", tmux_session="training")

tracker = InterpretabilityTracker(model, run_id="run_042", session=session)
tracker.add_modules([
    EntropyTracker(layers="all", freq=10),
    LogitLensDecoder(every_n_steps=100),
    LLMJudge(criteria="safety_default", every_n_steps=500),
    CircuitBreaker(rules="default"),
    RepEProbe(concepts=["honesty", "toxicity"], every_n_steps=200),
    BenchmarkRunner(tasks=["mmlu", "gsm8k"], every_n_checkpoints=5),
])

# Works with any training loop; session survives SSH disconnect
for batch in dataloader:
    loss = train_step(batch)
    tracker.step(loss=loss)    # interpretability runs automatically

report = tracker.export_report(format="pdf", audience="safety_team")

# Inference interpretability — no retraining needed
interp = InferenceInterp(model)
trace = interp.logit_lens("The Eiffel Tower is located in")
patch = interp.activation_patch(prompt, source_token=3, target_layer=8)
```

---

## Progress Tracker

> Updated manually — check off items as work progresses.

### Phase 1 · Foundation
| Task | Status | Notes |
|------|--------|-------|
| Universal hook system (nnsight wrapper) | `[ ] todo` | |
| Auto-discovery of PyTorch layers | `[ ] todo` | |
| Basic activation + gradient capture | `[ ] todo` | |
| `InterpretabilityTracker` minimal class | `[ ] todo` | |
| Local disk storage backend | `[ ] todo` | |
| HuggingFace Trainer callback | `[ ] todo` | |
| Unit tests (>70% coverage) | `[ ] todo` | |

### Phase 2 · Core Analysis Modules
| Task | Status | Notes |
|------|--------|-------|
| `EntropyTracker` | `[ ] todo` | |
| `LogitLensDecoder` | `[ ] todo` | |
| `UnembeddedAnalyzer` | `[ ] todo` | |
| `GradientFlowMonitor` + alerts | `[ ] todo` | |
| `ParameterDriftTracker` | `[ ] todo` | |
| `CheckpointDiffer` | `[ ] todo` | |
| TransformerLens integration | `[ ] todo` | |
| TunedLens integration | `[ ] todo` | |

### Phase 3 · LLM Judge
| Task | Status | Notes |
|------|--------|-------|
| `LLMJudge` class + Anthropic API | `[ ] todo` | |
| Built-in criteria templates (safety, quality, alignment) | `[ ] todo` | |
| Custom YAML/JSON criteria | `[ ] todo` | |
| Multi-judge consensus mechanism | `[ ] todo` | |
| Async execution mode | `[ ] todo` | |
| Slack / email alert integration | `[ ] todo` | |

### Phase 4 · Temporal Feature Discovery
| Task | Status | Notes |
|------|--------|-------|
| `TemporalSAE` multi-checkpoint trainer | `[ ] todo` | |
| Cross-checkpoint feature matching | `[ ] todo` | |
| Feature event detection (birth/death/split/merge) | `[ ] todo` | |
| `CircuitFormationTracker` | `[ ] todo` | |
| `NeuronSpecializationTracker` | `[ ] todo` | |
| Circuit timeline HTML export | `[ ] todo` | |

### Phase 5 · Real-Time Intervention
| Task | Status | Notes |
|------|--------|-------|
| `CircuitBreaker` with rule engine | `[ ] todo` | |
| `DynamicRegularizer` | `[ ] todo` | |
| `SafetySteerer` (SAE-based) | `[ ] todo` | |
| `CurriculumManager` | `[ ] todo` | |
| Intervention audit log | `[ ] todo` | |
| Human-in-the-loop approval flow | `[ ] todo` | |

### Phase 6 · Comparative Analysis
| Task | Status | Notes |
|------|--------|-------|
| Multi-run `ComparisonDashboard` | `[ ] todo` | |
| `HyperparamImpactAnalyzer` | `[ ] todo` | |
| `ABTest` with statistical tests | `[ ] todo` | |
| `AblationStudy` automation | `[ ] todo` | |
| `PatternMiner` (PrefixSpan) | `[ ] todo` | |
| W&B / MLflow export | `[ ] todo` | |

### Phase 7 · Production
| Task | Status | Notes |
|------|--------|-------|
| API documentation (Sphinx) | `[ ] todo` | |
| Tutorial notebooks (5+) | `[ ] todo` | |
| DDP / FSDP compatibility | `[ ] todo` | |
| Performance optimization (<2% overhead) | `[ ] todo` | |
| Test suite (>90% coverage) | `[ ] todo` | |
| PyPI package release | `[ ] todo` | |

### Phase 8 · Extended Analysis Modules
| Task | Status | Notes |
|------|--------|-------|
| Novel analysis suite (gradient 3D, weight update analyzer, token geometry) | `[ ] todo` | |
| Layer norm / curse of depth analysis | `[ ] todo` | |
| Induction head detector | `[ ] todo` | |
| Freeze manager (selective layer freezing) | `[ ] todo` | |
| Inference interpretability suite (`InferenceInterp`) | `[ ] todo` | |
| Logit lens at inference | `[ ] todo` | |
| Activation patching at inference | `[ ] todo` | |
| Attention pattern explorer at inference | `[ ] todo` | |
| Inference-time steering | `[ ] todo` | |
| RepE suite (`RepEProbe`, concept directions, linear/nonlinear probes, TCAV) | `[ ] todo` | |
| Desktop app shell (Pywebview integration) | `[ ] todo` | |
| 3-tier UI (Clean / Moderate / Advanced) | `[ ] todo` | |

### Phase 9 · Platform Features
| Task | Status | Notes |
|------|--------|-------|
| Evaluation & benchmarking system (`BenchmarkRunner`) | `[ ] todo` | |
| MMLU, GSM8K, HumanEval, TruthfulQA integration | `[ ] todo` | |
| Prompt engineering platform (optimizer, frontier library, templates) | `[ ] todo` | |
| Red-teaming & adversarial analysis (`RedTeamCampaign`) | `[ ] todo` | |
| Jailbreak library with checkpoint-level campaigns | `[ ] todo` | |
| Training session manager (`SessionManager`, tmux/libtmux) | `[ ] todo` | |
| Pause / play / restart training controls | `[ ] todo` | |
| System resource manager (`ResourceMonitor`) | `[ ] todo` | |
| Hardware profiling (GPU, CPU, RAM via pynvml + psutil) | `[ ] todo` | |
| Unsloth integration for training efficiency | `[ ] todo` | |

### Phase 10 · Community & Ecosystem
| Task | Status | Notes |
|------|--------|-------|
| Community plugin system (Plugin SDK) | `[ ] todo` | |
| Plugin marketplace / catalog | `[ ] todo` | |
| Sandboxed plugin execution | `[ ] todo` | |
| PyPI library v2.0 release | `[ ] todo` | |
| Full documentation site | `[ ] todo` | |
| Paper plugin templates (10+ major interp papers) | `[ ] todo` | |

---

### Design Docs & GUI
| Artifact | Status | File |
|----------|--------|------|
| Overview (this file) | `[~] in progress` | `system-design/00-overview.md` |
| Training Dynamics spec | `[~] draft` | `system-design/01-training-dynamics.md` |
| LLM Judge spec | `[~] draft` | `system-design/02-llm-judge.md` |
| Feature Discovery spec | `[~] draft` | `system-design/03-feature-discovery.md` |
| Architecture Support spec | `[~] draft` | `system-design/04-architecture-support.md` |
| Storage & Logging spec | `[~] draft` | `system-design/05-storage-logging.md` |
| Intervention System spec | `[~] draft` | `system-design/06-intervention-system.md` |
| Comparative Analysis spec | `[~] draft` | `system-design/07-comparative-analysis.md` |
| Unified Interface spec | `[~] draft` | `system-design/08-unified-interface.md` |
| Explainability Export spec | `[~] draft` | `system-design/09-explainability-export.md` |
| Integration Matrix | `[~] draft` | `system-design/10-integration-matrix.md` |
| Pattern Correlation spec | `[~] draft` | `system-design/11-pattern-correlation.md` |
| Implementation Roadmap | `[~] draft` | `system-design/12-roadmap.md` |
| Tech Stack | `[~] draft` | `system-design/13-tech-stack.md` |
| Minimal mock UI | `[x] done` | `mockui/index.html` |
| Full dashboard mock UI | `[x] done` | `mockui/dashboard.html` |

---

### Milestone Status

| Milestone | Target | Status | Criteria |
|-----------|--------|--------|----------|
| **Alpha** | End Phase 2 | `[ ]` | Works on 3 architectures; basic analysis modules |
| **Beta** | End Phase 4 | `[ ]` | Full analysis + LLM judge + temporal feature discovery |
| **RC** | End Phase 6 | `[ ]` | All features; comparative analysis; integration tests |
| **v1.0** | End Phase 7 | `[ ]` | Production-ready; documented; PyPI published |
| **v2.0** | End Phase 10 | `[ ]` | Desktop app; inference interp; eval; red-team; plugins; community |

---

## Open Questions (Consolidated)

> Cross-cutting questions that span multiple sections. Section-specific questions live in their respective files.

- [ ] **DDP / FSDP hooks** — how to synchronize tracker state across GPU workers? (§01, §04, §06)
- [ ] **Storage budget** — what's the acceptable overhead per 100K-step run? (suggest: 1 GB) (§05)
- [ ] **Judge latency** — synchronous vs async buffered; how far can judgment lag behind training? (§02, §06)
- [ ] **Tracker config versioning** — how to guarantee reproducibility when module configs change? (§08)
- [ ] **`torch.compile` compatibility** — are hooks stripped by compilation? (§04)
- [ ] **JAX / Flax** — out of scope for v1.0? nnsight is PyTorch-only. (§04)
- [ ] **Intervention safety** — how to prevent an intervention cascade (each fix triggering another)? (§06)
- [ ] **Package name** — `proceduralinterp` · `interptrack` · `lenslab` · other? (§08)
- [ ] **Local judge model** — minimum hardware spec for offline judge (7B quantized on 24 GB VRAM)? (§02, §13)
- [ ] **Public paper** — timing: after Phase 4 (beta) or after Phase 6 (RC)? (§12)
- [ ] **Headless mode** — what is the minimal interface for fully headless (no terminal UI) operation? Should there be a REST API for remote control? (§18)
- [ ] **tmux dependency** — tmux is Linux/Mac only; what's the Windows equivalent for session persistence? (§18)
- [ ] **Desktop app** — Pywebview vs Electron vs Tauri: which shell to commit to in Phase 8? See tech stack comparison table. (§13)
- [ ] **UI tier system** — how are tiers (Clean / Moderate / Advanced) persisted and switched? Per-user profile, URL param, or local storage? (§00)

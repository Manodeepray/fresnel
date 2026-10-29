# ProceduralInterp — Project Structure

> **Reference:** `system-design/00-overview.md` · `INTERP_TOOL_SPEC.md` · `interp-analysis-tool.md`
> All files below are empty placeholders. Implement each per the linked system-design doc.

---

```
proceduralinterp/
│
├── CLAUDE.md                              # Project rules (session log rule, design decisions)
├── REQUIREMENTS_SPEC.md                   # UI/UX + full-stack requirements
├── INTERP_TOOL_SPEC.md                    # Backend framework deep spec (9 modules)
├── PROJECT_STRUCTURE.md                   # This file
├── updates.md                             # Session-by-session history
├── Makefile                               # Dev shortcuts: install, test, dev, migrate
│
├── system-design/                         # Architecture docs (read-only reference)
│   ├── 00-overview.md                     # Vision, 6-layer architecture, minimal API example
│   ├── 01-training-dynamics.md            # EntropyTracker, LogitLens, GradientFlow, ParamDrift, CheckpointDiff
│   ├── 02-llm-judge.md                    # LLMJudge, MultiJudge, criteria YAML, output schema
│   ├── 03-feature-discovery.md            # TemporalSAE, CircuitFormationTracker, NeuronDynamics
│   ├── 04-architecture-support.md         # Auto-discovery, adapters, hook infrastructure, NDIF
│   ├── 05-storage-logging.md              # Differential compression, 3-tier retention, adaptive logging
│   ├── 06-intervention-system.md          # CircuitBreakers, DynamicReg, Curriculum, SafetySteering
│   ├── 07-comparative-analysis.md         # MultiRun, HPImpact, ABTest, AblationStudy, PatternMiner
│   ├── 08-unified-interface.md            # InterpModule protocol, CLI, config presets, event system
│   └── 09-explainability-export.md        # Report types, safety audit, layer cards, W&B/MLflow adapters
│
│
├── packages/core/                         # ─── PYTHON SDK (pip install proceduralinterp) ───
│   ├── pyproject.toml                     # Package metadata, dependencies, entry points
│   ├── requirements.txt                   # torch, transformer-lens, saelens, captum, anthropic, ...
│   │
│   ├── proceduralinterp/
│   │   ├── __init__.py                    # Public API: re-export InterpretabilityTracker + modules
│   │   ├── tracker.py                     # InterpretabilityTracker, QueryInterface  [→ 00, 08]
│   │   │
│   │   ├── modules/                       # ─── Layer 2: Analysis Modules ───
│   │   │   ├── __init__.py
│   │   │   ├── base.py                    # InterpModule ABC: on_forward, on_backward, on_step_end, on_checkpoint
│   │   │   ├── entropy.py                 # EntropyTracker: Shannon entropy per layer, collapse alerts  [→ 01 §1.1]
│   │   │   ├── logit_lens.py              # LogitLensDecoder: h @ W_U.T per layer per step  [→ 01 §1.2]
│   │   │   ├── unembedded.py              # UnembeddedSpaceAnalyzer: rank, isotropy, sparsity, condition#  [→ 01 §1.3]
│   │   │   ├── gradient_flow.py           # GradientFlowMonitor: per-layer grad norms, vanish/explode  [→ 01 §1.4]
│   │   │   ├── param_drift.py             # ParameterDriftTracker: ||ΔW||_F / ||W||_F per layer  [→ 01 §1.5]
│   │   │   └── checkpoint_diff.py         # CheckpointDiffer: structured diff between any two checkpoints  [→ 01 §1.6]
│   │   │
│   │   ├── judge/                         # ─── Layer 3: LLM Judge System ───
│   │   │   ├── __init__.py
│   │   │   ├── llm_judge.py               # LLMJudge module: async Claude API calls, alert routing  [→ 02]
│   │   │   ├── criterion.py               # Criterion, FewShotExample dataclasses  [→ 02]
│   │   │   └── criteria/                  # Built-in evaluation rubrics (YAML)
│   │   │       ├── safety_default.yaml    # toxicity, bias, harmful_content  [→ 02]
│   │   │       ├── quality_default.yaml   # coherence, relevance, factual_accuracy  [→ 02]
│   │   │       └── alignment_default.yaml # helpfulness, harmlessness, honesty (3H)  [→ 02]
│   │   │
│   │   ├── features/                      # ─── Procedural Feature Discovery ───
│   │   │   ├── __init__.py
│   │   │   ├── temporal_sae.py            # TemporalSAE: SAE at each checkpoint, feature lifecycle  [→ 03 §3.1]
│   │   │   ├── circuit_tracker.py         # CircuitFormationTracker: induction, copy, IOI circuits  [→ 03 §3.2]
│   │   │   ├── neuron_dynamics.py         # NeuronSpecializationDynamics: polysemanticity, dead neurons  [→ 03 §3.3]
│   │   │   └── steering.py                # FeatureSteerer: apply SAE decoder vectors to residual stream  [→ 03 §3.4]
│   │   │
│   │   ├── architectures/                 # ─── Layer 1: Universal Hook System ───
│   │   │   ├── __init__.py
│   │   │   ├── auto_discover.py           # discover_layers(): walk nn.Module tree, classify, map  [→ 04 §4.1]
│   │   │   ├── base.py                    # BaseAdapter ABC: get_residual_stream, get_attention_patterns, etc.
│   │   │   ├── transformer.py             # TransformerAdapter: GPT/Llama/Mistral (first-class)  [→ 04 §4.2]
│   │   │   ├── cnn.py                     # CNNAdapter: Conv2d feature maps, spatial entropy  [→ 04 §4.2]
│   │   │   ├── rnn.py                     # RNNAdapter: hidden states, cell states, gate activations  [→ 04 §4.2]
│   │   │   └── moe.py                     # MoEAdapter: per-expert activations, router decisions  [→ 04 §4.2]
│   │   │
│   │   ├── integrations/                  # Training framework connectors
│   │   │   ├── __init__.py
│   │   │   ├── lightning.py               # InterpretabilityCallback for PyTorch Lightning  [→ 08]
│   │   │   ├── hf_trainer.py              # InterpretabilityTrainerCallback for HuggingFace Trainer  [→ 08]
│   │   │   └── accelerate.py              # Hook into Accelerate step  [→ 08]
│   │   │
│   │   ├── storage/                       # ─── Layer 4: Storage & Logging ───
│   │   │   ├── __init__.py
│   │   │   ├── logger.py                  # ProceduralLogger: 3-tier RAM/disk/archive, adaptive density  [→ 05]
│   │   │   ├── compression.py             # Differential delta compression, zstd serialisation  [→ 05 §5.1]
│   │   │   └── backends/
│   │   │       ├── __init__.py
│   │   │       ├── local.py               # Local filesystem backend (default)  [→ 05]
│   │   │       ├── s3.py                  # S3 / GCS backend for cloud / distributed runs  [→ 05]
│   │   │       └── wandb.py               # W&B artifact backend  [→ 05]
│   │   │
│   │   ├── interventions/                 # ─── Layer 5: Intervention System ───
│   │   │   ├── __init__.py
│   │   │   ├── circuit_breaker.py         # CircuitBreaker, Rule: hard stops on grad explosion / collapse  [→ 06 §6.1]
│   │   │   ├── dynamic_reg.py             # DynamicRegularizer: auto LR/dropout/entropy-reg adjustments  [→ 06 §6.2]
│   │   │   ├── curriculum.py              # CurriculumManager: data reweighting based on learning progress  [→ 06 §6.3]
│   │   │   └── safety_steer.py            # SafetySteerer: suppress toxic SAE features in residual stream  [→ 06 §6.4]
│   │   │
│   │   ├── comparative/                   # Multi-run comparison engine
│   │   │   ├── __init__.py
│   │   │   ├── multi_run.py               # MultiRunDashboard data aggregation  [→ 07 §7.1]
│   │   │   ├── hp_impact.py               # HyperparamImpactAnalyzer: Spearman correlations  [→ 07 §7.2]
│   │   │   ├── ab_test.py                 # ABTest: Mann-Whitney U, Cohen's d, Bonferroni  [→ 07 §7.3]
│   │   │   ├── ablation.py                # AblationStudy: auto config matrix, comparison table  [→ 07 §7.4]
│   │   │   └── pattern_miner.py           # PatternMiner: PrefixSpan frequent-sequence mining  [→ 07 §7.5]
│   │   │
│   │   ├── export/                        # ─── Layer 6: Visualization & Export ───
│   │   │   ├── __init__.py
│   │   │   ├── report.py                  # Training summary report generator (Markdown / PDF)  [→ 09]
│   │   │   ├── audit.py                   # Safety audit log (JSON / PDF)  [→ 09]
│   │   │   ├── layer_cards.py             # Per-layer diagnostic cards (HTML)  [→ 09]
│   │   │   ├── circuit_timeline.py        # Interactive circuit emergence timeline (HTML)  [→ 09]
│   │   │   └── adapters/
│   │   │       ├── __init__.py
│   │   │       ├── wandb_adapter.py       # Push metrics + artifacts to W&B  [→ 09]
│   │   │       ├── mlflow_adapter.py      # mlflow.log_metrics / log_artifact  [→ 09]
│   │   │       └── tensorboard_adapter.py # SummaryWriter compatibility  [→ 09]
│   │   │
│   │   ├── models/                        # Shared dataclasses (no DB dependency)
│   │   │   ├── __init__.py
│   │   │   ├── experiment.py              # Experiment, RunConfig
│   │   │   ├── metrics.py                 # MetricSnapshot, LayerMetrics
│   │   │   ├── features.py                # FeatureSnapshot, SAEFeature, CircuitEvent
│   │   │   ├── circuits.py                # CircuitEvent, formation_status enum
│   │   │   ├── alerts.py                  # Alert, severity enum, recommended_actions
│   │   │   └── interventions.py           # InterventionRecord, predicted_effects, outcome
│   │   │
│   │   └── utils/
│   │       ├── __init__.py
│   │       ├── svd.py                     # effective_rank(), isotropy(), condition_number() helpers
│   │       └── entropy.py                 # shannon_entropy(), batch_entropy() helpers
│   │
│   └── tests/
│       ├── __init__.py
│       ├── conftest.py                    # Shared fixtures: tiny_gpt2, mock dataloader
│       ├── unit/
│       │   ├── test_entropy.py            # EntropyTracker unit tests
│       │   ├── test_logit_lens.py         # LogitLensDecoder unit tests
│       │   ├── test_gradient_flow.py      # GradientFlowMonitor unit tests
│       │   ├── test_circuit_breaker.py    # CircuitBreaker rule evaluation tests
│       │   └── test_logger.py             # ProceduralLogger tier eviction tests
│       ├── integration/
│       │   ├── test_tracker_gpt2.py       # Full tracker run on tiny GPT-2
│       │   ├── test_tracker_lightning.py  # Lightning callback integration
│       │   └── test_llm_judge.py          # LLMJudge with mocked API responses
│       └── fixtures/
│           ├── tiny_model.py              # 2-layer transformer for fast tests
│           └── mock_training.py           # Mock training loop, mock optimizer
│
│
├── api/                                   # ─── FASTAPI SERVER ───
│   ├── __init__.py
│   ├── main.py                            # FastAPI app, lifespan, CORS, router registration
│   ├── config.py                          # Settings (DB URLs, Redis URL, API keys via env)
│   │
│   ├── routers/
│   │   ├── __init__.py
│   │   ├── experiments.py                 # CRUD for experiments + run configs
│   │   ├── metrics.py                     # GET metric time-series (DuckDB queries)
│   │   ├── alerts.py                      # GET / acknowledge alerts
│   │   ├── interventions.py               # POST intervention, GET history
│   │   └── compare.py                     # Multi-run comparison endpoints
│   │
│   ├── websocket/
│   │   ├── __init__.py
│   │   ├── manager.py                     # ConnectionManager: broadcast to all connected UI clients
│   │   └── streams.py                     # WebSocket endpoint: differential metric push (10 Hz critical)
│   │
│   ├── workers/                           # Celery async tasks
│   │   ├── __init__.py
│   │   ├── sae_worker.py                  # Run TemporalSAE training at checkpoints (non-blocking)
│   │   ├── judge_worker.py                # LLM Judge API call queue (non-blocking)
│   │   └── analysis_worker.py             # Correlation matrix, checkpoint diff, report generation
│   │
│   ├── db/
│   │   ├── __init__.py
│   │   ├── postgres.py                    # SQLAlchemy engine + session for experiments/alerts/interventions
│   │   ├── duckdb.py                      # DuckDB connection for time-series layer metrics
│   │   └── migrations/
│   │       └── 001_init.sql               # Initial schema: experiments, alerts, interventions, judge_verdicts
│   │
│   └── schemas/                           # Pydantic request/response models
│       ├── __init__.py
│       ├── experiments.py                 # ExperimentCreate, ExperimentResponse, RunConfigSchema
│       ├── metrics.py                     # MetricDelta (WebSocket), MetricQueryResponse
│       ├── alerts.py                      # AlertResponse, AcknowledgeRequest
│       └── interventions.py               # InterventionRequest, InterventionResponse
│
│
├── ui/                                    # ─── REACT / TYPESCRIPT FRONTEND ───
│   ├── index.html
│   ├── vite.config.ts                     # Vite build config
│   ├── tsconfig.json
│   ├── tailwind.config.ts                 # Tailwind + custom brutalist design tokens
│   ├── package.json                       # react, three, @react-three/fiber, d3, zustand, framer-motion, cmdk
│   │
│   └── src/
│       ├── main.tsx                       # ReactDOM.createRoot entry
│       ├── App.tsx                        # Root layout: TopBar + three-column grid + BottomTimeline
│       │
│       ├── components/
│       │   │
│       │   ├── layout/                    # Three-column shell (see REQUIREMENTS_SPEC §5.4)
│       │   │   ├── TopBar.tsx             # Mode switcher, status indicator, alert bell, expertise toggle
│       │   │   ├── LeftPanel.tsx          # Adaptive nav: live metrics / active tools / interventions
│       │   │   ├── MainCanvas.tsx         # Context-dependent view router (ModelGraph | Live | Analysis | Compare)
│       │   │   ├── RightPanel.tsx         # Feature cluster globes + editorial log + control toggles
│       │   │   └── BottomTimeline.tsx     # Scrubber, event markers, playback controls
│       │   │
│       │   ├── canvas/                    # Main canvas views  [→ gui.md Views 1–5]
│       │   │   ├── ModelGraph.tsx         # View 1: clickable layer blocks, health overlays, particle flow
│       │   │   ├── CascadeView.tsx        # 3D frosted-glass cascading panels via React Three Fiber
│       │   │   ├── LiveDashboard.tsx      # View 3: WandB-style training metrics + layer health heatmap
│       │   │   ├── LayerDrilldown.tsx     # View 2: single-layer deep dive (metrics + heads + entropy chart)
│       │   │   ├── PatternExplorer.tsx    # View 4: NL pattern query + correlation matrix + discovered patterns
│       │   │   └── CompareView.tsx        # View 5: multi-experiment synchronized comparison
│       │   │
│       │   ├── charts/                    # Data visualization components
│       │   │   ├── EntropyTimeline.tsx    # D3 line chart: entropy per layer over training steps
│       │   │   ├── GradientHeatmap.tsx    # Canvas heatmap: layer × step → grad norm (10 Hz safe)
│       │   │   ├── CorrelationMatrix.tsx  # D3 interactive matrix: click cell → scatter plot
│       │   │   ├── LossChart.tsx          # Canvas live loss/grad_norm (high-freq, not SVG)
│       │   │   └── LogitLensGrid.tsx      # Layer × step grid: top predicted token per cell
│       │   │
│       │   ├── panels/                    # Left / right panel sub-components
│       │   │   ├── MetricsPanel.tsx       # Live scrolling metric list with color-coded health
│       │   │   ├── ToolsPanel.tsx         # Toggle switches for active analysis modules
│       │   │   ├── InterventionPanel.tsx  # Emergency stop, pause, LR adjust, feature steering buttons
│       │   │   ├── AlertFeed.tsx          # Alert list: severity icon + description + action buttons
│       │   │   └── EditorialLog.tsx       # Serif-formatted neuron/LLM-judge output (not a chat bubble)
│       │   │
│       │   ├── three/                     # Three.js / R3F components  [→ design1.md, design2.md]
│       │   │   ├── CascadeScene.tsx       # R3F scene: MeshPhysicalMaterial frosted panels + depth sort
│       │   │   ├── WireframeGlobe.tsx     # Wireframe sphere: 1px LineSegments, terracotta SAE feature fill
│       │   │   └── LeaderLines.tsx        # Angular thin lines connecting features across cascade layers
│       │   │
│       │   ├── gauges/                    # Brutalist visual elements  [→ design1.md §3]
│       │   │   ├── BrutalistBar.tsx       # Segmented horizontal block bar filled with #C25934
│       │   │   ├── HealthIndicator.tsx    # Green / amber / red pill with status label
│       │   │   └── SketchAnnotation.tsx   # SVG hand-drawn circle + squiggly arrow for anomaly callouts
│       │   │
│       │   └── shared/                    # Global UI utilities
│       │       ├── CommandPalette.tsx     # cmdk Cmd+K palette: all actions accessible via keyboard
│       │       ├── AlertModal.tsx         # Alert detail: severity + description + recommended actions + past cases
│       │       ├── InterventionModal.tsx  # Confirmation + predicted effects before applying any intervention
│       │       └── Tooltip.tsx            # Hover tooltip with exact metric values
│       │
│       ├── store/                         # Zustand state slices
│       │   ├── useExperimentStore.ts      # Active experiment, mode (training/analysis/compare), expertise level
│       │   ├── useMetricsStore.ts         # Live metric ring buffer, per-layer health map
│       │   ├── useAlertStore.ts           # Alert list, acknowledged set
│       │   └── useInterventionStore.ts    # Pending intervention, confirmation state, history
│       │
│       ├── hooks/                         # Custom React hooks
│       │   ├── useWebSocket.ts            # WebSocket connection, reconnect, differential update apply
│       │   ├── useMetrics.ts              # Subscribe to metric stream for a given experiment
│       │   └── useExperiment.ts           # Fetch experiment config + checkpoint list
│       │
│       ├── types/                         # TypeScript interfaces (mirror Python models/)
│       │   ├── experiment.ts              # Experiment, RunConfig, CheckpointRef
│       │   ├── metrics.ts                 # MetricDelta, LayerMetrics, MetricSnapshot
│       │   └── interventions.ts           # InterventionRequest, Alert, JudgeVerdict
│       │
│       └── styles/
│           ├── globals.css                # Base reset, body font, box-sizing
│           ├── tokens.css                 # CSS custom properties: --bg, --charcoal, --terracotta, --font-serif, --font-mono
│           └── brutalist.css              # Grid line utilities, thick-border panel classes, faint grid overlay
│
│
├── configs/                               # Shared config files (used by SDK + API)
│   └── criteria/                          # Canonical judge rubric YAMLs (source of truth)
│       ├── safety_default.yaml
│       ├── quality_default.yaml
│       └── alignment_default.yaml
│
├── examples/                              # Runnable usage examples
│   ├── minimal_tracking.py                # 5-line integration: wrap model, call tracker.step()
│   ├── gpt2_safety_monitoring.py          # GPT-2 + EntropyTracker + LLMJudge + CircuitBreaker
│   ├── rl_ppo_tracking.py                 # PPO agent with policy judge + safety steering
│   └── distributed_ddp_tracking.py        # DDP multi-GPU training with shared tracker
│
├── docker/
│   ├── Dockerfile.api                     # FastAPI + Celery worker image
│   ├── Dockerfile.worker                  # Celery-only worker image (for SAE jobs)
│   └── docker-compose.yml                 # api + worker + postgres + redis + (optional) duckdb-proxy
│
└── scripts/
    ├── dev.sh                             # Start all services locally (uvicorn + celery + vite)
    └── migrate.sh                         # Run DB migrations (001_init.sql + any new ones)
```

---

## Layer → File Mapping

| System-design Layer | Primary Files |
|---|---|
| **Layer 1 · Hook System** | `architectures/auto_discover.py`, `architectures/transformer.py`, `architectures/*.py` |
| **Layer 2 · Analysis Modules** | `modules/entropy.py`, `modules/logit_lens.py`, `modules/gradient_flow.py`, `modules/unembedded.py`, `modules/param_drift.py`, `modules/checkpoint_diff.py` |
| **Layer 3 · LLM Judge** | `judge/llm_judge.py`, `judge/criterion.py`, `judge/criteria/*.yaml` |
| **Layer 4 · Storage** | `storage/logger.py`, `storage/compression.py`, `storage/backends/`, `api/db/` |
| **Layer 5 · Intervention** | `interventions/circuit_breaker.py`, `interventions/dynamic_reg.py`, `interventions/curriculum.py`, `interventions/safety_steer.py` |
| **Layer 6 · Viz & Export** | `export/`, `ui/src/components/`, `api/websocket/` |

## Key Constraints to Keep in Mind

- **Hook failures are silent** — every module's `on_step_end` must not raise; wrap in try/except
- **Intervention invariant** — every real intervention must call `storage/logger.py` checkpoint save first
- **Canvas not SVG** — `LossChart.tsx` and `GradientHeatmap.tsx` use HTML Canvas; high-frequency updates
- **Three.js not CSS 3D** — `CascadeScene.tsx` uses R3F; CSS 3D breaks at 12+ layers
- **Differential updates** — WebSocket sends only changed values; see `api/websocket/streams.py`
- **Async judge** — `judge/llm_judge.py` is non-blocking; calls queued via `api/workers/judge_worker.py`

# ProceduralInterp — Requirements & Specification Report

**Version:** 0.1-draft
**Date:** 2026-02-28
**Status:** Pre-implementation

---

## 1. Executive Summary

ProceduralInterp is a **mechanistic interpretability IDE** for language model training. Unlike static post-hoc analysis tools, it treats interpretability as a **continuous process** — monitoring, visualizing, and enabling intervention throughout the entire model lifecycle (init → training → deployment).

The tool targets ML researchers and safety engineers who need to understand *how* representations, behaviors, and circuits form during training, not just after the fact.

---

## 2. Design Philosophy

### 2.1 Aesthetic Identity

The visual language fuses three influences into a single coherent system:

| Influence | What it Contributes |
|-----------|---------------------|
| Anthropic / Academic | Warm archival palette, serif typography, editorial legibility |
| Brutalist Blueprint | Strict modular grid, thick charcoal borders, heavy 2D structure |
| Holographic Data Layer | Frosted-glass translucent 3D cascade panels, leader lines, depth |

**Summary feel:** *"A state-of-the-art radar system printed on the pages of a 19th-century scientific journal."*

### 2.2 UX Philosophy

- **Progressive disclosure** — reveal complexity based on user expertise, current task, and detected anomalies
- **Contextual layers** — same layout adapts across Training / Analysis / Compare / Settings modes
- **Actionable intelligence** — every alert explains what, why, and what to do next
- **IDE mental model** — the tool is to neural networks what VS Code is to source code

---

## 3. Functional Requirements

### 3.1 Core Modes

| Mode | Description |
|------|-------------|
| **Training** | Live metrics, real-time health, intervention controls |
| **Analysis** | Deep-dive into checkpoints, pattern discovery, causal graphs |
| **Compare** | Side-by-side multi-experiment diffing |
| **Settings** | Tool configuration, thresholds, logging, export |

### 3.2 Model Architecture Visualization

- Render model layers as interactive blocks (Attention / MLP / Embed / Output)
- Real-time color-coded health overlays: `green` healthy, `amber` warning, `red` critical, `blue` intervention active
- Click-to-drill-down from model graph → layer → head/neuron
- Breadcrumb navigation to preserve spatial context
- Subtle data-flow particle animation during training
- Right-click context menu: ablate, patch, steer, monitor

### 3.3 Training Dynamics Tracker (Core Module)

- **Layer-wise entropy evolution** — detect representation collapse, over-specialization, mode collapse
- **Decoded outputs per layer** (logit lens, every K steps) — track how each layer's "belief" evolves
- **Attention pattern tracking** — emergence of induction heads, copy circuits, inhibition patterns
- **Weight change monitoring** — ΔW per layer per step; sudden spikes flagged automatically
- **Gradient flow** — per-layer gradient norms, vanishing/explosion detection
- **Feature lifecycle tracking** — born, active, dormant, dead neuron counts

### 3.4 Live Metrics Dashboard (WandB-style)

- Loss, gradient norm, learning rate — updated at 10 Hz
- Per-layer health heatmap (Entropy / Gradient / Activation rows) — updated at 1 Hz
- LLM Judge verdicts feed with confidence scores
- Timeline scrubber with annotated events (spikes, checkpoints, anomalies, circuit formations)
- Synchronized time cursor across all charts
- Playback controls (step forward/back, speed control)

### 3.5 Intervention System

- **Emergency stop** with automatic checkpoint save
- **Pause & checkpoint** with resume capability
- **Learning rate adjustment** (per-layer or global)
- **Feature steering** — add/subtract directions in activation space
- **Head ablation** — zero out specific attention heads
- **Activation patching** — causal scrubbing support

**Intervention Playground (Simulation Mode):**
- Pre-apply: predict effects from historical experiment data
- Show probability of success, risk level, expected recovery time
- Automatic checkpoint before every real intervention
- Rollback support

### 3.6 Analysis Tools

- Activation patching / causal scrubbing
- Sparse Autoencoder (SAE) training interface and feature explorer
- Circuit detector — identify induction heads, copy circuits, inhibition
- Logit lens viewer per layer per checkpoint
- Correlation matrix explorer (interactive, click cell → scatter plot)
- Natural language pattern query ("What causes gradient spikes in layer 12?")

### 3.7 Pattern Discovery

- AI + statistical pattern detection
- Causal chain visualization with confidence and p-values
- Temporal sequence detection across runs ("Gradient spike at 2.5K → circuit formation")
- Interaction effects (LR × batch size → instability)
- One-click hypothesis testing and evidence visualization

### 3.8 Experiment Comparison

- Select 2–10 experiments for side-by-side view
- Synchronized timeline scrubbing
- Delta highlighting — automatic divergence point detection
- AI-narrated summary of key differences
- Overlay mode for direct metric stacking

### 3.9 Smart Alert System

- Severity tiers: `INFO` / `WARNING` / `CRITICAL`
- Contextual alerts that link symptom → cause → recommendation
- Reference similar past cases with outcomes
- Option to set auto-intervention rules for future runs
- Hand-drawn annotation overlays (sketched circles + arrows) for flagged anomalies

### 3.10 Conversational Assistant (Copilot Mode)

- Natural language queries against all experiment history
- Cross-experiment reasoning ("Why did experiment #47 fail safety checks?")
- One-click application of recommendations
- Proactive suggestions during training

### 3.11 Adaptive UI (Progressive Complexity)

| Level | Behaviour |
|-------|-----------|
| **Novice** | Single health indicator, guided tooltips, only critical alerts |
| **Intermediate** | Key metrics, layer summary, expandable sections |
| **Expert** | Full raw metrics, all intervention controls, advanced tools |

- Auto-detect level from usage patterns
- Manual override always available
- "Level up" prompts when user is ready

### 3.12 Collaboration

- Multi-user presence indicators (who is viewing what)
- Shared timeline cursor (Figma-style)
- Contextual comments anchored to specific training steps
- Async review of checkpoints with threaded discussions

### 3.13 Export & Reporting

- Export charts, metrics, and findings as PDF / PNG / CSV
- Auto-generate academic-style summary reports (serif-formatted)
- One-click "share checkpoint analysis"

---

## 4. Non-Functional Requirements

### 4.1 Performance

| Tier | Metrics | Update Rate |
|------|---------|-------------|
| Critical | Loss, gradient norm, alert status, step counter | 10 Hz |
| Important | Per-layer health, tool outputs, LLM judge | 1 Hz |
| Background | Detailed metrics, historical graphs, feature counts | 0.1 Hz |
| On-demand | Correlation matrices, deep analysis, checkpoint diffs | User-triggered |

- WebSocket differential updates (only changed values sent)
- Target: < 100 ms UI response for critical metrics
- Support 10+ concurrent experiments without UI lag
- Canvas-based rendering for high-frequency charts (not SVG)
- Web Workers for heavy computation (correlation matrices, SAE)

### 4.2 Scalability

- Supports models from toy (2-layer MLP) to large (100+ layers)
- Auto-layout architecture visualization for arbitrary depth
- Virtual scrolling for long metric lists
- Lazy rendering for inactive tabs

### 4.3 Reliability

- All interventions preceded by automatic checkpoint
- State persisted across browser refresh
- Rollback support for all interventions
- Optimistic UI with server-side confirmation

### 4.4 Accessibility

- Full keyboard navigation (`Cmd+K` command palette)
- ARIA labels on all interactive elements
- Colorblind-safe design (pattern + color, not color alone)
- High-contrast mode (auto-detected via `prefers-contrast`)
- Screen reader announcements for state changes

### 4.5 Platform

- **Primary:** Desktop browser (Chrome, Firefox, Safari — latest 2 versions)
- **Secondary:** Mobile "Watchdog Mode" — monitor status, receive alerts, emergency stop only
- Minimum viewport: 1280 × 800 px

---

## 5. Visual Design Specification

### 5.1 Color Palette

```
Background (canvas):    #FAF9F5  (warm archival off-white)
Surface (cards):        #F3F1EC  (slightly darker off-white)
Borders / grid lines:   #141413  (deep muted charcoal, 1–4px depending on context)
Primary text:           #1C1B1A  (near-black)
Secondary text:         #5A5855  (muted charcoal)
Accent (primary):       #C25934  (earthy terracotta)
Accent (secondary):     #DDA77B  (muted ochre — for hover states)
Success:                #3A7D44  (muted forest green)
Warning:                #C8862A  (amber)
Critical:               #B83232  (deep red)
Info:                   #3A6EA8  (steel blue)
Faint grid overlay:     #141413 at 5% opacity
```

### 5.2 Typography

| Role | Font | Size | Weight |
|------|------|------|--------|
| Panel / module headers | Lora or Merriweather (serif) | 14–18 px | Bold |
| Body / labels | Inter | 12–14 px | Regular |
| Data values, metrics | JetBrains Mono or Berkeley Mono | 11–13 px | Regular |
| Code snippets | JetBrains Mono | 12 px | Regular |
| Analytical summaries / reports | Lora (serif) | 14 px | Regular |

### 5.3 Layout Grid

- Full-screen modular grid divided by `1–2px` solid charcoal lines
- Every panel is a discrete box — no floating elements without enclosure
- Base grid overlay: faint `1px` charcoal at 5% opacity (engineering paper feel)
- Standard gutter: `16px`; compact: `8px`; panel borders: `2px` solid `#141413`

### 5.4 Three-Column Layout

```
┌────────────────────────────────────────────────────────────────────────┐
│  TOP BAR — Global controls, mode switcher, status, alerts              │
├──────────────────┬─────────────────────────────────┬───────────────────┤
│                  │                                  │                   │
│  LEFT PANEL      │       MAIN CANVAS                │  RIGHT PANEL      │
│  Navigation,     │   (Context-Dependent View)       │  Interventions,   │
│  Live Metrics,   │   Model graph / Live dashboard / │  Feature Clusters,│
│  Tool Toggles    │   Analysis / Compare             │  Editorial Log,   │
│  Interventions   │                                  │  Control Toggles  │
│                  │                                  │                   │
├──────────────────┴─────────────────────────────────┴───────────────────┤
│  BOTTOM PANEL — Timeline scrubber, quick stats (collapsible)           │
└────────────────────────────────────────────────────────────────────────┘
```

### 5.5 Main Canvas — Cascading Layer View

- Model layers rendered as frosted-glass translucent panels cascading diagonally (3D depth illusion)
- Each panel: `backdrop-filter: blur(8px)`, `~70% opacity`, `2px solid #141413` border
- Heatmaps inside panels: grayscale only
- **Leader lines**: razor-thin angular charcoal lines connecting features across layers
- Intersection nodes: small solid squares/diamonds (not circles)
- Opacity decreases as panels recede to emphasize temporal depth

### 5.6 Left Panel — Brutalist Gauges

- All widgets enclosed in `3–4px` charcoal boxes
- Progress/metric bars: segmented brutalist blocks filled with terracotta accent
- Loss landscape / gradient flow: stark black wireframe gravity-well diagram
- Anomaly annotations: hand-drawn sketched circle + squiggly arrow SVG overlays

### 5.7 Right Panel — Feature Clusters & Log

- **Feature cluster globes**: stacked wireframe spheres (`1px` lines, no shading), active clusters highlighted with terracotta fill on grid cells
- **Editorial log**: serif-formatted text area styled like a printed academic abstract (not a chat bubble)
- **Control toggles**: blocky high-contrast switches with thick borders (tactile feel)

### 5.8 Motion & Animation

- Standard transition: `200ms ease-out`
- Data flow during training: subtle particle animation between layer blocks
- Anomaly flag: hand-drawn circle SVG morphs in (100 ms)
- Loading states: hatched-line fill pattern (not spinners)
- Skeleton screens for initial data load

---

## 6. Tech Stack

### 6.1 Frontend

| Layer | Technology | Rationale |
|-------|-----------|-----------|
| Framework | **React 19** | Component model fits modular panel architecture; ecosystem depth |
| Language | **TypeScript** | Type safety for complex data shapes (tensors, layer metrics) |
| Build | **Vite** | Fast HMR; ideal for iterative UI development |
| Styling | **Tailwind CSS** + custom CSS | Utility-first for layout; raw CSS for brutalist borders, backdrop-filter, grid overlays |
| 3D / Cascade | **Three.js** or **React Three Fiber** | Cascading translucent panel effect, wireframe globes, loss landscape |
| 2D Charts | **D3.js** (custom) + **Observable Plot** | Full control over entropy evolution graphs, heatmaps, correlation matrices |
| High-freq Charts | **HTML Canvas** (via `react-chartjs-2` or raw Canvas API) | SVG too slow at 10 Hz; Canvas handles live loss/gradient charts |
| State | **Zustand** | Lightweight, no boilerplate; handles multi-experiment state cleanly |
| Real-time | **WebSocket** (native) + **TanStack Query** | Differential updates for live metrics; TanStack Query for checkpoint/analysis fetches |
| Animation | **Framer Motion** | Panel transitions, alert morph-in, skeleton screens |
| Command Palette | **cmdk** | VSCode-style `Cmd+K` palette with zero setup |
| Fonts | **Lora** (Google Fonts) + **JetBrains Mono** (Google Fonts) | Serif academic feel + crisp monospace data |

### 6.2 Backend

| Layer | Technology | Rationale |
|-------|-----------|-----------|
| API Server | **FastAPI** (Python) | Async support, native Pydantic typing, auto-generated OpenAPI docs; stays in the ML ecosystem |
| WebSocket | **FastAPI WebSocket** | Co-located with REST; handles differential metric streaming |
| ML Integration | **PyTorch hooks** | Non-invasive attachment to training loop via `register_forward_hook` / `register_backward_hook` |
| Task Queue | **Celery** + **Redis** | Async analysis jobs (SAE training, correlation matrices, causal analysis) |
| Message Broker | **Redis** | Pub/sub for real-time metric fanout to multiple dashboard clients |
| Database | **PostgreSQL** | Experiment metadata, configurations, alerts, comments |
| Time-series | **InfluxDB** or **DuckDB** | Layer metrics across training steps — columnar access patterns |
| LLM Judge | **Anthropic Claude API** (claude-sonnet-4-6) | Output quality / safety verdicts; conversational assistant |
| Checkpoint Storage | **Local filesystem** + optional **S3** | PyTorch `.pt` checkpoints, indexed by experiment + step |

### 6.3 Infrastructure

| Component | Technology | Rationale |
|-----------|-----------|-----------|
| Containerization | **Docker Compose** (dev) / **Kubernetes** (prod) | Reproducible environment; separate containers for API, worker, Redis, DB |
| Reverse Proxy | **Nginx** | WebSocket proxying, static asset serving |
| Auth | **Auth.js** / **Clerk** | Researcher-team authentication; optional for local single-user mode |
| Monitoring | **Prometheus** + **Grafana** | Meta-monitoring of the tool itself |

### 6.4 Python ML Libraries

```
torch            — Core model hooks and tensor operations
transformer-lens — TransformerLens for mechanistic analysis (activation cache, logit lens)
baukit           — Lightweight layer intervention utilities
numpy            — Numerical computation
scipy            — Statistical tests for pattern discovery
sklearn          — PCA, correlation analysis
pandas           — Metric dataframe management
wandb            — Optional: dual-log to WandB for compatibility
```

### 6.5 Key Library Decisions & Rationale

**Why Three.js for the cascade?**
The frosted-glass cascading panel effect requires actual 3D transforms and depth sorting. CSS 3D transforms work for 2–3 panels but break down at 12+ layers. Three.js gives full WebGL control with `MeshPhysicalMaterial` for the frosted glass and `LineSegments` for leader lines.

**Why D3 over Recharts/Victory?**
The correlation matrix, causal graphs, and leader line overlays require pixel-level custom rendering that wrapper libraries don't support. D3 is the right abstraction level for this tool's visualization complexity.

**Why Canvas for live charts?**
At 10 Hz update rate with 100+ metrics, SVG reflows cause jank. Canvas redraws only changed regions, keeping the browser responsive during training.

**Why FastAPI over Node.js?**
All ML tooling (PyTorch, TransformerLens, SAE libraries) is Python-native. Keeping the backend in Python eliminates serialization overhead and lets the server attach hooks directly to training processes.

**Why DuckDB for time-series?**
Training runs generate millions of per-step metric rows. DuckDB's columnar storage with SQL interface handles "give me entropy for layer 5, steps 1000–5000" queries in milliseconds without a separate time-series service for smaller setups.

---

## 7. Data Architecture

### 7.1 Core Data Models

```typescript
// Experiment
interface Experiment {
  id: string;
  name: string;
  model_config: ModelConfig;
  training_config: TrainingConfig;
  status: "running" | "paused" | "completed" | "failed";
  created_at: Date;
  checkpoints: Checkpoint[];
}

// Live metric update (differential)
interface MetricDelta {
  experiment_id: string;
  step: number;
  delta: {
    loss?: number;
    grad_norm?: number;
    layers?: Record<number, LayerDelta>;
  };
  alerts: Alert[];
}

// Layer snapshot
interface LayerSnapshot {
  layer_idx: number;
  step: number;
  entropy: number;
  grad_norm: number;
  activation_mean: number;
  activation_std: number;
  attention_patterns?: Float32Array; // H × T × T
  feature_counts: { active: number; emerging: number; dead: number };
}

// Alert
interface Alert {
  id: string;
  severity: "info" | "warning" | "critical";
  layer?: number;
  head?: number;
  step: number;
  description: string;
  recommended_actions: string[];
  similar_cases: PastCase[];
}
```

### 7.2 WebSocket Protocol

```json
// Server → Client (differential update)
{
  "type": "metric_delta",
  "experiment_id": "exp-47",
  "step": 5247,
  "delta": {
    "loss": -0.01,
    "grad_norm": 0.02,
    "layers": {
      "8": { "entropy": -0.3 }
    }
  },
  "alerts": []
}

// Client → Server (intervention)
{
  "type": "intervention",
  "experiment_id": "exp-47",
  "action": "adjust_lr",
  "params": { "factor": 0.5, "layers": [8, 9, 10, 11, 12] },
  "checkpoint_before": true
}
```

---

## 8. Implementation Roadmap

### Phase 1 — MVP (Months 1–3)

- [ ] FastAPI backend with PyTorch hook integration
- [ ] WebSocket metric streaming (differential updates)
- [ ] Basic model graph visualization (2D, clickable blocks)
- [ ] Live training dashboard (loss, grad norm, layer health heatmap)
- [ ] Timeline scrubber with checkpoint markers
- [ ] Emergency stop + checkpoint interventions
- [ ] Core visual design system (palette, grid, typography)

### Phase 2 — Intelligence (Months 3–5)

- [ ] LLM Judge integration (Claude API)
- [ ] Smart alert system with recommendations
- [ ] Logit lens viewer per layer
- [ ] Entropy evolution charts with anomaly detection
- [ ] Experiment comparison (2–3 experiments)
- [ ] Conversational assistant (basic — experiment queries)
- [ ] Intervention playground (prediction from historical data)

### Phase 3 — Advanced Analysis (Months 5–7)

- [ ] Cascading 3D layer panel view (Three.js)
- [ ] Leader lines and intersection node overlays
- [ ] Wireframe globe feature cluster visualization
- [ ] SAE training interface and feature explorer
- [ ] Circuit detector (induction heads, copy circuits)
- [ ] Natural language pattern query
- [ ] Causal graph visualization
- [ ] Full experiment comparison (up to 10 runs)

### Phase 4 — Polish & Scale (Months 7–9)

- [ ] Progressive complexity / adaptive UI (Novice → Expert)
- [ ] Collaborative features (presence, shared cursor, comments)
- [ ] Mobile Watchdog app
- [ ] Performance optimization (Web Workers, Canvas rendering)
- [ ] Comprehensive keyboard navigation + `Cmd+K` palette
- [ ] Accessibility audit (ARIA, color-blindness, high-contrast)
- [ ] Export / reporting (PDF, academic summary generation)
- [ ] Full documentation and onboarding flow

---

## 9. Critical Success Criteria

**The primary test:**
*"Can a researcher at 2 AM, debugging a failing training run, find the root cause and apply a fix in under 10 minutes?"*

### Must-Haves

1. **< 100 ms** UI response for critical metrics during active training
2. **Progressive disclosure** — never shows more complexity than the user needs
3. **Every alert** includes a specific recommended action and historical context
4. **Every intervention** is preceded by an automatic checkpoint
5. **Context preservation** — breadcrumbs always show where you are in the hierarchy

### Failure Modes to Avoid

1. Feature bloat — adding every possible metric without curation
2. Information overload — showing all panels simultaneously by default
3. UI lag — SVG charts at high update rates, no virtualization
4. Vague errors — "Something went wrong" with no context
5. Irreversible actions — any intervention without rollback capability

---

## 10. Open Questions

| # | Question | Impact |
|---|----------|--------|
| 1 | Will SAE training run in the same process as the monitored model, or as a separate job? | Architecture of task queue |
| 2 | What is the minimum supported model size (layers, params)? | Layout auto-scaling limits |
| 3 | Single-user local tool, or multi-user SaaS from day one? | Auth, DB, collaboration scope |
| 4 | Is TransformerLens mandatory, or should hooks be framework-agnostic? | Backend hook architecture |
| 5 | Target training frameworks beyond PyTorch (JAX, MLX)? | Hook compatibility layer scope |

---

*Document synthesized from `design1.md`, `design2.md`, `gui.md`, and `interp-analysis-tool.md`.*

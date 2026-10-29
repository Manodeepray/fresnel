# 19 · Community Plugin System

> **Status:** Draft v0.1 · Iterable
> **Dependencies:** [01-training-dynamics.md](./01-training-dynamics.md), [05-storage-logging.md](./05-storage-logging.md), [08-unified-interface.md](./08-unified-interface.md)
> **Consumed by:** All modules (plugins may extend any module)

---

## Purpose

Enable the community to extend the framework with new analysis methods, visualizations, interventions, and paper implementations — without modifying core code and without any risk of destabilizing training. The plugin system enforces the same hook-safety invariant that governs native modules: **a plugin crash is silently swallowed and logged; it must never propagate to training or the core loop**.

---

## Sub-Components

### 19.1 BasePlugin Interface

Every plugin implements a well-defined abstract base class. Hooks are called by the framework at defined lifecycle points. All hooks are optional — implement only the ones you need.

**Abstract base class:**
```python
from abc import ABC, abstractmethod
from proceduralinterp.plugin import PluginContext, PluginUISpec
from dataclasses import dataclass, field
from typing import Any

class BasePlugin(ABC):
    # Required metadata
    name: str                          # unique slug, e.g. "curse_of_depth"
    version: str                       # semver, e.g. "0.2.1"
    description: str                   # one-line description
    author: str
    paper: str | None = None           # arXiv ID or DOI
    requires: list[str] = field(default_factory=list)  # other plugin slugs

    # Lifecycle hooks (all optional — default implementations are no-ops)

    def setup(self, ctx: PluginContext) -> None:
        """Called once when plugin is loaded, before training starts."""
        pass

    def on_step(self, ctx: PluginContext) -> None:
        """Called after every training step. Keep this fast."""
        pass

    def on_checkpoint(self, ctx: PluginContext) -> None:
        """Called when a checkpoint is saved."""
        pass

    def on_inference(self, ctx: PluginContext) -> None:
        """Called when InferenceInterp.run() is invoked."""
        pass

    def on_alert(self, ctx: PluginContext, alert: dict) -> None:
        """Called when any alert fires from any framework module."""
        pass

    def on_pause(self, ctx: PluginContext) -> None:
        """Called when training is paused (safe or force)."""
        pass

    def on_resume(self, ctx: PluginContext) -> None:
        """Called when training resumes after a pause."""
        pass

    def on_end(self, ctx: PluginContext) -> None:
        """Called when training ends (gracefully or otherwise)."""
        pass

    def render_ui(self) -> PluginUISpec | None:
        """Declare a UI panel to render in the dashboard. Return None to skip."""
        return None

    def teardown(self) -> None:
        """Called on plugin unload or framework shutdown."""
        pass
```

**PluginContext — read-only interface to framework state:**
```python
@dataclass(frozen=True)
class PluginContext:
    run_id: str
    step: int
    model: ModelInterface           # read-only access to model + activations
    config: dict                    # full training config
    metrics: MetricsSnapshot        # latest metrics from all core modules
    checkpoint_path: str | None     # path to just-saved checkpoint, if applicable

    # Write API (controlled)
    def log_metrics(self, metrics: dict[str, float]) -> None: ...
    def log_text(self, key: str, value: str) -> None: ...
    def fire_alert(self, level: str, message: str, data: dict) -> None: ...
    def save_artifact(self, name: str, data: Any) -> str: ...  # returns artifact path
```

**UI spec:**
```python
@dataclass
class PluginUISpec:
    panel_type: str      # "heatmap" | "line_chart" | "table" | "scatter" | "custom"
    title: str
    data_key: str        # metric key registered via log_metrics()
    position: str        # "sidebar" | "main" | "overlay"
    refresh_hz: float    # how often to refresh (default: 1.0)
    custom_component: str | None  # path to React component (advanced)
```

---

### 19.2 Plugin Isolation

Plugin crashes must not destabilize training or the core framework.

**Isolation strategy (per hook invocation):**
```python
def _safe_invoke(plugin: BasePlugin, hook_name: str, *args, **kwargs) -> None:
    try:
        getattr(plugin, hook_name)(*args, **kwargs)
    except Exception as e:
        logger.warning(
            f"Plugin '{plugin.name}' raised exception in {hook_name}: {e!r}. "
            f"Plugin output will be missing for this step. Training continues."
        )
        plugin._error_count += 1
        if plugin._error_count >= PLUGIN_ERROR_LIMIT:
            logger.error(
                f"Plugin '{plugin.name}' exceeded error limit ({PLUGIN_ERROR_LIMIT}). "
                f"Disabling plugin for remainder of run."
            )
            plugin._disabled = True
```

**Additional isolation constraints:**

| Constraint | Rationale |
|------------|-----------|
| Plugins run in the same process but with timeout (default: 5s per hook) | OOM or infinite loops do not block training indefinitely |
| Plugins cannot modify `ctx.model` parameters | Weight changes require intervention system (§06) |
| Plugins cannot call `ctx.model.backward()` | No gradient interference |
| Plugin `log_metrics` keys are namespaced: `plugin.{name}.{key}` | No collision with core metric keys |
| Memory budget per plugin: configurable (default: 500 MB) | Prevent OOM from plugin artifact accumulation |
| Plugin error count logged to PostgreSQL | Full audit trail |

---

### 19.3 Plugin Registry

**Local discovery:**
Plugins installed as Python packages with the `proceduralinterp.plugins` entry point group are automatically discovered at startup.

```toml
# pyproject.toml of a plugin package
[project.entry-points."proceduralinterp.plugins"]
curse_of_depth = "curse_of_depth_plugin:CurseOfDepthPlugin"
```

**File-based discovery:**
Plugins can also be placed as Python files in a configured `plugin_dir`:
```yaml
plugins:
  plugin_dir: "./plugins"          # scanned for *_plugin.py files
  auto_load: true
```

**Remote catalog:**
A curated registry of community plugins, installable via CLI:
```bash
# List available plugins
proceduralinterp plugins list

# Search by tag
proceduralinterp plugins search --tag "paper-implementation"

# Install a plugin
proceduralinterp plugins install curse-of-depth-plugin

# View plugin metadata
proceduralinterp plugins info curse-of-depth-plugin

# Update all plugins
proceduralinterp plugins update
```

**Remote catalog schema (each entry):**
```yaml
name: "curse-of-depth-plugin"
slug: "curse_of_depth"
version: "0.3.1"
description: "Implements Sun et al. (2024) Curse of Depth layer contribution analysis"
author: "community_contributor"
paper: "arXiv:2402.05880"
tags: [paper-implementation, layer-analysis, depth]
install: "pip install curse-of-depth-plugin"
checksum: "sha256:abc123..."
compatible_with: ">=0.5.0"
last_updated: "2025-11-01"
```

---

### 19.4 Paper Plugin Template

A standard scaffold for implementing research papers as plugins, with structured metadata for reproducibility.

**Scaffold:**
```python
"""
Paper: [Full paper title]
Authors: [Author list]
Venue: [Conference/Journal/arXiv]
arXiv: [arXiv ID]
Year: [Year]

Implements: [Which specific algorithm, figure, or result from the paper]
Notes: [Any approximations, deviations from paper, known limitations]
"""

from proceduralinterp.plugin import BasePlugin, PluginContext, PluginUISpec


class CurseOfDepthPlugin(BasePlugin):
    name = "curse_of_depth"
    version = "0.3.1"
    description = "Layer contribution score analysis from Sun et al. (2024)"
    author = "community_contributor"
    paper = "arXiv:2402.05880"

    def setup(self, ctx: PluginContext) -> None:
        self.scores: dict[int, float] = {}
        self.freq = ctx.config.get("plugins.curse_of_depth.freq", 1000)

    def on_checkpoint(self, ctx: PluginContext) -> None:
        if ctx.step % self.freq != 0:
            return

        activations = ctx.model.get_activations(ctx.model.diagnostic_batch)
        self.scores = self._compute_layer_contribution_scores(activations)

        ctx.log_metrics({f"layer_contribution_l{i}": s for i, s in self.scores.items()})

        if min(self.scores.values()) < 0.01:
            ctx.fire_alert(
                level="warning",
                message="Near-redundant layer detected (Curse of Depth)",
                data={"redundant_layers": [i for i, s in self.scores.items() if s < 0.01]},
            )

    def _compute_layer_contribution_scores(self, activations: dict) -> dict[int, float]:
        # Paper algorithm: bypass each layer, measure KL divergence from full model
        ...

    def render_ui(self) -> PluginUISpec:
        return PluginUISpec(
            panel_type="heatmap",
            title="Layer Contribution Scores (Curse of Depth)",
            data_key="layer_contribution",
            position="sidebar",
            refresh_hz=0.2,        # update every 5 seconds
        )
```

**Reproducibility notes block (required for paper plugins):**
```python
REPRODUCIBILITY = {
    "paper_algorithm": "Algorithm 1, Section 3.2",
    "deviations": [
        "We use KL divergence instead of cross-entropy difference (equivalent for softmax outputs)",
        "Bypass uses zero-output rather than identity; see notes in §18.4",
    ],
    "validation": "Scores on GPT-2 medium match Figure 3 within ±0.02 at step 10K",
    "known_issues": [
        "Slow on models > 13B without chunked bypass",
    ],
}
```

---

### 19.5 UI Integration

Plugins declare optional UI panels that are rendered in the dashboard alongside native module panels.

**Panel placement:**
```
┌──────────────────────────────────────────────────────────────────┐
│  ProceduralInterp Dashboard                                      │
├─────────────────────────┬────────────────────────────────────────┤
│  NATIVE PANELS          │  MAIN VIEW                             │
│  ├── Training Dynamics  │  [Main chart area]                     │
│  ├── Feature Discovery  │                                        │
│  ├── Alerts             │                                        │
│  │                      │                                        │
│  PLUGIN PANELS          │                                        │
│  ├── curse_of_depth     │                                        │
│  │   [heatmap]          │                                        │
│  └── my_custom_plugin   │                                        │
│      [line_chart]       │                                        │
└─────────────────────────┴────────────────────────────────────────┘
```

**Custom React components (advanced):**
Plugins that need a custom visualization beyond the built-in panel types can supply a React component path. The framework dynamically loads it via module federation.

```python
def render_ui(self) -> PluginUISpec:
    return PluginUISpec(
        panel_type="custom",
        custom_component="./dist/MyPlugin3DView.js",   # built React component
        title="My 3D Loss Landscape",
        data_key="loss_landscape",
        position="main",
    )
```

---

### 19.6 Plugin Types

| Type | Description | Implements |
|------|-------------|-----------|
| `Analysis` | Computes new metrics from training data | `on_step`, `on_checkpoint` |
| `Visualization` | Provides new chart or visual representation | `render_ui` |
| `Intervention` | Proposes or executes training interventions | `on_alert`, `on_checkpoint` → calls `ctx.fire_alert` which routes to §06 |
| `Judge` | Provides a new evaluation criterion | `on_checkpoint` with judge rubric |
| `Paper` | Implements a specific published paper | Any hooks; includes `REPRODUCIBILITY` block |
| `Connector` | Integrates an external tool (W&B, MLflow, etc.) | `on_step`, `on_end` |

**Plugin declaration:**
```yaml
# plugin metadata in pyproject.toml or plugin_config.yaml
plugin_type: Paper        # Analysis | Visualization | Intervention | Judge | Paper | Connector
tags: [paper-implementation, layer-analysis, pruning]
min_framework_version: "0.5.0"
conflicts_with: []        # list of plugin slugs that cannot be co-loaded
```

---

## Plugin Config (YAML)

```yaml
plugins:
  enabled: true
  plugin_dir: "./plugins"
  auto_load: true

  # Per-plugin configuration
  curse_of_depth:
    enabled: true
    freq: 1000
    alert_threshold: 0.01

  my_custom_plugin:
    enabled: false         # disabled for this run

  # Isolation settings
  isolation:
    timeout_seconds: 5
    max_errors_before_disable: 3
    memory_limit_mb: 500

  # Remote catalog
  catalog:
    url: "https://plugins.proceduralinterp.dev/catalog.json"
    auto_update_check: true
```

---

## Data Flow

```
Training Loop / Checkpoint / Inference / Alert
        │
        ▼
PluginManager.dispatch(hook_name, ctx)
        │
        ├── For each enabled plugin:
        │       ├── Check: plugin._disabled? → skip
        │       ├── Check: timeout guard (5s watchdog)
        │       ├── try:
        │       │     plugin.{hook_name}(ctx)
        │       │     plugin._log_success(hook_name)
        │       └── except:
        │             plugin._error_count += 1
        │             logger.warning(...)
        │             [disable if over limit]
        │
        ├── Collect: all log_metrics() calls → DuckDB
        ├── Collect: all log_text() / save_artifact() → storage backend (§05)
        ├── Collect: all fire_alert() → InterventionSystem (§06)
        │
        └── Collect: render_ui() specs → WebSocket push to dashboard
```

---

## Storage Budget (Estimates)

| Artifact | Per plugin, per run |
|----------|---------------------|
| Plugin metric logs (scalars) | Same as native module metrics; ~100 KB/100K steps |
| Plugin text logs | ~1 MB per run (typical) |
| Plugin artifacts (e.g., custom plots) | Plugin-defined; suggest 50 MB budget cap per plugin |
| Plugin error log (PostgreSQL) | ~10 KB (sparse events) |
| Installed plugin code | ~1–10 MB per plugin (disk, not per-run) |

---

## Open Questions

- [ ] Should plugin isolation use the same process (try/except + timeout) or a subprocess with IPC? Subprocess is safer but adds latency overhead per hook call.
- [ ] How to handle plugins that want to modify training hyperparameters — should they fire an alert that routes through the Intervention System (§06), or have a direct `ctx.set_hyperparameter()` call?
- [ ] Remote catalog trust model: how are plugins verified for safety before one-click install? Code signing? Manual review? Both?
- [ ] Custom React components via module federation: this requires a bundler step; is this complexity worth supporting, or should we limit plugins to the built-in panel types?
- [ ] Plugin `on_step` is called every step by default — if a plugin does heavy computation in `on_step`, it will slow training. Should the framework enforce a per-hook duration budget with automatic `freq` throttling?
- [ ] Inter-plugin dependencies (`requires` field): if plugin B depends on plugin A's metrics, how is execution order and data availability guaranteed?
- [ ] Should paper plugins be required to pass a reproducibility test suite before admission to the remote catalog?

# 05 · Memory-Efficient Procedural Logging

> **Status:** Draft v0.1 · Iterable
> **Dependencies:** [04-architecture-support.md](./04-architecture-support.md)
> **Consumed by:** All analysis modules, [09-explainability-export.md](./09-explainability-export.md)

---

## Purpose

Log the complete training history without storage explosion. A naive logger for a 100K-step run on a 7B model would produce terabytes; this system targets <1 GB for full procedural coverage.

---

## Storage Strategies

### 5.1 Differential Compression

Store **deltas from the previous checkpoint** instead of full state:

```
Checkpoint 0: full snapshot            ~500 MB
Checkpoint 1: delta from 0            ~  5 MB  (if training was stable)
Checkpoint 2: delta from 1            ~  8 MB
...
Checkpoint N: delta from N-1          ~  X MB
```

**Delta computation:**
```python
delta = {
    key: new_val - old_val
    for key, new_val in new_checkpoint.items()
    if abs((new_val - old_val).norm()) > threshold
}
```

**Reconstruction:**
```python
checkpoint_at_step_N = base_checkpoint + sum(deltas[:N])
```

---

### 5.2 Importance Sampling

Not every step needs equal coverage:

```
Dense logging:   steps where rapid change detected  → every step
Normal logging:  stable training phases              → every 10 steps
Sparse logging:  very stable phases                  → every 100 steps
Key milestones:  full snapshot                       → steps: 1, 100, 1K, 5K, 10K, 50K, 100K
```

**Adaptive rate switching:**
```python
if delta_entropy > threshold_fast:     log_every = 1
elif delta_entropy > threshold_slow:   log_every = 10
else:                                  log_every = 100
```

---

### 5.3 Metric Summarization

Never store raw activations; always store statistics:

| Raw data | Summary stored |
|----------|---------------|
| Full activation tensor (batch × seq × d_model) | Mean, std, max, entropy, top-k values |
| Full gradient tensor | Norm, SNR, percentiles (p5, p50, p95) |
| Full attention pattern matrix (seq × seq) | Entropy, top attending positions, induction score |
| SAE feature activations | Activation rate, top tokens, decoder norm |

**Compression ratios (example, GPT-2 medium, 24 layers):**
```
Raw activations per step:   24 × 1024 × 1024 × 4 bytes = 100 MB
Summarized:                 24 × 50 floats × 4 bytes  = 4.7 KB
Compression ratio: ~21000x
```

---

### 5.4 Hierarchical Retention

Three-tier memory architecture:

```
┌─ TIER 1: RAM (immediate) ──────────────────────────────────────┐
│  Last N=100 steps; full metric resolution                       │
│  Purpose: real-time alerting, intervention triggers             │
│  Size: ~10 MB (configurable)                                    │
└─────────────────────────────────────────────────────────────────┘

┌─ TIER 2: Disk (short-term) ────────────────────────────────────┐
│  Last M=1000 steps; delta-compressed                            │
│  Purpose: recent history for pattern correlation                │
│  Size: ~100 MB (configurable)                                   │
└─────────────────────────────────────────────────────────────────┘

┌─ TIER 3: Archive (long-term) ──────────────────────────────────┐
│  Key milestones only; full snapshots at sparse schedule          │
│  Purpose: longitudinal analysis, checkpoint diffing             │
│  Size: ~500 MB–2 GB for full training run                       │
└─────────────────────────────────────────────────────────────────┘
```

---

### 5.5 Adaptive Logging Triggers

Automatically increase logging density when interesting things happen:

| Trigger condition | Action |
|------------------|--------|
| `entropy_delta > 2σ` | Switch to dense logging for next 50 steps |
| `grad_norm > 10` | Log every step; alert intervention system |
| `LLM judge score drops > 1 point` | Full snapshot + dense logging |
| Anomaly detector fires | Full snapshot immediately |
| Scheduled milestone (1K, 5K, etc.) | Full snapshot |

---

## Storage Backends

```python
# Pluggable backends
logger = ProceduralLogger(
    backend="local_disk",           # "local_disk" | "s3" | "gcs" | "wandb" | "mlflow"
    path="/experiments/run_042/",
    compression="zstd",             # "none" | "gzip" | "zstd" | "lz4"
    retention_policy={
        "tier1_steps": 100,
        "tier2_steps": 1000,
        "tier3_milestones": [1, 100, 1000, 5000, 10000, 50000, 100000],
    },
)
```

**Backend comparison:**

| Backend | Best for | Latency | Cost |
|---------|----------|---------|------|
| `local_disk` | Single machine runs | Low | Storage cost only |
| `s3` / `gcs` | Distributed, cloud training | Medium | Pay per GB stored |
| `wandb` | Experiment tracking integration | Low | Free tier limited |
| `mlflow` | On-prem ML platforms | Low | Free |

---

## Log Schema

```json
{
  "run_id": "run_042",
  "step": 5000,
  "timestamp": "2025-01-15T10:23:11Z",
  "metrics": {
    "entropy": {"layer_0": 3.12, "layer_12": 2.87, "layer_23": 1.94},
    "grad_norms": {"layer_0": 0.021, "layer_12": 0.008, "layer_23": 0.003},
    "logit_lens_top1": {"layer_0": "the", "layer_12": "dog", "layer_23": "runs"},
    "param_drift": {"layer_0": 0.002, "layer_12": 0.015, "layer_23": 0.011}
  },
  "alerts": [],
  "log_density": "sparse",
  "schema_version": "1.0"
}
```

---

## Retention Policy & Pruning

```python
# Priority-based retention on space pressure
retention_priority = [
    "milestone_snapshots",      # never pruned
    "anomaly_snapshots",        # never pruned
    "dense_logging_windows",    # pruned last
    "normal_logging",           # pruned second
    "sparse_logging",           # pruned first
]
```

---

## Open Questions

- [ ] What is the target total storage budget per 100K-step run? (suggest: 1 GB)
- [ ] Should users be able to query historical logs during training (streaming)?
- [ ] Delta compression: how to handle stochastic weight updates (Adam momentum)?
- [ ] Log schema versioning: backward compatibility when we add new metrics?
- [ ] Should Tier 1 (RAM) use a ring buffer or sliding window?

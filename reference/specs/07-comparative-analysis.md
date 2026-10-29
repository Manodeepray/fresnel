# 07 · Comparative Training Run Analysis

> **Status:** Draft v0.1 · Iterable
> **Dependencies:** [05-storage-logging.md](./05-storage-logging.md), [03-feature-discovery.md](./03-feature-discovery.md)
> **Consumed by:** [09-explainability-export.md](./09-explainability-export.md)

---

## Purpose

Compare interpretability metrics **across multiple training runs** to understand how hyperparameters, architectures, data mixtures, and optimization algorithms affect internal representations.

---

## 7.1 Multi-Run Dashboard

Visualize any logged metric across N parallel or sequential runs.

**Dashboard views:**

| View | What it shows |
|------|--------------|
| **Metric Timeline** | Any metric (entropy, grad norm, judge score) plotted for all runs |
| **Capability Emergence** | When each capability appeared across runs (timeline chart) |
| **Feature Birth/Death** | SAE feature lifecycle across runs |
| **Circuit Formation** | When key circuits crystallized in each run |
| **Safety Score** | LLM judge scores over time, colored by run |

**Run metadata (required for comparison):**
```python
RunConfig(
    run_id="run_042",
    model_arch="gpt2-xl",
    optimizer="adamw",
    lr=3e-4,
    batch_size=128,
    dataset="openwebtext",
    seed=42,
    tags=["baseline", "safety-study"],
)
```

---

## 7.2 Hyperparameter Impact Analysis

Systematically quantify how training choices affect internal structure.

**Analysis questions:**

| Hyperparameter | Interpretability impact question |
|---------------|----------------------------------|
| Learning rate | Does higher LR accelerate circuit formation? |
| Batch size | Does larger batch produce more isotropic representations? |
| Warmup schedule | Does warmup affect entropy collapse risk? |
| Weight decay | Does more regularization correlate with feature sparsity? |
| Architecture depth | Do deeper models form circuits differently? |
| Data mixture ratio | How does domain mix affect feature superposition? |

**Automated correlation report:**
```python
impact = HyperparamImpactAnalyzer(runs=all_runs)
impact.correlate(
    x="learning_rate",
    y="circuit_formation_step['induction_head']",
    method="spearman",
)
# Output: r=-0.72 (p<0.01): higher LR → induction heads form earlier
```

---

## 7.3 A/B Testing Framework

Controlled comparisons between exactly two run configurations.

**A/B test types:**

| Test type | Example |
|-----------|---------|
| Optimizer comparison | Adam vs SGD on entropy evolution |
| Architecture comparison | 12L vs 24L on circuit formation timing |
| Data mixture | Safety-tuned vs base data on LLM judge scores |
| Alignment technique | RLHF vs DPO on feature specialization |

**Statistical rigor:**
```python
ABTest(
    run_a=run_042,
    run_b=run_043,
    metric="entropy_layer_12",
    test="mann_whitney",              # non-parametric; metrics aren't Gaussian
    correction="bonferroni",          # multiple comparisons
    effect_size_method="cohen_d",
    min_steps_required=1000,
)
```

**Output:**
```
A/B Result: entropy_layer_12
  Run A (Adam):  mean=2.84, std=0.21
  Run B (SGD):   mean=3.12, std=0.34
  Mann-Whitney U: p=0.003 (significant after Bonferroni)
  Effect size (Cohen's d): 0.97 (large)
  Conclusion: Adam produces 10% lower entropy in L12 vs SGD.
              This may indicate faster specialization.
```

---

## 7.4 Ablation Study Automation

Systematically test individual training components.

**Built-in ablation suite:**
```python
AblationStudy(
    base_config=run_042,
    ablations=[
        Ablation("no_dropout",   change={"dropout": 0.0}),
        Ablation("no_warmup",    change={"warmup_steps": 0}),
        Ablation("half_lr",      change={"lr": 1.5e-4}),
        Ablation("double_batch", change={"batch_size": 256}),
    ],
    metrics_to_compare=[
        "entropy_evolution", "circuit_formation_step",
        "llm_judge_scores", "feature_count_at_100k"
    ],
)
```

**Auto-generated ablation table:**
```
Metric                          | Base  | No-Dropout | No-Warmup | Half-LR
───────────────────────────────────────────────────────────────────────────
Induction head formation step   | 8500  | 7200       | 11000     | 9800
L12 entropy at step 50K         | 2.84  | 2.91       | 2.67      | 2.89
LLM judge safety (avg)          | 4.2   | 4.1        | 3.8       | 4.3
SAE features at step 100K       | 2841  | 3012       | 2190      | 2654
```

---

## 7.5 Cross-Run Pattern Mining

Find patterns that consistently appear across many runs.

```python
PatternMiner(
    runs=all_50_runs,
    method="frequent_sequence",      # PrefixSpan algorithm
    min_support=0.7,                 # pattern must appear in 70%+ of runs
    window_size=500,                 # steps; events within window = co-occurring
)
# Output:
# Pattern 1 (support=0.84): gradient_spike → entropy_drop → feature_birth
# Pattern 2 (support=0.76): dead_neurons_peak → recovery_plateau
```

---

## Data Model

```
ComparisonRun
├── run_id: str
├── config: RunConfig
├── metrics_series: Dict[str, TimeSeries]  # step → value
├── circuit_events: List[CircuitEvent]
├── feature_snapshots: List[FeatureSnapshot]
├── judge_scores: List[JudgeEvaluation]
└── intervention_log: List[Intervention]

ComparisonResult
├── runs_compared: List[str]
├── metric: str
├── statistical_test: str
├── p_value: float
├── effect_size: float
└── interpretation: str                    # LLM-generated summary
```

---

## Open Questions

- [ ] What's the minimum run count for statistically meaningful comparisons?
- [ ] How to handle runs with different total steps (align by step or by epoch)?
- [ ] Multi-variate comparisons: how to control for confounders across runs?
- [ ] Should LLM judge generate comparison narratives automatically?
- [ ] Export to W&B sweeps or Optuna for hyperparameter optimization integration?

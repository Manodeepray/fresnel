# 11 · Pattern Correlation & Causality Analysis

> **Status:** Draft v0.1 · Iterable
> **Dependencies:** [05-storage-logging.md](./05-storage-logging.md), [07-comparative-analysis.md](./07-comparative-analysis.md)

---

## Purpose

Move from **observation → correlation → causation → understanding**. Once rich procedural data is collected, extract meaningful patterns—especially causal ones—automatically.

---

## The Core Challenge

> "I see pattern X in experiment A and pattern Y in experiment B. Are they related? Does one cause the other? How do I find out?"

The answer is a **hybrid approach**: math for exhaustive unbiased discovery, AI for interpretation, experiments for causal validation.

---

## 11.1 Statistical Correlation Methods

### Time-Series Correlation
```python
# Does metric X predict metric Y with a time lag?
CrossCorrelation(
    x="entropy_layer_5",
    y="grad_vanishing_layer_7",
    max_lag=200,                    # test all lags 0–200 steps
    method="pearson",               # or "spearman", "mutual_info"
)
# Output: r=0.74 at lag=87 steps → entropy collapse predicts grad vanishing ~87 steps later
```

### Granger Causality
```python
GrangerCausality(
    cause="entropy_layer_5",
    effect="grad_norm_layer_7",
    max_lag=100,
    test="f_test",                  # or "likelihood_ratio"
)
# Output: F-stat=12.4, p=0.0003 → entropy does Granger-cause grad norm reduction
```

### Mutual Information
```python
MutualInformation(
    x="circuit_formation_step",
    y="final_accuracy",
    k=5,                            # k-NN estimator
)
# Non-linear; catches relationships Pearson misses
```

---

## 11.2 Multi-Experiment Pattern Mining

### Association Rules (Frequent Pattern Mining)
```python
FrequentPatternMiner(
    runs=all_50_runs,
    events=[
        "entropy_collapse",
        "gradient_spike",
        "feature_birth",
        "circuit_crystallized",
        "judge_score_drop",
    ],
    algorithm="apriori",            # or "fp_growth"
    min_support=0.6,                # occurs in 60%+ of runs
    min_confidence=0.8,             # if X then Y with 80% confidence
    window_steps=500,               # events within 500 steps = co-occurring
)
# Output: "gradient_spike → entropy_collapse" (support=0.72, conf=0.89)
```

### Sequence Pattern Mining
```python
SequenceMiner(
    runs=all_50_runs,
    algorithm="prefixspan",
    min_support=0.6,
)
# Output:
# Sequence 1 (support=0.84): [grad_spike] → [entropy_drop] → [feature_birth]
# Sequence 2 (support=0.72): [dead_neuron_peak] → [slow_recovery]
```

---

## 11.3 Dimensionality Reduction for Pattern Discovery

When you have 1000+ metrics per experiment and 50+ experiments:

```python
# Reduce 1000-dimensional metric space to 2D
UMAP(
    data=experiment_metric_matrix,   # shape: (n_runs, n_metrics)
    n_components=2,
    metric="euclidean",
).fit_transform()
# Reveals clusters of runs with similar dynamics
```

**Interpretation:** Each cluster = a "training regime." Runs in the same cluster likely developed features/circuits in the same order.

---

## 11.4 AI-Based Pattern Discovery

### LLM Hypothesis Generation
```python
PatternAnalysisLLM(
    model="claude-opus-4-6",
    prompt_template="hypothesis_generation",
).analyze(
    run_summaries=all_run_summaries,   # condensed metric stats per run
    question="What patterns distinguish successful from failed alignment runs?",
    generate_n_hypotheses=20,
)
```

### Counterfactual Reasoning
```python
CounterfactualAnalyzer(
    run_a=run_042,   # lr=1e-4
    run_b=run_043,   # lr=1e-3
    llm="claude-opus-4-6",
).explain_differences()
# Output: "Higher LR caused faster gradient noise → delayed circuit formation by ~500 steps"
```

### Automated Hypothesis Testing Loop
```python
# Iterative refinement
HypothesisTester(
    llm="claude-opus-4-6",
    validator=StatisticalValidator(runs=all_runs),
    max_iterations=5,
).run(
    initial_hypothesis="entropy collapse causes gradient vanishing",
)
# Iteration 1: math says r=0.73, p<0.001 → partially confirmed
# Iteration 2: LLM refines: "only in layers 8–15, not all layers"
# Iteration 3: math confirms refined hypothesis on held-out runs
```

---

## 11.5 Causal Discovery

Move beyond correlation to **direction of causation**.

```python
# PC Algorithm: learns causal graph from observational data
from causal_learn import PC

data = load_experiment_metrics(runs=all_50_runs)
causal_graph = PC(data, alpha=0.05).run()
# Output: DAG: "learning_rate → gradient_noise → entropy_collapse → feature_death"
```

```python
# Intervention experiment for validation
ABlationExperiment(
    base_config=run_042,
    intervention="set_entropy_high",    # manually maintain high entropy
    test_hypothesis="gradient_vanishing_decreases",
).run()
```

---

## 11.6 Hybrid Pipeline (Recommended)

```
┌─ Stage 1: Mathematical Discovery ──────────────────────────────┐
│  All pairwise correlations · all time lags · all experiments   │
│  Granger causality · mutual information · frequent patterns    │
│  Output: ~100 statistically robust findings (p < 0.01)         │
└────────────────────────────────────────────────────────────────┘
                               ↓
┌─ Stage 2: AI Clustering + Interpretation ──────────────────────┐
│  LLM groups findings into 5–10 pattern families               │
│  Generates mechanistic hypotheses for each family             │
│  Flags likely spurious correlations                           │
└────────────────────────────────────────────────────────────────┘
                               ↓
┌─ Stage 3: Causal Validation ───────────────────────────────────┐
│  Design ablation experiments to test LLM hypotheses           │
│  Activation patching to verify circuit claims                 │
│  Confirm or reject each hypothesis with new data              │
└────────────────────────────────────────────────────────────────┘
                               ↓
┌─ Stage 4: Report + Iterate ────────────────────────────────────┐
│  Build causal graph of confirmed relationships                 │
│  Generate human-readable findings with evidence                │
│  Feed into next round of analysis                              │
└────────────────────────────────────────────────────────────────┘
```

---

## 11.7 Pattern Type Decision Tree

```
What kind of pattern are you looking for?
│
├─ TEMPORAL SEQUENCE ("does A always precede B?")
│  → Sequence mining (PrefixSpan) + time-series cross-correlation
│
├─ PHASE TRANSITION ("when does training shift regime?")
│  → Change point detection (PELT, Bayesian) + HMM
│
├─ CAUSAL CHAIN ("does A cause B which causes C?")
│  → Causal discovery (PC, GES) + mediation analysis + ablations
│
├─ INTERACTION EFFECT ("does effect of X on Y depend on Z?")
│  → Factorial ANOVA + regression with interaction terms
│
└─ EMERGENT PROPERTIES ("what arises from combinations?")
   → Combinatorial search + synergy measures + LLM analysis
```

---

## 11.8 Toolkit

**Statistical:** `scipy.stats`, `statsmodels` (Granger), `ruptures` (change point), `mlxtend` (patterns)
**ML/Clustering:** `scikit-learn`, `hdbscan`, `umap-learn`, `tslearn`
**Causal:** `causal-learn`, `dowhy`, `causalnex`, `econml`
**Visualization:** `plotly`, `seaborn`, `networkx` + `pyvis`

---

## Open Questions

- [ ] Multiple testing correction: Bonferroni (conservative) or FDR (liberal)—which default?
- [ ] How many runs are needed for statistically meaningful pattern mining? (suggest: N≥10)
- [ ] Temporal resolution: should correlations be tested at step level or epoch level?
- [ ] Causal discovery on observational data—how to communicate limitations to users?
- [ ] LLM-generated hypotheses: should they be logged to allow reproducibility audits?

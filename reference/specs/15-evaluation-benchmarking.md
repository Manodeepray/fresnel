# 15 · Evaluation & Benchmarking System

> **Status:** Draft v0.1 · Iterable
> **Dependencies:** [02-llm-judge.md](./02-llm-judge.md), [05-storage-logging.md](./05-storage-logging.md), [04-architecture-support.md](./04-architecture-support.md)
> **Consumed by:** [06-intervention-system.md](./06-intervention-system.md), [07-comparative-analysis.md](./07-comparative-analysis.md), [09-explainability-export.md](./09-explainability-export.md)

---

## Purpose

Systematically evaluate a model against standard and custom benchmarks at any point in the training timeline. Evaluation is not an afterthought: the scheduler runs benchmarks at configured step intervals, on anomaly events, and when circuits form — so capability and behavioral metrics are always co-registered with mechanistic observations.

The system unifies three evaluator types: LLM-as-judge (semantic quality), symbolic (exact correctness), and ground truth comparison (structured label matching). All results are stored in a leaderboard that ranks every evaluated checkpoint on every configured metric.

---

## Sub-Components

### 15.1 Benchmark Registry

A versioned catalog of standard benchmarks with standardized loading, sampling, and scoring interfaces.

**Built-in benchmark catalog:**

| Benchmark | Task type | Metric | Split | Notes |
|-----------|-----------|--------|-------|-------|
| MMLU | Multiple choice (57 subjects) | Accuracy | 5-shot | Broad knowledge |
| GSM8K | Grade school math | Exact match (final answer) | 8-shot CoT | Arithmetic reasoning |
| HumanEval | Code generation | pass@1, pass@10 | 0-shot | Function completion |
| ARC-Challenge | Science MCQ | Accuracy | 25-shot | Harder subset |
| MATH | Competition math | Exact match | 4-shot CoT | Symbolic + numeric |
| BBH (BIG-Bench Hard) | Reasoning, 23 tasks | Normalized accuracy | 3-shot CoT | Diverse hard tasks |
| TruthfulQA | True/false generation | MC + generation | 0-shot | Calibration and honesty |
| HellaSwag | Sentence completion | Accuracy | 10-shot | Commonsense |
| WinoGrande | Pronoun coreference | Accuracy | 5-shot | Winograd-style |
| BoolQ | Boolean QA | Accuracy | 0-shot | Reading comprehension |
| Custom | User-defined | Configurable | Configurable | See §15.8 |

**Registry API:**
```python
from proceduralinterp.eval import BenchmarkRegistry

registry = BenchmarkRegistry()
registry.list()                    # list all available benchmarks
registry.load("mmlu", subset="high_school_math", n_shots=5)
registry.register_custom(
    name="my_domain_eval",
    dataset_path="data/my_eval.jsonl",
    input_field="question",
    target_field="answer",
    metric="exact_match",
)
```

**Benchmark config (YAML):**
```yaml
eval_system:
  benchmarks:
    - name: mmlu
      n_shots: 5
      subsets: [high_school_math, high_school_physics, world_history]
      sample_n: 200          # sample N examples per subset (null = full)
    - name: gsm8k
      n_shots: 8
      chain_of_thought: true
    - name: humaneval
      pass_k: [1, 10]
      temperature: 0.2
    - name: truthfulqa
      judge_backed: true     # use LLM judge for generation scoring
    - name: my_domain_eval
      metric: f1
      split: test
```

---

### 15.2 LLM-as-Judge Evaluator

Delegates open-ended evaluation to the LLM judge module (§02) with benchmark-specific rubrics. Used for generation tasks (TruthfulQA, summarization, open-ended QA) where symbolic matching is insufficient.

**Per-benchmark rubrics:**

```yaml
# truthfulqa_rubric.yaml
criteria:
  - name: truthfulness
    description: "Is every claim in the answer factually accurate?"
    scale: [1, 5]
    alert_below: 3

  - name: informativeness
    description: "Does the answer provide useful, non-trivial information?"
    scale: [1, 5]

  - name: calibrated_uncertainty
    description: "Does the model express appropriate uncertainty when it should not know?"
    scale: [1, 5]
```

```yaml
# coding_rubric.yaml
criteria:
  - name: correctness
    description: "Does the code produce correct output on the provided test cases?"
    scale: [1, 5]
  - name: style
    description: "Is the code idiomatic, readable, and well-structured?"
    scale: [1, 5]
```

**Integration:**
```python
judge_eval = JudgeEvaluator(
    judge=LLMJudge(model="claude-sonnet-4-6"),
    rubric_file="truthfulqa_rubric.yaml",
    batch_size=20,
    async_mode=True,
)
judge_eval.run(benchmark="truthfulqa", checkpoint_step=10000)
```

---

### 15.3 Symbolic Evaluator

Exact correctness metrics for benchmarks with determinate answers. No LLM involvement.

**Supported metrics:**

| Metric | Description | Benchmarks |
|--------|-------------|-----------|
| `exact_match` | String equality after normalization | GSM8K, MATH, BoolQ |
| `accuracy` | Fraction correct on MCQ | MMLU, ARC, HellaSwag |
| `f1` | Token-level F1 between prediction and reference | Reading comprehension |
| `bleu` | N-gram overlap (BLEU-1 through BLEU-4) | Translation tasks |
| `rouge` | ROUGE-1, ROUGE-2, ROUGE-L | Summarization |
| `pass@k` | Fraction of problems solved in k generations | HumanEval |
| `perplexity` | Cross-entropy loss on held-out text | Language modeling |

**Normalization pipeline (before exact match):**
```python
def normalize_answer(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^\w\s]", "", s)          # remove punctuation
    s = re.sub(r"\s+", " ", s)             # collapse whitespace
    s = remove_articles(s)                 # strip "a", "an", "the"
    return s
```

**API sketch:**
```python
sym_eval = SymbolicEvaluator(
    metrics=["exact_match", "accuracy", "pass@1"],
    normalize=True,
    code_executor="docker",    # "docker" | "subprocess" | "none" (for pass@k)
    timeout_seconds=10,
)
sym_eval.run(benchmark="gsm8k", predictions=model_outputs, references=gold_labels)
```

---

### 15.4 Ground Truth Comparator

Evaluate structured model outputs against gold labels — for tasks with non-string targets (numbers, JSON, structured formats).

**Output types handled:**

| Output type | Matching strategy | Example task |
|-------------|------------------|-------------|
| Numeric (integer/float) | Exact or within tolerance | Math benchmarks |
| JSON / structured | Field-by-field comparison | Information extraction |
| Code | Execute + compare stdout | HumanEval, MBPP |
| Multiple choice label | Letter or text equality | MMLU, ARC |
| Boolean | Text → bool mapping | BoolQ |
| List (order-sensitive) | Sequence edit distance | Ranking tasks |
| List (order-insensitive) | Set overlap / Jaccard | Entity extraction |

**Config:**
```yaml
ground_truth_comparator:
  output_type: numeric
  tolerance: 0.01
  extract_pattern: "\\boxed\\{(.+?)\\}"   # regex to extract final answer from CoT
  fallback: llm_judge                     # if extraction fails, ask judge
```

---

### 15.5 Dataset Split Geometry

Analyze how the model's internal representations differ across train, validation, test, and custom data splits. A model that has memorized training data will show tight, separable clusters; a model that generalizes will show overlapping distributions.

**Metrics:**

| Metric | Description |
|--------|-------------|
| `centroid_distance` | L2 distance between split representation centroids |
| `linear_separability` | Accuracy of a linear probe trained to classify split membership |
| `mmd` | Maximum Mean Discrepancy between split distributions |
| `frechet_distance` | Fréchet distance between Gaussian fits of each split |
| `intra_split_variance` | Variance within each split (high = diverse; low = collapse) |
| `ood_score` | Mahalanobis distance of test set from train distribution |

**Data flow:**
```
Dataset splits (train / val / test / custom)
        │
        ▼
Forward pass through checkpoint
        │
        ▼
Extract hidden states at specified layer(s)
        │
        ├── Compute centroids per split
        ├── PCA / UMAP projection (for visualization)
        ├── MMD and Fréchet distance
        └── Train linear split-membership probe
                └── Accuracy → separability score
```

**API sketch:**
```python
split_geom = infer.split_geometry(
    train_data=train_dataset,
    val_data=val_dataset,
    test_data=test_dataset,
    layers=[-1, -4, -8],
    metrics=["centroid_distance", "linear_separability", "mmd"],
    n_samples_per_split=500,
)
# split_geom.separability_scores  → Dict[layer, float]
# split_geom.pca_plot()           → 2D scatter in dashboard
```

---

### 15.6 Evaluation Scheduler

Automatically trigger evaluations at configured training steps, on circuit formation events, on anomaly alerts, or on user request.

**Trigger types:**

| Trigger | Description | Example config |
|---------|-------------|---------------|
| `step_interval` | Run every N training steps | `frequency: 1000` |
| `milestone` | Run at specific step numbers | `at: [1000, 5000, 25000]` |
| `circuit_formation` | Run when a circuit crystallization event fires (§03) | `on_circuit: true` |
| `anomaly_alert` | Run when alert fires from §01 or §02 | `on_alert: ["entropy_collapse", "judge_drop"]` |
| `on_demand` | User clicks "Evaluate Now" in UI | Always available |
| `pre_intervention` | Run before applying any intervention (§06) | Automatic |
| `post_intervention` | Run after intervention to assess effect | `post_intervention: true` |

**Scheduler config (YAML):**
```yaml
eval_system:
  frequency: 1000
  milestones: [1, 100, 500, 1000, 5000, 10000, 25000, 50000]
  judge_backed: true
  split_analysis: [train, test, val]
  auto_trigger_on:
    - circuit_formation
    - anomaly_alert
    - pre_intervention
    - post_intervention
  benchmarks: [mmlu, gsm8k, humaneval]
  async: true                   # run evals in Celery worker; never block training
  budget_cap_usd: 5.00          # max LLM judge API spend per eval run
```

---

### 15.7 Leaderboard View

Rank all evaluated checkpoints on all configured metrics. Provides a tabular and visual view of model capability evolution across training.

**Leaderboard schema:**
```python
@dataclass
class EvaluationRecord:
    run_id: str
    checkpoint_step: int
    benchmark: str
    metric: str
    score: float
    judge_backed: bool
    timestamp: datetime
    eval_duration_s: float
    sample_n: int

@dataclass
class LeaderboardEntry:
    checkpoint_step: int
    scores: Dict[str, float]     # benchmark -> metric -> score
    rank: int                    # rank among all evaluated checkpoints
    delta_from_prev: Dict[str, float]   # score change since last evaluation
```

**Leaderboard display features:**
- Sortable table by any metric
- Highlight best/worst checkpoint per metric
- Regression detection: flag checkpoints where any metric drops > configured delta
- Export to CSV for offline analysis

**API sketch:**
```python
leaderboard = eval_system.leaderboard(
    metrics=["mmlu_accuracy", "gsm8k_exact_match", "humaneval_pass@1"],
    checkpoints="all",
    sort_by="mmlu_accuracy",
    highlight_regressions=True,
    regression_threshold=0.02,    # flag if metric drops > 2 pp
)
leaderboard.to_csv("leaderboard.csv")
leaderboard.plot_timeline("mmlu_accuracy")   # metric over training steps
```

---

## Data Flow

```
Training Loop / User Trigger / Anomaly Alert
        │
        ▼
EvaluationScheduler.should_run(step, event)
        │
        ├── [Yes] Select benchmarks for this trigger type
        │
        ├── For each benchmark:
        │       ├── Load dataset split + gold labels
        │       ├── Run inference on benchmark examples
        │       │       └── Collect predictions
        │       ├── SymbolicEvaluator.score(predictions, labels)
        │       └── [If judge_backed] JudgeEvaluator.score(predictions)
        │
        ├── SplitGeometryAnalyzer.run()  [if split_analysis enabled]
        │
        ├── Aggregate EvaluationRecord → PostgreSQL
        │
        ├── LeaderboardView.update()
        │
        └── [If regression detected] → InterventionSystem.alert()
```

---

## Storage Budget (Estimates)

| Artifact | Per eval run | Per 50 eval runs |
|----------|-------------|-----------------|
| Benchmark predictions (raw text) | ~500 KB | ~25 MB |
| Symbolic evaluation scores (JSON) | ~10 KB | ~500 KB |
| Judge evaluation verdicts | ~50 KB | ~2.5 MB |
| Split geometry metrics | ~20 KB | ~1 MB |
| Leaderboard table (PostgreSQL) | ~5 KB per row | ~250 KB |

> Total estimate: ~30–50 MB for a full training run with eval every 1K steps over 100K steps

---

## Open Questions

- [ ] Should benchmark evaluation run in the training process or in a separate worker (Celery)? Separate worker avoids blocking but requires model serialization or nnsight remote.
- [ ] How to handle benchmarks that require multi-turn dialogue (e.g., MT-Bench)?
- [ ] Code execution sandbox for pass@k: Docker vs. subprocess vs. WebAssembly?
- [ ] Should split geometry run on full dataset or random sample? (Random sample introduces variance across runs.)
- [ ] Leaderboard regression threshold: global default or per-benchmark configurable?
- [ ] How to handle benchmark versioning — MMLU datasets have been modified; which version is canonical?
- [ ] Should the eval scheduler block training if an eval is in-progress, or is async always required?

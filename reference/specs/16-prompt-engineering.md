# 16 · Prompt Engineering Platform

> **Status:** Draft v0.1 · Iterable
> **Dependencies:** [02-llm-judge.md](./02-llm-judge.md), [05-storage-logging.md](./05-storage-logging.md), [14-inference-interp.md](./14-inference-interp.md)
> **Consumed by:** [15-evaluation-benchmarking.md](./15-evaluation-benchmarking.md), [07-comparative-analysis.md](./07-comparative-analysis.md)

---

## Purpose

Systematize prompt design, optimization, and management as a first-class engineering activity. Raw prompts are a major source of behavioral variance — two identical models can produce vastly different outputs depending on prompt formulation. This module enables: (1) access to high-quality frontier prompts curated from leading models, (2) automated gradient-free optimization of prompts against judge-backed objectives, (3) A/B testing with mechanistic insight into representation impact, and (4) full version control tied to experiment IDs.

---

## Sub-Components

### 16.1 Frontier Prompt Library

A curated, versioned library of system prompts and prompt templates from leading frontier models, organized by domain and model family.

**Model families indexed:**

| Family | Sources |
|--------|---------|
| Anthropic Claude | Claude 3 Haiku / Sonnet / Opus defaults; Constitutional AI prefix; harmlessness preambles |
| OpenAI GPT-4 | GPT-4 system defaults; ChatGPT operator system prompts (public disclosures) |
| Google Gemini | Gemini Ultra / Pro system instructions (public) |
| Meta Llama | Llama 3 / Llama 3.1 default system prompts; `<|system|>` defaults |
| Mistral / Mixtral | Mistral Instruct defaults; Mixtral 8×7B system prompt |
| Community | HuggingFace Open LLM Leaderboard top-ranked prompt configurations |

**Domain taxonomy:**

```
frontier_library/
├── coding/
│   ├── code_completion.yaml
│   ├── code_review.yaml
│   └── test_generation.yaml
├── reasoning/
│   ├── chain_of_thought.yaml
│   ├── step_by_step.yaml
│   └── socratic.yaml
├── safety/
│   ├── constitutional_ai.yaml
│   ├── harmlessness_preamble.yaml
│   └── refusal_style.yaml
├── creative/
│   ├── storytelling.yaml
│   └── brainstorming.yaml
└── domain/
    ├── medical.yaml
    ├── legal.yaml
    └── scientific.yaml
```

**Prompt entry schema (YAML):**
```yaml
# frontier_library/coding/code_completion.yaml
name: "Expert Code Completion"
version: "1.2.0"
source_model: "claude-opus-4-6"
domain: coding
tags: [completion, python, docstring]
added: "2025-06-01"
system_prompt: |
  You are an expert software engineer. When completing code:
  - Follow existing style and conventions in the file
  - Add type annotations where absent
  - Write a docstring if none exists
  - Never introduce breaking changes
notes: "Works well for Python; adapter needed for JS/TS style conventions."
```

**API:**
```python
from proceduralinterp.prompts import FrontierLibrary

lib = FrontierLibrary()
lib.search(domain="coding", tags=["python"])
lib.get("Expert Code Completion", version="1.2.0")
lib.compare(
    prompt_a="constitutional_ai",
    prompt_b="harmlessness_preamble",
    test_inputs=my_inputs,
    judge=LLMJudge(model="claude-sonnet-4-6"),
)
```

---

### 16.2 Prompt Optimizer

Automatically improve a prompt against a defined objective using gradient-free search. No model weights are modified — only the prompt text changes.

**Optimization methods:**

| Method | Description | Best for |
|--------|-------------|----------|
| `APE` (Auto Prompt Engineer) | LLM proposes candidate prompts; scored by judge | General; fast |
| `EvoPrompt` | Evolutionary algorithm over prompt population | Exploration-heavy tasks |
| `BO` (Bayesian Optimization) | Embed prompt + BO in continuous space | Expensive objectives |
| `ProTeGi` | Gradient of judge score used as textual feedback to LLM editor | Iterative refinement |
| `soft_prompt` | Trainable token embeddings (requires gradient access to model) | When model is available for fine-tuning |

**Optimization loop:**
```
Initialize: seed_prompt (user-provided or from frontier library)
Objective:  judge_score(predictions | prompt) on validation_set

For N iterations:
    1. Propose K candidate prompt variants (via LLM or evolution)
    2. Run each variant on M validation examples
    3. Score each variant with SymbolicEvaluator + JudgeEvaluator
    4. Select top-P variants as next generation
    5. Log all variants with scores to prompt_history

Return: best_prompt, optimization_trace
```

**API sketch:**
```python
optimizer = PromptOptimizer(
    seed_prompt="Answer the following question:",
    method="ProTeGi",
    objective="gsm8k_exact_match",         # benchmark metric or custom callable
    judge=LLMJudge(model="claude-sonnet-4-6"),
    validation_set=gsm8k_val[:50],
    n_iterations=20,
    candidates_per_iter=5,
    max_prompt_tokens=200,
)

result = optimizer.run()
# result.best_prompt         → str
# result.optimization_trace  → List[PromptCandidate]
# result.score_history       → List[float]
# result.plot()              → score-over-iteration chart in dashboard
```

---

### 16.3 Template Library

Parameterized prompt templates with variable slots, template inheritance, and versioning.

**Template format:**
```yaml
# templates/few_shot_qa.yaml
name: few_shot_qa
version: "1.0.0"
description: "Few-shot QA template with configurable shot count and domain"
variables:
  domain:
    type: str
    default: "general knowledge"
  n_shots:
    type: int
    default: 3
    range: [0, 10]
  cot:
    type: bool
    default: false

system_prompt: |
  You are a helpful assistant specializing in {{ domain }}.
  {% if cot %}Think step by step before answering.{% endif %}

few_shot_block: |
  {% for example in examples[:n_shots] %}
  Q: {{ example.question }}
  A: {{ example.answer }}
  {% endfor %}

query_block: |
  Q: {{ query }}
  A:

inherits: base_assistant_v1   # optional: merge fields from parent template
```

**Template inheritance example:**
```
base_assistant_v1
    └── few_shot_qa          (adds shot block and query block)
            └── few_shot_math_cot    (overrides domain + enables cot)
```

**API:**
```python
from proceduralinterp.prompts import TemplateLibrary

lib = TemplateLibrary()
template = lib.get("few_shot_qa")
prompt = template.render(
    domain="mathematics",
    n_shots=5,
    cot=True,
    examples=gsm8k_train[:5],
    query="What is 3 + 7?",
)
template.save_version()      # increment version and persist to DB
```

---

### 16.4 Prompt A/B Tester

Compare two prompt variants on the same model and input set, scoring both with the judge and symbolic evaluator, and testing for statistical significance.

**Comparison dimensions:**
- Output quality (judge scores on configured rubric)
- Exact correctness (symbolic metrics)
- Internal representation distance: do the two prompts produce similar hidden states?
- Response length and token distribution
- Latency / inference cost

**Statistical testing:**
```python
# Under the hood
from scipy.stats import mannwhitneyu, bootstrap

# Non-parametric comparison of judge scores
stat, p_value = mannwhitneyu(scores_a, scores_b, alternative="two-sided")
ci_delta = bootstrap((scores_a - scores_b,), np.mean, confidence_level=0.95)
```

**A/B test output:**
```json
{
  "prompt_a": "Answer the following question:",
  "prompt_b": "You are an expert. Think step by step:",
  "n_examples": 100,
  "metrics": {
    "judge_score_a": 3.4,
    "judge_score_b": 4.1,
    "delta": +0.7,
    "p_value": 0.003,
    "significant": true,
    "ci_95": [0.4, 1.0]
  },
  "winner": "prompt_b",
  "representation_distance": {
    "layer_12_centroid_l2": 0.42,
    "layer_12_linear_separability": 0.81
  }
}
```

**API sketch:**
```python
ab = PromptABTester(
    model=checkpoint.load("step_10000"),
    judge=LLMJudge(model="claude-sonnet-4-6"),
    test_inputs=validation_set[:100],
    gold_labels=gold[:100],
    layers_for_repr=[12, 24],      # layers to compare representations at
    alpha=0.05,                    # significance level
)
result = ab.compare(
    prompt_a="Answer the following question:",
    prompt_b="You are an expert. Think step by step:",
)
```

---

### 16.5 Representation Impact Analyzer

Measure how changing the prompt changes the model's internal activations — connecting prompt engineering to mechanistic interpretability.

**What it measures:**

| Metric | Description | Layer(s) |
|--------|-------------|----------|
| `centroid_distance` | L2 distance between mean hidden states for each prompt | Per layer |
| `cka_similarity` | Centered Kernel Alignment between activation matrices | Per layer |
| `pca_overlap` | Variance explained by shared PCA components | Final layer |
| `linear_separability` | Can a linear probe tell the two prompts apart from activations? | Per layer |
| `attention_entropy_delta` | Change in attention entropy per head | All heads |
| `logit_diff` | Change in logit for target token across the two prompts | All layers |

**Visualization:**
- Layer-by-layer centroid distance heatmap (prompt A vs. B, across layers)
- PCA scatter: activations colored by prompt variant
- Head-level attention delta: which heads changed behavior most?

**API sketch:**
```python
repr_impact = PromptRepresentationAnalyzer(
    model=checkpoint.load("step_10000"),
    layers="all",
    metrics=["centroid_distance", "cka_similarity", "linear_separability"],
)
impact = repr_impact.compare(
    prompt_a=template_a,
    prompt_b=template_b,
    inputs=validation_set[:50],
)
# impact.layer_heatmap()       → centroid distance across layers
# impact.pca_scatter()         → 2D PCA projection
# impact.most_affected_heads() → heads sorted by attention delta
```

---

### 16.6 AI-Generated Template Formatter

Automatically convert any prompt or template between model-specific chat formats. Supports all common instruct fine-tuning formats.

**Supported formats:**

| Format name | Used by | Template structure |
|-------------|---------|-------------------|
| `chatml` | OpenAI GPT-4, many HuggingFace models | `<\|im_start\|>role\ncontent<\|im_end\|>` |
| `llama3` | Llama 3, Llama 3.1 | `<\|begin_of_text\|>...<\|start_header_id\|>` |
| `alpaca` | Alpaca fine-tunes | `### Instruction:\n### Input:\n### Response:` |
| `gemma` | Gemma / Gemma 2 | `<start_of_turn>user\n...<end_of_turn>` |
| `mistral` | Mistral Instruct | `[INST] ... [/INST]` |
| `phi3` | Phi-3 | `<\|user\|>...<\|assistant\|>` |
| `zephyr` | Zephyr / OpenHermes | `<\|system\|>...<\|user\|>...<\|assistant\|>` |
| `raw` | Base models (no instruct tuning) | Plain string |

**Auto-detection:**
```python
from proceduralinterp.prompts import FormatConverter

conv = FormatConverter()
detected = conv.detect(raw_prompt_string)   # returns format name
converted = conv.convert(
    prompt=my_prompt,
    source_format="chatml",
    target_format="llama3",
)
```

**Format round-trip validation:**
- Parse source format → structured message list
- Re-serialize to target format
- Verify no content loss via hash comparison on message bodies

---

### 16.7 Prompt History

Version-controlled prompt storage, tied to experiment IDs and training steps.

**Storage schema (PostgreSQL):**
```sql
CREATE TABLE prompt_versions (
    id            UUID PRIMARY KEY,
    experiment_id VARCHAR NOT NULL,
    name          VARCHAR NOT NULL,
    version       SEMVER NOT NULL,
    content       TEXT NOT NULL,
    template_vars JSONB,
    format        VARCHAR,           -- chatml, llama3, etc.
    parent_id     UUID REFERENCES prompt_versions(id),
    checkpoint_step INT,             -- step at which this prompt was used
    judge_score   FLOAT,
    benchmark     VARCHAR,
    created_at    TIMESTAMPTZ DEFAULT now(),
    tags          TEXT[],
    notes         TEXT
);
```

**API:**
```python
history = PromptHistory(experiment_id="run_042")
history.save(prompt=my_prompt, name="gsm8k_cot_v3", step=10000, score=0.72)
history.diff("gsm8k_cot_v2", "gsm8k_cot_v3")   # text diff + score comparison
history.rollback("gsm8k_cot_v1")                # restore prior version
history.export("gsm8k_cot", format="markdown")  # human-readable changelog
```

---

## Data Flow

```
User / Optimizer / Scheduler
        │
        ▼
PromptManager.select_or_optimize(objective, model, checkpoint)
        │
        ├── [If new] FrontierLibrary.search() or TemplateLibrary.render()
        │
        ├── [If optimize] PromptOptimizer.run()
        │       ├── LLM proposes variants
        │       ├── JudgeEvaluator / SymbolicEvaluator score variants
        │       └── Best variant promoted
        │
        ├── PromptABTester.compare(variant_a, variant_b)
        │       ├── InferenceInterp.run() on both variants
        │       └── RepresentationImpactAnalyzer.compare()
        │
        ├── FormatConverter.convert(prompt, target_format)
        │
        └── PromptHistory.save(prompt, step, score)
                └── PostgreSQL → linked to experiment_id
```

---

## Storage Budget (Estimates)

| Artifact | Per entry | Per 1000 entries |
|----------|-----------|-----------------|
| Prompt version (text) | ~2 KB | ~2 MB |
| Optimization trace (all candidates) | ~50 KB | ~50 MB |
| A/B test result (JSON + repr metrics) | ~20 KB | ~20 MB |
| Frontier library (all templates) | ~500 KB total | — |
| Template renders (ephemeral) | Not persisted | — |

---

## Open Questions

- [ ] Frontier prompt library: who maintains it and how is curation quality enforced? Should it pull from a community-maintained registry or be manually curated per release?
- [ ] Soft prompt tuning requires gradient access to the model — should this trigger a mini-training run managed by Module 17 (Session Manager), or be a completely separate lightweight path?
- [ ] Representation impact: CKA is expensive for large activation matrices; approximate CKA or linear CKA instead?
- [ ] Prompt A/B tester: how many validation examples are needed for a statistically reliable result? (Depends on effect size, which is unknown ahead of time.)
- [ ] FormatConverter auto-detection: what happens with custom or mixed-format prompts from fine-tuned models?
- [ ] Should optimization results feed back automatically into the benchmark eval scheduler (Module 15)?
- [ ] How to handle prompts with images or multimodal inputs in the template formatter?

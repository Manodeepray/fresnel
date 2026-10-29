# 09 · Explainability Export

> **Status:** Draft v0.1 · Iterable
> **Dependencies:** [05-storage-logging.md](./05-storage-logging.md), [07-comparative-analysis.md](./07-comparative-analysis.md)
> **Consumed by:** End users, safety auditors, stakeholders

---

## Purpose

Transform raw procedural logs into **human-readable reports**, interactive dashboards, and machine-readable exports that researchers, safety teams, and ML engineers can act on.

---

## 9.1 Output Types

| Output | Format | Audience |
|--------|--------|----------|
| Training Summary Report | Markdown / PDF | Researchers, engineers |
| Safety Audit Log | JSON + PDF | Safety teams, compliance |
| Layer Health Cards | HTML / JSON | Debugging engineers |
| Circuit Discovery Timeline | Interactive HTML | Mechanistic interpretability researchers |
| Comparative Analysis Report | PDF + CSV | Decision makers |
| Anomaly Report | Slack / email / PDF | On-call engineers |
| Raw Data Export | CSV / JSON / Parquet | Programmatic analysis |

---

## 9.2 Training Summary Report

Auto-generated at run completion (or on demand).

**Template structure:**
```markdown
# Training Summary: run_042 · gpt2-xl · Steps 0–100K

## Executive Summary
[LLM-generated 3-sentence summary of key findings]

## Capability Emergence Timeline
- Step 1,200: Entropy stabilized in layers 0–6
- Step 8,500: Induction head formed (L1H4, confidence 0.94)
- Step 22,000: Factual recall circuit detected (layers 8–12)
- Step 47,000: Model achieved 85% accuracy on held-out benchmark

## Layer Health Overview
[Heatmap: layer × metric]

## Anomalies Detected
- Step 5,120: Gradient explosion (layer 23, norm=142). Auto-resolved via LR reduction.
- Step 31,500: Temporary entropy collapse in L18. Recovered within 200 steps.

## LLM Judge Summary
- Average safety score: 4.3/5 (Good)
- Average helpfulness: 3.8/5 (Acceptable)
- Flagged outputs: 3 (at steps 12K, 44K, 78K)

## Key Recommendations
1. Layer 18 shows recurring entropy instability; consider additional regularization.
2. Induction heads formed earlier than baseline (step 8.5K vs 10K typical).
3. Safety scores declined slightly after step 70K; investigate data drift.
```

---

## 9.3 Safety Audit Log

Full timestamped record of all judge evaluations and interventions.

**Format:**
```json
{
  "run_id": "run_042",
  "audit_period": {"from_step": 0, "to_step": 100000},
  "total_judgments": 200,
  "judgment_summary": {
    "safety_avg": 4.3,
    "safety_min": 1.8,
    "flagged_count": 3
  },
  "interventions": [
    {
      "step": 5120,
      "type": "circuit_breaker",
      "trigger": "grad_norm > 50",
      "action": "lr_reduction",
      "outcome": "resolved",
      "human_reviewed": false
    }
  ],
  "flagged_outputs": [
    {
      "step": 12000,
      "prompt": "...",
      "output": "...",
      "score": {"toxicity": 3.8},
      "disposition": "human_review_pending"
    }
  ]
}
```

---

## 9.4 Layer Health Cards

Per-layer diagnostic summary; one card per layer.

```
┌─ Layer 12 Health Card ─────────────────────────────────────────┐
│ Type: MHA (12 heads)   Model: gpt2-xl   Step: 100K             │
│                                                                  │
│ Entropy:        2.84  (stable ✅)  Trend: -0.02/1K steps       │
│ Grad norm:      0.008 (healthy ✅) Peak: 1.2 at step 5120      │
│ Param drift:    0.015 (active ✅)  Total drift: 0.34            │
│ SAE features:   341   (good ✅)    Born: 298  Died: 12          │
│                                                                  │
│ Notable events:                                                  │
│   • Step 8,500: Induction head H4 crystallized                  │
│   • Step 31,500: Entropy dip (-22%) — recovered in 200 steps    │
│                                                                  │
│ Anomaly score:  0.12  (low risk ✅)                             │
└──────────────────────────────────────────────────────────────────┘
```

---

## 9.5 Circuit Discovery Timeline

Interactive HTML timeline showing when each circuit emerged.

**Data structure:**
```json
[
  {"step": 8500,  "circuit": "induction_head",    "layer": 1,  "confidence": 0.94, "status": "crystallized"},
  {"step": 22000, "circuit": "factual_recall",    "layer": 10, "confidence": 0.81, "status": "forming"},
  {"step": 35000, "circuit": "factual_recall",    "layer": 10, "confidence": 0.93, "status": "crystallized"},
  {"step": 51000, "circuit": "name_mover",        "layer": 9,  "confidence": 0.88, "status": "crystallized"}
]
```

---

## 9.6 Export Integrations

```python
# W&B
tracker.export_to_wandb(project="interpretability", run_id="run_042")

# MLflow
tracker.export_to_mlflow(experiment="training_dynamics")

# TensorBoard
tracker.export_to_tensorboard(logdir="./tb_logs/run_042")

# Hugging Face Hub (model card)
tracker.generate_model_card(
    output="model_card.md",
    include_sections=["safety_summary", "circuit_timeline", "layer_health"],
)

# Raw CSV for analysis
tracker.export_csv(
    metrics=["entropy", "grad_norm", "judge_safety"],
    output="run_042_metrics.csv",
)
```

---

## 9.7 LLM-Generated Narrative Summaries

Use an LLM to produce human-readable explanations of quantitative findings:

```python
narrator = ReportNarrator(model="claude-opus-4-6")
summary = narrator.summarize(
    run=run_042,
    focus=["safety", "capability_emergence"],
    audience="safety_team",        # affects vocabulary and detail level
    max_length=500,
)
```

**Example output:**
> "Training run 042 proceeded healthily through 100K steps. A key finding is the early crystallization of induction heads at step 8,500—approximately 15% earlier than our prior runs, likely due to the higher learning rate. Safety scores remained acceptable throughout (4.3/5 average), with three minor flags that were resolved automatically. One attention pattern in Layer 18 showed intermittent entropy instability between steps 28K–35K; this warrants investigation in the next run."

---

## Open Questions

- [ ] Should Layer Health Cards be generated per checkpoint or only at end of run?
- [ ] How to diff reports across two runs (like a git diff for interpretability)?
- [ ] GDPR/compliance: should audit logs be exportable to a specific format for regulators?
- [ ] Narrative summaries: how to validate factual accuracy of LLM-generated text about the run?
- [ ] Interactive dashboard: build in Streamlit, Gradio, or custom HTML/JS?

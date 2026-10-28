# Commands Reference

## Setup

```bash
# Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Step 1: Extract Logits

```bash
python extract_logits.py
```

This will:
- Load GPT-2 (124M) from HuggingFace
- Load the Anthropic HH-RLHF dataset
- Tokenize the first 50 prompts (padded/truncated to 128 tokens)
- Run forward passes and compute log-probabilities
- Save outputs to `outputs/`:
  - `logprobs.npy` — shape `(50, 128, 50257)`, full log-probability tensor
  - `token_ids.npy` — shape `(50, 128)`, input token IDs
  - `metadata.json` — model name, dataset, prompt texts, etc.

**Note**: On CPU this takes a few minutes. On GPU it's much faster. The logprobs file is ~1.2 GB.

## Step 2: Visualize

```bash
python visualize_3d.py
```

This will:
- Load the saved logprobs tensor
- Filter to top-K tokens per position (default K=200) for renderable density
- Generate an interactive 3D scatter plot using Plotly
- Save and auto-open `outputs/logit_volume.html` in your browser

## Configuration

Edit `config.py` to adjust:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `MODEL_NAME` | `"gpt2"` | HuggingFace model ID |
| `DATASET_NAME` | `"Anthropic/hh-rlhf"` | HuggingFace dataset ID |
| `SEQ_LEN` | `128` | Sequence length (pad/truncate) |
| `NUM_PROMPTS` | `50` | Number of prompts to process |
| `VIZ_MODE` | `"topk"` | `"topk"` or `"threshold"` |
| `TOP_K` | `200` | Tokens per position in topk mode |
| `LOGPROB_THRESHOLD` | `-5.0` | Min log-prob in threshold mode |

## File Overview

| File | Purpose |
|------|---------|
| `config.py` | Shared constants and paths |
| `extract_logits.py` | Model inference → saves logprobs to disk |
| `visualize_3d.py` | Loads logprobs → 3D interactive visualization |
| `requirements.txt` | Python dependencies |
| `commands.md` | This file |

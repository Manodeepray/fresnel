"""Shared configuration for 3D logit volume visualization."""

import os

# Model
MODEL_NAME = "gpt2"

# Dataset
DATASET_NAME = "Anthropic/hh-rlhf"

# Extraction parameters
SEQ_LEN = 128          # Fixed sequence length (pad/truncate)
NUM_PROMPTS = 50       # Number of datapoints to process
VOCAB_SIZE = 50257     # GPT-2 vocabulary size

# Output paths
OUTPUT_DIR = "outputs/"
LOGITS_FILE = os.path.join(OUTPUT_DIR, "logprobs.npy")
TOKEN_IDS_FILE = os.path.join(OUTPUT_DIR, "token_ids.npy")
METADATA_FILE = os.path.join(OUTPUT_DIR, "metadata.json")

# Visualization parameters
VIZ_MODE = "topk"      # "topk" or "threshold"
TOP_K = 200            # Top-K tokens per position to render
LOGPROB_THRESHOLD = -5.0  # Only render voxels above this log-prob (threshold mode)
HTML_OUTPUT = os.path.join(OUTPUT_DIR, "logit_volume.html")

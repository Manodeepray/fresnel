"""Extract log-probabilities from GPT-2 on Anthropic HH dataset.

Loads GPT-2 and the Anthropic HH-RLHF dataset, runs forward passes,
and saves log-probabilities as a numpy array for visualization.

Output shape: (NUM_PROMPTS, SEQ_LEN, VOCAB_SIZE)
"""

import json
import os

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

import config


def main():
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    print(f"Loading model: {config.MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(config.MODEL_NAME)
    model.eval()

    # GPT-2 has no pad token by default; use eos_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Using device: {device}")

    print(f"Loading dataset: {config.DATASET_NAME}")
    dataset = load_dataset(config.DATASET_NAME, split="train")

    # Extract the 'chosen' field from each example (the preferred response)
    texts = [example["chosen"] for example in dataset.select(range(config.NUM_PROMPTS))]

    print(f"Tokenizing {config.NUM_PROMPTS} prompts (seq_len={config.SEQ_LEN})")
    encodings = tokenizer(
        texts,
        max_length=config.SEQ_LEN,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )

    input_ids = encodings["input_ids"]  # (NUM_PROMPTS, SEQ_LEN)
    attention_mask = encodings["attention_mask"]

    # Process in batches to manage memory
    batch_size = 10
    all_logprobs = []

    print("Running forward passes...")
    for i in range(0, config.NUM_PROMPTS, batch_size):
        batch_end = min(i + batch_size, config.NUM_PROMPTS)
        batch_ids = input_ids[i:batch_end].to(device)
        batch_mask = attention_mask[i:batch_end].to(device)

        with torch.no_grad():
            outputs = model(input_ids=batch_ids, attention_mask=batch_mask)
            logits = outputs.logits  # (batch, seq_len, vocab_size)
            logprobs = torch.log_softmax(logits, dim=-1)

        all_logprobs.append(logprobs.cpu().numpy())
        print(f"  Processed prompts {i+1}-{batch_end}/{config.NUM_PROMPTS}")

    logprobs_array = np.concatenate(all_logprobs, axis=0)
    print(f"Logprobs shape: {logprobs_array.shape}")  # (NUM_PROMPTS, SEQ_LEN, VOCAB_SIZE)

    # Save logprobs
    print(f"Saving logprobs to {config.LOGITS_FILE}")
    np.save(config.LOGITS_FILE, logprobs_array)

    # Save token IDs for reference
    print(f"Saving token IDs to {config.TOKEN_IDS_FILE}")
    np.save(config.TOKEN_IDS_FILE, input_ids.numpy())

    # Save metadata
    metadata = {
        "model_name": config.MODEL_NAME,
        "dataset_name": config.DATASET_NAME,
        "seq_len": config.SEQ_LEN,
        "num_prompts": config.NUM_PROMPTS,
        "vocab_size": config.VOCAB_SIZE,
        "logprobs_shape": list(logprobs_array.shape),
        "texts": [t[:200] for t in texts],  # First 200 chars of each prompt
    }
    with open(config.METADATA_FILE, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata to {config.METADATA_FILE}")

    file_size_mb = os.path.getsize(config.LOGITS_FILE) / (1024 * 1024)
    print(f"Done. Logprobs file size: {file_size_mb:.1f} MB")


if __name__ == "__main__":
    main()

---
name: add-dataset
description: Download a text dataset (URL or Hugging Face) and train on it with data.char_dataset.
---
1. `list_datasets` first; it may already be there.
2. `download_dataset(source, name)`: `source` is an https URL to a plain-text file
   or `hf:<repo>[:<config>]` (optional `split`, `column`, default `text`).
   Capped at 50 MB. The user approves every download.
3. Use the returned absolute `path` as the `path` param of a `data.char_dataset`
   node (e.g. copy `nanogpt_logit_lens` and set_param on its data node).
4. Character-level models: keep the corpus small (a few MB) on CPU, and check
   `distinct_chars` in the result (thousands means a char model is a poor fit).

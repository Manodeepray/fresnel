---
name: add-model
description: Download a Hugging Face model (public, or gated/private with HF_TOKEN) to the FRESNEL home.
---
1. `list_models` first; it may already be there. It also says whether `hf_token_set`.
2. `download_model(repo)`: `repo` is the Hub id, e.g. `openai-community/gpt2`
   (optional `revision`, `max_mb`, default cap 2048 MB, max 4096). Only config,
   tokenizer and one copy of the weights (safetensors, else .bin) are fetched;
   the size is checked first. The user approves every download.
3. Gated repo (Llama, Gemma, ...)? The error says so: the user must accept the
   licence on huggingface.co and put `HF_TOKEN` in `.env`. Don't retry until they have.
4. Prefer small models on this CPU machine (gpt2 ~550 MB, distilgpt2 ~350 MB,
   EleutherAI/pythia-70m ~170 MB). Report the returned `path` and size.
5. The Inspector views cannot load Hugging Face models yet (the adapter is the
   next task); say so instead of calling inspect_* with the path.

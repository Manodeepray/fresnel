# Downloads: datasets and Hugging Face models

## What it is

Two ways to put data on disk under the FRESNEL home (`.fresnel/` by default):

| What | Lands in | Code |
|---|---|---|
| Text dataset (URL or `hf:<repo>`) | `<home>/datasets/<name>.txt` | `fresnel/runtime/datasets.py` |
| Hugging Face model repo | `<home>/models/<org>__<name>/` | `fresnel/runtime/hfmodels.py` |

Both are reachable **by hand** (CLI) and **by the agent** (tools). They are the
same functions, so a file the agent downloads and one you download are the
same thing (the "agents use the same surface as humans" rule).

## By hand

```bash
fresnel download dataset https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt tinyshakespeare
fresnel download dataset hf:roneneldan/TinyStories tinystories --max-mb 5
fresnel download model openai-community/gpt2              # ~550 MB, no token needed
fresnel download model meta-llama/Llama-3.2-1B --max-mb 4096   # gated: needs HF_TOKEN
fresnel datasets        # list what is on disk
fresnel models
```

Add `--home DIR` to use another home. Plain files work too: drop any UTF-8
`.txt` into `<home>/datasets/` and it is listed; any HF-format model folder
(with `config.json`) in `<home>/models/` is listed.

**HF_TOKEN.** Put `HF_TOKEN=hf_...` in `.env` (see `.env.example`). The CLI and
the server read `.env` from the directory you start them in. Gated models
(Llama, Gemma, ...) also need you to accept their licence on huggingface.co.
The token is passed to `huggingface_hub` and never printed, returned to the
agent, or written to disk by FRESNEL (`hf_token`, `runtime/hfmodels.py:51`;
`HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` and `HUGGINGFACE_TOKEN` are accepted).

## By the agent

- `list_datasets`, `list_models` (read; `list_models` also says whether
  `hf_token_set`, never the token): `fresnel/agent/lab_tools.py:260`.
- `download_dataset`, `download_model` (act: you approve every call):
  `lab_tools.py:291`. Prechecks reject bad repo ids / sizes before the
  approval prompt (`_check_model`, `:268`).
- Skills `add-dataset` and `add-model` (`fresnel/agent/skills/`).

## How the model download works

1. `_check_repo`: the id must be `<org>/<name>` (letters, digits, `._-`, no
   `..`), the revision a branch/tag/hash.
2. `_remote_files` (`runtime/hfmodels.py:98`): asks the Hub for every file and
   its size (`HfApi.model_info(files_metadata=True)`). Gated / missing /
   bad-revision errors become a plain message with the fix.
3. `pick_files` (`:72`): top-level config + tokenizer files and **one** copy of
   the weights, `*.safetensors` if present, else `pytorch_model*.bin`. TF,
   Flax, ONNX, GGUF, tflite copies are skipped (for gpt2 that is ~550 MB
   instead of ~3.5 GB).
4. The total is checked against the cap (default 2048 MB, `--max-mb` up to
   4096) **before** anything is written.
5. `snapshot_download(allow_patterns=files, local_dir=...)` fetches them;
   `fresnel_source.json` records repo, revision and files.

Datasets (`runtime/datasets.py:74`): a URL is read with the stdlib up to the
cap (50 MB); `hf:` streams rows from `datasets.load_dataset(streaming=True)`
and truncates at the cap.

## Rebuild it from scratch

1. `hfmodels.py`: repo-id regex, `pick_files`, a metadata call, a size check, a
   `snapshot_download` call. Keep the Hub behind two small functions
   (`_remote_files`, `_snapshot`) so tests can fake them.
2. Two agent tools in `lab_tools.py` (`list_models` read, `download_model` act)
   plus a precheck; add `list_models` to the read-only profile set.
3. CLI: `download {dataset,model}` sub-commands and `datasets` / `models`
   listings in `fresnel/cli.py:351`.
4. Tests: `tests/test_hfmodels.py` (no network: the Hub is faked).

## Extend it

- **Inspect a downloaded model:** the Hugging Face Inspector adapter (TODO) will
  load from `<home>/models/<org>__<name>/` and expose it as a checkpoint ref.
- **Another source** (e.g. a ModelScope mirror): another `_remote_files` /
  `_snapshot` pair behind the same `download`.

## Your notes

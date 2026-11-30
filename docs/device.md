# Device: CPU by default, any GPU from a dropdown

## What it is

Every node that holds tensors has a `device` param of its own param kind,
`ParamSpec("device")`. The values are:

| value | meaning |
|---|---|
| `cpu` | the CPU (the default for model nodes) |
| `cuda`, `cuda:N` | the current or the Nth NVIDIA GPU |
| `mps` | Apple GPU |
| `auto` | best available: cuda, then mps, then cpu |
| `inherit` | follow what this node is connected to (the default for trainers and datasets) |

What `inherit` does depends on the node:

- **Trainer** (`train.*`): trains wherever the model already is. Pick
  `cuda:1` on the model node and the trainer follows, so you choose the GPU in
  one place. An explicit trainer device still wins, and the move is logged
  (`[fresnel] moving model cpu -> cuda:0`).
- **Dataset** (`data.*`): keeps the data on the CPU, and the trainer moves each
  batch to its own device. That is the usual, memory-cheap choice. Pin a small
  dataset to `cuda:N` only if you want it resident on the GPU.
- **Model**: there is nothing upstream to follow, so `inherit` means cpu (model
  nodes don't offer it).

## Where it lives

- **The param kind.** `fresnel/graph/ports.py:87` `DEVICE_PATTERN` is the syntax
  check, run in `ParamSpec.check` (`:144`). `fresnel validate` rejects `"gpu"`
  before anything launches. The core stays torch-free, so validation checks
  syntax only and can't check whether this machine actually has `cuda:3`.
- **Meaning.** `fresnel/lib/devices.py:26` `resolve_device(device, like=None)`
  maps `auto` and `inherit` (via `like`: a module, a tensor or a device) to a
  concrete string.
- **What exists.** `fresnel/lib/devices.py:50` `list_devices()` returns CPU
  first, then each `cuda:N` with its name, total and free memory, then mps.
  Façade: `fresnel.models.list_devices`. The API serves it at
  `GET /api/system/devices` (`api/system.py`).
- **Nodes.** Model nodes (default `cpu`): `fresnel/nodes/models.py:44`, `:73`.
  Data nodes (default `inherit`): `fresnel/nodes/data.py:38`, `:67`. Trainer
  nodes (default `inherit`): `fresnel/nodes/train.py:69`, `:92`.
- **Trainer.** `fresnel/lib/train.py:78` resolves the device against the model.
  On CUDA, every step logs `gpu_mem_gb` (peak allocated, `train.py:436`), which
  appears in the Training tab under "other". The status file also records the
  device.
- **Checkpoints** load with `map_location="cpu"` first (`models.py:289`) and
  are moved afterwards, so a GPU-trained checkpoint opens on a CPU-only laptop.
- **UI.** `ui/src/components/DeviceSelect.tsx` fills a dropdown from
  `/system/devices`, showing for example `cuda:0 · RTX 4090 · 20.1/24.0 GB free`.
  The node param panel (`Inspector.tsx`) uses it for every `device` param.
  Choosing the default again clears the param, so the script stays minimal. A
  saved value this machine lacks shows as "not on this machine" and is not
  silently rewritten.
- **Inspector tab.** The "on" picker next to the checkpoint sets
  `inspectorDevice` in `ui/src/api/client.ts`. That value is merged into every
  `/inspector/*` request, so the views stay unchanged. The API checks it against
  `auto|cpu|mps|cuda[:N]` (`api/inspector.py:64`). Loaded models are cached per
  (checkpoint, mtime, device).

## Why

The user develops on a CPU laptop and trains on a GPU box (see
[remote.md](remote.md)). Because the device is a param rather than a code path,
the same graph runs on either machine by changing one dropdown, and the
generated script shows exactly where each thing was loaded:

```python
model = fresnel.models.nano_gpt(dataset, ..., device="cuda:1")
run = fresnel.train.sft(model, dataset, ..., device="inherit")
```

The device list comes from the **server**, which matters remotely: the browser
is on your laptop, but the GPUs it should offer are the box's.

## Rebuild it from scratch

1. Add `"device"` to `ParamKind` with a regex check in `ParamSpec.check`.
2. Write `resolve_device(device, like)` and `list_devices()` in a torch-side module.
3. Give each tensor-holding factory a `device` param and call `resolve_device` once.
4. In the trainer, resolve against the model, move the model, and move each batch.
5. Add `GET /system/devices`, then build a `<select>` from it for `type === 'device'`.

## How to extend it

- A new node that holds tensors declares
  `"device": ParamSpec("device", default="cpu" | "inherit", doc=...)` and calls
  `resolve_device(device, like=<upstream thing>)`. The canvas widget comes free.
- Multi-GPU (`device_map`, DDP) is **not** handled. One node goes to one device.
  Sharding a model across GPUs would need its own param, not an overload of this one.
- Verified on CPU only. GPU works by construction but has **not been tested** here.

## Your notes


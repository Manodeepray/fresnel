# 04 · Cross-Architecture Compatibility

> **Status:** Draft v0.1 · Iterable
> **Dependencies:** PyTorch, nnsight
> **Consumed by:** All analysis modules (§01–§03, §06)

---

## Purpose

Make all framework capabilities work with **any PyTorch model**, not just GPT-like transformers. Auto-discover hookable layers, infer structure, gracefully degrade for unsupported operations.

---

## Supported Architecture Classes

| Class | Examples | Hook strategy | Limitations |
|-------|----------|---------------|-------------|
| **Decoder-only transformers** | GPT-2, Llama, Mistral, Falcon | TransformerLens + nnsight | None (first-class) |
| **Encoder-only transformers** | BERT, RoBERTa, DeBERTa | nnsight hooks | Logit lens N/A (no unembedding) |
| **Encoder-decoder** | T5, BART, mT5 | nnsight hooks | Cross-attention needs custom handler |
| **CNNs** | ResNet, EfficientNet, ViT | Module hooks on Conv2d/Linear | No language lens |
| **RNNs / LSTMs** | Seq2seq, time series models | Hook on cell state | Entropy tracker adapted |
| **Mixture of Experts** | Mixtral, Switch Transformer | nnsight + custom router hooks | Expert load tracking needed |
| **Custom PyTorch** | Any `nn.Module` | Auto-discovery (see §4.1) | May degrade gracefully |

---

## 4.1 Auto-Discovery System

Automatically identify and categorize hookable layers without user configuration.

**Discovery algorithm:**
```python
def discover_layers(model: nn.Module) -> LayerMap:
    layer_map = {}
    for name, module in model.named_modules():
        layer_type = classify_module(module)
        if layer_type != LayerType.UNKNOWN:
            layer_map[name] = LayerInfo(
                type=layer_type,
                input_shape=infer_shape(module),
                is_hookable=True,
                suggested_analyses=ANALYSIS_MAP[layer_type],
            )
    return layer_map
```

**Module classification:**

| Module class | Detected as | Suggested analyses |
|--------------|-------------|-------------------|
| `nn.Linear` | `LINEAR` | Entropy, gradient flow, drift |
| `nn.MultiheadAttention` | `ATTENTION` | Attention patterns, induction heads |
| `nn.Conv2d` | `CONV` | Feature maps, activation entropy |
| `nn.LSTM`, `nn.GRU` | `RECURRENT` | Hidden state entropy, gate analysis |
| `nn.LayerNorm`, `nn.BatchNorm` | `NORM` | Activation statistics |
| Custom attention (e.g., flash attn) | `ATTENTION` (via signature detection) | Attention patterns |

**Graceful degradation:**
```
TransformerLens-compatible model → Full feature set
nnsight-compatible model         → Hook-based features (no built-in circuits)
Generic nn.Module                → Basic entropy + gradient tracking only
Unknown module                   → Skip + warn user
```

---

## 4.2 Architecture-Specific Adapters

### Transformer Adapter
```python
class TransformerAdapter(BaseAdapter):
    def get_residual_stream(self, layer: int) -> Tensor: ...
    def get_attention_patterns(self, layer: int) -> Tensor: ...
    def apply_logit_lens(self, hidden: Tensor) -> Tensor: ...
    def get_mlp_activations(self, layer: int) -> Tensor: ...
```

### CNN Adapter
```python
class CNNAdapter(BaseAdapter):
    def get_feature_maps(self, layer: int) -> Tensor: ...
    def get_spatial_entropy(self, layer: int) -> float: ...
    # logit_lens: N/A (no language model head)
    # attention_patterns: N/A
```

### RNN Adapter
```python
class RNNAdapter(BaseAdapter):
    def get_hidden_states(self, step: int) -> Tensor: ...
    def get_cell_states(self, step: int) -> Tensor: ...    # LSTM only
    def get_gate_activations(self, step: int) -> Tensor: ...
```

---

## 4.3 Hook Infrastructure

Built on nnsight's tracing model with extensions:

```python
# Low-level hook API
with model.trace(input):
    # Capture
    hidden = model.layers[12].output.save()
    grad   = model.layers[12].output.grad.save()

    # Intervene
    model.layers[6].output[:] = patched_activation
```

**Hook types supported:**

| Type | When | Use for |
|------|------|---------|
| `forward_hook` | After each module forward | Capture activations |
| `backward_hook` | After each module backward | Capture gradients |
| `forward_pre_hook` | Before each module forward | Intervention / patching |
| `full_backward_hook` | Gradients of input | Attribution patching |

---

## 4.4 Remote Execution (via NDIF)

For models too large for local hardware:

```python
tracker = InterpretabilityTracker(
    model="meta-llama/Llama-3-70B",
    execution="remote",           # use NDIF infrastructure
    ndif_endpoint="https://ndif.us/",
    local_cache=True,             # cache hook outputs locally
)
```

**Remote limitations:**
- Latency per hook call: ~50–200ms (network bound)
- Not suitable for real-time intervention (§06)
- Best for periodic checkpoint analysis, not step-by-step logging

---

## 4.5 Multi-Architecture Support Matrix

| Feature | Transformer | CNN | RNN | Custom |
|---------|------------|-----|-----|--------|
| Entropy tracking | ✅ | ✅ | ✅ | ✅ |
| Gradient flow | ✅ | ✅ | ✅ | ✅ |
| Logit lens | ✅ | ❌ | ❌ | ❌ |
| Attention patterns | ✅ | ❌ | ❌ | ❌ |
| SAE training | ✅ | ✅ | ✅ | ✅ |
| Circuit detection | ✅ | ❌ | ❌ | ❌ |
| Activation patching | ✅ | ✅ | ✅ | ✅ |
| Parameter drift | ✅ | ✅ | ✅ | ✅ |

---

## Open Questions

- [ ] How to detect custom attention implementations (flash attn, xformers)?
- [ ] FSDP and DeepSpeed: hook points may differ across sharding strategies?
- [ ] Auto-discovery on `torch.compile`-d models — hooks may be stripped?
- [ ] For MoE: track per-expert activations separately or aggregate?
- [ ] Should adapters be plugin-based (user can register new arch types)?

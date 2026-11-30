"""Model adapter: the one place the Inspector knows about a model's internals.

Every Inspector view (lens, attention, patching, directions, weights) needs the
same few things from a model: run it while recording intermediate activations,
run it while *replacing* some of them, decode the residual stream into tokens,
and find the weight matrices that write into the residual stream. An adapter
provides exactly that, so the views are architecture-agnostic.

Adding an architecture = one adapter class + `register_adapter`. Nothing in the
views changes. `NanoGPTAdapter` is the reference implementation; a Hugging Face
/ TransformerLens adapter is the natural next one.

Activation "sites", per layer `l` (names follow TransformerLens conventions):

- `resid_pre`  [B, T, d]       residual stream entering block l
- `attn_out`   [B, T, d]       what attention adds to the residual stream
- `mlp_out`    [B, T, d]       what the MLP adds
- `z`          [B, T, H, dh]   per-head attention output, before the out-projection
- `pattern`    [B, H, T, T]    attention probabilities (recorded, never patched)

plus `resid_final` [B, T, d], the stream after the last block (layer = n_layers).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

Hook = Callable[[str, int, torch.Tensor], torch.Tensor | None]
"""`hook(site, layer, tensor) -> replacement or None`. Lets patching overwrite."""


@dataclass
class Cache:
    """Activations recorded during one forward pass, keyed by (site, layer)."""

    acts: dict[tuple[str, int], torch.Tensor] = field(default_factory=dict)
    logits: torch.Tensor | None = None

    def __getitem__(self, key: tuple[str, int]) -> torch.Tensor:
        return self.acts[key]

    def resid(self) -> list[torch.Tensor]:
        """Residual stream after the embedding and after every block: L+1 entries."""
        n = 1 + max(layer for site, layer in self.acts if site == "resid_pre")
        return [self.acts[("resid_pre", i)] for i in range(n)] + [
            self.acts[("resid_final", n)]
        ]


class NanoGPTAdapter:
    """Adapter for `fresnel.lib.models.NanoGPT`.

    The forward is re-implemented here, step by step, rather than hooked. That
    is a deliberate trade: it duplicates ~15 lines of `NanoGPT.forward`, but it
    exposes per-head outputs and attention patterns (which the model's fused
    `scaled_dot_product_attention` never materialises) and makes patching a
    plain `if` instead of hook bookkeeping. `test_inspector.py` checks that the
    two forwards agree, so the duplication cannot drift silently.
    """

    def __init__(self, model: nn.Module, vocab: list[str] | None = None) -> None:
        self.model = model.eval()
        self.vocab: list[str] | None = vocab or getattr(model, "vocab", None)
        self.n_layers: int = len(model.blocks)  # type: ignore[arg-type]
        self.n_heads: int = model.blocks[0].attn.n_head  # type: ignore[index,union-attr]
        self.d_model: int = model.d_model  # type: ignore[assignment]
        self.device = next(model.parameters()).device

    # -- tokens ------------------------------------------------------------

    def encode(self, text: str) -> torch.Tensor:
        if self.vocab is None:
            raise ValueError("model has no vocab; load it from a FRESNEL checkpoint")
        stoi = {c: i for i, c in enumerate(self.vocab)}
        ids = [stoi[c] for c in text if c in stoi]
        if not ids:
            raise ValueError(f"no characters of {text!r} are in the model's vocab")
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    def token_str(self, i: int) -> str:
        if self.vocab is None or not 0 <= i < len(self.vocab):
            return f"<{i}>"
        ch = self.vocab[i]
        return "\\n" if ch == "\n" else ch

    # -- forward with recording and patching ---------------------------------

    @torch.no_grad()
    def run(self, tokens: torch.Tensor, hook: Hook | None = None) -> Cache:
        m: Any = self.model
        cache = Cache()

        def visit(site: str, layer: int, t: torch.Tensor) -> torch.Tensor:
            if hook is not None:
                replaced = hook(site, layer, t)
                if replaced is not None:
                    t = replaced
            cache.acts[(site, layer)] = t
            return t

        _, seq = tokens.shape
        pos = torch.arange(seq, device=tokens.device)
        x = m.tok_emb(tokens) + m.pos_emb(pos)
        for i, block in enumerate(m.blocks):
            x = visit("resid_pre", i, x)
            attn = block.attn
            h = block.ln1(x)
            b, t, d = h.shape
            q, k, v = attn.qkv(h).split(d, dim=2)

            def heads(
                u: torch.Tensor, attn: Any = attn, b: int = b, t: int = t
            ) -> torch.Tensor:
                return u.view(b, t, attn.n_head, attn.d_head).transpose(1, 2)

            q, k, v = heads(q), heads(k), heads(v)
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(attn.d_head)
            causal = torch.ones(t, t, dtype=torch.bool, device=x.device).tril()
            pattern = F.softmax(scores.masked_fill(~causal, float("-inf")), dim=-1)
            cache.acts[("pattern", i)] = pattern
            z = (pattern @ v).transpose(1, 2)  # [B, T, H, dh]
            z = visit("z", i, z)
            attn_out = visit("attn_out", i, attn.proj(z.reshape(b, t, d)))
            x = x + attn_out
            mlp_out = visit("mlp_out", i, block.mlp(block.ln2(x)))
            x = x + mlp_out
        x = visit("resid_final", self.n_layers, x)
        cache.logits = m.head(m.ln_f(x))
        return cache

    # -- residual stream -> vocabulary ----------------------------------------

    def unembed(self, resid: torch.Tensor) -> torch.Tensor:
        """Final norm + unembedding. Applying this to an intermediate layer is the logit lens."""
        m: Any = self.model
        return m.head(m.ln_f(resid))  # type: ignore[no-any-return]

    # -- weights that write into the residual stream --------------------------

    def write_matrices(self, layer: int) -> dict[str, torch.Tensor]:
        """Matrices whose *columns* are directions written into the residual stream.

        `attn_out`: the attention out-projection, [d_model, d_model].
        `mlp_out`:  the MLP down-projection, [d_model, 4*d_model]. Column j is
        what neuron j adds to the stream when it fires. Weight-space edits act on
        these columns.
        """
        block: Any = self.model.blocks[layer]  # type: ignore[index]
        return {"attn_out": block.attn.proj.weight, "mlp_out": block.mlp.proj.weight}

    def write_modules(self, layer: int) -> dict[str, nn.Linear]:
        """The modules behind `write_matrices`: weight-space edits change these,
        and a pre-hook on them captures each column's activation (its input)."""
        block: Any = self.model.blocks[layer]  # type: ignore[index]
        return {"attn_out": block.attn.proj, "mlp_out": block.mlp.proj}

    def named_matrices(self) -> list[tuple[str, int, torch.Tensor]]:
        """Every 2-D weight with its layer index (-1 for embeddings), for weight stats."""
        out: list[tuple[str, int, torch.Tensor]] = []
        for name, p in self.model.named_parameters():
            if p.dim() != 2:
                continue
            layer = int(name.split(".")[1]) if name.startswith("blocks.") else -1
            out.append((name, layer, p.detach()))
        return out


_ADAPTERS: dict[str, type[NanoGPTAdapter]] = {"NanoGPT": NanoGPTAdapter}


def register_adapter(model_class_name: str, adapter: type[Any]) -> None:
    """Teach the Inspector a new architecture."""
    _ADAPTERS[model_class_name] = adapter


def adapt(model: nn.Module, vocab: list[str] | None = None) -> NanoGPTAdapter:
    """Wrap a model in its adapter. Raises if the architecture is unknown."""
    if isinstance(model, NanoGPTAdapter):
        return model
    cls = _ADAPTERS.get(type(model).__name__)
    if cls is None:
        raise TypeError(
            f"no Inspector adapter for {type(model).__name__}; "
            f"known: {sorted(_ADAPTERS)}. See fresnel/lib/inspector/model.py."
        )
    return cls(model, vocab)


def load(source: str, device: str = "cpu", home: str | None = None) -> NanoGPTAdapter:
    """Load a model for inspection: a checkpoint path or `run:<id>[/<tag>]`."""
    from fresnel.lib.models import from_checkpoint, resolve_checkpoint

    path = resolve_checkpoint(source, home)
    if not Path(path).is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    return adapt(from_checkpoint(path, device=device))

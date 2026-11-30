"""NanoGPT: a small decoder-only transformer.

Follows Karpathy's nanoGPT closely, including weight tying between the token
embedding and the output head. Small enough to train on CPU, which is what makes
the whole FRESNEL pipeline testable without a GPU.

One structural detail matters for interpretability rather than for training: the
blocks are held in an `nn.ModuleList` and named `blocks.0`, `blocks.1`, ... so
hook targets are stable and discoverable. The logit lens reads each block's
output, and `named_modules()` is how it finds them. An architecture that buries
its layers in a single fused module is far harder to instrument.
"""

from __future__ import annotations

import math
from typing import Protocol, cast, runtime_checkable

import torch
import torch.nn.functional as F
from torch import nn

from fresnel.lib.devices import resolve_device


@runtime_checkable
class Hookable(Protocol):
    """A model that can enumerate its own instrumentable layers, in depth order.

    This is the contract between a model and every activation-based observer.
    A protocol rather than a `hasattr` probe, so the requirement is explicit and
    checkable: anyone adding an architecture can see exactly what FRESNEL needs
    from it, and one that cannot satisfy it fails visibly instead of silently
    producing empty activations.
    """

    def layer_modules(self) -> list[tuple[str, nn.Module]]: ...


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention."""

    def __init__(self, d_model: int, n_head: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_head={n_head}")

        self.n_head = n_head
        self.d_head = d_model // n_head
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, d_model = x.shape
        q, k, v = self.qkv(x).split(d_model, dim=2)

        def heads(t: torch.Tensor) -> torch.Tensor:
            return t.view(batch, seq, self.n_head, self.d_head).transpose(1, 2)

        q, k, v = heads(q), heads(k), heads(v)

        # Flash/SDPA path when available; it is markedly faster and is_causal
        # handles the mask without materializing it.
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
        )
        out = out.transpose(1, 2).contiguous().view(batch, seq, d_model)
        return cast("torch.Tensor", self.resid_drop(self.proj(out)))


class MLP(nn.Module):
    """Position-wise feed-forward, 4x expansion, GELU."""

    def __init__(self, d_model: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.fc = nn.Linear(d_model, 4 * d_model, bias=False)
        self.proj = nn.Linear(4 * d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast("torch.Tensor", self.drop(self.proj(F.gelu(self.fc(x)))))


class Block(nn.Module):
    """Pre-norm transformer block.

    Pre-norm (`x + attn(ln(x))`) rather than post-norm, so the residual stream
    stays a clean additive accumulator. That is what makes the logit lens
    meaningful: each block's output is directly comparable to the final hidden
    state because they live in the same space.
    """

    def __init__(self, d_model: int, n_head: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return cast("torch.Tensor", x + self.mlp(self.ln2(x)))


class NanoGPT(nn.Module):
    """A small decoder-only transformer."""

    def __init__(
        self,
        vocab_size: int,
        n_layer: int = 4,
        n_head: int = 4,
        d_model: int = 128,
        block_size: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_layer = n_layer
        self.d_model = d_model

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [Block(d_model, n_head, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying. Beyond saving parameters, it is what makes the logit lens
        # coherent: the same matrix embeds tokens and unembeds the residual
        # stream, so "decode this layer through the unembedding" is well defined.
        self.tok_emb.weight = self.head.weight

        self.apply(self._init_weights)
        for name, param in self.named_parameters():
            # Scaled init for residual projections, per GPT-2. Without it the
            # residual stream variance grows with depth.
            if name.endswith("proj.weight"):
                nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, seq = idx.shape
        if seq > self.block_size:
            raise ValueError(
                f"sequence length {seq} exceeds block_size {self.block_size}"
            )

        pos = torch.arange(seq, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.reshape(-1)
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Autoregressive sampling. Used by eval and by inference-side interp."""
        self.eval()
        for _ in range(max_new_tokens):
            window = idx[:, -self.block_size :]
            logits, _ = self(window)
            logits = logits[:, -1, :] / max(temperature, 1e-8)
            if top_k is not None:
                kth = torch.topk(logits, min(top_k, logits.size(-1)))[0][..., -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx

    def config(self) -> dict[str, int | float]:
        """Constructor arguments, so a checkpoint can rebuild this model."""
        return {
            "vocab_size": self.vocab_size,
            "n_layer": self.n_layer,
            "n_head": self.blocks[0].attn.n_head,  # type: ignore[union-attr,dict-item]
            "d_model": self.d_model,
            "block_size": self.block_size,
        }

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def layer_modules(self) -> list[tuple[str, nn.Module]]:
        """Hookable layers, in depth order.

        The logit lens and every future activation-based observer find their
        targets through this, so the naming contract lives in one place.
        """
        return [(f"blocks.{i}", block) for i, block in enumerate(self.blocks)]


def nano_gpt(
    dataset: object = None,
    *,
    vocab_size: int | None = None,
    n_layer: int = 4,
    n_head: int = 4,
    d_model: int = 128,
    block_size: int = 128,
    dropout: float = 0.0,
    device: str = "cpu",
    seed: int = 1337,
) -> NanoGPT:
    """Build a `NanoGPT`. The factory the `models.nano_gpt` node wraps.

    `vocab_size` is taken from `dataset` when given, which is why the node
    declares a dataset input: a head that does not match the tokenizer is a
    silent, confusing failure, so the graph makes the dependency explicit.
    """
    if vocab_size is None:
        vocab_size = getattr(dataset, "vocab_size", None)
    if vocab_size is None:
        raise ValueError("nano_gpt needs either a `dataset` or an explicit vocab_size")

    torch.manual_seed(seed)
    model = NanoGPT(
        vocab_size=int(vocab_size),
        n_layer=n_layer,
        n_head=n_head,
        d_model=d_model,
        block_size=block_size,
        dropout=dropout,
    )
    return model.to(resolve_device(device))


def from_checkpoint(path: str, device: str = "cpu") -> NanoGPT:
    """Rebuild a model from a FRESNEL checkpoint (`<run>/checkpoints/*.pt`).

    `path` may also be `run:<run_id>` or `run:<run_id>/<tag>` to pick a run's
    checkpoint by id (default tag `final`) without spelling out the directory.
    The returned model carries `.vocab` (the tokenizer's characters) when the
    checkpoint recorded one, which is what the Inspector uses to decode tokens.
    """
    state = load_checkpoint_state(path, device="cpu")
    config = state.get("model_config")
    if not config:
        raise ValueError(f"{path} has no model_config; it predates from_checkpoint")
    model = NanoGPT(**config)
    model.load_state_dict(state["model"])
    model.vocab = state.get("vocab")  # type: ignore[assignment]
    return model.to(resolve_device(device))


def resolve_checkpoint(path: str, home: str | None = None) -> str:
    """Turn `run:<id>[/<tag>]` into a checkpoint path; pass real paths through.

    The logic lives in `fresnel.runtime.control.resolve_run_ref` (torch-free,
    so the API can resolve refs for lineage without importing torch).
    """
    from fresnel.runtime.control import resolve_run_ref

    return resolve_run_ref(path, home)


def load_checkpoint_state(path: str, device: str = "cpu") -> dict:  # type: ignore[type-arg]
    return torch.load(resolve_checkpoint(path), map_location=device, weights_only=False)  # type: ignore[no-any-return]

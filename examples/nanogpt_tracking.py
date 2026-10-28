"""
NanoGPT + ProceduralInterp — minimal end-to-end test.

Trains a tiny GPT on character-level Shakespeare (or random tokens if the
dataset isn't downloaded) and tracks it with EntropyTracker + GradientFlowMonitor.

Run:
    cd packages/core
    pip install -e .
    python ../../examples/nanogpt_tracking.py

No API server needed — metrics write to a local DuckDB file.
"""

from __future__ import annotations

import math
import os
import sys
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Add core package to path if running directly ──────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent / "packages" / "core"))

from proceduralinterp import Tracker
from proceduralinterp.modules.entropy import EntropyTracker
from proceduralinterp.modules.gradient_flow import GradientFlowMonitor
from proceduralinterp.modules.logit_lens import LogitLensDecoder
from proceduralinterp.modules.param_drift import ParameterDriftTracker
from proceduralinterp.modules.unembedded import UnembeddedSpaceAnalyzer


# ─────────────────────────────────────────────────────────────────────────────
# Tiny GPT (NanoGPT-style)
# ─────────────────────────────────────────────────────────────────────────────

class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.1):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.n_embd = n_embd
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        self.c_proj = nn.Linear(n_embd, n_embd)
        self.drop = nn.Dropout(dropout)
        # causal mask
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        head_size = C // self.n_head
        q = q.view(B, T, self.n_head, head_size).transpose(1, 2)
        k = k.view(B, T, self.n_head, head_size).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_size).transpose(1, 2)

        scale = 1.0 / math.sqrt(head_size)
        att = (q @ k.transpose(-2, -1)) * scale
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.drop(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, n_embd: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(n_embd, 4 * n_embd)
        self.fc2 = nn.Linear(4 * n_embd, n_embd)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, block_size: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class NanoGPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        block_size: int = 64,
        n_embd: int = 128,
        n_layer: int = 4,
        n_head: int = 4,
    ):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(0.1)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block_size) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)
        # weight tying
        self.tok_emb.weight = self.head.weight
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, 1)
            idx = torch.cat([idx, next_tok], dim=1)
        return idx


# ─────────────────────────────────────────────────────────────────────────────
# Dataset — tiny Shakespeare (character-level)
# ─────────────────────────────────────────────────────────────────────────────

SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_PATH = Path(__file__).parent / "data" / "tinyshakespeare.txt"


def get_data() -> tuple[list[int], dict[str, int], dict[int, str]]:
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading tiny Shakespeare to {DATA_PATH} …")
        try:
            urllib.request.urlretrieve(SHAKESPEARE_URL, DATA_PATH)
        except Exception:
            print("Download failed — using random tokens instead")
            return _random_tokens()

    text = DATA_PATH.read_text()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    data = [stoi[c] for c in text]
    print(f"Dataset: {len(text):,} chars, vocab={len(chars)}")
    return data, stoi, itos


def _random_tokens(n: int = 100_000, vocab: int = 65) -> tuple[list[int], dict, dict]:
    import random
    data = [random.randint(0, vocab - 1) for _ in range(n)]
    stoi = {str(i): i for i in range(vocab)}
    itos = {i: str(i) for i in range(vocab)}
    print(f"Random token dataset: {n:,} tokens, vocab={vocab}")
    return data, stoi, itos


def get_batch(
    data: list[int],
    block_size: int,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    import random
    ix = [random.randint(0, len(data) - block_size - 1) for _ in range(batch_size)]
    x = torch.tensor([data[i : i + block_size] for i in ix], dtype=torch.long, device=device)
    y = torch.tensor([data[i + 1 : i + block_size + 1] for i in ix], dtype=torch.long, device=device)
    return x, y


# ─────────────────────────────────────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────────────────────────────────────

def train(
    max_steps: int = 500,
    batch_size: int = 32,
    block_size: int = 64,
    lr: float = 3e-4,
    device_str: str = "cpu",
    db_path: str = "nanogpt_interp.duckdb",
    redis_url: str | None = None,
) -> None:
    device = torch.device(device_str)

    data, stoi, itos = get_data()
    vocab_size = len(stoi)

    model = NanoGPT(
        vocab_size=vocab_size,
        block_size=block_size,
        n_embd=128,
        n_layer=4,
        n_head=4,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"NanoGPT: {n_params:,} parameters")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_steps)

    # ── ProceduralInterp tracker ──────────────────────────────────────────
    tracker = Tracker(
        model=model,
        run_id="nanogpt_run3",
        db_path=db_path,
        redis_url=redis_url,
        log_every=10,
        layer_filter=lambda name: any(k in name for k in ("attn", "mlp", "ln", "blocks")),
    )
    tracker.register(EntropyTracker(freq=50, alert_threshold=0.35))
    tracker.register(GradientFlowMonitor(explode_threshold=10.0, vanish_threshold=1e-7, freq=10))
    tracker.register(LogitLensDecoder(every_n_steps=100, top_k=5))
    tracker.register(ParameterDriftTracker(checkpoint_interval=50))   # drift every 50 steps
    tracker.register(UnembeddedSpaceAnalyzer(
        layer_patterns=["ln_f", "blocks.3", "blocks.2"],
        freq=50,
    ))
    tracker.attach()
    # ─────────────────────────────────────────────────────────────────────

    print(f"\nTraining for {max_steps} steps  |  db: {db_path}\n")
    print(f"{'Step':>6}  {'Loss':>8}  {'LR':>10}  {'Alerts':>6}")
    print("-" * 40)

    model.train()
    for step in range(1, max_steps + 1):
        x, y = get_batch(data, block_size, batch_size, device)

        optimizer.zero_grad()
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        summary = tracker.step(loss=loss.item(), model=model)

        if step % 50 == 0:
            lr_now = scheduler.get_last_lr()[0]
            n_alerts = len(summary.alerts) if summary else 0
            print(f"{step:>6}  {loss.item():>8.4f}  {lr_now:>10.2e}  {n_alerts:>6}")

    tracker.detach()

    # ── Sample from trained model ─────────────────────────────────────────
    print("\n── Sample generation ────────────────────────────────")
    model.eval()
    start = torch.zeros(1, 1, dtype=torch.long, device=device)
    generated = model.generate(start, max_new_tokens=200, temperature=0.8)
    tokens = generated[0].tolist()
    if itos and all(isinstance(k, int) for k in itos):
        text = "".join(itos.get(t, "?") for t in tokens)
    else:
        text = str(tokens)
    print(text)
    print("\n── Tracker summary ──────────────────────────────────")
    print(tracker.summary())
    print(f"\nMetrics saved to: {db_path}")
    print("Query example:")
    print(f"  duckdb {db_path}")
    print("  SELECT step, value FROM metric_points WHERE run_id='nanogpt_test_001' AND key='loss' ORDER BY step;")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="NanoGPT + ProceduralInterp test")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    p.add_argument("--redis", default=None, help="Redis URL for live streaming (optional)")
    p.add_argument("--db", default="nanogpt_interp.duckdb")
    args = p.parse_args()

    train(
        max_steps=args.steps,
        batch_size=args.batch_size,
        device_str=args.device,
        db_path=args.db,
        redis_url=args.redis,
    )

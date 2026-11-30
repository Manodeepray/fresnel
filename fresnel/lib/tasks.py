"""Toy tasks with checkable answers, small enough for a CPU.

Real post-training (SFT -> DPO -> GRPO) needs three things a plain text corpus
does not give you: prompts, a correct answer per prompt, and a way to *check* a
completion. Arithmetic has all three and a character-level model can learn it in
seconds. That makes it the test bench for every trainer and interp tool here:
if GRPO cannot move exact-match accuracy on "12+07=", something is broken.

One object serves every trainer:

- `batch()`      -> next-token (x, y) over "a+b=c\\n" lines   (SFT / plain LM)
- `prompts()`    -> [(prompt, answer)]                          (GRPO / RLOO)
- `pairs()`      -> [(prompt, chosen, rejected)]                (DPO)
- `preview()`    -> JSON for the Training tab's dataset pane

Operands are zero-padded to a fixed width, so every prompt has the same length.
That keeps batched generation trivial: no left-padding, no attention masks.
"""

from __future__ import annotations

import random
from typing import Any

import torch

from fresnel.lib.devices import resolve_device

VOCAB: list[str] = list("\n+0123456789=")
"""Fixed vocabulary. Sorted so ids are stable across runs and checkpoints."""


class ArithmeticTask:
    """Addition problems `aa+bb=` with answer `c`, terminated by a newline."""

    def __init__(
        self,
        n_digits: int = 2,
        block_size: int = 32,
        seed: int = 0,
        device: str = "inherit",
    ) -> None:
        if n_digits < 1 or n_digits > 6:
            raise ValueError("n_digits must be between 1 and 6")
        self.n_digits = n_digits
        self.block_size = block_size
        self.device = resolve_device(
            device
        )  # "inherit" -> cpu; the trainer moves batches
        self.vocab: list[str] = list(VOCAB)
        self.vocab_size = len(self.vocab)
        self.stoi = {c: i for i, c in enumerate(self.vocab)}
        self.itos = dict(enumerate(self.vocab))
        self.eos = self.stoi["\n"]
        self.prompt_len = 2 * n_digits + 2  # "aa+bb="
        self.max_answer_len = n_digits + 1 + 1  # digits of the sum, plus "\n"
        if block_size < self.prompt_len + self.max_answer_len:
            raise ValueError(
                f"block_size={block_size} is too small for {n_digits} digits"
            )
        # Held-out split by problem: the val set is never seen in training, so
        # accuracy on it measures arithmetic, not memorisation.
        rng = random.Random(seed)
        hi = 10**n_digits
        problems = [(a, b) for a in range(hi) for b in range(hi)]
        rng.shuffle(problems)
        cut = max(1, int(len(problems) * 0.9))
        self.train_problems = problems[:cut]
        self.val_problems = problems[cut:] or problems[:1]
        self._rng = random.Random(seed + 1)

    # -- tokenization ----------------------------------------------------------

    def encode(self, text: str) -> list[int]:
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids: Any) -> str:
        return "".join(self.itos.get(int(i), "") for i in ids)

    # -- formatting ------------------------------------------------------------

    def prompt_of(self, a: int, b: int) -> str:
        return f"{a:0{self.n_digits}d}+{b:0{self.n_digits}d}="

    @staticmethod
    def answer_of(a: int, b: int) -> str:
        return str(a + b)

    def _pick(self, split: str) -> tuple[int, int]:
        pool = self.train_problems if split == "train" else self.val_problems
        return pool[self._rng.randrange(len(pool))]

    # -- trainer views ---------------------------------------------------------

    def batch(
        self, batch_size: int = 32, split: str = "train", generator: Any = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Next-token batches over concatenated problems (SFT / plain LM)."""
        rows = []
        for _ in range(batch_size):
            text = ""
            while len(text) < self.block_size + 1:
                a, b = self._pick(split)
                text += self.prompt_of(a, b) + self.answer_of(a, b) + "\n"
            rows.append(self.encode(text[: self.block_size + 1]))
        data = torch.tensor(rows, dtype=torch.long)
        x, y = data[:, :-1], data[:, 1:]
        return x.to(self.device), y.to(self.device)

    def prompts(self, n: int, split: str = "train") -> list[tuple[str, str]]:
        """`n` (prompt, answer) pairs for RL trainers."""
        return [
            (self.prompt_of(a, b), self.answer_of(a, b))
            for a, b in (self._pick(split) for _ in range(n))
        ]

    def pairs(self, n: int, split: str = "train") -> list[tuple[str, str, str]]:
        """`n` (prompt, chosen, rejected) triples for preference trainers.

        Rejected answers are near misses (off by 1-10), which is what makes the
        preference informative: an obviously wrong answer teaches nothing.
        """
        out = []
        for a, b in (self._pick(split) for _ in range(n)):
            right = a + b
            wrong = max(0, right + self._rng.choice([-1, 1]) * self._rng.randint(1, 10))
            if wrong == right:
                wrong = right + 1
            out.append((self.prompt_of(a, b), f"{right}\n", f"{wrong}\n"))
        return out

    def preview(self, n: int = 8) -> dict[str, Any]:
        """Dataset pane data: example rows, sizes, and a length histogram."""
        rows = [
            {"prompt": p, "answer": ans} for p, ans in self.prompts(n, split="train")
        ]
        lengths = [len(self.answer_of(a, b)) for a, b in self.train_problems]
        hist: dict[int, int] = {}
        for length in lengths:
            hist[length] = hist.get(length, 0) + 1
        return {
            "name": f"arithmetic-{self.n_digits}digit",
            "rows": len(self.train_problems),
            "val_rows": len(self.val_problems),
            "samples": rows,
            "template": "aa+bb=<answer>\\n",
            "length_hist": {
                "label": "answer length (chars)",
                "bins": sorted(hist),
                "counts": [hist[k] for k in sorted(hist)],
            },
        }

    def __repr__(self) -> str:
        return (
            f"ArithmeticTask(n_digits={self.n_digits}, train={len(self.train_problems)}, "
            f"val={len(self.val_problems)}, block_size={self.block_size})"
        )


def arithmetic(
    n_digits: int = 2, block_size: int = 32, seed: int = 0, device: str = "inherit"
) -> ArithmeticTask:
    """Build an `ArithmeticTask`. The factory the `data.arithmetic` node wraps."""
    return ArithmeticTask(
        n_digits=n_digits, block_size=block_size, seed=seed, device=device
    )

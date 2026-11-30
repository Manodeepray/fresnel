"""Character-level dataset.

Chosen as the v1 dataset because it has no download step and no tokenizer
dependency: a text file is enough to get a real training run going, which keeps
the end-to-end path testable on a laptop.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from fresnel.lib.devices import resolve_device


class CharDataset:
    """Character-level tokenization of a text file, with a train/val split.

    Holds the whole corpus as one tensor and samples random windows, rather than
    materializing examples. For character data that is both simpler and faster
    than an index of offsets.
    """

    def __init__(
        self,
        path: str | Path,
        block_size: int = 128,
        split: float = 0.9,
        device: str = "inherit",
    ) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"dataset file not found: {self.path}")

        text = self.path.read_text(encoding="utf-8")
        if not text:
            raise ValueError(f"dataset file is empty: {self.path}")

        self.block_size = block_size
        self.device = resolve_device(
            device
        )  # "inherit" -> cpu; the trainer moves batches

        self.vocab: list[str] = sorted(set(text))
        self.vocab_size: int = len(self.vocab)
        self.stoi: dict[str, int] = {ch: i for i, ch in enumerate(self.vocab)}
        self.itos: dict[int, str] = dict(enumerate(self.vocab))

        data = torch.tensor([self.stoi[c] for c in text], dtype=torch.long)
        cut = int(len(data) * split)
        self.train_data = data[:cut]
        self.val_data = data[cut:] if cut < len(data) else data[:0]

        if len(self.train_data) <= block_size:
            raise ValueError(
                f"corpus of {len(data)} tokens is too small for block_size={block_size}"
            )

    # -- tokenization --------------------------------------------------------

    def encode(self, text: str) -> list[int]:
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids: Any) -> str:
        return "".join(self.itos.get(int(i), "") for i in ids)

    # -- sampling ------------------------------------------------------------

    def batch(
        self,
        batch_size: int = 32,
        split: str = "train",
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample a batch of (inputs, targets).

        Targets are inputs shifted by one -- next-token prediction. Windows are
        sampled uniformly at random rather than swept in order, which is what
        nanoGPT does and avoids needing epoch bookkeeping.
        """
        data = self.train_data if split == "train" else self.val_data
        if len(data) <= self.block_size:
            data = self.train_data

        high = len(data) - self.block_size - 1
        idx = torch.randint(high, (batch_size,), generator=generator)
        x = torch.stack([data[i : i + self.block_size] for i in idx])
        y = torch.stack([data[i + 1 : i + 1 + self.block_size] for i in idx])

        if self.device != "cpu":
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
        return x, y

    def __len__(self) -> int:
        return len(self.train_data)

    def __repr__(self) -> str:
        return (
            f"CharDataset(path={str(self.path)!r}, vocab_size={self.vocab_size}, "
            f"train={len(self.train_data)}, val={len(self.val_data)}, "
            f"block_size={self.block_size})"
        )


def char_dataset(
    path: str | Path,
    block_size: int = 128,
    split: float = 0.9,
    device: str = "inherit",
) -> CharDataset:
    """Build a `CharDataset`. The factory the `data.char_dataset` node wraps."""
    return CharDataset(path, block_size=block_size, split=split, device=device)

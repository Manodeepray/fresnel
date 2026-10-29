"""
UnembeddedSpaceAnalyzer — tracks hidden-state geometry during training.

Metrics: effective rank, isotropy, activation sparsity, condition number.
Uses SVD on batched hidden states; stores summary statistics (not raw tensors).

See system-design/01-training-dynamics.md §1.3.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, TYPE_CHECKING

from .base import InterpModule

if TYPE_CHECKING:
    import torch


@dataclass
class UnembeddedSpaceAnalyzer(InterpModule):
    """
    Args:
        layer_patterns: substrings to match layer names. Default: final ln and blocks.
        freq:           compute every N steps (SVD is expensive)
        rank_method:    "stable" (default) | "approximate" (randomized SVD, faster)
        sparsity_eps:   threshold for counting near-zero activations
    """

    layer_patterns: list[str] = None   # type: ignore[assignment]
    freq: int = 100
    rank_method: Literal["stable", "approximate"] = "stable"
    sparsity_eps: float = 0.01

    _hidden_cache: dict[str, "torch.Tensor"] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        if self.layer_patterns is None:
            self.layer_patterns = ["ln_f", "blocks.3"]   # last LayerNorm + last block

    @property
    def name(self) -> str:
        return "unembedded_analyzer"

    def on_forward(self, layer_name: str, output: "torch.Tensor", step: int) -> None:
        import torch
        if not any(pat in layer_name for pat in self.layer_patterns):
            return
        if not isinstance(output, torch.Tensor):
            return
        # Always overwrite with the latest activation — on_step_end decides when to analyse.
        # (Hooks fire during the forward pass, one step before tracker.step() increments,
        # so we can't gate caching on step % freq here.)
        self._hidden_cache[layer_name] = output.detach().float()

    def on_step_end(self, step: int, loss: float | None, **kwargs) -> dict[str, Any]:
        if step % self.freq != 0:
            return {}
        if not self._hidden_cache:
            return {}

        import torch
        metrics: dict[str, Any] = {}
        alerts: list[dict] = []

        for layer_name, H in self._hidden_cache.items():
            # H shape: (B, T, D) or (B, D) or (T, D)
            if H.dim() == 3:
                N, T, D = H.shape
                X = H.reshape(N * T, D)
            elif H.dim() == 2:
                X = H
                D = H.shape[-1]
            else:
                continue

            # Cap sample size for speed
            if X.shape[0] > 512:
                idx = torch.randperm(X.shape[0])[:512]
                X = X[idx]

            tag = layer_name.replace("/", ".")

            # SVD
            try:
                if self.rank_method == "approximate":
                    # Randomized SVD via torch.svd_lowrank
                    _, S, _ = torch.svd_lowrank(X, q=min(64, min(X.shape)))
                else:
                    S = torch.linalg.svdvals(X)

                S = S[S > 1e-6]
                if S.numel() == 0:
                    continue

                # Effective rank = exp(Shannon entropy of normalised singular value spectrum)
                s2 = (S ** 2)
                s2_norm = s2 / (s2.sum() + 1e-10)
                eff_rank = torch.exp(-(s2_norm * torch.log(s2_norm + 1e-10)).sum()).item()
                metrics[f"geometry/{tag}/effective_rank"] = eff_rank

                # Condition number
                cond = (S.max() / (S.min() + 1e-10)).item()
                metrics[f"geometry/{tag}/condition_number"] = cond

            except Exception:
                pass

            # Activation sparsity = fraction of |h| < eps
            sparsity = (X.abs() < self.sparsity_eps).float().mean().item()
            metrics[f"geometry/{tag}/sparsity"] = sparsity

            # Isotropy: mean pairwise cosine similarity of random row pairs
            if X.shape[0] >= 32:
                idx_a = torch.randperm(X.shape[0])[:32]
                idx_b = torch.randperm(X.shape[0])[:32]
                a = torch.nn.functional.normalize(X[idx_a], dim=-1)
                b = torch.nn.functional.normalize(X[idx_b], dim=-1)
                iso = (a * b).sum(dim=-1).mean().item()
                metrics[f"geometry/{tag}/isotropy"] = iso

            # Alert on near-total collapse (very low effective rank)
            er = metrics.get(f"geometry/{tag}/effective_rank")
            if er is not None and er < 3.0:
                    alerts.append({
                        "severity": "critical",
                        "layer": layer_name,
                        "message": f"Representation collapse in {layer_name}: effective_rank={er:.2f}",
                    })

        self._hidden_cache.clear()
        if alerts:
            metrics["alerts"] = alerts
        return metrics

    def get_config(self) -> dict[str, Any]:
        return {
            "layer_patterns": self.layer_patterns,
            "freq": self.freq,
            "rank_method": self.rank_method,
        }

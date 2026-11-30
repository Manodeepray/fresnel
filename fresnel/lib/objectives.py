"""Training objectives: what one optimizer step *computes*.

`TrainLoop` owns everything that is the same for every trainer: control
polling, checkpoint-before-act, observers, storage, the optimizer and the LR
schedule. An `Objective` owns the only part that differs -- how to turn the
model and the dataset into a loss for this step. That split is what makes a new
trainer a contained contribution: SFT, DPO and GRPO are each one class here and
inherit pause/resume, checkpointing and live interp for free.

The objectives are implemented natively in PyTorch rather than by wrapping
TRL's trainers. TRL's trainers own their own loop, which would fight
FRESNEL's control channel, and they need `transformers` models. The maths here
follows TRL's (and the papers') definitions so results are comparable; a TRL
adapter for Hugging Face models is a later, separate module.

Each `step` returns an `ObjectiveOutput`:

- `loss`     -- the scalar to backprop
- `metrics`  -- logged per step, shown as charts in the Training tab
- `probe`    -- a small input batch for interp observers (logit lens etc.)
- `samples`  -- optional generations / pairs for the Training tab's table
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Protocol

import torch
import torch.nn.functional as F
from torch import nn

from fresnel.lib.rewards import Reward


@dataclass
class ObjectiveOutput:
    loss: torch.Tensor
    metrics: dict[str, float] = field(default_factory=dict)
    probe: torch.Tensor | None = None
    samples: list[dict[str, Any]] | None = None


class Objective(Protocol):
    """What a trainer must provide. Three methods, no base class required."""

    name: str

    def bind(self, model: nn.Module, dataset: Any, device: str) -> None:
        """Called once, after the model is on its device."""

    def step(self, model: nn.Module, step: int) -> ObjectiveOutput:
        """Compute this step's loss. The loop does backward and the update."""

    def describe(self) -> dict[str, Any]:
        """Hyperparameters, recorded in the run config."""


# -- shared helpers ------------------------------------------------------------


def _logits(model: nn.Module, idx: torch.Tensor) -> torch.Tensor:
    out = model(idx)
    return out[0] if isinstance(out, tuple) else out  # type: ignore[no-any-return]


def token_logprobs(
    model: nn.Module, seq: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Log-prob of each token given its prefix, plus the logits that made it.

    Returns `(logp, logits)` where `logp[:, t]` is log p(seq[t+1] | seq[:t+1]).
    """
    logits = _logits(model, seq)[:, :-1]
    logp = torch.log_softmax(logits.float(), dim=-1)
    return logp.gather(-1, seq[:, 1:].unsqueeze(-1)).squeeze(-1), logits


def completion_mask(tokens: torch.Tensor, eos: int) -> torch.Tensor:
    """1 for every completion token up to and including the first `eos`."""
    is_eos = (tokens == eos).int()
    before = torch.cumsum(is_eos, dim=1) - is_eos  # eos tokens seen strictly before t
    return (before == 0).float()


@torch.no_grad()
def sample(
    model: nn.Module,
    prompt: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Sample continuations for a batch of equal-length prompts. Returns new tokens."""
    seq = prompt
    for _ in range(max_new_tokens):
        logits = _logits(model, seq)[:, -1, :]
        if temperature <= 0:
            nxt = logits.argmax(-1, keepdim=True)
        else:
            probs = torch.softmax(logits.float() / temperature, dim=-1)
            nxt = torch.multinomial(probs, 1)
        seq = torch.cat([seq, nxt], dim=1)
    return seq[:, prompt.size(1) :]


def _encode_batch(dataset: Any, texts: list[str], device: str) -> torch.Tensor:
    return torch.tensor(
        [dataset.encode(t) for t in texts], dtype=torch.long, device=device
    )


@torch.no_grad()
def task_accuracy(
    model: nn.Module, dataset: Any, n: int = 64, split: str = "val"
) -> float | None:
    """Greedy exact-match accuracy on held-out prompts. None if not a task dataset."""
    if not hasattr(dataset, "prompts"):
        return None
    device = next(model.parameters()).device
    pairs = dataset.prompts(n, split=split)
    prompts = _encode_batch(dataset, [p for p, _ in pairs], str(device))
    out = sample(model, prompts, dataset.max_answer_len, temperature=0)
    hits = 0
    for row, (_, ans) in zip(out.tolist(), pairs, strict=True):
        hits += int(dataset.decode(row).split("\n", 1)[0] == ans)
    return hits / len(pairs)


def _frozen_copy(model: nn.Module) -> nn.Module:
    ref = copy.deepcopy(model).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref


# -- SFT / language modelling ---------------------------------------------------


class LanguageModeling:
    """Next-token cross-entropy. Pre-training and SFT are both this."""

    name = "sft"

    def __init__(self, batch_size: int = 32) -> None:
        self.batch_size = batch_size

    def bind(self, model: nn.Module, dataset: Any, device: str) -> None:
        self.dataset = dataset
        self.device = device

    def step(self, model: nn.Module, step: int) -> ObjectiveOutput:
        x, y = self.dataset.batch(self.batch_size, split="train")
        x, y = x.to(self.device), y.to(self.device)
        _, loss = model(x, y)
        if loss is None:
            raise RuntimeError("model returned no loss; targets were provided")
        return ObjectiveOutput(loss=loss, probe=x[:4])

    def describe(self) -> dict[str, Any]:
        return {"objective": self.name, "batch_size": self.batch_size}


# -- DPO -------------------------------------------------------------------------


class DPO:
    """Direct Preference Optimization (Rafailov et al., 2023).

    loss = -log sigmoid( beta * [(log pi(c) - log ref(c)) - (log pi(r) - log ref(r))] )

    The bracketed terms are the "implicit rewards" of chosen and rejected. Their
    margin and how often chosen beats rejected (`rewards/accuracy`) are the
    numbers to watch.
    """

    name = "dpo"

    def __init__(
        self, beta: float = 0.1, pairs_per_step: int = 16, sample_every: int = 10
    ) -> None:
        self.beta = beta
        self.pairs_per_step = pairs_per_step
        self.sample_every = sample_every

    def bind(self, model: nn.Module, dataset: Any, device: str) -> None:
        if not hasattr(dataset, "pairs"):
            raise TypeError("DPO needs a dataset with .pairs(n) (preference triples)")
        self.dataset = dataset
        self.device = device
        self.ref = _frozen_copy(model)

    def _seq_logp(
        self, model: nn.Module, prompts: list[str], completions: list[str]
    ) -> torch.Tensor:
        texts = [p + c for p, c in zip(prompts, completions, strict=True)]
        width = max(len(t) for t in texts)
        eos = self.dataset.encode("\n")[0]
        ids = [self.dataset.encode(t) + [eos] * (width - len(t)) for t in texts]
        seq = torch.tensor(ids, dtype=torch.long, device=self.device)
        logp, _ = token_logprobs(model, seq)
        plen = len(prompts[0])
        comp = logp[:, plen - 1 :]
        mask = completion_mask(seq[:, plen:], eos)
        return (comp * mask).sum(-1)

    def step(self, model: nn.Module, step: int) -> ObjectiveOutput:
        triples = self.dataset.pairs(self.pairs_per_step)
        prompts = [t[0] for t in triples]
        chosen = [t[1] for t in triples]
        rejected = [t[2] for t in triples]
        pc = self._seq_logp(model, prompts, chosen)
        pr = self._seq_logp(model, prompts, rejected)
        with torch.no_grad():
            rc = self._seq_logp(self.ref, prompts, chosen)
            rr = self._seq_logp(self.ref, prompts, rejected)
        r_chosen = self.beta * (pc - rc)
        r_rejected = self.beta * (pr - rr)
        margin = r_chosen - r_rejected
        loss = -F.logsigmoid(margin).mean()
        r_chosen, r_rejected, margin = (
            r_chosen.detach(),
            r_rejected.detach(),
            margin.detach(),
        )
        pc, pr = pc.detach(), pr.detach()
        metrics = {
            "rewards/chosen": float(r_chosen.mean()),
            "rewards/rejected": float(r_rejected.mean()),
            "rewards/margin": float(margin.mean()),
            "rewards/accuracy": float((margin > 0).float().mean()),
            "logps/chosen": float(pc.mean()),
            "logps/rejected": float(pr.mean()),
        }
        samples = None
        if self.sample_every and (step == 1 or step % self.sample_every == 0):
            samples = [
                {
                    "prompt": p,
                    "chosen": c.strip(),
                    "rejected": r.strip(),
                    "margin": round(float(m), 4),
                }
                for p, c, r, m in list(
                    zip(prompts, chosen, rejected, margin.tolist(), strict=True)
                )[:8]
            ]
        probe = torch.tensor(
            [self.dataset.encode(prompts[0] + chosen[0])],
            dtype=torch.long,
            device=self.device,
        )
        return ObjectiveOutput(loss=loss, metrics=metrics, probe=probe, samples=samples)

    def describe(self) -> dict[str, Any]:
        return {
            "objective": self.name,
            "beta": self.beta,
            "pairs_per_step": self.pairs_per_step,
        }


# -- GRPO / RLOO -------------------------------------------------------------------


class GRPO:
    """Group Relative Policy Optimization (Shao et al., 2024), on-policy.

    For each prompt, sample a group of completions, score them with the reward
    functions, and push up the ones that beat their group's average:

        advantage_i = (r_i - mean(group)) / (std(group) + eps)        # "group"
        advantage_i = r_i - mean(group without i)                      # "rloo"
        loss = -mean_t[ advantage * ratio_t ] + beta * KL_t(pi || ref)

    One update per batch, so the policy ratio is 1 and PPO-style clipping never
    triggers; `ratio = exp(logp - logp.detach())` keeps the gradient correct.
    KL uses the k3 estimator, `exp(d) - d - 1` with `d = ref - logp`, as TRL does.

    With `advantage="rloo"` this is RLOO (Ahmadian et al., 2024). With verifiable
    reward functions (exact match) this is RLVR.
    """

    name = "grpo"

    def __init__(
        self,
        rewards: list[Reward],
        group_size: int = 8,
        prompts_per_step: int = 4,
        beta: float = 0.04,
        temperature: float = 1.0,
        max_new_tokens: int | None = None,
        advantage: str = "group",
        sample_every: int = 10,
    ) -> None:
        if not rewards:
            raise ValueError("GRPO needs at least one reward function")
        if group_size < 2:
            raise ValueError("group_size must be at least 2 (advantages are relative)")
        if advantage not in ("group", "rloo"):
            raise ValueError("advantage must be 'group' or 'rloo'")
        self.rewards = list(rewards)
        self.group_size = group_size
        self.prompts_per_step = prompts_per_step
        self.beta = beta
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.advantage = advantage
        self.sample_every = sample_every
        if advantage == "rloo":
            self.name = "rloo"

    def bind(self, model: nn.Module, dataset: Any, device: str) -> None:
        if not hasattr(dataset, "prompts"):
            raise TypeError(
                "GRPO needs a dataset with .prompts(n) -> [(prompt, answer)]"
            )
        self.dataset = dataset
        self.device = device
        self.eos = dataset.encode("\n")[0]
        self.max_new = self.max_new_tokens or getattr(dataset, "max_answer_len", 8)
        self.ref = _frozen_copy(model)

    def step(self, model: nn.Module, step: int) -> ObjectiveOutput:
        g = self.group_size
        pairs = self.dataset.prompts(self.prompts_per_step)
        prompts = [p for p, _ in pairs for _ in range(g)]
        answers = [a for _, a in pairs for _ in range(g)]
        prompt_ids = _encode_batch(self.dataset, prompts, self.device)
        plen = prompt_ids.size(1)

        was_training = model.training
        model.eval()
        new = sample(model, prompt_ids, int(self.max_new or 1), self.temperature)
        if was_training:
            model.train()
        mask = completion_mask(new, self.eos)
        completions = [self.dataset.decode(row) for row in new.tolist()]

        # Rewards: one column per function, then the weighted total.
        per_fn = torch.tensor(
            [
                [r(p, c, a) for r in self.rewards]
                for p, c, a in zip(prompts, completions, answers, strict=True)
            ],
            dtype=torch.float,
            device=self.device,
        )
        weights = torch.tensor([r.weight for r in self.rewards], device=self.device)
        total = per_fn @ weights

        grouped = total.view(-1, g)
        if self.advantage == "group":
            adv = (grouped - grouped.mean(1, keepdim=True)) / (
                grouped.std(1, keepdim=True) + 1e-4
            )
        else:
            loo = (grouped.sum(1, keepdim=True) - grouped) / (g - 1)
            adv = grouped - loo
        adv = adv.view(-1, 1)

        seq = torch.cat([prompt_ids, new], dim=1)
        logp_all, logits = token_logprobs(model, seq)
        logp = logp_all[:, plen - 1 :]
        with torch.no_grad():
            ref_logp, _ = token_logprobs(self.ref, seq)
            ref_logp = ref_logp[:, plen - 1 :]
        d = ref_logp - logp
        kl = torch.exp(d) - d - 1
        ratio = torch.exp(logp - logp.detach())
        per_tok = -(adv * ratio) + self.beta * kl
        lengths = mask.sum(1).clamp(min=1)
        loss = ((per_tok * mask).sum(1) / lengths).mean()

        with torch.no_grad():
            comp_logits = logits[:, plen - 1 :].float()
            probs = torch.softmax(comp_logits, -1)
            ent = -(probs * torch.log(probs + 1e-12)).sum(-1)
            entropy = float((ent * mask).sum() / mask.sum().clamp(min=1))
            mean_kl = float((kl * mask).sum() / mask.sum().clamp(min=1))
            zero_std = float((grouped.std(1) < 1e-6).float().mean())

        metrics: dict[str, float] = {
            "reward/mean": float(total.mean()),
            "reward/std": float(total.std()),
            "kl": mean_kl,
            "entropy": entropy,
            "completion_len": float(lengths.mean()),
            "frac_zero_std_groups": zero_std,
        }
        for j, r in enumerate(self.rewards):
            metrics[f"reward/{r.name}"] = float(per_fn[:, j].mean())

        samples = None
        if self.sample_every and (step == 1 or step % self.sample_every == 0):
            rows = []
            for i in range(g):  # the first prompt's whole group
                rows.append(
                    {
                        "prompt": prompts[i],
                        "answer": answers[i],
                        "completion": completions[i].split("\n", 1)[0],
                        "rewards": {
                            r.name: round(float(per_fn[i, j]), 3)
                            for j, r in enumerate(self.rewards)
                        },
                        "total": round(float(total[i]), 3),
                        "advantage": round(float(adv[i]), 3),
                    }
                )
            samples = sorted(rows, key=lambda row: -row["total"])

        return ObjectiveOutput(
            loss=loss, metrics=metrics, probe=seq[:4].detach(), samples=samples
        )

    def describe(self) -> dict[str, Any]:
        return {
            "objective": self.name,
            "rewards": [{"name": r.name, "weight": r.weight} for r in self.rewards],
            "group_size": self.group_size,
            "prompts_per_step": self.prompts_per_step,
            "beta": self.beta,
            "temperature": self.temperature,
            "advantage": self.advantage,
        }

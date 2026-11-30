"""Reward functions for RL trainers (GRPO, RLOO).

A reward is a plain callable `(prompt, completion, answer) -> float` plus a name
and a weight. Keeping it that small is the point: a "verifiable reward" (RLVR)
is just a function that checks the answer, and anyone -- a user, or later an
agent -- can write a new one in five lines and wire it into the canvas.

The trainer sums `weight * reward` for the total, but also logs every reward
separately (`reward/<name>`). The per-function breakdown is how you spot reward
hacking: total reward rising while the *correctness* reward stays flat means the
policy found a cheaper way to score.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

RewardFn = Callable[[str, str, str], float]


@dataclass(frozen=True)
class Reward:
    """A named, weighted reward function."""

    name: str
    fn: RewardFn
    weight: float = 1.0

    def __call__(self, prompt: str, completion: str, answer: str) -> float:
        return float(self.fn(prompt, completion, answer))


def _strip(completion: str) -> str:
    return completion.split("\n", 1)[0]


def exact_match(weight: float = 1.0) -> Reward:
    """1 if the completion (up to the first newline) equals the answer, else 0."""
    return Reward("correct", lambda p, c, a: float(_strip(c) == a), weight)


_FORMAT = re.compile(r"^\d+\n")


def format_ok(weight: float = 0.2) -> Reward:
    """1 if the completion is digits followed by a newline -- well formed."""
    return Reward("format", lambda p, c, a: float(bool(_FORMAT.match(c))), weight)


def brevity(weight: float = 0.1, max_len: int = 8) -> Reward:
    """1 for an answer of at most the right length, falling linearly to 0.

    Deliberately exploitable (an empty answer is "brief"), so a run that weights
    it too highly shows reward hacking in the per-function charts.
    """

    def fn(p: str, c: str, a: str) -> float:
        n = len(_strip(c))
        if n <= len(a):
            return 1.0
        return max(0.0, 1.0 - (n - len(a)) / max_len)

    return Reward("brevity", fn, weight)


def custom(name: str, fn: RewardFn, weight: float = 1.0) -> Reward:
    """Wrap any `(prompt, completion, answer) -> float` callable as a reward."""
    return Reward(name, fn, weight)

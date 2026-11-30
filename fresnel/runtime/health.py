"""Run health: turn metric series into alerts a human should look at.

The invariant "every metric carries a health color" applied to a whole run. Each
rule reads the logged series and returns at most one `Alert`; the Training tab
shows them above the charts, and `fresnel status` can print them headless.

Rules are deliberately few and conservative. A noisy alert gets ignored, and
then the real one does too. Each targets a failure that is easy to miss on a
chart and expensive to discover after the run:

- `nonfinite`      loss is NaN/inf -- the run is dead
- `kl_spike`       policy KL jumped far above its own recent level (DPO/GRPO)
- `reward_hacking` reward keeps climbing while task accuracy falls
- `no_signal`      GRPO groups with zero reward variance -- nothing to learn from
- `overfitting`    val loss rising while train loss keeps falling
- `grad_spike`     gradient norm far above its own median

Pure Python on `{key: [(step, value), ...]}`, so it is torch- and duckdb-free.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from statistics import median
from typing import Any, Literal

Series = Sequence[tuple[int, float]]
Level = Literal["yellow", "orange", "red"]


@dataclass(frozen=True)
class Alert:
    rule: str
    level: Level
    step: int
    message: str
    keys: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _values(s: Series) -> list[float]:
    return [v for _, v in s if v is not None and math.isfinite(v)]


def _halves(s: Series) -> tuple[list[float], list[float]] | None:
    """Earlier vs. recent part of a series (recent = last third)."""
    vals = _values(s)
    if len(vals) < 6:
        return None
    cut = len(vals) - max(2, len(vals) // 3)
    return vals[:cut], vals[cut:]


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def nonfinite(m: Mapping[str, Series]) -> Alert | None:
    for key in ("loss", "train_loss"):
        bad = [(st, v) for st, v in m.get(key, ()) if v is None or not math.isfinite(v)]
        if bad:
            return Alert(
                "nonfinite",
                "red",
                bad[0][0],
                f"{key} became {bad[0][1]} at step {bad[0][0]}",
                (key,),
            )
    return None


def kl_spike(
    m: Mapping[str, Series], factor: float = 4.0, floor: float = 0.05
) -> Alert | None:
    s = m.get("kl", ())
    vals = _values(s)
    if len(vals) < 6:
        return None
    base = median(vals[:-1])
    last = vals[-1]
    if last > floor and last > factor * max(base, 1e-6):
        return Alert(
            "kl_spike",
            "orange",
            s[-1][0],
            f"KL {last:.3g} is {last / max(base, 1e-6):.1f}x its median {base:.3g}: the policy is moving fast",
            ("kl",),
        )
    return None


def reward_hacking(m: Mapping[str, Series], margin: float = 0.02) -> Alert | None:
    rkey = next(
        (k for k in ("reward/mean", "rewards/margin", "reward") if k in m), None
    )
    if rkey is None or "val_accuracy" not in m:
        return None
    r, a = _halves(m[rkey]), _halves(m["val_accuracy"])
    if r is None or a is None:
        return None
    reward_up = _mean(r[1]) > _mean(r[0]) + abs(_mean(r[0])) * 0.05
    acc_down = _mean(a[1]) < _mean(a[0]) - margin
    if reward_up and acc_down:
        return Alert(
            "reward_hacking",
            "orange",
            m[rkey][-1][0],
            f"{rkey} is rising but val_accuracy fell {_mean(a[0]):.2f} -> {_mean(a[1]):.2f}: "
            "the reward may be paying for something other than the task",
            (rkey, "val_accuracy"),
        )
    return None


def no_signal(m: Mapping[str, Series], threshold: float = 0.8) -> Alert | None:
    vals = _values(m.get("frac_zero_std_groups", ()))
    recent = vals[-5:]
    if len(recent) >= 3 and _mean(recent) >= threshold:
        return Alert(
            "no_signal",
            "yellow",
            m["frac_zero_std_groups"][-1][0],
            f"{_mean(recent):.0%} of GRPO groups have identical rewards: no gradient signal. "
            "Raise group size or temperature, or use a denser reward",
            ("frac_zero_std_groups",),
        )
    return None


def overfitting(m: Mapping[str, Series]) -> Alert | None:
    v, t = _halves(m.get("val_loss", ())), _halves(m.get("loss", ()))
    if v is None or t is None:
        return None
    if min(v[1]) > min(v[0]) * 1.05 and _mean(t[1]) < _mean(t[0]):
        return Alert(
            "overfitting",
            "yellow",
            m["val_loss"][-1][0],
            f"val_loss rose from its best {min(v[0]):.3g} to {v[1][-1]:.3g} while train loss kept falling",
            ("val_loss", "loss"),
        )
    return None


def grad_spike(m: Mapping[str, Series], factor: float = 10.0) -> Alert | None:
    s = m.get("grad_norm", ())
    vals = _values(s)
    if len(vals) < 10:
        return None
    base = median(vals[:-1])
    if base > 0 and vals[-1] > factor * base:
        return Alert(
            "grad_spike",
            "yellow",
            s[-1][0],
            f"grad_norm {vals[-1]:.3g} is {vals[-1] / base:.0f}x its median",
            ("grad_norm",),
        )
    return None


RULES: list[Callable[[Mapping[str, Series]], Alert | None]] = [
    nonfinite,
    kl_spike,
    reward_hacking,
    no_signal,
    overfitting,
    grad_spike,
]


def check(metrics: Mapping[str, Series]) -> list[Alert]:
    """Every rule's alert, worst first. A rule that errors is skipped, never raised."""
    out = []
    for rule in RULES:
        try:
            alert = rule(metrics)
        except Exception:  # health checks must never break the page that shows them
            continue
        if alert is not None:
            out.append(alert)
    order = {"red": 0, "orange": 1, "yellow": 2}
    return sorted(out, key=lambda a: order[a.level])


__all__ = ["RULES", "Alert", "check"]

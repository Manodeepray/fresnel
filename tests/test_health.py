"""Run health alerts: each rule fires on its failure and stays quiet otherwise."""

from __future__ import annotations

import math

from fresnel.runtime.health import check


def ramp(n: int, start: float, end: float) -> list[tuple[int, float]]:
    return [(i + 1, start + (end - start) * i / (n - 1)) for i in range(n)]


def rules(metrics: dict[str, list[tuple[int, float]]]) -> set[str]:
    return {a.rule for a in check(metrics)}


def test_healthy_run_is_quiet() -> None:
    m = {
        "loss": ramp(30, 3.0, 1.0),
        "val_loss": ramp(30, 3.1, 1.2),
        "kl": ramp(30, 0.01, 0.03),
        "grad_norm": ramp(30, 1.0, 0.8),
        "reward/mean": ramp(30, 0.1, 0.8),
        "val_accuracy": ramp(30, 0.1, 0.7),
    }
    assert check(m) == []


def test_nonfinite_loss_is_red_and_first() -> None:
    m = {"loss": [(1, 2.0), (2, math.nan)], "kl": [*ramp(9, 0.01, 0.01), (10, 1.0)]}
    alerts = check(m)
    assert alerts[0].rule == "nonfinite" and alerts[0].level == "red"
    assert alerts[0].step == 2


def test_kl_spike() -> None:
    assert "kl_spike" in rules({"kl": [*ramp(10, 0.02, 0.02), (11, 0.5)]})
    assert "kl_spike" not in rules(
        {"kl": [*ramp(10, 0.001, 0.001), (11, 0.01)]}
    )  # below floor


def test_reward_hacking() -> None:
    m = {"reward/mean": ramp(12, 0.2, 0.9), "val_accuracy": ramp(12, 0.6, 0.2)}
    assert "reward_hacking" in rules(m)
    m["val_accuracy"] = ramp(12, 0.2, 0.6)
    assert "reward_hacking" not in rules(m)


def test_no_signal() -> None:
    assert "no_signal" in rules(
        {"frac_zero_std_groups": [(i, 0.9) for i in range(1, 8)]}
    )
    assert "no_signal" not in rules(
        {"frac_zero_std_groups": [(i, 0.2) for i in range(1, 8)]}
    )


def test_overfitting() -> None:
    m = {"loss": ramp(12, 2.0, 0.5), "val_loss": ramp(6, 2.0, 1.0) + ramp(6, 1.1, 1.6)}
    assert "overfitting" in rules(m)


def test_grad_spike() -> None:
    assert "grad_spike" in rules(
        {"grad_norm": [(i, 1.0) for i in range(1, 12)] + [(12, 50.0)]}
    )


def test_short_series_never_alert() -> None:
    assert check({"kl": [(1, 0.0), (2, 9.0)], "grad_norm": [(1, 1.0), (2, 99.0)]}) == []


def test_metrics_endpoint_serves_alerts(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import pytest

    pytest.importorskip("duckdb")
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from api.main import app
    from fresnel.runtime import control
    from fresnel.runtime.events import StepEvent
    from fresnel.runtime.storage import Storage

    monkeypatch.setattr(control, "FRESNEL_HOME", tmp_path)
    s = Storage(tmp_path / "runs.duckdb", buffer=1)
    for step in range(1, 12):
        kl = 0.5 if step == 11 else 0.02
        s.log_event(
            StepEvent(
                wall_time=0.0, step=step, metrics={"loss": 1.0, "kl": kl}, run_id="r"
            )
        )
    body = TestClient(app).get("/runs/r/metrics").json()
    assert [a["rule"] for a in body["alerts"]] == ["kl_spike"]

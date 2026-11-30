"""Device selection: the `device` param kind and what inherit means."""

from __future__ import annotations

import pytest

from fresnel.errors import ParamError
from fresnel.graph.ports import ParamSpec


@pytest.mark.parametrize(
    "value", ["cpu", "cuda", "cuda:0", "cuda:7", "mps", "auto", "inherit"]
)
def test_device_param_accepts(value: str) -> None:
    ParamSpec("device", default="cpu").check(value)


@pytest.mark.parametrize("value", ["gpu", "cuda:", "cuda:x", "CPU", "tpu"])
def test_device_param_rejects(value: str) -> None:
    with pytest.raises(ParamError):
        ParamSpec("device", default="cpu").check(value)


torch = pytest.importorskip("torch")


def test_inherit_follows_the_model() -> None:
    from fresnel.lib.devices import resolve_device

    model = torch.nn.Linear(2, 2)
    assert resolve_device("inherit", like=model) == "cpu"
    assert resolve_device("inherit") == "cpu"
    assert resolve_device("cuda:1", like=model) == "cuda:1"  # explicit wins


def test_list_devices_has_cpu_first() -> None:
    from fresnel.lib.devices import list_devices

    devs = list_devices()
    assert devs[0]["id"] == "cpu"
    assert all({"id", "label", "kind"} <= d.keys() for d in devs)


def test_trainer_inherits_model_device() -> None:
    from fresnel.lib.models import nano_gpt
    from fresnel.lib.tasks import arithmetic
    from fresnel.lib.train import sft

    task = arithmetic(n_digits=1, block_size=8)
    model = nano_gpt(task, n_layer=1, n_head=1, d_model=16, block_size=8)
    loop = sft(model, task, steps=1)
    assert loop.device == "cpu"
    assert task.device == "cpu"  # inherit -> data stays on CPU


def test_devices_endpoint() -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from api.main import app

    body = TestClient(app).get("/system/devices").json()
    assert body["devices"][0]["id"] == "cpu"
    assert body["torch"]


def test_inspector_rejects_bad_device() -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from api.main import app

    r = TestClient(app).post(
        "/inspector/lens", json={"checkpoint": "x", "text": "a", "device": "gpu"}
    )
    assert r.status_code == 422

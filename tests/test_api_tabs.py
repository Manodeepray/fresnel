"""Training-tab and Inspector endpoints against a real (tiny) run directory."""

from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

import fresnel.runtime.control as control  # noqa: E402
from api.main import app  # noqa: E402
from fresnel.lib.models import nano_gpt  # noqa: E402
from fresnel.lib.rewards import exact_match  # noqa: E402
from fresnel.lib.tasks import arithmetic  # noqa: E402
from fresnel.lib.train import grpo  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory: Any) -> Any:
    home = tmp_path_factory.mktemp("home")
    mp = pytest.MonkeyPatch()
    mp.setattr(control, "FRESNEL_HOME", home)
    task = arithmetic(n_digits=2, block_size=16)
    model = nano_gpt(task, n_layer=2, n_head=2, d_model=32, block_size=16)
    grpo(
        model,
        task,
        exact_match(),
        steps=2,
        group_size=4,
        prompts_per_step=2,
        sample_every=1,
        eval_every=0,
        checkpoint_every=0,
        warmup_steps=1,
        log_every=100,
        control=control.ControlFile(run_id="r1", home=home),
    ).start()
    with TestClient(app) as c:
        yield c
    mp.undo()


def test_dataset_and_samples(client: Any) -> None:
    assert client.get("/runs/r1/dataset").json()["samples"]
    s = client.get("/runs/r1/samples").json()
    assert s["steps"] and s["rows"]
    assert client.get("/runs/..%2Fx/samples").status_code in (400, 404)


def test_checkpoints_listed(client: Any) -> None:
    refs = [c["ref"] for c in client.get("/inspector/checkpoints").json()]
    assert "run:r1/final" in refs


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/inspector/lens", {"text": "12+34="}),
        ("/inspector/lens", {"text": "12+34=", "kind": "tuned", "fit_steps": 5}),
        ("/inspector/attention", {"text": "12+34="}),
        ("/inspector/patching", {"clean": "12+34=", "corrupt": "12+35="}),
        (
            "/inspector/direction",
            {"positive": ["12+34=", "22+11="], "negative": ["19+34=", "28+19="]},
        ),
        ("/inspector/weights", {"compare": "run:r1/final"}),
    ],
)
def test_views(client: Any, path: str, body: dict[str, Any]) -> None:
    r = client.post(path, json={"checkpoint": "run:r1/final", **body})
    assert r.status_code == 200, r.text


def test_raw_paths_are_refused(client: Any) -> None:
    r = client.post("/inspector/weights", json={"checkpoint": "/etc/passwd"})
    assert r.status_code == 400


def test_bad_input_is_422_not_500(client: Any) -> None:
    r = client.post(
        "/inspector/patching",
        json={"checkpoint": "run:r1/final", "clean": "1+2=", "corrupt": "12+34="},
    )
    assert r.status_code == 422

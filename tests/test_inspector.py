"""Inspector views 1-5 on a tiny untrained model: shapes, invariants, no crashes."""

from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch")

import fresnel.inspector as I  # noqa: E402
from fresnel.lib.models import nano_gpt  # noqa: E402
from fresnel.lib.tasks import arithmetic  # noqa: E402


@pytest.fixture(scope="module")
def model() -> Any:
    torch.manual_seed(0)
    task = arithmetic(n_digits=2, block_size=16)
    m = nano_gpt(task, n_layer=2, n_head=2, d_model=32, block_size=16)
    m.vocab = task.vocab  # type: ignore[assignment]
    return m.eval()


def test_adapter_forward_matches_model(model: Any) -> None:
    x = torch.tensor([[2, 3, 1, 4, 5, 11, 3]])
    assert torch.allclose(model(x)[0], I.adapt(model).run(x).logits, atol=1e-5)


def test_hook_replacement_changes_output(model: Any) -> None:
    ad = I.adapt(model)
    x = ad.encode("12+34=")
    base = ad.run(x).logits
    out = ad.run(
        x, lambda s, _layer, t: torch.zeros_like(t) if s == "mlp_out" else None
    ).logits
    assert not torch.allclose(base, out)


def test_logit_lens_shape(model: Any) -> None:
    r = I.logit_lens(model, "12+34=46", top_k=3)
    assert r["layers"] == ["embed", "L0", "L1 (final)"]
    assert (
        len(r["top"]) == 3
        and len(r["top"][0]) == len(r["tokens"])
        and len(r["top"][0][0]) == 3
    )


def test_tuned_lens_fits_and_lowers_kl(model: Any) -> None:
    lens, curve = I.fit_tuned_lens(
        model, ["12+34=46\n", "55+21=76\n"], steps=30, lr=1e-2
    )
    assert curve[-1] < curve[0]
    assert I.tuned_lens(model, "12+34=", lens)["kind"] == "tuned"


def test_attention_patterns_are_causal_distributions(model: Any) -> None:
    r = I.attention(model, "12+34=")
    pat = torch.tensor(r["patterns"][0][0])
    assert torch.allclose(pat.sum(-1), torch.ones(pat.size(0)), atol=1e-3)
    assert float(pat.triu(1).abs().sum()) < 1e-6
    assert set(r["scores"]) == {"previous_token", "first_token", "induction"}


def test_patching_endpoints_are_normalised(model: Any) -> None:
    r = I.activation_patching(model, "12+34=", "12+35=")
    grid = r["results"]["resid_pre"]
    assert len(grid) == 2 and len(grid[0]) == 6
    # Patching layer-0 resid at every changed position restores the clean run:
    # the only differing position is 4, so that cell must be exactly 1.
    assert grid[0][4] == pytest.approx(1.0, abs=1e-3)
    assert grid[0][0] == pytest.approx(0.0, abs=1e-3)
    assert len(r["results"]["z"][0]) == 2


def test_patching_rejects_length_mismatch(model: Any) -> None:
    with pytest.raises(ValueError):
        I.activation_patching(model, "1+2=", "12+34=")


def test_direction_find_locate_export(model: Any, tmp_path: Any) -> None:
    r = I.find_direction(model, ["12+34=", "22+11="], ["19+34=", "28+19="], position=1)
    assert len(r["direction"]) == 32 and len(r["per_layer"]) == 3
    assert r["locate"]["top_columns"]
    path = I.export_direction(r, "digit2", tmp_path)
    assert path.is_file()


def test_weight_stats_and_diff(model: Any) -> None:
    s = I.weight_stats(model)
    assert all(m["stable_rank"] >= 1.0 - 1e-6 for m in s["matrices"])
    other = nano_gpt(
        arithmetic(n_digits=2, block_size=16),
        n_layer=2,
        n_head=2,
        d_model=32,
        block_size=16,
    )
    other.load_state_dict(model.state_dict())
    with torch.no_grad():
        w = dict(other.named_parameters())["blocks.0.mlp.proj.weight"]
        w.add_(0.1 * torch.outer(torch.randn(w.size(0)), torch.randn(w.size(1))))
    d = {m["name"]: m for m in I.weight_diff(model, other)["matrices"]}
    assert d["blocks.0.mlp.proj.weight"]["rank1_energy"] == pytest.approx(1.0, abs=1e-3)
    assert d["blocks.1.mlp.proj.weight"]["dw_fro"] == 0.0

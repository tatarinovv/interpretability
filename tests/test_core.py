"""Unit tests that need no model download.

    python -m pytest tests -q          (or simply: python tests/test_core.py)
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from steerdn.denoisers import DenoiserConfig, ResidualMLPDenoiser, apply_denoiser  # noqa: E402
from steerdn.evaluate import auc_pareto, concept_at_fluency, pareto_front  # noqa: E402
from steerdn.metrics import distinct_n, fluency_score, repetition_rate  # noqa: E402
from steerdn.model import HookContext, position_mask  # noqa: E402
from steerdn.utils import unit  # noqa: E402
from steerdn.vectors import split_features  # noqa: E402


def test_denoiser_is_identity_at_init():
    cfg = DenoiserConfig(d_model=32, hidden=64, conditional=True)
    dn = ResidualMLPDenoiser(cfg)
    h = torch.randn(4, 7, 32)
    assert torch.allclose(dn(h, torch.zeros(4, 7)), h, atol=1e-6)


def test_ocd_preserves_the_injected_component_exactly():
    """The whole point of the OCD rule: the component along v is untouchable."""
    torch.manual_seed(0)
    d = 64
    cfg = DenoiserConfig(d_model=d, hidden=128, conditional=False)
    dn = ResidualMLPDenoiser(cfg)
    for p in dn.out.parameters():           # give the (zero-init) denoiser something to say
        torch.nn.init.normal_(p, std=0.05)

    h = torch.randn(16, d) * 2.0
    v = unit(torch.randn(d))
    alpha = 3.0
    hs = h + alpha * v

    ocd = apply_denoiser(hs, dn, v_hat=v, mode="ocd")
    naive = apply_denoiser(hs, dn, v_hat=v, mode="naive")

    eff_ocd = (ocd - h) @ v
    eff_naive = (naive - h) @ v
    assert torch.allclose(eff_ocd, torch.full_like(eff_ocd, alpha), atol=1e-4)
    assert not torch.allclose(eff_naive, torch.full_like(eff_naive, alpha), atol=1e-2)
    assert (ocd - hs).norm() > 0  # it still changes something


def test_ocd_gain_interpolates():
    torch.manual_seed(0)
    d = 32
    dn = ResidualMLPDenoiser(DenoiserConfig(d_model=d, hidden=64, conditional=False))
    torch.nn.init.normal_(dn.out.weight, std=0.05)
    h = torch.randn(8, d)
    v = unit(torch.randn(d))
    hs = h + 2.0 * v
    a = apply_denoiser(hs, dn, v_hat=v, mode="ocd")
    b = apply_denoiser(hs, dn, v_hat=v, mode="ocd_gain", gain=1.0)
    c = apply_denoiser(hs, dn, v_hat=v, mode="naive")
    assert torch.allclose(b, c, atol=1e-5)      # gain=1 == naive
    assert not torch.allclose(a, b, atol=1e-4)


def test_position_masks():
    ctx = HookContext(pos_offset=0, prompt_len=3)
    assert position_mask(5, ctx, "all", "cpu").sum() == 5
    assert position_mask(5, ctx, "gen", "cpu").sum() == 2
    assert position_mask(5, ctx, "prompt", "cpu").sum() == 3
    assert position_mask(5, ctx, "last_prompt", "cpu").sum() == 1
    ctx2 = HookContext(pos_offset=5, prompt_len=3)      # a generation step
    assert position_mask(1, ctx2, "gen", "cpu").sum() == 1
    assert position_mask(1, ctx2, "prompt", "cpu").sum() == 0


def test_feature_split_is_disjoint():
    train, val = split_features(list(range(100)), n_val=8, seed=1)
    assert len(val) == 8 and len(train) == 92
    assert not set(train) & set(val)
    assert split_features(list(range(100)), n_val=8, seed=1)[1] == val   # deterministic


def test_text_metrics():
    assert distinct_n(["a a a a"], 1) == 0.25
    assert repetition_rate(["a b c d a b c d"], 4) > 0
    assert fluency_score(20.0, 20.0) == 100.0
    assert fluency_score(2000.0, 20.0) < 20.0


def test_pareto_helpers():
    rows = [{"method": "m", "alpha": a, "fluency": f, "concept_lexical_score": c}
            for a, f, c in [(1, 95, 5), (2, 80, 20), (3, 55, 45), (4, 30, 60)]]
    front = pareto_front(rows)
    assert len(front) == 4                       # strictly trading off -> all on the front
    assert concept_at_fluency(rows, 70.0) == 20
    assert 0 < auc_pareto(rows) < 100


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(fns)} tests passed")

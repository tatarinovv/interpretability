"""Mechanistic analysis: *why* a method works, not just *that* it works.

Three questions, three tools:

1. **Is the gain real, or is the method secretly just lowering alpha?**
   ``effective_alpha`` measures the component along ``v`` that actually survives
   the intervention.  If a method's Pareto advantage disappears once curves are
   re-parameterised by effective alpha, it is a rescaling, not an improvement.
   This is the falsification test for our own method.

2. **Does steering push activations off the natural manifold, and does the
   denoiser bring them back?**  ``offmanifold_metrics`` (norm ratio, diagonal
   Mahalanobis distance, residual outside the top-k PCA subspace).

3. **What breaks downstream?**  ``feature_interference`` re-encodes the
   intervened activations with the SAE and separates the *target* feature's
   activation from the collateral activation of every other feature.  The story
   we expect: raw steering buys concept strength by lighting up hundreds of
   unrelated features; the constrained denoiser keeps the target and suppresses
   the collateral.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
from torch import Tensor

from .activations import ActivationStats
from .metrics import offmanifold_metrics
from .model import HookContext, HookedLM
from .steering import SteeringSpec, make_intervention
from .utils import unit


@torch.no_grad()
def capture_pre_post(
    lm: HookedLM,
    spec: SteeringSpec,
    token_blocks: Tensor,
    n_batches: int = 4,
    batch_size: int = 4,
    max_tokens: int = 8192,
) -> tuple[Tensor, Tensor]:
    """Run the intervention over natural text and return (pre, post) activations."""
    fn = make_intervention(spec)
    pre_all: List[Tensor] = []
    post_all: List[Tensor] = []

    def probe(h: Tensor, ctx: HookContext):
        out = fn(h, ctx) if fn is not None else None
        pre_all.append(h.detach().reshape(-1, h.shape[-1]).to(torch.float32).cpu())
        post = h if out is None else out
        post_all.append(post.detach().reshape(-1, post.shape[-1]).to(torch.float32).cpu())
        return out

    for b in range(0, min(token_blocks.shape[0], n_batches * batch_size), batch_size):
        ids = token_blocks[b : b + batch_size].to(lm.device)
        with lm.intervention(probe):
            lm.model(input_ids=ids)
    pre = torch.cat(pre_all)[:max_tokens]
    post = torch.cat(post_all)[:max_tokens]
    return pre, post


@torch.no_grad()
def intervention_geometry(
    lm: HookedLM,
    spec: SteeringSpec,
    token_blocks: Tensor,
    stats: ActivationStats,
    **kw,
) -> Dict[str, float]:
    """Effective alpha + off-manifold diagnostics for one (method, alpha) point."""
    pre, post = capture_pre_post(lm, spec, token_blocks, **kw)
    v = unit(spec.v.flatten().to(torch.float32)).cpu()
    delta = post - pre
    par = delta @ v
    orth = delta - par.unsqueeze(-1) * v
    out = {
        "requested_alpha": spec.alpha,
        "effective_alpha": float(par.mean() / max(stats.mean_norm, 1e-6)),
        "orth_alpha": float(orth.norm(dim=-1).mean() / max(stats.mean_norm, 1e-6)),
        "delta_norm_rel": float(delta.norm(dim=-1).mean() / max(stats.mean_norm, 1e-6)),
        "cos_pre_post": float(torch.nn.functional.cosine_similarity(pre, post, dim=-1).mean()),
    }
    out.update({f"post_{k}": v_ for k, v_ in offmanifold_metrics(post, stats).items()})
    out.update({f"pre_{k}": v_ for k, v_ in offmanifold_metrics(pre, stats).items()})
    return out


@torch.no_grad()
def feature_interference(
    lm: HookedLM,
    sae,
    spec: SteeringSpec,
    token_blocks: Tensor,
    target_feature: Optional[int] = None,
    thr_quantile: float = 0.999,
    **kw,
) -> Dict[str, float]:
    """Separate on-target from collateral SAE-feature activation.

    ``interference_ratio`` = collateral L1 change / on-target change.  Lower is
    better: it says how much unrelated machinery we had to disturb per unit of
    concept we bought.
    """
    kw.setdefault("max_tokens", 4096)
    pre, post = capture_pre_post(lm, spec, token_blocks, **kw)
    dev = sae.W_dec.device
    dt = sae.W_dec.dtype
    chunk = 256

    # threshold for "this feature is on" from a small clean sample
    probe = sae.encode(pre[:chunk].to(dev, dt)).to(torch.float32)
    thr = float(torch.quantile(probe.flatten()[:1_000_000], thr_quantile)) if probe.numel() else 0.0

    acc = {"on_target": 0.0, "collateral": 0.0, "newly_on": 0.0,
           "l0_pre": 0.0, "l0_post": 0.0, "n": 0}
    for i in range(0, pre.shape[0], chunk):
        a = sae.encode(pre[i : i + chunk].to(dev, dt)).to(torch.float32)
        b = sae.encode(post[i : i + chunk].to(dev, dt)).to(torch.float32)
        d = b - a
        n = a.shape[0]
        if target_feature is not None:
            acc["on_target"] += float(d[:, target_feature].sum())
            d = d.clone()
            d[:, target_feature] = 0.0
        newly = (b > thr) & (a <= thr)
        if target_feature is not None:
            newly[:, target_feature] = False
        acc["collateral"] += float(d.abs().sum())
        acc["newly_on"] += float(newly.float().sum())
        acc["l0_pre"] += float((a > 0).float().sum())
        acc["l0_post"] += float((b > 0).float().sum())
        acc["n"] += n
        del a, b, d

    n = max(acc["n"], 1)
    on_target = acc["on_target"] / n
    collateral_l1 = acc["collateral"] / n
    return {
        "on_target_delta": on_target,
        "collateral_l1": collateral_l1,
        "interference_ratio": collateral_l1 / max(abs(on_target), 1e-6),
        "n_features_newly_active": acc["newly_on"] / n,
        "l0_pre": acc["l0_pre"] / n,
        "l0_post": acc["l0_post"] / n,
        "feature_on_threshold": thr,
    }


def reparameterise_by_effective_alpha(rows: Sequence[Dict], geo_rows: Sequence[Dict]) -> List[Dict]:
    """Join evaluation rows with their measured effective alpha."""
    key = {(g["method"], g["alpha"]): g for g in geo_rows}
    out = []
    for r in rows:
        g = key.get((r["method"], r["alpha"]))
        rr = dict(r)
        if g:
            rr["effective_alpha"] = g["effective_alpha"]
            rr["orth_alpha"] = g["orth_alpha"]
        out.append(rr)
    return out


def matched_effective_alpha_table(rows: Sequence[Dict], tol: float = 0.15) -> List[Dict]:
    """Pair each denoised point with the raw-steering point of the same *effective* alpha.

    If the denoiser is doing something beyond rescaling, matched pairs should show
    lower perplexity at equal effective alpha.
    """
    raw = [r for r in rows if r["method"] == "raw" and "effective_alpha" in r]
    out = []
    for r in rows:
        if r["method"] == "raw" or "effective_alpha" not in r:
            continue
        cands = [q for q in raw if abs(q["effective_alpha"] - r["effective_alpha"]) <=
                 tol * max(abs(r["effective_alpha"]), 1e-6)]
        if not cands:
            continue
        match = min(cands, key=lambda q: abs(q["effective_alpha"] - r["effective_alpha"]))
        out.append({
            "method": r["method"],
            "alpha": r["alpha"],
            "effective_alpha": r["effective_alpha"],
            "ppl": r["ppl"],
            "raw_ppl_at_same_effective_alpha": match["ppl"],
            "ppl_reduction": match["ppl"] - r["ppl"],
            "concept": r.get("concept_lexical_score"),
            "raw_concept": match.get("concept_lexical_score"),
        })
    return out

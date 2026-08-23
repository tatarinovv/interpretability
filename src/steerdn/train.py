"""Training objectives for the denoiser.

Four objectives, in increasing order of how well they match what happens at
inference time:

``l2_gauss``       h + eps,  eps ~ N(0, sigma^2 I)            -- the task's starting point
``l2_flow``        t*h + (1-t)*eps, t ~ U[0,1]                -- the flow-matching-style variant
``l2_spike``       h + a*u,  u a random unit direction        -- *matched* corruption:
                   at inference the corruption is exactly one rank-1 spike, not
                   isotropic noise, so this is the distribution we should train on
``lm_constrained`` h + a*u, denoised under the OCD rule, trained to minimise the
                   frozen LM's cross-entropy on natural text.  The constraint is
                   what makes this legitimate: the component along ``u`` is held
                   fixed, so the network cannot lower the loss by deleting the
                   steering -- it can only repair the collateral damage.

The **firewall**: ``directions`` passed in here must come from the training split
(``vectors.split_features``) or be random.  Validation vectors are never used.

WARNING -- ``l2_spike`` + ``apply_mode="ocd"`` is provably degenerate
--------------------------------------------------------------------
A rank-1 corruption ``x = h + a*u`` leaves the orthogonal complement of ``u``
untouched, so ``P_perp x = P_perp h`` and the OCD-constrained L2 loss reduces to

    ||h - h*||^2 = a^2 + ||P_perp (D(x) - x)||^2,

whose unique minimiser is ``D(x) = x``: the identity.  In the run reported in
``report/report.md`` this checkpoint reproduced raw steering bit-for-bit in 96/96
evaluation cells.  L2 reconstruction cannot supervise off-target repair when the
corruption is rank-1 -- only an objective that sees the model's output
distribution (``lm_constrained``) can.  The combination is kept here because the
negative result is the point.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .activations import ActivationBuffer, ActivationStats
from .denoisers import apply_denoiser
from .model import HookContext, HookedLM


@dataclass
class TrainConfig:
    objective: str = "lm_constrained"   # l2_gauss | l2_flow | l2_spike | lm_constrained | hybrid
    apply_mode: str = "ocd"             # rule used *during training* (keep == inference rule)
    steps: int = 2000
    batch_size: int = 2048              # activation tokens per step (L2 objectives)
    lr: float = 1e-3
    weight_decay: float = 0.0
    warmup: int = 100
    grad_clip: float = 1.0
    alpha_max: float = 4.0              # in units of E[||h||]
    alpha_min: float = 0.0
    sigma_max: float = 2.0              # for l2_gauss, in units of E[||h||]
    n_train_directions: int = 4096
    direction_source: str = "random"    # random | sae_train | mixed
    # LM-loss objective
    lm_batch_size: int = 4
    lm_seq_len: int = 128
    lm_weight: float = 1.0
    l2_weight: float = 0.0              # for "hybrid"
    trust_weight: float = 0.0           # penalise moving far from the steered point
    log_every: int = 50
    eval_every: int = 250
    seed: int = 0
    meta: Dict = field(default_factory=dict)


def _lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / max(cfg.warmup, 1)
    p = (step - cfg.warmup) / max(cfg.steps - cfg.warmup, 1)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))


def sample_directions(pool: Tensor, n: int, generator: torch.Generator) -> Tensor:
    idx = torch.randint(0, pool.shape[0], (n,), generator=generator, device="cpu")
    return pool[idx.to(pool.device)]


def corrupt(
    h: Tensor,
    cfg: TrainConfig,
    stats: ActivationStats,
    dirs: Optional[Tensor],
    generator: torch.Generator,
) -> tuple[Tensor, Optional[Tensor], Tensor]:
    """Return ``(corrupted, direction, relative_perturbation)``."""
    b, d = h.shape
    dev = h.device
    mean_norm = stats.mean_norm

    if cfg.objective == "l2_gauss":
        s = torch.rand(b, 1, device=dev) * cfg.sigma_max * mean_norm
        eps = torch.randn(b, d, device=dev) / math.sqrt(d)
        x = h + s * eps
        return x, None, (x - h).norm(dim=-1) / x.norm(dim=-1).clamp_min(1e-6)

    if cfg.objective == "l2_flow":
        t = torch.rand(b, 1, device=dev)
        eps = torch.randn(b, d, device=dev) * stats.std.to(dev) + stats.mean.to(dev)
        x = t * h + (1 - t) * eps
        return x, None, (x - h).norm(dim=-1) / x.norm(dim=-1).clamp_min(1e-6)

    # spike-based corruption (l2_spike, lm_constrained, hybrid)
    u = sample_directions(dirs, b, generator).to(dev)
    a = (torch.rand(b, 1, device=dev) * (cfg.alpha_max - cfg.alpha_min) + cfg.alpha_min) * mean_norm
    x = h + a * u
    return x, u, (a.squeeze(-1)) / x.norm(dim=-1).clamp_min(1e-6)


def _apply_batch(x: Tensor, denoiser: nn.Module, u: Optional[Tensor], rel: Tensor,
                 mode: str) -> Tensor:
    """Apply the denoiser to a *batch of per-token directions* (u differs per row)."""
    if u is None or mode == "naive":
        return apply_denoiser(x, denoiser, None, mode="naive", rel_pert=rel)
    out = denoiser(x, rel) if getattr(denoiser, "conditional", False) else denoiser(x)
    delta = out - x
    par = (delta * u).sum(-1, keepdim=True) * u
    return x + (delta - par)


def train_l2(
    denoiser: nn.Module,
    buffer: ActivationBuffer,
    stats: ActivationStats,
    cfg: TrainConfig,
    dirs: Optional[Tensor] = None,
    val_acts: Optional[Tensor] = None,
    device="cuda",
) -> List[Dict]:
    """Objectives ``l2_gauss`` / ``l2_flow`` / ``l2_spike``."""
    g = torch.Generator().manual_seed(cfg.seed)
    opt = torch.optim.AdamW(
        [p for p in denoiser.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    hist: List[Dict] = []
    t0 = time.time()
    for step in range(cfg.steps):
        for gparam in opt.param_groups:
            gparam["lr"] = _lr_at(step, cfg)
        h = buffer.sample(cfg.batch_size)
        x, u, rel = corrupt(h, cfg, stats, dirs, g)
        out = _apply_batch(x, denoiser, u, rel, cfg.apply_mode)
        loss = F.mse_loss(out, h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.grad_clip:
            torch.nn.utils.clip_grad_norm_(denoiser.parameters(), cfg.grad_clip)
        opt.step()
        if step % cfg.log_every == 0 or step == cfg.steps - 1:
            rec = {"step": step, "loss": float(loss), "lr": _lr_at(step, cfg),
                   "secs": time.time() - t0}
            if val_acts is not None:
                rec["val_identity_mse"] = float(
                    F.mse_loss(denoiser(val_acts.to(device)), val_acts.to(device))
                )
            hist.append(rec)
            print(f"[train:{cfg.objective}] " + "  ".join(f"{k}={v:.4g}" if isinstance(v, float)
                                                          else f"{k}={v}" for k, v in rec.items()),
                  flush=True)
    return hist


def train_lm_constrained(
    lm: HookedLM,
    denoiser: nn.Module,
    token_blocks: Tensor,
    stats: ActivationStats,
    cfg: TrainConfig,
    dirs: Tensor,
    buffer: Optional[ActivationBuffer] = None,
    device="cuda",
) -> List[Dict]:
    """Objective ``lm_constrained`` (and ``hybrid``, which adds the L2 term).

    One intervention direction is sampled per sequence; the OCD constraint makes
    the injected component un-removable, so the only way down is to repair the
    off-manifold damage.
    """
    g = torch.Generator().manual_seed(cfg.seed)
    params = [p for p in denoiser.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    hist: List[Dict] = []
    t0 = time.time()
    n_blocks = token_blocks.shape[0]

    for step in range(cfg.steps):
        for gp in opt.param_groups:
            gp["lr"] = _lr_at(step, cfg)

        idx = torch.randint(0, n_blocks, (cfg.lm_batch_size,), generator=g)
        ids = token_blocks[idx][:, : cfg.lm_seq_len].to(lm.device)
        u = sample_directions(dirs, cfg.lm_batch_size, g).to(lm.device)          # [B, D]
        a = (torch.rand(cfg.lm_batch_size, 1, generator=g) *
             (cfg.alpha_max - cfg.alpha_min) + cfg.alpha_min).to(lm.device) * stats.mean_norm

        state = {"trust": torch.zeros((), device=lm.device)}

        def fn(h: Tensor, ctx: HookContext):
            hf = h.to(torch.float32)
            uu = u.unsqueeze(1)                                   # [B, 1, D]
            x = hf + a.unsqueeze(1) * uu
            rel = (a / x.norm(dim=-1).clamp_min(1e-6))            # [B, T]
            out = denoiser(x, rel) if getattr(denoiser, "conditional", False) else denoiser(x)
            delta = out - x
            if cfg.apply_mode.startswith("ocd"):
                par = (delta * uu).sum(-1, keepdim=True) * uu
                out = x + (delta - par)
            state["trust"] = (out - x).pow(2).mean()
            return out.to(h.dtype)

        logits = lm.logits(ids, fn=fn)
        lp = F.log_softmax(logits[:, :-1].to(torch.float32), dim=-1)
        ce = -lp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1).mean()
        loss = cfg.lm_weight * ce + cfg.trust_weight * state["trust"]

        if cfg.objective == "hybrid" and buffer is not None and cfg.l2_weight > 0:
            h2 = buffer.sample(cfg.batch_size)
            x2, u2, rel2 = corrupt(h2, TrainConfig(**{**cfg.__dict__, "objective": "l2_spike"}),
                                   stats, dirs, g)
            out2 = _apply_batch(x2, denoiser, u2, rel2, cfg.apply_mode)
            loss = loss + cfg.l2_weight * F.mse_loss(out2, h2)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.grad_clip:
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()

        if step % cfg.log_every == 0 or step == cfg.steps - 1:
            rec = {"step": step, "loss": float(loss), "ce": float(ce),
                   "trust": float(state["trust"]), "lr": _lr_at(step, cfg),
                   "secs": time.time() - t0}
            hist.append(rec)
            print("[train:lm] " + "  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                            for k, v in rec.items()), flush=True)
    return hist


@torch.no_grad()
def clean_lm_loss(lm: HookedLM, token_blocks: Tensor, n_batches: int = 8, batch_size: int = 4,
                  seq_len: int = 128) -> float:
    """Reference cross-entropy of the untouched model (the floor for lm_constrained)."""
    tot, n = 0.0, 0
    for b in range(0, min(token_blocks.shape[0], n_batches * batch_size), batch_size):
        ids = token_blocks[b : b + batch_size][:, :seq_len].to(lm.device)
        logits = lm.logits(ids).to(torch.float32)
        lp = F.log_softmax(logits[:, :-1], dim=-1)
        tot += float(-lp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1).mean())
        n += 1
    return tot / max(n, 1)

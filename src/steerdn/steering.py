"""Steering methods: everything that decides what to write into the residual stream.

All methods share one interface -- they turn a :class:`SteeringSpec` into an
``fn(hidden, ctx) -> hidden`` closure that :class:`steerdn.model.HookedLM` installs
at the intervention site.

Baselines implemented (so the comparison is honest):

``clean``        no intervention
``raw``          h + a*v                                    (ActAdd / SAE steering)
``norm``         (h + a*v) rescaled to ||h||                (norm-preserving steering)
``ablate_add``   h - (h.v)v + a*v                           (replace rather than add)
``denoise``      one of the denoiser rules in ``denoisers.apply_denoiser``

``alpha`` is always expressed **relative to the mean residual-stream norm** at the
intervention site, so the same sweep is meaningful across layers, models and
vector families.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional

import torch
import torch.nn as nn
from torch import Tensor

from .denoisers import apply_denoiser
from .model import HookContext, position_mask
from .utils import unit


@dataclass
class SteeringSpec:
    method: str = "raw"
    alpha: float = 0.0                 # in units of E[||h||]
    v: Optional[Tensor] = None         # [D] unit norm
    denoiser: Optional[nn.Module] = None
    denoise_mode: str = "ocd"          # naive | ocd | ocd_gain
    gain: float = 0.0
    preserve_norm: bool = False
    positions: str = "all"
    mean_norm: float = 1.0
    label: str = ""

    def name(self) -> str:
        if self.label:
            return self.label
        if self.method == "clean":
            return "clean"
        if self.method == "denoise":
            g = f",gain={self.gain}" if self.denoise_mode == "ocd_gain" else ""
            n = ",norm" if self.preserve_norm else ""
            return f"denoise[{self.denoise_mode}{g}{n}]"
        return self.method + (",norm" if self.preserve_norm and self.method == "raw" else "")


def make_intervention(spec: SteeringSpec) -> Optional[Callable[[Tensor, HookContext], Optional[Tensor]]]:
    """Compile a spec into a residual-stream hook function."""
    if spec.method == "clean" or spec.alpha == 0.0:
        if spec.method != "denoise":
            return None  # nothing to do at all

    v = None if spec.v is None else unit(spec.v.flatten().to(torch.float32))
    a_abs = float(spec.alpha) * float(spec.mean_norm)

    def fn(h: Tensor, ctx: HookContext) -> Optional[Tensor]:
        mask = position_mask(h.shape[1], ctx, spec.positions, h.device)
        if not bool(mask.any()):
            return None
        idx = mask.nonzero(as_tuple=True)[0]
        base = h[:, idx, :].to(torch.float32)                    # [B, t, D]
        vv = None if v is None else v.to(base.device)

        if spec.method == "clean":
            out = base
        elif spec.method == "raw":
            out = base + a_abs * vv
        elif spec.method == "norm":
            s = base + a_abs * vv
            out = s * (base.norm(dim=-1, keepdim=True) / s.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        elif spec.method == "ablate_add":
            proj = (base @ vv).unsqueeze(-1) * vv
            out = base - proj + a_abs * vv
        elif spec.method == "denoise":
            s = base + a_abs * vv
            rel = torch.full(s.shape[:-1], a_abs, device=s.device, dtype=s.dtype) / \
                s.norm(dim=-1).clamp_min(1e-6)
            out = apply_denoiser(
                s, spec.denoiser, v_hat=vv, mode=spec.denoise_mode, gain=spec.gain,
                target_norm=base.norm(dim=-1) if spec.preserve_norm else None,
                rel_pert=rel,
            )
        else:
            raise ValueError(f"unknown steering method {spec.method!r}")

        if spec.preserve_norm and spec.method == "raw":
            out = out * (base.norm(dim=-1, keepdim=True) / out.norm(dim=-1, keepdim=True).clamp_min(1e-6))

        new_h = h.clone()
        new_h[:, idx, :] = out.to(h.dtype)
        return new_h

    return fn


def method_grid(
    v: Tensor,
    alphas: List[float],
    mean_norm: float,
    denoiser: Optional[nn.Module] = None,
    methods: Optional[List[str]] = None,
    positions: str = "all",
    gains: Optional[List[float]] = None,
) -> List[SteeringSpec]:
    """Build the full (method x alpha) list evaluated for one steering vector."""
    methods = methods or ["raw", "norm", "denoise_naive", "denoise_ocd"]
    gains = gains or [0.25]
    specs: List[SteeringSpec] = []
    for m in methods:
        for a in alphas:
            common = dict(alpha=a, v=v, mean_norm=mean_norm, positions=positions)
            if m in ("raw", "norm", "ablate_add"):
                specs.append(SteeringSpec(method=m, label=m, **common))
            elif m == "denoise_naive":
                specs.append(SteeringSpec(method="denoise", denoiser=denoiser,
                                          denoise_mode="naive", label="denoise_naive", **common))
            elif m == "denoise_ocd":
                specs.append(SteeringSpec(method="denoise", denoiser=denoiser,
                                          denoise_mode="ocd", label="denoise_ocd", **common))
            elif m == "denoise_ocd_norm":
                specs.append(SteeringSpec(method="denoise", denoiser=denoiser, denoise_mode="ocd",
                                          preserve_norm=True, label="denoise_ocd_norm", **common))
            elif m == "denoise_ocd_gain":
                for g in gains:
                    specs.append(SteeringSpec(method="denoise", denoiser=denoiser,
                                              denoise_mode="ocd_gain", gain=g,
                                              label=f"denoise_ocd_gain{g}", **common))
            else:
                raise ValueError(f"unknown method {m!r}")
    return specs

"""Denoiser architectures + the inference-time application rules.

The important object here is not really the network -- it is
:func:`apply_denoiser`, which defines *how* a denoiser is allowed to modify a
steered activation.  Training and evaluation both go through it, so whatever
constraint we impose at train time is exactly the one that holds at inference.

Modes
-----
``naive``       h* = D(h + av)                       (the baseline from the task)
``ocd``         h* = h_s + (I - vv^T)(D(h_s) - h_s)  ("orthogonal-correction denoising")
``ocd_gain``    like ``ocd`` but keeps a fraction ``gain`` of the parallel correction
``ocd_norm``    ``ocd`` followed by rescaling to the natural norm

Why ``ocd`` exists: a denoiser trained to undo a rank-1 spike cannot tell our
steering vector apart from the corruption it was trained to remove, so the naive
rule *deletes the steering* as well as the damage.  Projecting the correction
onto the orthogonal complement of ``v`` keeps the requested component along ``v``
exactly intact and lets the network fix only the collateral damage.
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .utils import ensure_dir, torch_load


# --------------------------------------------------------------------------- #
#  application rule                                                            #
# --------------------------------------------------------------------------- #
def apply_denoiser(
    h_steered: Tensor,
    denoiser: Optional[nn.Module],
    v_hat: Optional[Tensor] = None,
    mode: str = "ocd",
    gain: float = 0.0,
    target_norm: Optional[Tensor] = None,
    rel_pert: Optional[Tensor] = None,
) -> Tensor:
    """Apply ``denoiser`` to an already-steered activation under a given rule.

    Parameters
    ----------
    h_steered : [..., D] activation after ``h + alpha * v``
    v_hat     : [D] unit steering direction (needed for the ``ocd*`` modes)
    gain      : how much of the *parallel* correction to keep (0 = keep steering intact,
                1 = fall back to the naive rule)
    target_norm : [...] optional norm to rescale the output to
    rel_pert  : [...] relative perturbation size handed to a conditional denoiser
    """
    if denoiser is None or mode == "none":
        out = h_steered
    else:
        d_out = denoiser(h_steered, rel_pert) if getattr(denoiser, "conditional", False) \
            else denoiser(h_steered)
        if mode == "naive":
            out = d_out
        elif mode in ("ocd", "ocd_gain", "ocd_norm"):
            if v_hat is None:
                raise ValueError("ocd modes need v_hat")
            delta = d_out - h_steered
            v = v_hat.to(delta.dtype).flatten()
            par = (delta @ v).unsqueeze(-1) * v            # component along v
            keep = gain if mode == "ocd_gain" else 0.0
            out = h_steered + (delta - par) + keep * par
        else:
            raise ValueError(f"unknown denoiser mode {mode!r}")

    if target_norm is not None:
        # ``target_norm`` is the norm we want the output to have -- normally the
        # norm of the *unsteered* activation, which the steering hook still knows.
        tn = target_norm if target_norm.dim() == out.dim() else target_norm.unsqueeze(-1)
        out = out * (tn / out.norm(dim=-1, keepdim=True).clamp_min(1e-6))
    return out


# --------------------------------------------------------------------------- #
#  architectures                                                               #
# --------------------------------------------------------------------------- #
@dataclass
class DenoiserConfig:
    kind: str = "mlp"              # "mlp" | "lowrank" | "model_mlp"
    d_model: int = 768
    hidden: int = 2048
    n_hidden_layers: int = 2
    rank: int = 64                 # for "lowrank" / LoRA
    conditional: bool = True       # FiLM on the relative perturbation size
    out_scale: float = 1.0
    dropout: float = 0.0
    meta: Dict = field(default_factory=dict)


class Standardizer(nn.Module):
    """Whitens per-dimension with dataset statistics (kept as buffers)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(d_model))
        self.register_buffer("std", torch.ones(d_model))

    def fit(self, mean: Tensor, std: Tensor) -> "Standardizer":
        self.mean.copy_(mean.to(self.mean.device, self.mean.dtype))
        self.std.copy_(std.clamp_min(1e-5).to(self.std.device, self.std.dtype))
        return self

    def forward(self, x: Tensor) -> Tensor:
        return (x - self.mean) / self.std

    def inverse_delta(self, dz: Tensor) -> Tensor:
        return dz * self.std


class FiLM(nn.Module):
    """Scale/shift conditioned on a scalar corruption level (Fourier-featurised)."""

    def __init__(self, dim: int, n_freq: int = 8):
        super().__init__()
        self.n_freq = n_freq
        self.net = nn.Sequential(nn.Linear(2 * n_freq + 1, 128), nn.SiLU(), nn.Linear(128, 2 * dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def embed(self, r: Tensor) -> Tensor:
        r = r.reshape(-1, 1)
        freqs = torch.arange(self.n_freq, device=r.device, dtype=r.dtype)
        ang = r * (2.0 ** freqs) * math.pi
        return torch.cat([r, torch.sin(ang), torch.cos(ang)], dim=-1)

    def forward(self, x: Tensor, r: Optional[Tensor]) -> Tensor:
        if r is None:
            return x
        r = r.to(x.dtype)
        if r.dim() == 0:
            r = r.expand(x.shape[:-1])
        emb = self.net(self.embed(r)).view(*r.shape, -1)
        scale, shift = emb.chunk(2, dim=-1)
        return x * (1 + scale) + shift


class ResidualMLPDenoiser(nn.Module):
    """h -> h + std * MLP(standardise(h)); zero-initialised so it starts as identity."""

    def __init__(self, cfg: DenoiserConfig):
        super().__init__()
        self.cfg = cfg
        self.conditional = cfg.conditional
        d, hdim = cfg.d_model, cfg.hidden
        self.std = Standardizer(d)
        self.inp = nn.Linear(d, hdim)
        self.film = FiLM(hdim) if cfg.conditional else None
        blocks = []
        for _ in range(max(cfg.n_hidden_layers - 1, 0)):
            blocks += [nn.Linear(hdim, hdim), nn.GELU()]
            if cfg.dropout:
                blocks.append(nn.Dropout(cfg.dropout))
        self.body = nn.Sequential(*blocks)
        self.out = nn.Linear(hdim, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, h: Tensor, r: Optional[Tensor] = None) -> Tensor:
        z = self.std(h)
        x = F.gelu(self.inp(z))
        if self.film is not None:
            x = self.film(x, r)
        x = self.body(x)
        dz = self.out(x) * self.cfg.out_scale
        return h + self.std.inverse_delta(dz)


class LowRankDenoiser(nn.Module):
    """A deliberately tiny baseline: h + std * B(A(standardise(h)))."""

    def __init__(self, cfg: DenoiserConfig):
        super().__init__()
        self.cfg = cfg
        self.conditional = False
        self.std = Standardizer(cfg.d_model)
        self.a = nn.Linear(cfg.d_model, cfg.rank, bias=False)
        self.b = nn.Linear(cfg.rank, cfg.d_model, bias=True)
        nn.init.zeros_(self.b.weight)
        nn.init.zeros_(self.b.bias)

    def forward(self, h: Tensor, r: Optional[Tensor] = None) -> Tensor:
        dz = self.b(self.a(self.std(h))) * self.cfg.out_scale
        return h + self.std.inverse_delta(dz)


class LoRAWrapper(nn.Module):
    """Adds a zero-initialised low-rank update to a Linear or a GPT-2 Conv1D."""

    def __init__(self, base: nn.Module, rank: int = 16, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        w = base.weight
        if w.dim() != 2:
            raise ValueError("LoRAWrapper expects a 2-D weight")
        # nn.Linear: [out, in]; transformers Conv1D: [in, out]
        if isinstance(base, nn.Linear):
            d_in, d_out = w.shape[1], w.shape[0]
        else:
            d_in, d_out = w.shape[0], w.shape[1]
        self.a = nn.Parameter(torch.zeros(d_in, rank))
        self.b = nn.Parameter(torch.zeros(rank, d_out))
        nn.init.normal_(self.a, std=1.0 / math.sqrt(d_in))
        self.scale = alpha / rank

    def forward(self, x: Tensor) -> Tensor:
        return self.base(x) + ((x @ self.a) @ self.b) * self.scale


class ModelMLPDenoiser(nn.Module):
    """Reuse the LM's *own* MLP at the steering layer as the denoiser.

    This answers the "can we just fine-tune the existing MLP?" question from the
    task: the module below is a copy of ``ln_2 + mlp`` of the intervention block,
    with either a LoRA adapter (default) or full fine-tuning.  At inference the
    architecture of the model is unchanged -- the adapter can be merged back into
    the block's weights, so steering costs zero extra parameters at serving time.
    """

    def __init__(self, block: nn.Module, rank: int = 16, mode: str = "lora", alpha: float = 16.0):
        super().__init__()
        self.conditional = False
        self.ln = copy.deepcopy(getattr(block, "ln_2"))
        self.mlp = copy.deepcopy(getattr(block, "mlp"))
        self.mode = mode
        if mode == "lora":
            for p in self.parameters():
                p.requires_grad_(False)
            for name in ("c_fc", "c_proj"):
                if hasattr(self.mlp, name):
                    setattr(self.mlp, name, LoRAWrapper(getattr(self.mlp, name), rank, alpha))
        elif mode == "full":
            for p in self.parameters():
                p.requires_grad_(True)
        else:
            raise ValueError(mode)

    def forward(self, h: Tensor, r: Optional[Tensor] = None) -> Tensor:
        return h + self.mlp(self.ln(h))


# --------------------------------------------------------------------------- #
#  factory / checkpoint IO                                                     #
# --------------------------------------------------------------------------- #
def build_denoiser(cfg: DenoiserConfig, block: Optional[nn.Module] = None) -> nn.Module:
    if cfg.kind == "mlp":
        return ResidualMLPDenoiser(cfg)
    if cfg.kind == "lowrank":
        return LowRankDenoiser(cfg)
    if cfg.kind == "model_mlp":
        if block is None:
            raise ValueError("model_mlp needs the LM block to copy")
        return ModelMLPDenoiser(block, rank=cfg.rank, mode=cfg.meta.get("lora_mode", "lora"))
    raise ValueError(f"unknown denoiser kind {cfg.kind!r}")


def save_denoiser(denoiser: nn.Module, cfg: DenoiserConfig, path: str | Path, extra: Optional[Dict] = None) -> None:
    ensure_dir(Path(path).parent)
    torch.save(
        {"state_dict": denoiser.state_dict(), "config": asdict(cfg), "extra": extra or {}},
        path,
    )


def load_denoiser(path: str | Path, block: Optional[nn.Module] = None, map_location="cpu"):
    ck = torch_load(path, map_location=map_location)
    cfg = DenoiserConfig(**ck["config"])
    model = build_denoiser(cfg, block=block)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, cfg, ck.get("extra", {})

#!/usr/bin/env python
"""Stage 2 -- train a denoiser.

The training directions come from the *train* feature split or from random unit
vectors; the validation directions from stage 1 are never touched here, which is
what makes the stage-3 comparison meaningful.

Examples
--------
    python scripts/02_train_denoiser.py --objective l2_gauss   --tag l2gauss
    python scripts/02_train_denoiser.py --objective l2_spike   --tag l2spike
    python scripts/02_train_denoiser.py --objective lm_constrained --tag lmc
    python scripts/02_train_denoiser.py --denoiser-kind model_mlp --objective lm_constrained --tag lora
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from steerdn.activations import ActivationBuffer, ActivationStats  # noqa: E402
from steerdn.config import SMOKE_OVERRIDES, add_common_args, load_config  # noqa: E402
from steerdn.denoisers import DenoiserConfig, build_denoiser, save_denoiser  # noqa: E402
from steerdn.model import HookedLM  # noqa: E402
from steerdn.train import TrainConfig, clean_lm_loss, train_l2, train_lm_constrained  # noqa: E402
from steerdn.utils import (ensure_dir, human_params, save_json, set_seed, torch_load,
                           unit)  # noqa: E402
from steerdn.vectors import random_directions  # noqa: E402


def build_training_directions(cfg, artifacts: Path, d_model: int, device) -> torch.Tensor:
    """Directions the denoiser is allowed to see. Never the validation ones."""
    src = cfg["direction_source"]
    rand = random_directions(cfg["n_train_directions"], d_model, device, seed=cfg["seed"])
    if src == "random":
        return rand
    sae_path = artifacts / "sae_dirs.pt"
    if not sae_path.exists():
        print("[02] no sae_dirs.pt -- falling back to random directions")
        return rand
    d = torch_load(sae_path, map_location="cpu")
    train_dirs = unit(d["train"].to(torch.float32)).to(device)
    if src == "sae_train":
        return train_dirs
    if src == "mixed":
        return torch.cat([train_dirs, rand], 0)
    raise ValueError(src)


def main() -> None:
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--objective", default=None)
    p.add_argument("--apply-mode", dest="apply_mode", default=None)
    p.add_argument("--denoiser-kind", dest="denoiser_kind", default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--alpha-max", dest="alpha_max", type=float, default=None)
    p.add_argument("--hidden", type=int, default=None)
    p.add_argument("--rank", type=int, default=None)
    p.add_argument("--trust-weight", dest="trust_weight", type=float, default=None)
    p.add_argument("--direction-source", dest="direction_source", default=None)
    p.add_argument("--tag", default="denoiser")
    args = p.parse_args()

    cfg = load_config(args.config, **{k: v for k, v in vars(args).items()
                                      if k not in ("config", "smoke_test", "tag")})
    if args.smoke_test:
        cfg.update(SMOKE_OVERRIDES)
    set_seed(cfg["seed"])
    artifacts = Path(cfg["artifacts"])
    ensure_dir(artifacts / "checkpoints")

    lm = HookedLM(cfg["model_name"], layer=cfg["layer"], device=cfg["device"],
                  dtype="float32" if cfg["objective"] in ("lm_constrained", "hybrid") else cfg["dtype"])
    stats = ActivationStats.load(artifacts / "stats.pt").to(lm.device)
    acts = torch_load(artifacts / "acts.pt", map_location="cpu")
    tokens = torch_load(artifacts / "tokens.pt", map_location="cpu")

    n_val = max(int(0.02 * acts.shape[0]), 256)
    val_acts = acts[:n_val].to(torch.float32)
    buffer = ActivationBuffer(acts[n_val:], batch_size=cfg["batch_size"], device=lm.device,
                              seed=cfg["seed"])

    dcfg = DenoiserConfig(
        kind=cfg["denoiser_kind"], d_model=lm.d_model, hidden=cfg["hidden"],
        n_hidden_layers=cfg["n_hidden_layers"], rank=cfg["rank"], conditional=cfg["conditional"],
        meta={"layer": cfg["layer"], "model": cfg["model_name"], "tag": args.tag},
    )
    denoiser = build_denoiser(dcfg, block=lm.blocks[cfg["layer"]]).to(lm.device)
    if hasattr(denoiser, "std"):
        denoiser.std.fit(stats.mean, stats.std)
    print(f"[02] denoiser={dcfg.kind} params={human_params(denoiser)} objective={cfg['objective']}")

    dirs = build_training_directions(cfg, artifacts, lm.d_model, lm.device)
    print(f"[02] training directions: {tuple(dirs.shape)} ({cfg['direction_source']})")

    tcfg = TrainConfig(
        objective=cfg["objective"], apply_mode=cfg["apply_mode"], steps=cfg["steps"],
        batch_size=cfg["batch_size"], lr=cfg["lr"], alpha_max=cfg["alpha_max"],
        lm_batch_size=cfg["lm_batch_size"], lm_seq_len=cfg["lm_seq_len"],
        trust_weight=cfg["trust_weight"], n_train_directions=cfg["n_train_directions"],
        direction_source=cfg["direction_source"], seed=cfg["seed"],
    )

    if tcfg.objective in ("lm_constrained", "hybrid"):
        base_ce = clean_lm_loss(lm, tokens, seq_len=tcfg.lm_seq_len)
        print(f"[02] clean cross-entropy (floor) = {base_ce:.4f}")
        hist = train_lm_constrained(lm, denoiser, tokens, stats, tcfg, dirs, buffer=buffer,
                                    device=lm.device)
    else:
        base_ce = None
        hist = train_l2(denoiser, buffer, stats, tcfg, dirs=dirs, val_acts=val_acts,
                        device=lm.device)

    ckpt = artifacts / "checkpoints" / f"{args.tag}.pt"
    save_denoiser(denoiser, dcfg, ckpt,
                  extra={"train_config": tcfg.__dict__, "mean_norm": stats.mean_norm,
                         "clean_ce": base_ce, "history": hist})
    save_json({"tag": args.tag, "config": cfg, "train_config": tcfg.__dict__,
               "history": hist, "clean_ce": base_ce},
              Path(cfg["results"]) / f"train_{args.tag}.json")
    print(f"[02] saved {ckpt}")


if __name__ == "__main__":
    main()

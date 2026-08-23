#!/usr/bin/env python
"""Stage 4 -- the analysis that turns a working method into an explained one.

Runs three studies on held-out natural text (no generation involved, so it is
cheap and low-variance):

1. effective-alpha: is the Pareto gain real or just an implicit rescaling of α?
2. off-manifold geometry: norm ratio, Mahalanobis distance, PCA residual.
3. SAE feature interference: on-target vs collateral feature activation.

    python scripts/04_analysis.py --ckpts lmc --max-vectors 3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from steerdn.activations import ActivationStats  # noqa: E402
from steerdn.analysis import (feature_interference, intervention_geometry,
                              matched_effective_alpha_table,
                              reparameterise_by_effective_alpha)  # noqa: E402
from steerdn.config import SMOKE_OVERRIDES, add_common_args, load_config  # noqa: E402
from steerdn.denoisers import load_denoiser  # noqa: E402
from steerdn.evaluate import build_method_specs  # noqa: E402
from steerdn.model import HookedLM  # noqa: E402
from steerdn.plotting import plot_curve, plot_effective_alpha, plot_interference  # noqa: E402
from steerdn.utils import ensure_dir, load_json, save_json, set_seed, torch_load  # noqa: E402
from steerdn.vectors import load_sae  # noqa: E402


def main() -> None:
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--ckpts", default="")
    p.add_argument("--baselines", default="raw,norm")
    p.add_argument("--max-vectors", dest="max_vectors", type=int, default=3)
    p.add_argument("--eval-rows", dest="eval_rows", default=None,
                   help="results/eval_rows_main.json, to join the Pareto rows with geometry")
    p.add_argument("--tag", default="main")
    args = p.parse_args()

    cfg = load_config(args.config, **{k: v for k, v in vars(args).items()
                                      if k not in ("config", "smoke_test", "ckpts", "baselines",
                                                   "max_vectors", "eval_rows", "tag")})
    if args.smoke_test:
        cfg.update(SMOKE_OVERRIDES)
    set_seed(cfg["seed"])

    artifacts = Path(cfg["artifacts"])
    results = ensure_dir(cfg["results"])
    figs = ensure_dir(results / "figures")

    lm = HookedLM(cfg["model_name"], layer=cfg["layer"], device=cfg["device"], dtype=cfg["dtype"])
    stats = ActivationStats.load(artifacts / "stats.pt")
    tokens = torch_load(artifacts / "tokens.pt", map_location="cpu")
    vectors = torch_load(artifacts / "vectors_val.pt", map_location="cpu")[: args.max_vectors]

    sae = None
    if cfg["use_sae"]:
        try:
            sae = load_sae(cfg["sae_release"], layer=cfg["layer"], sae_id=cfg["sae_id"],
                           device=str(lm.device))
        except Exception as e:  # pragma: no cover
            print(f"[04] SAE unavailable ({e}); skipping the interference study")

    denoisers = {}
    for tag in [t for t in args.ckpts.split(",") if t]:
        dn, dcfg, _ = load_denoiser(artifacts / "checkpoints" / f"{tag}.pt",
                                    block=lm.blocks[cfg["layer"]], map_location=str(lm.device))
        denoisers[tag] = dn.to(lm.device).eval()

    geo_all: List[Dict] = []
    intf_all: List[Dict] = []
    for rec in vectors:
        v = rec["v"].to(lm.device, torch.float32)
        specs = build_method_specs(v, cfg["alphas"], stats.mean_norm, denoisers,
                                   baselines=[b for b in args.baselines.split(",") if b],
                                   positions=cfg["positions"])
        for spec in specs:
            g = intervention_geometry(lm, spec, tokens, stats)
            g.update({"vector": rec["name"], "method": spec.name(), "alpha": spec.alpha})
            geo_all.append(g)
            if sae is not None:
                fi = feature_interference(lm, sae, spec, tokens,
                                          target_feature=rec.get("feature_id"))
                fi.update({"vector": rec["name"], "method": spec.name(), "alpha": spec.alpha})
                intf_all.append(fi)
            print(f"[04] {rec['name']:>16} {spec.name():>26} α={spec.alpha:<4} "
                  f"eff_α={g['effective_alpha']:.2f} maha={g['post_mahalanobis']:.1f}", flush=True)

        safe = rec["name"].replace(":", "_")
        plot_effective_alpha([g for g in geo_all if g["vector"] == rec["name"]],
                             figs / f"effective_alpha_{safe}.png", title=f"{rec['name']}")
        plot_curve([g | {"alpha": g["requested_alpha"]} for g in geo_all
                    if g["vector"] == rec["name"]],
                   figs / f"manifold_{safe}.png", x="alpha", y="post_mahalanobis",
                   title=f"{rec['name']}: distance from the natural activation manifold")
        if intf_all:
            plot_interference([r for r in intf_all if r["vector"] == rec["name"]],
                              figs / f"interference_{safe}.png", title=f"{rec['name']}")

    save_json(geo_all, results / f"geometry_{args.tag}.json")
    if intf_all:
        save_json(intf_all, results / f"interference_{args.tag}.json")

    if args.eval_rows and Path(args.eval_rows).exists():
        rows = load_json(args.eval_rows)
        joined: List[Dict] = []
        for rec in vectors:
            r_v = [r for r in rows if r["vector"] == rec["name"]]
            g_v = [g for g in geo_all if g["vector"] == rec["name"]]
            joined.extend(reparameterise_by_effective_alpha(r_v, g_v))
        save_json(joined, results / f"eval_rows_with_effective_alpha_{args.tag}.json")
        table = matched_effective_alpha_table(joined)
        save_json(table, results / f"matched_effective_alpha_{args.tag}.json")
        print("\n[04] matched-effective-α check (positive ppl_reduction = a real gain)")
        for t in table[:40]:
            print(f"  {t['method']:>28} α={t['alpha']:<4} eff_α={t['effective_alpha']:.2f} "
                  f"ppl {t['ppl']:.1f} vs raw {t['raw_ppl_at_same_effective_alpha']:.1f} "
                  f"→ Δ={t['ppl_reduction']:+.1f}")
    print("[04] done")


if __name__ == "__main__":
    main()

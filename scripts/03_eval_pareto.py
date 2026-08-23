#!/usr/bin/env python
"""Stage 3 -- sweep alpha for every method and every held-out steering vector.

Produces one row per (vector, method, alpha) with both axes of the trade-off,
writes ``results/eval_rows.json`` / ``.csv`` and the Pareto figures.

    python scripts/03_eval_pareto.py --ckpts l2gauss,l2spike,lmc
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from steerdn.activations import ActivationStats  # noqa: E402
from steerdn.config import SMOKE_OVERRIDES, add_common_args, load_config  # noqa: E402
from steerdn.denoisers import load_denoiser  # noqa: E402
from steerdn.evaluate import (EvalConfig, auc_pareto, build_method_specs, concept_at_fluency,
                              run_specs)  # noqa: E402
from steerdn.metrics import Evaluator  # noqa: E402
from steerdn.model import HookedLM  # noqa: E402
from steerdn.plotting import plot_curve, plot_pareto  # noqa: E402
from steerdn.utils import ensure_dir, save_json, set_seed, torch_load  # noqa: E402
from steerdn.vectors import SteeringVector, load_sae  # noqa: E402


def main() -> None:
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--ckpts", default="", help="comma-separated checkpoint tags from stage 2")
    p.add_argument("--baselines", default="raw,norm")
    p.add_argument("--alphas", default=None, help="comma-separated override")
    p.add_argument("--max-vectors", dest="max_vectors", type=int, default=None)
    p.add_argument("--tag", default="main")
    args = p.parse_args()

    cfg = load_config(args.config, **{k: v for k, v in vars(args).items()
                                      if k not in ("config", "smoke_test", "ckpts", "baselines",
                                                   "alphas", "tag", "max_vectors")})
    if args.smoke_test:
        cfg.update(SMOKE_OVERRIDES)
    if args.alphas:
        cfg["alphas"] = [float(x) for x in args.alphas.split(",")]
    set_seed(cfg["seed"])

    artifacts = Path(cfg["artifacts"])
    results = ensure_dir(cfg["results"])
    figs = ensure_dir(results / "figures")

    lm = HookedLM(cfg["model_name"], layer=cfg["layer"], device=cfg["device"], dtype=cfg["dtype"])
    evaluator = Evaluator(cfg["evaluator_name"], device=cfg["device"], dtype=cfg["dtype"])
    stats = ActivationStats.load(artifacts / "stats.pt")
    tokens = torch_load(artifacts / "tokens.pt", map_location="cpu")
    raw_vectors = torch_load(artifacts / "vectors_val.pt", map_location="cpu")
    if args.max_vectors:
        raw_vectors = raw_vectors[: args.max_vectors]

    sae = None
    if cfg["use_sae"]:
        try:
            sae = load_sae(cfg["sae_release"], layer=cfg["layer"], sae_id=cfg["sae_id"],
                           device=str(lm.device))
        except Exception as e:  # pragma: no cover
            print(f"[03] SAE unavailable ({e}); concept score falls back to the lexical probe")

    denoisers = {}
    for tag in [t for t in args.ckpts.split(",") if t]:
        path = artifacts / "checkpoints" / f"{tag}.pt"
        dn, dcfg, extra = load_denoiser(path, block=lm.blocks[cfg["layer"]],
                                        map_location=str(lm.device))
        dn.to(lm.device).eval()
        denoisers[tag] = dn
        print(f"[03] loaded denoiser '{tag}' ({dcfg.kind})")

    ecfg = EvalConfig(
        alphas=cfg["alphas"], n_prompts=cfg["n_prompts"],
        samples_per_prompt=cfg["samples_per_prompt"], max_new_tokens=cfg["max_new_tokens"],
        batch_size=cfg["gen_batch_size"], positions=cfg["positions"], seed=cfg["seed"],
        eval_kl=cfg["eval_kl"],
    )

    all_rows: List[Dict] = []
    for rec in raw_vectors:
        vec = SteeringVector(name=rec["name"], v=rec["v"].to(lm.device, torch.float32),
                             source=rec["source"], feature_id=rec.get("feature_id"))
        sae_ref = float(rec.get("ref", 1.0))  # measured on natural text in stage 1
        specs = build_method_specs(vec.v, cfg["alphas"], stats.mean_norm, denoisers,
                                   baselines=[b for b in args.baselines.split(",") if b],
                                   positions=cfg["positions"])
        rows = run_specs(lm, evaluator, specs, vec, ecfg, sae=sae, sae_ref=sae_ref,
                         token_blocks=tokens)
        all_rows.extend(rows)

        safe = vec.name.replace(":", "_")
        plot_pareto(rows, figs / f"pareto_{safe}_lexical.png", y="concept_lexical_score",
                    title=f"{vec.name}: fluency vs concept (logit-lens probe)")
        if sae is not None and vec.feature_id is not None:
            plot_pareto(rows, figs / f"pareto_{safe}_sae.png", y="concept_sae_score",
                        title=f"{vec.name}: fluency vs concept (SAE probe)")
        plot_curve(rows, figs / f"ppl_{safe}.png", x="alpha", y="ppl", logy=True,
                   title=f"{vec.name}: perplexity vs α")
        if cfg["eval_kl"]:
            plot_curve(rows, figs / f"kl_{safe}.png", x="alpha", y="kl_clean",
                       title=f"{vec.name}: KL(clean‖steered) on natural text")

    save_json(all_rows, results / f"eval_rows_{args.tag}.json")
    if all_rows:
        keys = sorted({k for r in all_rows for k in r})
        with open(results / f"eval_rows_{args.tag}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in all_rows:
                w.writerow(r)

    # ---- headline summary (per method, averaged over the held-out vectors) --
    summary = []
    vec_names = sorted({r["vector"] for r in all_rows})
    for m in sorted({r["method"] for r in all_rows}):
        per_vec = []
        for vn in vec_names:
            rows_mv = [r for r in all_rows if r["method"] == m and r["vector"] == vn]
            if not rows_mv:
                continue
            per_vec.append({
                "auc_lexical": auc_pareto(rows_mv, y="concept_lexical_score"),
                "auc_sae": auc_pareto(rows_mv, y="concept_sae_score")
                if all("concept_sae_score" in r for r in rows_mv) else float("nan"),
                "concept@fluency70": concept_at_fluency(rows_mv, 70.0),
                "concept@fluency50": concept_at_fluency(rows_mv, 50.0),
                "mean_ppl": sum(r["ppl"] for r in rows_mv) / len(rows_mv),
            })

        def avg(key: str) -> float:
            vals = [d[key] for d in per_vec if d[key] == d[key]]  # drop NaNs
            return sum(vals) / max(len(vals), 1)

        summary.append({
            "method": m, "n_vectors": len(per_vec),
            "auc_lexical": avg("auc_lexical"), "auc_sae": avg("auc_sae"),
            "concept@fluency70": avg("concept@fluency70"),
            "concept@fluency50": avg("concept@fluency50"),
            "mean_ppl": avg("mean_ppl"),
        })
    save_json(summary, results / f"summary_{args.tag}.json")
    print("\n[03] summary")
    for s in sorted(summary, key=lambda s: -s["auc_lexical"]):
        print(f"  {s['method']:>28}  AUC={s['auc_lexical']:7.2f}  "
              f"concept@fluency70={s['concept@fluency70']:6.2f}")


if __name__ == "__main__":
    main()

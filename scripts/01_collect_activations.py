#!/usr/bin/env python
"""Stage 1 -- build everything the later stages read.

Outputs (into ``--artifacts``):
    acts.pt            [N, D] fp16 residual-stream activations at the steering site
    stats.pt           per-dim mean/std, E||h||, PCA basis of the natural manifold
    tokens.pt          [M, T] packed token blocks (LM-loss training + KL evaluation)
    features.json      candidate SAE features, split into disjoint train / val sets
    vectors_val.pt     the validation steering vectors (SAE + persona)
    meta.json          config + environment
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from steerdn.activations import collect_activations, compute_stats, load_corpus, tokenize_corpus  # noqa: E402
from steerdn.config import SMOKE_OVERRIDES, add_common_args, load_config  # noqa: E402
from steerdn.metrics import sae_feature_stats  # noqa: E402
from steerdn.model import HookedLM  # noqa: E402
from steerdn.utils import ensure_dir, env_report, save_json, set_seed  # noqa: E402
from steerdn.vectors import (build_persona_vectors, interference_free_direction, load_sae,
                             rank_features_by_activity, sae_decoder_directions,
                             split_features)  # noqa: E402


def main() -> None:
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--corpus", default=None)
    p.add_argument("--n-docs", dest="n_docs", type=int, default=None)
    p.add_argument("--max-tokens", dest="max_tokens", type=int, default=None)
    p.add_argument("--no-sae", dest="use_sae", action="store_false", default=None)
    args = p.parse_args()

    cfg = load_config(args.config, **{k: v for k, v in vars(args).items()
                                      if k not in ("config", "smoke_test")})
    if args.smoke_test:
        cfg.update(SMOKE_OVERRIDES)
    set_seed(cfg["seed"])
    out = ensure_dir(cfg["artifacts"])
    print(f"[01] config: {cfg['model_name']} layer={cfg['layer']} -> {out}")
    print(f"[01] env: {env_report()}")

    lm = HookedLM(cfg["model_name"], layer=cfg["layer"], device=cfg["device"], dtype=cfg["dtype"])

    texts = load_corpus(cfg["corpus"], n_docs=cfg["n_docs"])
    print(f"[01] corpus: {len(texts)} documents")

    acts = collect_activations(lm, texts, max_tokens=cfg["max_tokens"], seq_len=cfg["seq_len"])
    torch.save(acts, out / "acts.pt")

    stats = compute_stats(acts)
    stats.save(out / "stats.pt")
    print(f"[01] E||h|| = {stats.mean_norm:.2f}")

    tokens = tokenize_corpus(lm, texts, seq_len=cfg["seq_len"], max_sequences=cfg["n_token_blocks"])
    torch.save(tokens, out / "tokens.pt")
    print(f"[01] token blocks: {tuple(tokens.shape)}")

    val_vectors = []
    features = {"train": [], "val": []}
    if cfg["use_sae"]:
        sae = load_sae(cfg["sae_release"], layer=cfg["layer"], sae_id=cfg["sae_id"],
                       device=str(lm.device))
        cand = rank_features_by_activity(sae, lm, texts[:200], top_n=cfg["n_candidate_features"])
        train_f, val_f = split_features(cand, n_val=cfg["n_val_features"], seed=cfg["seed"])
        features = {"train": train_f, "val": val_f}
        print(f"[01] SAE features: {len(train_f)} train / {len(val_f)} val (disjoint)")
        v_val = sae_decoder_directions(sae, val_f).cpu()
        v_train = sae_decoder_directions(sae, train_f).cpu()
        torch.save({"val": v_val, "val_ids": val_f, "train": v_train, "train_ids": train_f},
                   out / "sae_dirs.pt")
        for i, fid in enumerate(val_f):
            # reference activation scale of this feature on natural text -- used to
            # normalise the SAE concept score in stage 3
            fs = sae_feature_stats(sae, lm, texts[:200], int(fid))
            val_vectors.append({"name": f"sae:{fid}", "v": v_val[i], "source": "sae",
                                "feature_id": int(fid), "ref": max(fs["nonzero_mean"], 1e-3),
                                "feature_stats": fs})
            print(f"[01]   sae:{fid} density={fs['density']:.4f} scale={fs['nonzero_mean']:.2f}")
            if cfg.get("use_decorrelated_vectors", True):
                # same target feature, interference-minimising direction (zero-cost control)
                d = interference_free_direction(sae, int(fid), ridge=cfg["decorr_ridge"]).cpu()
                val_vectors.append({"name": f"saeperp:{fid}", "v": d, "source": "sae_decorr",
                                    "feature_id": int(fid), "ref": max(fs["nonzero_mean"], 1e-3),
                                    "cos_with_decoder": float((d @ v_val[i]).item())})

    for pv in build_persona_vectors(lm):
        val_vectors.append({"name": pv.name, "v": pv.v.cpu(), "source": pv.source,
                            "feature_id": None})
    torch.save(val_vectors, out / "vectors_val.pt")
    print(f"[01] validation vectors: {[v['name'] for v in val_vectors]}")

    save_json(features, out / "features.json")
    save_json({"config": cfg, "env": env_report(), "mean_norm": stats.mean_norm},
              out / "meta.json")
    print("[01] done")


if __name__ == "__main__":
    main()

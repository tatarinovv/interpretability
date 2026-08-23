"""Tiny YAML config loader: file defaults, overridable from the command line."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

DEFAULTS: Dict[str, Any] = {
    "model_name": "gpt2",
    "evaluator_name": "gpt2-large",
    "layer": 6,
    "device": "auto",
    "dtype": "auto",
    "seed": 0,
    "artifacts": "artifacts",
    "results": "results",
    # data
    "corpus": "NeelNanda/pile-10k",
    "n_docs": 3000,
    "seq_len": 128,
    "max_tokens": 200000,
    "n_token_blocks": 1500,
    # SAE
    "use_sae": True,
    "sae_release": "gpt2-small-res-jb",
    "sae_id": None,
    "n_candidate_features": 256,
    "n_val_features": 6,
    "use_decorrelated_vectors": True,
    "decorr_ridge": 1.0,
    # denoiser
    "denoiser_kind": "mlp",
    "hidden": 2048,
    "n_hidden_layers": 2,
    "rank": 64,
    "conditional": True,
    # training
    "objective": "lm_constrained",
    "apply_mode": "ocd",
    "steps": 1500,
    "batch_size": 2048,
    "lr": 1e-3,
    "alpha_max": 4.0,
    "lm_batch_size": 4,
    "lm_seq_len": 128,
    "trust_weight": 0.0,
    "n_train_directions": 4096,
    "direction_source": "random",
    # evaluation
    "alphas": [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0],
    "methods": ["raw", "norm", "denoise_naive", "denoise_ocd"],
    "n_prompts": 24,
    "samples_per_prompt": 2,
    "max_new_tokens": 48,
    "gen_batch_size": 24,
    "positions": "all",
    "eval_kl": True,
}


def load_config(path: str | Path | None = None, **overrides) -> Dict[str, Any]:
    cfg = dict(DEFAULTS)
    if path:
        import yaml

        with open(path, "r", encoding="utf-8") as f:
            cfg.update(yaml.safe_load(f) or {})
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def add_common_args(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    p.add_argument("--config", default=None, help="YAML file with overrides")
    p.add_argument("--artifacts", default=None)
    p.add_argument("--results", default=None)
    p.add_argument("--model-name", dest="model_name", default=None)
    p.add_argument("--layer", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--smoke-test", dest="smoke_test", action="store_true",
                   help="tiny random-weight model + tiny data: validates the pipeline in <1 min")
    return p


SMOKE_OVERRIDES: Dict[str, Any] = {
    "model_name": "sshleifer/tiny-gpt2",
    "evaluator_name": "sshleifer/tiny-gpt2",
    "layer": 0,
    "use_sae": False,
    "corpus": "__fallback__",
    "n_docs": 64,
    "max_tokens": 4000,
    "n_token_blocks": 32,
    "seq_len": 64,
    "steps": 20,
    "batch_size": 128,
    "lm_batch_size": 2,
    "lm_seq_len": 32,
    "hidden": 64,
    "alphas": [0.0, 1.0, 3.0],
    "n_prompts": 4,
    "samples_per_prompt": 1,
    "max_new_tokens": 8,
    "gen_batch_size": 4,
    "n_candidate_features": 8,
    "n_val_features": 2,
    "use_decorrelated_vectors": False,
    "eval_kl": True,
    "dtype": "float32",
}

#!/usr/bin/env python
"""Stage 5 -- publish the best checkpoint to the HuggingFace Hub.

    huggingface-cli login          # or set HF_TOKEN
    python scripts/05_push_to_hub.py --ckpt lmc --repo <user>/gpt2-steering-denoiser
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

CARD = """---
license: mit
library_name: pytorch
tags:
  - interpretability
  - activation-steering
  - sparse-autoencoder
  - gpt2
---

# Steering denoiser for {model} (layer {layer})

A small residual-stream denoiser that repairs the collateral damage caused by
activation steering, so that a steering vector can be applied at a larger
strength without the usual perplexity blow-up.

At inference the intervention is

```
h_s   = h + alpha * v                        # ordinary steering
delta = denoiser(h_s) - h_s                  # proposed correction
h*    = h_s + (I - v v^T) delta              # keep the steering, fix the rest
```

The orthogonal projection is the important part: a denoiser cannot tell the
steering vector apart from the corruption it was trained to remove, so without
the projection it deletes the steering along with the damage.

* intervention site: residual stream after block {layer} of `{model}`
* trained with objective `{objective}` on {steps} steps
* the training directions were **disjoint** from every direction used for
  evaluation

## Usage

```python
import torch
from steerdn.denoisers import load_denoiser, apply_denoiser

denoiser, cfg, extra = load_denoiser("denoiser.pt")
h_star = apply_denoiser(h + alpha * v, denoiser, v_hat=v, mode="ocd")
```

Code, evaluation and report: {repo_url}
"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", default="lmc", help="checkpoint tag from stage 2")
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--repo", required=True, help="e.g. yourname/gpt2-steering-denoiser")
    p.add_argument("--repo-url", dest="repo_url", default="https://github.com/<you>/steer-denoise")
    p.add_argument("--private", action="store_true")
    args = p.parse_args()

    import torch
    from huggingface_hub import HfApi, create_repo

    src = Path(args.artifacts) / "checkpoints" / f"{args.ckpt}.pt"
    ck = torch.load(src, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    extra = ck.get("extra", {})
    tcfg = extra.get("train_config", {})

    staging = Path(args.artifacts) / "hub" / args.ckpt
    staging.mkdir(parents=True, exist_ok=True)
    torch.save(ck, staging / "denoiser.pt")
    (staging / "config.json").write_text(json.dumps(
        {"denoiser": cfg, "train": tcfg, "mean_norm": extra.get("mean_norm")}, indent=2))
    (staging / "README.md").write_text(CARD.format(
        model=cfg.get("meta", {}).get("model", "gpt2"),
        layer=cfg.get("meta", {}).get("layer", 6),
        objective=tcfg.get("objective", "lm_constrained"),
        steps=tcfg.get("steps", "?"),
        repo_url=args.repo_url,
    ))

    create_repo(args.repo, exist_ok=True, private=args.private)
    HfApi().upload_folder(folder_path=str(staging), repo_id=args.repo)
    print(f"pushed to https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()

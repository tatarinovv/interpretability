"""The two axes of the Pareto plot, plus the diagnostics we need for the analysis.

Fluency axis
------------
* ``ppl``  -- perplexity of the *generated continuation* under an **external**
  evaluator model (``gpt2-large`` by default).  Scoring with the same model that
  was steered would flatter the method, so we do not do that.
* ``dist_1/2/3`` -- distinct-n ratios (cheap degeneracy detector; steering
  collapse usually shows up here before perplexity notices).
* ``kl_clean`` -- KL(clean || intervened) of the next-token distribution on
  held-out natural text.  Generation-free, so it isolates the damage the
  intervention does to the model rather than to one sample.

Concept axis
------------
* ``concept_sae``     -- re-encode the generated text and read the target SAE
  feature back out.  Sensitive, but it shares a basis with the steering vector.
* ``concept_lexical`` -- fraction of generated tokens that lie in the top-k
  tokens promoted by ``v`` through the unembedding (logit lens).  Uses no SAE at
  all, so agreement between the two is real evidence, not circularity.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import math
import torch
import torch.nn.functional as F
from torch import Tensor

from .model import HookedLM
from .utils import get_device, get_dtype


# ------------------------------------------------------------------ fluency
class Evaluator:
    """A separate, un-steered LM used only to score text."""

    def __init__(self, model_name: str = "gpt2-large", device=None, dtype: str = "auto"):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = get_device(device)
        self.dtype = get_dtype(dtype, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"  # keeps position ids correct for scoring
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=self.dtype)
        self.model.to(self.device).eval().requires_grad_(False)

    @torch.no_grad()
    def nll_per_token(self, texts: Sequence[str], batch_size: int = 8, max_length: int = 128) -> List[float]:
        out: List[float] = []
        for i in range(0, len(texts), batch_size):
            chunk = [t if t.strip() else " " for t in texts[i : i + batch_size]]
            enc = self.tokenizer(chunk, return_tensors="pt", padding=True,
                                 truncation=True, max_length=max_length)
            enc = {k: v.to(self.device) for k, v in enc.items()}
            logits = self.model(**enc).logits.to(torch.float32)
            lp = F.log_softmax(logits[:, :-1], dim=-1)
            tgt = enc["input_ids"][:, 1:]
            nll = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            mask = enc["attention_mask"][:, 1:].to(nll.dtype)
            per_text = (nll * mask).sum(1) / mask.sum(1).clamp_min(1)
            out.extend(per_text.tolist())
        return out

    def perplexity(self, texts: Sequence[str], **kw) -> float:
        nlls = self.nll_per_token(texts, **kw)
        nlls = [n for n in nlls if math.isfinite(n)]
        return float(math.exp(sum(nlls) / max(len(nlls), 1)))


def distinct_n(texts: Sequence[str], n: int = 1) -> float:
    """Ratio of unique n-grams to total n-grams (whitespace tokenisation)."""
    total, uniq = 0, set()
    for t in texts:
        w = t.split()
        grams = [tuple(w[i : i + n]) for i in range(max(len(w) - n + 1, 0))]
        total += len(grams)
        uniq.update(grams)
    return len(uniq) / max(total, 1)


def repetition_rate(texts: Sequence[str], n: int = 4) -> float:
    """Fraction of n-grams that repeat inside the same continuation."""
    vals = []
    for t in texts:
        w = t.split()
        grams = [tuple(w[i : i + n]) for i in range(max(len(w) - n + 1, 0))]
        if not grams:
            continue
        vals.append(1.0 - len(set(grams)) / len(grams))
    return float(sum(vals) / max(len(vals), 1))


def fluency_score(ppl: float, ppl_ref: float, max_ratio: float = 50.0) -> float:
    """Map perplexity to a 0-100 'fluency score' comparable to the task's figure.

    100 = as fluent as unsteered generation, 0 = ``max_ratio`` times worse.
    Monotone in ppl, so it never changes the ordering of methods -- it only makes
    the axis readable.
    """
    if not math.isfinite(ppl) or ppl <= 0:
        return 0.0
    r = math.log(max(ppl / max(ppl_ref, 1e-6), 1.0)) / math.log(max_ratio)
    return float(100.0 * max(0.0, 1.0 - r))


# ------------------------------------------------------------------ concept
@torch.no_grad()
def sae_feature_stats(sae, lm: HookedLM, texts: Sequence[str], feature_id: int,
                      batch_size: int = 8, max_length: int = 128) -> Dict[str, float]:
    """Reference activation scale of one feature on natural text."""
    acts: List[Tensor] = []
    for i in range(0, len(texts), batch_size):
        enc = lm.encode(texts[i : i + batch_size], max_length=max_length)
        h = lm.hidden_states(enc["input_ids"], enc["attention_mask"]).to(torch.float32)
        h = h[enc["attention_mask"].bool()]
        f = sae.encode(h.to(sae.W_dec.dtype)).to(torch.float32)[:, feature_id]
        acts.append(f.cpu())
    a = torch.cat(acts)
    nz = a[a > 0]
    # NOTE: do not use p99 as the reference scale.  SAE features are sparse -- for
    # any feature with density < 1% the 99th percentile is exactly 0, which makes
    # every concept score saturate at 100.  ``nonzero_mean`` (the mean over the
    # tokens where the feature actually fires) is the scale that behaves.
    return {
        "mean": float(a.mean()),
        "p99": float(torch.quantile(a, 0.99)) if a.numel() else 0.0,
        "max": float(a.max()) if a.numel() else 0.0,
        "density": float((a > 0).float().mean()),
        "nonzero_mean": float(nz.mean()) if nz.numel() else 0.0,
    }


@torch.no_grad()
def concept_score_sae(sae, lm: HookedLM, texts: Sequence[str], feature_id: int,
                      ref: float, batch_size: int = 8, max_length: int = 96) -> Dict[str, float]:
    """Re-encode generated text (no intervention) and read the target feature."""
    means, fracs = [], []
    thr = 0.25 * max(ref, 1e-6)
    for i in range(0, len(texts), batch_size):
        chunk = [t if t.strip() else " " for t in texts[i : i + batch_size]]
        enc = lm.encode(chunk, max_length=max_length)
        h = lm.hidden_states(enc["input_ids"], enc["attention_mask"]).to(torch.float32)
        m = enc["attention_mask"].bool()
        h = h[m]
        f = sae.encode(h.to(sae.W_dec.dtype)).to(torch.float32)[:, feature_id]
        means.append(f.mean().item())
        fracs.append((f > thr).float().mean().item())
    mean_act = sum(means) / max(len(means), 1)
    frac = sum(fracs) / max(len(fracs), 1)
    return {
        "concept_sae_mean": mean_act,
        "concept_sae_frac": frac,
        "concept_sae_score": 100.0 * min(mean_act / max(ref, 1e-6), 1.0),
    }


def concept_score_lexical(lm: HookedLM, texts: Sequence[str], token_ids: Sequence[int]) -> Dict[str, float]:
    """Fraction of generated tokens inside the logit-lens top-k of ``v``."""
    s = set(int(t) for t in token_ids)
    hit, tot = 0, 0
    for t in texts:
        ids = lm.tokenizer(t)["input_ids"]
        tot += len(ids)
        hit += sum(1 for i in ids if i in s)
    frac = hit / max(tot, 1)
    return {"concept_lexical_frac": frac, "concept_lexical_score": 100.0 * min(frac / 0.05, 1.0)}


# -------------------------------------------------------------- diagnostics
@torch.no_grad()
def kl_vs_clean(lm: HookedLM, token_blocks: Tensor, fn, batch_size: int = 4,
                max_batches: int = 16) -> float:
    """Mean KL(clean || intervened) over next-token distributions on natural text."""
    tot, n = 0.0, 0
    for b in range(0, min(token_blocks.shape[0], batch_size * max_batches), batch_size):
        ids = token_blocks[b : b + batch_size].to(lm.device)
        clean = lm.logits(ids).to(torch.float32)
        steer = lm.logits(ids, fn=fn).to(torch.float32)
        p = F.log_softmax(clean, dim=-1)
        q = F.log_softmax(steer, dim=-1)
        kl = (p.exp() * (p - q)).sum(-1)
        tot += float(kl.mean())
        n += 1
    return tot / max(n, 1)


@torch.no_grad()
def offmanifold_metrics(h: Tensor, stats) -> Dict[str, float]:
    """How far outside the natural activation distribution is ``h``?"""
    x = h.reshape(-1, h.shape[-1]).to(torch.float32)
    mean = stats.mean.to(x.device)
    std = stats.std.to(x.device)
    pcs = stats.pca_components.to(x.device)          # [k, D]
    xc = x - mean
    z = xc / std
    maha = z.pow(2).sum(-1).sqrt()                    # diagonal Mahalanobis
    proj = xc @ pcs.T @ pcs                           # projection onto top-k PCA subspace
    resid = (xc - proj).norm(dim=-1) / xc.norm(dim=-1).clamp_min(1e-6)
    return {
        "norm_ratio": float(x.norm(dim=-1).mean() / max(stats.mean_norm, 1e-6)),
        "mahalanobis": float(maha.mean()),
        "pca_residual_frac": float(resid.mean()),
    }

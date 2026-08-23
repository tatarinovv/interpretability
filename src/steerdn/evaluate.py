"""The alpha-sweep evaluation that produces the Pareto fronts."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import torch
from torch import Tensor

from .metrics import (Evaluator, concept_score_lexical, concept_score_sae, distinct_n,
                      fluency_score, kl_vs_clean, repetition_rate)
from .model import HookedLM
from .steering import SteeringSpec, make_intervention, method_grid
from .vectors import SteeringVector

# Neutral, concept-free prompts: any concept in the continuation must come from
# the intervention rather than from the prompt.
PROMPTS: List[str] = [
    "The next morning,",
    "I want to tell you about",
    "In my opinion,",
    "Yesterday I went to",
    "The report concluded that",
    "She looked at him and said",
    "Once the meeting started,",
    "It turns out that",
    "The best part of the day is",
    "When I opened the door,",
    "According to the notes,",
    "The first thing to know is",
    "Later that week,",
    "He explained that",
    "The problem with this is",
    "On the way home,",
    "My friend told me",
    "The room was",
    "After a long pause,",
    "What happened next was",
    "The story begins when",
    "They decided to",
    "A few hours later,",
    "The answer is",
]


@dataclass
class EvalConfig:
    alphas: List[float] = field(default_factory=lambda: [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0])
    methods: List[str] = field(default_factory=lambda: ["raw", "norm", "denoise_naive", "denoise_ocd"])
    n_prompts: int = 24
    samples_per_prompt: int = 4
    max_new_tokens: int = 48
    temperature: float = 1.0
    top_p: float = 0.95
    batch_size: int = 24
    positions: str = "all"
    seed: int = 0
    eval_kl: bool = True
    kl_batches: int = 8
    lexical_topk: int = 32


def _prompt_list(cfg: EvalConfig) -> List[str]:
    base = PROMPTS[: cfg.n_prompts]
    return [p for p in base for _ in range(cfg.samples_per_prompt)]


@torch.no_grad()
def run_specs(
    lm: HookedLM,
    evaluator: Evaluator,
    specs: Sequence[SteeringSpec],
    vec: SteeringVector,
    cfg: EvalConfig,
    sae=None,
    sae_ref: float = 1.0,
    token_blocks: Optional[Tensor] = None,
    ppl_ref: Optional[float] = None,
    verbose: bool = True,
) -> List[Dict]:
    prompts = _prompt_list(cfg)
    lex_tokens = lm.promoted_tokens(vec.v, k=cfg.lexical_topk)
    rows: List[Dict] = []

    for i, spec in enumerate(specs):
        fn = make_intervention(spec)
        texts = lm.generate(
            prompts, fn=fn, max_new_tokens=cfg.max_new_tokens, do_sample=True,
            temperature=cfg.temperature, top_p=cfg.top_p, batch_size=cfg.batch_size,
            seed=cfg.seed,
        )
        ppl = evaluator.perplexity(texts)
        row: Dict = {
            "vector": vec.name,
            "vector_source": vec.source,
            "feature_id": vec.feature_id,
            "method": spec.name(),
            "alpha": spec.alpha,
            "ppl": ppl,
            "dist_1": distinct_n(texts, 1),
            "dist_2": distinct_n(texts, 2),
            "dist_3": distinct_n(texts, 3),
            "rep_4": repetition_rate(texts, 4),
            "sample": texts[0][:300],
        }
        if sae is not None and vec.feature_id is not None:
            row.update(concept_score_sae(sae, lm, texts, vec.feature_id, ref=sae_ref))
        row.update(concept_score_lexical(lm, texts, lex_tokens))
        if cfg.eval_kl and token_blocks is not None:
            row["kl_clean"] = kl_vs_clean(lm, token_blocks, fn, max_batches=cfg.kl_batches)
        rows.append(row)
        if verbose:
            print(f"[eval] {i+1}/{len(specs)} {vec.name} {row['method']} a={spec.alpha} "
                  f"ppl={ppl:.1f} lex={row['concept_lexical_frac']:.4f}", flush=True)

    # fluency score is relative to the unsteered generation of *this* run
    if ppl_ref is None:
        clean_rows = [r for r in rows if r["method"] == "clean"]
        ppl_ref = min((r["ppl"] for r in clean_rows), default=min(r["ppl"] for r in rows))
    for r in rows:
        r["ppl_ref"] = ppl_ref
        r["fluency"] = fluency_score(r["ppl"], ppl_ref)
    return rows


def build_method_specs(
    v: Tensor,
    alphas: Sequence[float],
    mean_norm: float,
    denoisers: Optional[Dict[str, object]] = None,
    baselines: Sequence[str] = ("raw", "norm"),
    positions: str = "all",
) -> List[SteeringSpec]:
    """Baselines + (naive, ocd) variants of every loaded denoiser, over the alpha grid."""
    denoisers = denoisers or {}
    specs = [SteeringSpec(method="clean", alpha=0.0, v=v, mean_norm=mean_norm,
                          positions=positions, label="clean")]
    # alpha = 0 with the denoiser still applied: measures the denoiser's *identity cost*,
    # i.e. how much it damages the model when there is nothing to repair.
    for tag, dn in denoisers.items():
        specs.append(SteeringSpec(method="denoise", denoiser=dn, denoise_mode="naive",
                                  alpha=0.0, v=v, mean_norm=mean_norm, positions=positions,
                                  label=f"denoise_naive[{tag}]"))
    for a in alphas:
        if a == 0.0:
            continue
        common = dict(alpha=a, v=v, mean_norm=mean_norm, positions=positions)
        for b in baselines:
            specs.append(SteeringSpec(method=b, label=b, **common))
        for tag, dn in denoisers.items():
            specs.append(SteeringSpec(method="denoise", denoiser=dn, denoise_mode="naive",
                                      label=f"denoise_naive[{tag}]", **common))
            specs.append(SteeringSpec(method="denoise", denoiser=dn, denoise_mode="ocd",
                                      label=f"denoise_ocd[{tag}]", **common))
    return specs


def evaluate_vector(
    lm: HookedLM,
    evaluator: Evaluator,
    vec: SteeringVector,
    cfg: EvalConfig,
    mean_norm: float,
    denoiser=None,
    sae=None,
    sae_ref: float = 1.0,
    token_blocks: Optional[Tensor] = None,
    gains: Optional[List[float]] = None,
) -> List[Dict]:
    specs = method_grid(vec.v, cfg.alphas, mean_norm, denoiser=denoiser,
                        methods=cfg.methods, positions=cfg.positions, gains=gains)
    # one shared clean baseline (alpha = 0 is identical for every method)
    specs = [SteeringSpec(method="clean", alpha=0.0, v=vec.v, mean_norm=mean_norm,
                          positions=cfg.positions, label="clean")] + \
            [s for s in specs if s.alpha != 0.0]
    return run_specs(lm, evaluator, specs, vec, cfg, sae=sae, sae_ref=sae_ref,
                     token_blocks=token_blocks)


# ------------------------------------------------------------------- Pareto
def pareto_front(rows: Sequence[Dict], x: str = "fluency", y: str = "concept_lexical_score") -> List[Dict]:
    """Points not dominated on (higher x, higher y)."""
    pts = sorted(rows, key=lambda r: (-r[x], -r[y]))
    front, best_y = [], -float("inf")
    for r in pts:
        if r[y] > best_y:
            front.append(r)
            best_y = r[y]
    return front


def concept_at_fluency(rows: Sequence[Dict], threshold: float, x: str = "fluency",
                       y: str = "concept_lexical_score") -> float:
    """Headline number: best concept score reachable without dropping below ``threshold`` fluency."""
    ok = [r[y] for r in rows if r[x] >= threshold]
    return max(ok) if ok else 0.0


def auc_pareto(rows: Sequence[Dict], x: str = "fluency", y: str = "concept_lexical_score",
               grid: int = 101) -> float:
    """Mean achievable concept score over the whole fluency axis.

    For every fluency threshold on a fixed 0-100 grid we take the best concept
    score the method can reach at or above that threshold, then average.  Unlike a
    plain trapezoid over the observed points this does not reward a method merely
    for covering a wider x-range, so different methods stay comparable.
    """
    if not rows:
        return 0.0
    vals = []
    for i in range(grid):
        thr = 100.0 * i / (grid - 1)
        vals.append(concept_at_fluency(rows, thr, x, y))
    return sum(vals) / len(vals)

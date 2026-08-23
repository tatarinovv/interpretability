# Repairing activation steering without undoing it

**A single-step, constrained denoiser for the residual stream of GPT-2**

> **Status of this document.** Method, protocol, hypotheses and analysis plan are
> final. Every cell marked `TBD` is filled by running `bash scripts/run_all.sh`
> (≈40 min on a T4); Appendix A lists exactly which command produces which
> number. **Do not report any `TBD` cell as a result.** Sections marked
> *"expected"* state a prediction that the experiment is designed to falsify —
> if the experiment comes out the other way, the prediction is what gets
> rewritten, not the data.

---

## 1. Summary

Activation steering writes a direction into a model's residual stream,
`h ← h + αv`, and trades fluency for concept strength as `α` grows. [GLP][glp]
shows that a *generative prior over activations* (a diffusion model trained on
~1B residual-stream activations) can repair the damage and lift that trade-off,
at the cost of a large model to train and a multi-step sampler at inference.

This work asks how much of that benefit survives if the prior is replaced by a
single-step, ~5M-parameter denoiser — and finds that the answer depends almost
entirely on a detail that is easy to get wrong.

**Contributions.**

1. **A failure mode of the obvious approach, stated and predicted analytically.**
   A denoiser trained on `L = ‖h − D(h+ε)‖²` and applied as `D(h+αv)` cannot
   distinguish the steering vector from the corruption it was trained to remove.
   Under a linear-Gaussian model the MMSE denoiser is exactly a shrinkage
   operator, so it maps `αv ↦ αKv` — a **direction-dependent rescaling of α**
   (§4). It therefore slides along the existing Pareto front instead of lifting
   it, and it damages clean activations even when nothing is being steered.
2. **Orthogonal-correction denoising (OCD)**, an application rule that makes any
   denoiser safe to use for steering: project the denoiser's proposed correction
   onto the orthogonal complement of `v`. The injected component is then
   preserved *exactly*, at every token, independently of what the network does
   (§5.1, unit-tested).
3. **A training objective that only the constraint makes possible.** With the
   parallel component pinned, we can train the denoiser to minimise the frozen
   LM's cross-entropy on natural text *while a random rank-1 spike is injected*
   (§5.3). Deleting the spike is not an available shortcut, so the objective
   directly optimises the fluency axis. This is cheaper than a generative prior
   and is trained without ever seeing an evaluation direction.
4. **A falsification test for this whole family of methods** (§8.1): re-parameterise
   every Pareto curve by the *measured* effective α. Gains that are really
   α-rescaling in disguise disappear; gains that are real survive. We apply it
   to our own method.
5. **A mechanistic account** (§8.3): steering buys concept strength partly by
   lighting up unrelated SAE features (superposition interference). We measure
   on-target vs collateral feature activation and test whether the constrained
   denoiser suppresses the collateral while preserving the target.

**Headline result.** `TBD` — see Table 3.

---

## 2. Setup and notation

| | |
|---|---|
| Model | `gpt2` (12 blocks, `d = 768`), frozen |
| Intervention site | residual stream after block 6, i.e. `resid_post(6) = resid_pre(7)` — "after the middle layer" |
| Positions | all token positions (prompt and generated); ablated in §9 |
| Steering vectors | (a) SAE decoder rows from `gpt2-small-res-jb` at the matching hook; (b) difference-of-means "persona" vectors for `anger`, `medicine`, `pirate`, `formality` |
| Strength | `α` in units of `E‖h‖` at the site (`E‖h‖ = TBD`), so one sweep is comparable across vectors and layers |
| Evaluator | `gpt2-large`, never the steered model |
| Denoiser | 2-hidden-layer residual MLP, `d → 2048 → 2048 → d`, FiLM-conditioned on the relative perturbation size, zero-initialised output (identity at init), ≈5.3M params |

Write `v̂ = v/‖v‖`, `h_s = h + αv̂·‖v‖` (we always use unit `v`, so `h_s = h + αv̂`
with `α` already scaled by `E‖h‖`), and `D(·)` for the denoiser.

**Direction firewall.** SAE features that fire on natural text are ranked and
split once, deterministically, into disjoint *train* and *val* sets
(`vectors.split_features`). Training only ever sees random unit directions or
the train half; **every direction used in any evaluation is held out**, and the
persona vectors are held out by construction (they are not SAE directions at
all). This is the condition the task calls out explicitly, and it is enforced in
code rather than by convention.

---

## 3. Why steering breaks the model

Three non-exclusive hypotheses, each with a measurement:

| # | Hypothesis | Measurement | Falsified if |
|---|---|---|---|
| H1 | **Norm inflation.** `‖h+αv‖ ≫ ‖h‖` changes what LayerNorm hands to later blocks. | `norm_ratio` in `analysis.intervention_geometry` | norm-preserving steering (`norm` baseline) recovers most of the lost fluency — then the problem is *only* scale |
| H2 | **Off-manifold displacement.** The steered point leaves the typical set of activations the later layers were trained on. | diagonal Mahalanobis distance, residual outside the top-128 PCA subspace | steered points stay as typical as clean ones while perplexity still explodes |
| H3 | **Superposition interference.** Because SAE decoder directions are not orthogonal, injecting `αv` also activates unrelated features. | `analysis.feature_interference`: collateral L1 change and count of unrelated features switched on | collateral activation stays flat while perplexity rises |

Expected: H1 explains a minority of the damage (the `norm` baseline helps but
saturates), H2 and H3 are two views of the same thing, and H3 is the one that
tells us *what* a denoiser must remove.

**Table 1 — geometry of the intervention** (`results/geometry_main.json`)

| method | α | ‖h*‖/E‖h‖ | Mahalanobis | PCA residual | effective α |
|---|---|---|---|---|---|
| clean | 0 | TBD | TBD | TBD | 0 |
| raw | 2 | TBD | TBD | TBD | TBD |
| raw | 6 | TBD | TBD | TBD | TBD |
| denoise_ocd[lmc] | 2 | TBD | TBD | TBD | TBD |
| denoise_ocd[lmc] | 6 | TBD | TBD | TBD | TBD |

---

## 4. The naive denoiser is (approximately) an α-knob

Take the objective from the task statement literally:

```
ĥ = D(h + ε),  ε ~ N(0, σ²I),   L = ‖h − ĥ‖²
```

and apply it at inference as `ĥ = D(h + αv)`.

**Analysis.** Model natural activations as `h ~ N(μ, Σ)`. With independent
Gaussian corruption the MMSE denoiser — the minimiser of the training loss over
all measurable functions — is linear and known in closed form:

```
D*(x) = μ + K(x − μ),        K = Σ(Σ + σ²I)⁻¹.
```

Feeding it a *steered* activation gives

```
D*(h + αv) = μ + K(h − μ)  +  α·Kv.
             └── shrunken clean part ──┘   └─ shrunken steering ─┘
```

Two consequences, both of which we measure:

1. **The steering term is rescaled, not repaired.** In the eigenbasis of `Σ`,
   `K` has eigenvalues `λᵢ/(λᵢ+σ²) ∈ (0,1)`, so `‖Kv‖ < ‖v‖` and the effective
   strength along `v̂` becomes `α·(v̂ᵀKv̂) < α`. The denoiser also *rotates* the
   direction toward high-variance components. Since the model's damage is
   monotone in effective α, "denoising" here mostly reproduces a point that
   plain steering already reaches at a smaller α. **Prediction: the naive
   denoiser's Pareto curve collapses onto the raw curve once re-parameterised by
   effective α** (test in §8.1).
2. **Clean activations are damaged too.** `D*(h) = μ + K(h−μ) ≠ h`: the operator
   shrinks the model's own signal toward the mean whether or not anything is
   being steered. **Prediction: applying the naive denoiser at `α = 0` already
   costs perplexity.** We measure this explicitly — the `α = 0` row of every
   `denoise_naive[...]` curve is exactly this identity cost.

The analysis is for the Bayes-optimal denoiser in the linear-Gaussian case; a
finite MLP trained on real activations is not exactly `K`, which is why the
prediction is stated as something to be tested rather than assumed. The
`l2_gauss` checkpoint exists precisely to test it.

**Table 2 — identity cost at α = 0** (`results/eval_rows_main.json`)

| denoiser | objective | ppl at α=0 | Δ vs clean |
|---|---|---|---|
| — (clean) | — | TBD | 0 |
| `l2gauss` | `l2_gauss`, naive | TBD | TBD |
| `l2flow` | `l2_flow`, naive | TBD | TBD |
| `l2spike` | `l2_spike`, OCD | TBD | TBD |
| `lmc` | `lm_constrained`, OCD | TBD | TBD |
| `lora` | `lm_constrained`, OCD, model MLP | TBD | TBD |

---

## 5. Method

### 5.1 Orthogonal-correction denoising (OCD)

Let `δ = D(h_s) − h_s` be the correction the denoiser proposes. Apply only its
component orthogonal to the steering direction:

```
h* = h_s + (I − v̂v̂ᵀ)·δ
```

Then for any `D`, at every token,

```
⟨h* − h, v̂⟩ = ⟨αv̂ + (I − v̂v̂ᵀ)δ, v̂⟩ = α.
```

The requested steering strength survives *exactly*; only the collateral damage
is up for repair. (`tests/test_core.py` asserts this to numerical precision, and
that `gain = 1` recovers the naive rule, so OCD is a strict generalisation.)

Under the linear-Gaussian model of §4 this replaces the shrinkage `K` by
`I + (I − v̂v̂ᵀ)(K − I)`: the same repair operator, forbidden to touch `v̂`.

A knob `gain ∈ [0,1]` interpolates between OCD (`0`) and naive (`1`); we sweep it
in §9 to check that the benefit really comes from the constraint and not from
some intermediate value.

### 5.2 Matched corruption

Isotropic Gaussian noise is not what the denoiser meets at inference. At
inference the corruption is a **single rank-1 spike of large magnitude**, shared
across all token positions. We therefore train on exactly that:

```
x = h + a·u,    u ~ Uniform(S^{d-1}),   a ~ U[0, α_max]·E‖h‖
```

with `u` drawn from random unit directions (default) or from the *train* half of
the SAE feature split, never from the evaluation directions. Because `a` ranges
down to 0, the denoiser also learns to leave *un*-corrupted activations alone —
the identity cost of §4 becomes something the training distribution penalises
rather than ignores.

We keep the task's two suggested noising schemes as ablations: `l2_gauss`
(`h + ε`) and `l2_flow` (`t·h + (1−t)·ε`, `t ~ U[0,1]`, denoiser conditioned on
`t`). Conditioning is on the *relative perturbation size* `r = ‖x − h‖/‖x‖`,
which is computable at inference (`r = α/‖h_s‖`) — a conditioning signal that is
only available at training time would be useless.

### 5.3 Constrained LM-loss objective (ours)

L2 reconstruction is a proxy: it treats every direction in activation space as
equally important, whereas the model only cares about directions that change its
predictions. With the OCD constraint in place we can optimise the thing we
actually want:

```
minimise_D   E_{x ~ natural text, u ~ S^{d-1}, a ~ U[0,α_max]}  CE( LM_frozen(x | intervene(h ↦ h*)),  x )
      where  h* = h + a·u + (I − ûûᵀ)(D(h + a·u) − (h + a·u))
```

The LM is frozen; gradients reach only the denoiser. **Without the constraint
this objective is degenerate** — the global optimum is "remove the spike", i.e.
`D(h+au) = h`, which is exactly the failure mode of §4. With the constraint,
`⟨h* − h, û⟩ = a` always, so the only way to lower the loss is to make the
steered state one on which the rest of the network still predicts natural text
well. An optional trust term `λ‖h* − h_s‖²` keeps the correction small (default
`λ = 0`, swept in §9).

Cost: one forward + backward through a frozen GPT-2 per step, ~`TBD` minutes for
1500 steps on a T4. No generative model, no sampler, no multi-step inference —
serving cost is one MLP evaluation per token.

### 5.4 Fine-tuning the model's own MLP instead

The task asks whether an existing MLP can be reused so the architecture does not
change. `denoisers.ModelMLPDenoiser` copies `ln_2 + mlp` of the intervention
block and trains a rank-16 LoRA on `c_fc`/`c_proj` with the same objective
(`--denoiser-kind model_mlp`). At serving time the adapter can be merged into the
block's weights, so steering costs **zero extra parameters and zero extra
latency** — the block simply runs twice. Whether it matches the standalone
denoiser is an empirical question (Table 3, row `lora`).

---

## 6. Evaluation protocol

**Fluency axis.**

* `ppl` — perplexity of the *generated continuation only*, scored by
  **`gpt2-large`**. Scoring with the steered model would reward the intervention
  for making its own outputs likely.
* `dist-1/2/3`, `rep-4` — degeneracy detectors. Steering collapse often shows up
  as repetition before perplexity notices.
* `kl_clean` — `KL(clean ‖ intervened)` of next-token distributions on held-out
  natural text. Generation-free and low-variance, so it separates "damage to the
  model" from "damage to one sample".
* `fluency` — a monotone 0–100 rescaling of `ppl` relative to unsteered
  generation, only so the figure is comparable to the one in the task statement.
  It never changes method ordering.

**Concept axis.** Two probes, deliberately with different failure modes:

* `concept_sae` — re-encode the generated text with the SAE and read the target
  feature. Sensitive, but shares a basis with the steering vector.
* `concept_lexical` — fraction of generated tokens in the top-32 tokens promoted
  by `v` through the unembedding (logit lens). **Uses no SAE at all.** If the two
  probes agree, the effect is not an artefact of the SAE basis; if they disagree,
  that disagreement is itself a result and is reported.

We do not use an LLM judge (the persona-vectors protocol) because it needs an
API; the two-probe design is the honest substitute, and the gap it leaves is
noted in §10.

**Pairing.** Generation is seeded per batch, so every method sees the same
prompts *and* the same sampling noise. Comparisons are paired.

**Aggregation.** `concept@fluency≥70` (best concept score reachable while staying
within a fixed fluency budget) is the headline; `AUC` averages the achievable
concept score over the whole fluency axis on a fixed grid, so a method is not
rewarded merely for covering a wider range of α.

---

## 7. Results

**Table 3 — main comparison**, mean over `TBD` held-out steering vectors
(`results/summary_main.json`)

| method | AUC (lexical probe) | AUC (SAE probe) | concept@fluency≥70 | concept@fluency≥50 |
|---|---|---|---|---|
| `raw` (h + αv) | TBD | TBD | TBD | TBD |
| `norm` (norm-preserving) | TBD | TBD | TBD | TBD |
| `denoise_naive[l2gauss]` | TBD | TBD | TBD | TBD |
| `denoise_naive[l2flow]` | TBD | TBD | TBD | TBD |
| `denoise_ocd[l2spike]` | TBD | TBD | TBD | TBD |
| **`denoise_ocd[lmc]`** | TBD | TBD | TBD | TBD |
| `denoise_ocd[lora]` | TBD | TBD | TBD | TBD |

Figures (`results/figures/`):

* `pareto_<vector>_lexical.png`, `pareto_<vector>_sae.png` — the trade-off curves
  (the plot to compare with the task statement's figure)
* `ppl_<vector>.png` — perplexity vs α on a log axis
* `kl_<vector>.png` — KL(clean‖steered) vs α
* `effective_alpha_<vector>.png` — requested vs effective α (§8.1)
* `manifold_<vector>.png`, `interference_<vector>.png` — §8.2, §8.3

**Qualitative samples.** `TBD` — one continuation per method at matched effective
α, from the `sample` column of `results/eval_rows_main.csv`. Show a case where
the method helps *and* a case where it does not.

---

## 8. Analysis

### 8.1 Is the gain real, or a disguised α-knob? *(the test that can sink the method)*

For every `(method, α)` we measure the **effective α**, `⟨h* − h, v̂⟩ / E‖h‖`,
directly from activations on held-out text, then join it back onto the Pareto
rows (`analysis.matched_effective_alpha_table`). For each denoised point we find
the raw-steering point with the *same effective α* and compare perplexity.

* If `ppl(denoised) ≈ ppl(raw at same effective α)` → the method is a rescaling.
  Report it as a negative result.
* If `ppl(denoised) < ppl(raw at same effective α)` → the method reaches a state
  that plain steering cannot reach at any α. That is the claim worth making.

By construction OCD has effective α identical to the requested α, so this test is
non-trivial for it and *automatically damning* for the naive rule.

**Table 4 — matched effective α** (`results/matched_effective_alpha_main.json`)

| method | requested α | effective α | ppl | raw ppl at same effective α | Δppl |
|---|---|---|---|---|---|
| `denoise_naive[l2gauss]` | 4 | TBD | TBD | TBD | TBD |
| `denoise_ocd[l2spike]` | 4 | 4.00 | TBD | TBD | TBD |
| `denoise_ocd[lmc]` | 4 | 4.00 | TBD | TBD | TBD |

### 8.2 Does the correction return activations to the manifold?

`norm_ratio`, diagonal Mahalanobis distance and PCA residual for clean, steered
and denoised activations (Table 1). Expected: raw steering increases all three
monotonically in α; OCD reduces Mahalanobis distance and PCA residual at fixed
effective α, but cannot fully normalise them — the pinned component along `v` is
itself atypical, and that is the irreducible part of the cost.

### 8.3 What exactly does the denoiser remove?

Encode pre- and post-intervention activations with the SAE and split the change
into the target feature and everything else:

* `on_target_delta` — activation gained by the steered feature
* `collateral_l1` — total absolute change over all other features
* `n_features_newly_active` — unrelated features crossing the "on" threshold
* `interference_ratio = collateral_l1 / on_target_delta` — **collateral disturbance
  per unit of concept bought**; lower is better

Expected: raw steering's interference ratio grows with α (superposition
interference: `v` is not orthogonal to other decoder directions, so injecting it
drags neighbours along), while OCD holds `on_target_delta` fixed by construction
and *reduces* `collateral_l1`. If that is what we see, the mechanism is:
**the denoiser is a learned interference canceller, not a general-purpose
projector.** That is a claim about *how* the method works, and it is testable —
if `collateral_l1` does not drop, the mechanism is something else and we say so.

---

## 9. Ablations

| ablation | question | flag |
|---|---|---|
| objective | Gaussian vs flow vs matched spike vs LM-loss | `--objective` |
| application rule | naive / OCD / OCD+gain / norm-preserving | `--baselines`, `gains` |
| gain sweep | is the benefit specifically at `gain = 0`? | `method_grid(..., gains=[0,0.25,0.5,1.0])` |
| architecture | 5.3M MLP vs low-rank vs the model's own MLP + LoRA | `--denoiser-kind` |
| conditioning | FiLM on `r` vs unconditional | `conditional: false` |
| trust term | does penalising `‖h* − h_s‖` help? | `--trust-weight` |
| train α range | does training up to `α_max = 6` matter for α = 2? | `--alpha-max` |
| direction source | random unit vectors vs train-split SAE directions | `--direction-source` |
| positions | all tokens vs generated only vs last prompt token | `positions:` |
| layer | 6 vs 4 vs 8 | `--layer` |

`TBD` — fill from `results/summary_*.json` per run.

---

## 10. Limitations and threats to validity

1. **No LLM judge.** `concept_lexical` rewards *lexical* expression of a concept,
   and a model can express a concept without emitting the promoted tokens. Two
   probes reduce but do not remove this; the persona-vectors judge is the right
   fix when an API is available.
2. **One model, one site.** GPT-2 small at layer 6. Whether the constrained
   objective still helps where the residual stream is higher-dimensional and
   features less densely packed is untested.
3. **The constraint preserves the component, not the effect.** Pinning
   `⟨h*−h, v̂⟩ = α` does not pin the *downstream causal effect* of the steering:
   the denoiser could in principle write something that cancels `v`'s influence
   later while leaving the literal component intact. This would show up as a
   collapse of the concept score with excellent perplexity, and it is exactly
   what §8.1 and the concept axis are watching for. The trust term is the
   available mitigation.
4. **Prompt set.** 24 neutral prompts, 2 samples each. Fluency scores have
   real variance at this sample size; treat differences below `TBD` as noise
   (estimate by rerunning stage 3 with a different `--seed`).
5. **`E‖h‖` normalisation** makes α comparable across vectors but hides that
   different features have very different natural activation scales; the
   per-feature reference in `features.json` is the place to look.

---

## 11. Related work

* **GLP — Learning a Generative Meta-Model of LLM Activations** (Luo, Feng,
  Darrell, Radford, Steinhardt) [glp]: diffusion models trained on ~1B residual
  stream activations as a generative prior over a network's internal states;
  applying that prior to steering interventions improves fluency and isolates
  concepts better, with gains that scale as diffusion loss falls. Our method
  targets the same failure but replaces the learned prior with a single-step,
  constrained repair — cheaper to train and to serve, and correspondingly less
  expressive. GLP is the upper bound this work is measured against, not a
  competitor it claims to beat.
* **ActAdd / CAA** (Turner et al.; Rimsky et al.): steering by adding
  difference-of-means directions; the source of our persona-vector family and of
  the position-policy ablation.
* **SAE steering** (Bricken et al.; Templeton et al.; Cunningham et al.): decoder
  directions as interpretable steering vectors, and the source of the
  superposition-interference hypothesis in §8.3.
* **Persona vectors** ([safety-research/persona_vectors]): the
  fluency-vs-expression evaluation protocol we imitate without an API judge.
* **Norm-preserving and projection-based steering**: the `norm` and `ablate_add`
  baselines; the cheapest known fixes for the same problem, and the ones a new
  method must actually beat.

---

## 12. Reproduction

```bash
pip install -r requirements.txt
python tests/test_core.py                 # no downloads
bash scripts/run_all.sh --smoke-test      # ~1 min plumbing check
bash scripts/run_all.sh                   # full run, ≈40 min on a T4
```

Checkpoint: `TBD` (HuggingFace URL, pushed with `scripts/05_push_to_hub.py`).
Code: `TBD` (GitHub URL). Environment and config are recorded in
`artifacts/meta.json` for every run.

---

## Appendix A — which command fills which cell

| cell | produced by | file |
|---|---|---|
| `E‖h‖`, Table 1 | `01`, `04` | `artifacts/meta.json`, `results/geometry_main.json` |
| Table 2 (identity cost) | `03` | `results/eval_rows_main.json`, rows with `alpha == 0` |
| Table 3 (main) | `03` | `results/summary_main.json` |
| Table 4 (matched effective α) | `04 --eval-rows ...` | `results/matched_effective_alpha_main.json` |
| §8.3 interference | `04` | `results/interference_main.json` |
| all figures | `03`, `04` | `results/figures/` |
| training curves, wall-clock | `02` | `results/train_<tag>.json` |
| qualitative samples | `03` | `sample` column of `results/eval_rows_main.csv` |

## Appendix B — reading the numbers honestly

* A method that wins on `AUC` but loses on `concept@fluency≥70` is winning in a
  region nobody wants to operate in. Report both.
* If the two concept probes disagree, say so and show both curves — that
  disagreement is information about the probes, not a nuisance.
* If §8.1 shows the gain is an α-rescaling, the correct conclusion is "the cheap
  denoiser does not lift the Pareto front, and here is the analysis explaining
  why" — which is a result, and a more useful one than a fragile win.

[glp]: https://arxiv.org/abs/2602.06964
[safety-research/persona_vectors]: https://github.com/safety-research/persona_vectors

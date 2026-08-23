# Repairing activation steering without undoing it

**A constrained single-step denoiser for the residual stream of GPT-2 — and why it does not work**

---

## 1. Summary

Activation steering writes a direction into a model's residual stream, `h ← h + αv`,
and trades fluency for concept strength as `α` grows. [GLP][glp] shows that a
generative prior over activations (diffusion models trained on ~1B residual-stream
activations) can repair the damage and lift that trade-off. This work asks whether
a **single-step, ~7.9 M-parameter denoiser** can buy a useful fraction of that,
and — more importantly — builds the measurement apparatus needed to tell a real
gain from an illusory one.

**The headline is negative, and it is the result.** Across 16 held-out steering
directions, 7 values of `α`, 5 denoiser variants and 3 different fluency axes,
**no denoiser variant beats plain `h + αv`**. The falsification test in §6 shows
why: every variant that appears to help does so by silently shrinking the
steering, and at *equal effective* `α` all of them are worse than raw steering
(median Δ perplexity between −562 and −3032; only 19–28 % of matched pairs
improve at all).

Four things came out of the run that are worth more than a positive number would
have been:

1. **A degeneracy proof, confirmed to machine precision.** Training an L2
   denoiser on the corruption it actually meets at inference (a rank-1 spike)
   *under the projection rule that protects the steering* has the identity as its
   exact global optimum (§4.2). The trained network is bit-identical to no
   intervention in **96 / 96** (direction, α) evaluation cells. L2 reconstruction
   cannot supervise off-target repair at all; only a distribution-level objective
   can.
2. **The naive denoiser is an α-knob, as predicted analytically.** The
   linear-Gaussian analysis of §4.1 predicts `αv ↦ αKv` with `K` a shrinkage
   operator. Measured: requested `α = 6` → effective `α = 2.94`; `α = 2` → `0.71`
   (§6, Fig. 2). The norm-preserving baseline is worse still — its effective `α`
   **saturates at 0.83** no matter what is requested.
3. **Preserving the component along `v` does not preserve its causal effect.**
   The LM-constrained denoiser holds `⟨h*−h, v̂⟩ = α` exactly by construction, cuts
   the distributional damage nearly in half (KL 10.8 → 5.2 at `α = 6`) — and the
   concept score collapses with it (70.6 → 23.0). This is the sharpest limitation
   of the whole idea, and our own protocol found it.
4. **Two measurement traps that will fool anyone who repeats this experiment**
   (§7): perplexity is *non-monotone* in `α` on GPT-2 (degenerate repetition is
   easy to predict, so ppl at `α = 1` is 985 and at `α = 6` is 433), and a
   logit-lens concept probe cannot compare two different steering directions.

Everything below is measured on the run in `results/`; `artifacts/meta.json`
records the exact configuration and environment.

---

## 2. Setup

| | |
|---|---|
| Model | `gpt2` (12 blocks, `d = 768`), frozen, fp32 |
| Intervention site | residual stream after block 6 (`resid_post(6) = resid_pre(7)`) |
| Positions | all token positions (prompt and generated) |
| `E‖h‖` at the site | **112.61** — `α` is always quoted in these units |
| Evaluator | `gpt2-large`, never the steered model |
| Corpus | `NeelNanda/pile-10k` → 200 k activations, 1 500 blocks × 128 tokens |
| SAE | `gpt2-small-res-jb`, `blocks.7.hook_resid_pre`, 24 576 features |
| Denoiser | 768 → 2048 → 2048 → 768 residual MLP, FiLM-conditioned on the relative perturbation size, zero-init output (identity at init) — **7 875 584 params** |
| Training | 1 500 steps; L2 objectives 45 s, LM-constrained 125 s on a T4 |
| Environment | torch 2.11.0+cu128, transformers 5.15.0, sae\_lens 6.49.1, Tesla T4 |

**Direction firewall.** 250 SAE features (train) and 6 (validation: 2366, 571,
4830, 9472, 4164, 5248) were split once, deterministically, and are disjoint. The
denoisers were trained on **8 192 random unit directions** and never saw any SAE
direction at all, let alone a validation one.

**Evaluation set — 16 held-out directions:** 6 SAE decoder columns (`sae:*`),
6 interference-free directions for the same 6 features (`saeperp:*`, §8), and 4
difference-of-means persona vectors (anger, medicine, pirate, formality).
78 (method, α) points per direction → **1 248 evaluation rows**, each from 48
continuations (24 neutral prompts × 2 samples × 48 new tokens). Generation is
seeded per batch, so every method sees the same prompts and the same sampling
noise: comparisons are paired.

**Unsteered reference:** perplexity 46.7, distinct-2 0.938, distinct-3 0.998.

---

## 3. Method

### 3.1 Orthogonal-correction denoising (OCD)

Let `δ = D(h_s) − h_s` be the correction the denoiser proposes for the steered
activation `h_s = h + αv̂`. Apply only its component orthogonal to `v̂`:

```
h* = h_s + (I − v̂v̂ᵀ)·δ        ⟹   ⟨h* − h, v̂⟩ = α   exactly, for any D
```

Motivation: a denoiser cannot distinguish the steering vector from the corruption
it was trained to remove, so the naive rule `ĥ = D(h+αv)` deletes the steering
along with the damage. The projection makes that impossible.

Verified twice: as an exact identity in `tests/test_core.py`, and in production —
every `denoise_ocd[*]` row in `results/geometry_main.json` has effective `α` equal
to the requested `α` to two decimals (Fig. 2).

### 3.2 Four training objectives

| tag | corruption | applied during training as | note |
|---|---|---|---|
| `l2gauss` | `h + ε`, `ε ~ N(0, σ²I)`, `σ ≤ 2·E‖h‖` | naive | the objective in the task statement |
| `l2flow` | `t·h + (1−t)·ε`, `t ~ U[0,1]` | naive | flow-matching-style noising |
| `l2spike` | `h + a·u`, `u` random unit, `a ~ U[0,6]·E‖h‖` | OCD | corruption matched to inference |
| `lmc` | `h + a·u` | OCD | minimise the frozen LM's CE on natural text |
| `lora` | `h + a·u` | OCD | same objective, denoiser = a copy of the block's own `ln_2+mlp` with a rank-16 LoRA |

The `lmc` objective is only well-posed *because* of the constraint: without it the
global optimum is "delete the spike". With `⟨h*−h, û⟩ = a` pinned, the only way to
lower the LM's cross-entropy is to repair collateral damage.

---

## 4. Two analytical results

### 4.1 The naive denoiser is a shrinkage operator

Model natural activations as `h ~ N(μ, Σ)` and the training corruption as
`x = h + ε`, `ε ~ N(0, σ²I)`. The minimiser of `E‖h − D(x)‖²` over all measurable
`D` is linear and known:

```
D*(x) = μ + K(x − μ),        K = Σ(Σ + σ²I)⁻¹.
```

Feeding it a *steered* activation gives

```
D*(h + αv) = [μ + K(h − μ)]  +  α·Kv
              └ shrunken clean part ┘   └ shrunken steering ┘
```

Two testable predictions, both confirmed:

* **the steering is rescaled, not repaired** — `K` has eigenvalues
  `λᵢ/(λᵢ+σ²) ∈ (0,1)`, so effective `α` becomes `α·(v̂ᵀKv̂) < α`.
  Measured for `l2gauss`: 0.29, 0.40, 0.71, 1.24, 1.82, 2.94 for requested
  0.5, 1, 2, 3, 4, 6 — a shrinkage factor of ≈ 0.5 at the top end;
* **clean activations are damaged too** — `D*(h) ≠ h`. Measured: applying the
  naive denoiser at `α = 0` costs perplexity 46.7 → 78.0 (+67 %) and switches off
  26 % of the model's active SAE features (274.8 → 204.5 per token).

### 4.2 L2 + matched corruption + OCD is exactly degenerate

**Proposition.** Let the corruption be `x = h + a·u` with `‖u‖ = 1`, and let the
denoiser be applied under the OCD rule `h* = x + P_⊥(D(x) − x)`, `P_⊥ = I − uuᵀ`.
Then

```
‖h − h*‖²  =  ‖P_∥(h − x)‖² + ‖P_⊥(h − x) − P_⊥(D(x) − x)‖²
           =  a²             + ‖P_⊥(D(x) − x)‖²
```

because a rank-1 corruption leaves the orthogonal complement untouched:
`P_⊥x = P_⊥h`. The first term is fixed; the second is minimised **exactly** at
`P_⊥(D(x) − x) = 0`. The identity is the unique global optimum. ∎

**Confirmation.** The `l2spike` checkpoint reproduces raw steering *bit-for-bit*
in **96 / 96** (direction, α) cells — identical perplexity, identical concept
score, identical text — and its identity cost at `α = 0` is exactly zero
(ppl 46.7, dist-2 0.938, KL −0.00). The zero-initialised output layer never moved,
because there was no gradient to move it.

**Consequence.** The two ideas that look most sensible in isolation — train on the
corruption you will actually meet, and protect the steering direction — are
*jointly* empty under an L2 objective. Off-target repair can only be supervised by
something that looks at the model's output distribution. That is an argument for
the `lmc` objective, not against it.

---

## 5. Results

**Table 1 — Pareto quality, mean over the 16 held-out directions.** AUC is the
mean achievable concept score over a fixed 0–100 grid of the fluency axis (higher
is better). Three different fluency axes, because perplexity alone is unreliable
here (§7.1).

| method | AUC (ppl axis) | AUC (distinct-2 axis) | AUC (KL axis) |
|---|---|---|---|
| **`raw` — h + αv** | **36.26** | **63.55** | **29.61** |
| `denoise_ocd[l2spike]` | 36.26 | 63.55 | 29.61 | ← *identical to `raw`, see §4.2* |
| `denoise_ocd[l2flow]` | 31.28 | 55.12 | 26.04 |
| `denoise_ocd[l2gauss]` | 28.98 | 56.31 | 21.17 |
| `denoise_ocd[lora]` | 24.91 | 44.88 | 25.29 |
| `denoise_naive[l2flow]` | 25.74 | 36.35 | 22.03 |
| `denoise_naive[l2gauss]` | 23.90 | 39.64 | 22.88 |
| `norm` — norm-preserving | 22.53 | 31.14 | 18.47 |
| `denoise_ocd[lmc]` | 17.03 | 42.21 | 25.91 |
| `denoise_naive[lmc]` | 17.07 | 34.45 | 23.17 |

Raw steering is first or joint-first on every axis. The ordering is stable across
axes, which is the one reassuring thing about it.

![Pareto front](figures/fig1_pareto.png)

*Fig. 1 — fluency (distinct-2) against concept strength (the target SAE feature
re-encoded from the generated text), averaged over the 6 held-out SAE directions.
Ideal is top-right. Every method traces essentially the same front.*

**Table 2 — identity cost.** The denoiser applied at `α = 0`, i.e. what it costs
when there is nothing to repair.

| denoiser | ppl (clean = 46.7) | distinct-2 (clean = 0.938) | KL vs clean |
|---|---|---|---|
| `l2spike` | 46.7 | 0.938 | −0.00 |
| `l2flow` | 50.5 | 0.945 | 0.02 |
| `lmc` | 72.2 | 0.947 | 0.33 |
| `l2gauss` | 78.0 | 0.948 | 0.07 |
| `lora` | 85.3 | 0.949 | 0.48 |

Every denoiser except the degenerate one damages the model before any steering
happens — the second prediction of §4.1.

**Table 3 — what the intervention does to the activation** (`sae:2366`, held out).

| method | α | ‖h*‖ / E‖h‖ | Mahalanobis | effective α |
|---|---|---|---|---|
| unsteered | 0 | 1.00 | 27.4 | 0 |
| `raw` | 2 | 2.34 | 99.8 | 2.00 |
| `raw` | 6 | 6.21 | 288.9 | 6.00 |
| `norm` | 6 | 1.00 | 41.3 | **0.83** |
| `denoise_ocd[l2gauss]` | 6 | 6.40 | 293.9 | 6.00 |
| `denoise_ocd[lmc]` | 6 | 36.33 | 576.5 | 6.00 |

Steering at `α = 6` inflates the residual norm 6.2× and moves the activation from
Mahalanobis distance 27 to 289. The OCD correction does not bring it back — it
cannot, because the displacement *is* the pinned component.

---

## 6. The falsification test

For every `(method, α)` we measured the **effective α**, `⟨h* − h, v̂⟩ / E‖h‖`,
directly from activations on held-out natural text, and matched each denoised
point against the raw-steering point with the same effective α.

![Effective alpha](figures/fig2_effective_alpha.png)

*Fig. 2 — requested vs effective α. `raw` and every `denoise_ocd` variant lie on
the identity (they coincide exactly). The naive denoiser shrinks the steering by
about half; norm-preserving steering saturates at 0.83 and is, to a good
approximation, an α-clamp rather than a repair.*

![Matched effective alpha](figures/fig4_matched_alpha.png)

*Fig. 3 — Δ perplexity against raw steering at equal effective α. Every variant is
worse. `denoise_naive[l2gauss]` −562 (25 % of matched pairs improve),
`denoise_ocd[l2gauss]` −633 (28 %), `denoise_naive[lmc]` −1506 (19 %),
`denoise_ocd[lmc]` −3032 (22 %).*

This is the test that decides the question, and it decides it against the method.
Any future claim in this line of work should be required to pass it.

### 6.1 Why nothing works here

The chain is short and each link is measured:

1. **The damage is dominated by the magnitude of the injected component itself.**
   Norm ratio 6.2× and Mahalanobis 27 → 289 at `α = 6` (Table 3).
2. **OCD forbids touching exactly that component.** So it can only address
   second-order effects — and the measurements say the second-order effects are
   small compared to the first-order one.
3. **Everything that does reduce the damage reduces the steering.**
   Norm-preserving: effective α clamped at 0.83. Naive denoiser: shrinkage ≈ 0.5.
   Both confirmed directly (Fig. 2).
4. **At equal effective α, nothing beats raw** (Fig. 3).

### 6.2 The component is not the effect

`denoise_ocd[lmc]` is the exception that clarifies the rule. It holds effective
`α = 6.00` exactly, and it genuinely reduces distributional damage:
KL(clean‖steered) falls from 10.82 (raw) to 5.23, and distinct-2 *rises* from
0.495 to 0.907 — it prevents the collapse into repetition entirely. But the
concept score falls with it (lexical 70.6 → 23.0; the SAE probe agrees), and
perplexity explodes to ~5 900.

So the network satisfied the constraint and neutralised the steering anyway, by
writing something in the orthogonal complement that cancels `v`'s influence
downstream. **Pinning `⟨h*−h, v̂⟩` does not pin the causal effect of the
intervention.** This was listed as a risk before the run and it is what happened;
the trust-region term `λ‖h*−h_s‖²` (default `λ = 0` in this run) is the available
mitigation and is untested.

**Caveat, stated plainly:** the `lmc` run also diverged. Its correction reaches
35× `E‖h‖` at `α = 6` and 1.5× `E‖h‖` even at `α = 0`; training CE oscillated
between 5.8 and 7.5 against a clean floor of 3.63 and never converged
(`results/train_lmc.json`). With `lm_batch_size = 4` the gradient noise is
enormous. **The LM-constrained objective has therefore not been given a fair
test**, and §9 lists exactly what to change. What *is* established is that it is
not a free win, and that the constraint alone does not protect the concept.

---

## 7. Mechanism, and two measurement traps

### 7.1 Perplexity is non-monotone in α

![Perplexity is non-monotone](figures/fig3_ppl_nonmonotone.png)

*Fig. 4 — raw steering. Median perplexity peaks at α = 1 (985) and then **falls**
to 433 at α = 6, while distinct-2 decreases monotonically 0.938 → 0.495.*

The reason is visible in the samples: at large `α` GPT-2 collapses into repeating
the concept's tokens (`" hard hard collabor collabor towards hard hard hard…"`),
and repetition is *easy to predict*, so the evaluator rewards it. At `α = 4` on
the strongest direction, perplexity (39) is **lower than unsteered generation**
(47) while distinct-2 is 0.100.

Anyone drawing a fluency-vs-concept Pareto for GPT-2 with perplexity alone will
draw a front that curls back on itself and will over-rate high-`α` steering.
Distinct-n and `KL(clean‖steered)` are monotone throughout and should carry the
fluency axis; we report all three.

### 7.2 A logit-lens probe cannot compare two directions

The lexical probe (fraction of generated tokens in the top-32 tokens promoted by
`v` through the unembedding) is direction-specific. Comparing the SAE decoder
column against the interference-free direction for the *same feature* (§8), the
lexical probe says `saeperp` wins decisively at `α = 6` (87.1 vs 66.7). Under the
**shared** probe — re-encoding the generated text and reading the same target
feature — the ranking reverses:

| α | decoder direction: feature act. / dist-2 | interference-free: feature act. / dist-2 |
|---|---|---|
| 0 | 7.15 / 0.938 | 7.15 / 0.938 |
| 1 | 12.67 / 0.638 | 7.42 / 0.886 |
| 2 | 15.93 / 0.380 | 7.55 / 0.846 |
| 6 | 18.11 / 0.045 | 7.78 / 0.790 |

The interference-free direction is far gentler on the model and barely expresses
the concept. The lexical probe was measuring "does the model emit *this
direction's* tokens", which is not the same question. **Use a probe that is fixed
to the concept, not to the vector, whenever the vector changes.**

### 7.3 Steering switches features off, it does not switch new ones on

![Feature effects](figures/fig5_features.png)

*Fig. 5 — `sae:2366`. Active SAE features per token fall from 274.8 (unsteered) to
186 at α = 1 and recover only partially by α = 6; unrelated features newly
switched on stay below 0.13 out of 24 576 at every α.*

The superposition-interference hypothesis — that steering buys concept strength by
lighting up hundreds of unrelated features — is **refuted** in this setting. The
collateral L1 change is large (3 239 at α = 1, 19 070 at α = 6) but it is a broad
*attenuation* of the features that were already on, not the appearance of new
ones. Raw steering has the *lowest* interference ratio of all methods (31.6 at
α = 6 vs 34.8 for OCD and 238.7 for norm-preserving).

The practical reading: what a repair operator would have to undo is the drowning
out of the rest of the residual stream by a vector 6× its norm — which is the one
thing OCD is not allowed to do.

---

## 8. The cheap idea that is not a denoiser

Decoder columns are interference-prone because they are not orthogonal. To first
order the SAE reads a perturbation as `Δf ≈ W_enc d`, so the direction producing a
one-hot response is the ridge solution

```
d* = (W_encᵀ W_enc + λI)⁻¹ W_encᵀ e_t
```

— one 768×768 solve, zero cost at inference
(`vectors.interference_free_direction`). Evaluated as 6 extra held-out directions
(`saeperp:*`).

Result (table in §7.2): it is dramatically gentler — at `α = 2`, distinct-2 0.846
vs 0.380 and KL 5.1 vs 9.5 — but it moves the target feature almost not at all
(7.55 vs 15.93). It is not a better steering vector; it is a *weaker* one that the
model tolerates. Interesting as a control, and it is the reason §7.2 exists.

---

## 9. What I would change before concluding the method is dead

The negative result of §5–6 is solid for the *L2* family (§4.2 proves the
strongest member of it is empty). The LM-constrained objective deserves one more
run, because the one reported here diverged:

1. **Stabilise `lmc`.** Bound the correction — `out_scale ≈ 0.1` or
   `--trust-weight 1e-3` — drop `lr` to `2e-4`, and raise the effective batch
   (`lm_batch_size 16`, or gradient accumulation). Target: training CE approaching
   the 3.63 floor at small `a`, and `‖h*−h_s‖ ≲ E‖h‖`.
2. **Train and evaluate on the α range that matters.** All the interesting
   structure is at `α ≤ 2`; `α = 6` is past total collapse for GPT-2 small and
   contributes only noise to the aggregate.
3. **Let the repair touch the parallel component under a budget** —
   `gain ∈ (0,1)` with the effective α reported, instead of `gain = 0`. §6.1 says
   the damage lives in that component; forbidding it outright may simply be the
   wrong constraint. The falsification test then does the honest accounting.
4. **A larger model.** At `d = 768` with `E‖h‖ = 112`, a rank-1 spike of 6·`E‖h‖`
   is a catastrophic edit. Whether the same holds where the residual stream is
   wider and features less densely packed is untested and is the most likely place
   for the conclusion to change.
5. **A judge for the concept axis.** Both probes here are lexical-ish; the
   persona-vectors LLM judge would measure expression rather than token emission.

---

## 10. Limitations

* One model, one site (GPT-2 small, layer 6), one steering-position policy.
* 24 prompts × 2 samples per point. Differences below ~5 AUC points should be
  treated as noise; the effects the conclusions rest on (identical-to-raw,
  shrinkage factor 0.5, sign of the matched-α test) are far larger than that.
* The SAE concept probe shares a basis with the SAE steering vectors. The
  agreement of the shared probe with the lexical probe *within* a direction is the
  only defence, and §7.2 shows how it fails *across* directions.
* `concept_sae_score` as originally normalised (by the feature's p99 on natural
  text) is meaningless for features with density < 1 %, where p99 = 0. The bug is
  fixed in the code (normalisation now uses the mean over active tokens); the
  numbers in this report use the raw mean feature activation, which is unaffected.

---

## 11. Related work

* **GLP — Learning a Generative Meta-Model of LLM Activations** (Luo, Feng,
  Darrell, Radford, Steinhardt) [glp]: diffusion models over ~1B residual-stream
  activations as a prior; applying it to steering improves fluency and isolates
  concepts, with gains that grow as diffusion loss falls. The results here suggest
  the gap between that and a one-step orthogonal correction is not a matter of
  scale but of kind: a generative prior can *re-synthesise* an in-distribution
  activation that still carries the concept, which is a strictly stronger
  operation than correcting orthogonally to it.
* **ActAdd / CAA** (Turner et al.; Rimsky et al.) — the difference-of-means
  vectors used as the persona family here.
* **SAE steering** (Bricken et al.; Templeton et al.; Cunningham et al.) — the
  decoder-column steering vectors, and the source of the (refuted, §7.3)
  interference hypothesis.
* **Persona vectors** ([safety-research/persona_vectors]) — the
  fluency-vs-expression protocol imitated here without an API judge.

---

## 12. Reproduction

```bash
pip install -r requirements.txt
python tests/test_core.py                 # no downloads
bash scripts/run_all.sh --smoke-test      # ~1 min plumbing check
bash scripts/run_all.sh                   # full run, ~2 h on a T4
python report/make_report_figures.py      # regenerates every figure in this report
```

Raw outputs: `results/eval_rows_main.{json,csv}` (1 248 rows),
`results/summary_main.json`, `results/geometry_main.json`,
`results/interference_main.json`, `results/matched_effective_alpha_main.json`,
`results/train_<tag>.json`. Configuration and environment: `artifacts/meta.json`.

[glp]: https://arxiv.org/abs/2602.06964
[safety-research/persona_vectors]: https://github.com/safety-research/persona_vectors

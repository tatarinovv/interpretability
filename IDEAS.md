# Ideas

The task explicitly asks for ideas beyond the suggested recipe. This file
separates **what is implemented and measured** from **what is designed but not
yet run**, and says for each what would make it fail. Nothing here is claimed to
work until `results/` says so.

---

## Implemented

### 1. Orthogonal-correction denoising (OCD) — *the load-bearing idea*

`h* = h_s + (I − v̂v̂ᵀ)(D(h_s) − h_s)`.

*Why.* A denoiser cannot distinguish `αv` from the corruption it was trained to
remove, so `D(h + αv)` removes the steering along with the damage. Under a
linear-Gaussian model the MMSE denoiser is exactly a shrinkage operator
`K = Σ(Σ+σ²I)⁻¹`, which maps `αv ↦ αKv` — a direction-dependent rescaling of α.
Projecting the correction orthogonal to `v̂` pins `⟨h*−h, v̂⟩ = α` exactly, so the
network can only repair collateral damage.

*Cost.* Free. It is a projection, not a model.

*Kill criterion.* If OCD's Pareto curve does not beat raw steering at **matched
effective α** (§8.1 of the report), the off-manifold damage is not separable from
the steering direction and the idea is wrong.

### 2. Constrained LM-loss objective

Train the denoiser to minimise the *frozen LM's* cross-entropy on natural text
while a random rank-1 spike is injected, with the OCD constraint applied inside
the training loop.

*Why.* L2 reconstruction treats all directions as equally important; the model
only cares about directions that change its predictions. This objective is
degenerate without the constraint (optimum = delete the spike) and well-posed
with it.

*Kill criterion.* Concept score collapses while perplexity looks great → the
denoiser found a way to neutralise `v`'s downstream effect while keeping its
literal component. Mitigation: the trust term `λ‖h*−h_s‖²`.

### 3. Corruption matched to inference

Train on `h + a·u` (one random unit direction, large `a`) rather than on
isotropic `ε`. At inference the corruption *is* a rank-1 spike shared across
positions; isotropic noise trains for a distribution the denoiser never meets.
`a ~ U[0, α_max]` includes `a ≈ 0`, so the identity case is part of training.

### 4. Conditioning on a quantity available at inference

FiLM on `r = ‖x − h‖/‖x‖`, which at inference equals `α/‖h_s‖` — computable.
Conditioning on the training-time `t` of a flow-style schedule would not be.

### 5. Reusing the model's own MLP (`--denoiser-kind model_mlp`)

A copy of `ln_2 + mlp` of the intervention block with a rank-16 LoRA, trained
with the same objective. Mergeable at serving time: **zero extra parameters,
zero architectural change** — the block just runs twice. Directly answers the
task's "can we just fine-tune the existing MLP?" question.

### 6. Interference-free steering directions (`saeperp:<id>`) — *zero-parameter control*

Steering with a decoder column is interference-prone because decoder directions
are not orthogonal. To first order the SAE reads a perturbation as `Δf ≈ W_enc d`,
so the direction that produces a one-hot response is the ridge solution

```
d* = (W_encᵀ W_enc + λI)⁻¹ W_encᵀ e_t
```

— a single 768×768 solve, free at inference (`vectors.interference_free_direction`).
It is evaluated as a *different direction for the same target feature*, so its
concept score is directly comparable.

*Why it matters.* If this cheap fix captures most of the benefit, the damage was
mostly first-order interference and a learned denoiser is overkill — an honest
and interesting negative result. If the denoiser still adds on top, the remaining
damage is genuinely non-linear.

---

## Designed, not yet run

### 7. Per-token adaptive α

Steering with a constant α ignores that some tokens can absorb it and some
cannot. Scale per token by, e.g., the residual norm (`α_t ∝ ‖h_t‖`, already
partially handled by the `E‖h‖` normalisation), by the model's predictive
entropy (steer where the model is undecided, leave confident tokens alone), or by
the target feature's own activation (steer where the concept is *nearly* present).
Cheap; interacts with the denoiser rather than competing with it.
*Risk:* gating on model-internal quantities can silently reduce mean effective α
— the §8.1 test must be applied to it too.

### 8. Iterating the one-step denoiser

Apply `h ← h + (I − v̂v̂ᵀ)(D(h) − h)` two or three times. A cheap approximation to
the multi-step sampler that makes a generative prior expensive, at 2–3 MLP
evaluations. Worth trying because the training distribution covers a range of
corruption sizes, so intermediate states stay in-distribution.
*Risk:* the fixed point may drift away from the steered state; monitor effective α.

### 9. Denoising in a whitened basis

Train and apply the correction in `Σ^{-1/2}` coordinates, so L2 distance matches
the geometry the model actually uses instead of raw Euclidean distance in a space
with a 100:1 spread of variances (GPT-2's outlier dimensions dominate plain MSE).
The PCA basis already computed in stage 1 makes this a small change.

### 10. Repairing at several layers

Damage does not stay where it is injected. Inject at layer 6 and denoise at
layers 6, 7 and 8 with a shared denoiser conditioned on layer index. Tests
whether one-site repair is intrinsically limited.

### 11. Distributional objective restricted to non-concept tokens

Minimise `KL(p_clean ‖ p_steered+denoised)` computed over the token vocabulary
**excluding** the tokens the steering direction is supposed to promote. This asks
for "everything except the concept stays the same" without needing the OCD
constraint to prevent degeneracy — a different, and arguably more principled,
way to state the same requirement.

### 12. Merging the correction into the weights, per steering vector

For a fixed `v`, distil the learned correction into a rank-1 update of the
block's output projection. Precompute per vector; inference cost becomes exactly
zero. Only sensible if the correction turns out to be close to linear in `h` —
which the linear analysis in §4 of the report suggests it partly is.

### 13. Inference-time one-step Newton on the LM loss

The ideal repair is `h* = argmin_{h': ⟨h'−h,v̂⟩=α} CE(LM(h'), text)`, which needs
the future text. The denoiser is best understood as an *amortised* version of
this. Making the connection explicit suggests a better training target: distil
from a few hundred expensive per-token optimisations rather than from the LM loss
directly.

---

## Things that look like ideas but are traps

* **Scoring fluency with the steered model.** It rewards the intervention for
  making its own outputs likely. Use an external evaluator.
* **Measuring the concept only with the SAE feature you steered.** Circular. Use
  a second probe with a different basis (here: the logit lens) and report both.
* **Comparing methods at equal requested α.** Methods that quietly shrink α look
  better for free. Compare at equal *effective* α.
* **Training the denoiser on the evaluation directions.** Even indirectly — e.g.
  choosing `α_max` or the architecture by looking at validation-vector results —
  leaks. Split once, deterministically, and keep the split in code.

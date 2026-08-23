# steer-denoise

**Cheap denoising for activation steering, done so that it does not simply undo the steering.**

Steering a language model by writing a direction into its residual stream,
`h ← h + αv`, buys concept strength at the cost of fluency: the larger `α`, the
further the activation sits outside the distribution the later layers were
trained on, and perplexity blows up. [GLP][glp] fixes this by learning a
generative model of activations and denoising with flow matching — accurate, but
expensive to train and to serve.

This repo asks how far a *single-step, 7.9M-parameter* denoiser gets, and — more
importantly — under what rule it must be applied to be worth anything at all.
The answer, measured rather than assumed, is below.

## Result

**The cheap denoiser does not lift the Pareto front.** Across 16 held-out
directions, 7 values of α, 5 denoiser variants and 3 fluency axes, nothing beats
plain `h + αv` — and the falsification test below shows why every variant that
looks like it helps is really just shrinking α. What the run did establish:

* an **exact degeneracy**: training an L2 denoiser on the corruption it meets at
  inference, under the projection rule that protects the steering, has the
  identity as its global optimum — proved in §4.2 of the report and confirmed
  bit-for-bit in 96/96 evaluation cells;
* the naive denoiser is an **α-knob**, exactly as the linear-Gaussian analysis
  predicts (requested α = 6 → effective α = 2.94; norm-preserving steering
  saturates at 0.83 whatever you ask for);
* **pinning the component along `v` does not pin its causal effect** — the
  LM-constrained variant keeps ⟨h*−h, v̂⟩ = α exactly, halves the distributional
  damage, and loses the concept anyway;
* two measurement traps that will fool a repeat of this experiment: perplexity is
  **non-monotone** in α on GPT-2 (degenerate repetition is easy to predict), and a
  logit-lens concept probe **cannot compare two different steering directions**.

Full write-up with numbers and figures: [`report/report.md`](report/report.md).

## The one idea worth remembering

A denoiser trained to remove a perturbation from an activation **cannot tell the
steering vector apart from the perturbation it was trained to remove.** Applied
naively, `ĥ = D(h + αv)` deletes the steering along with the damage, and the
"improvement" is nothing but an implicit reduction of `α` — it slides along the
same Pareto front instead of lifting it.

So we constrain the denoiser to leave the injected component alone:

```text
h_s   = h + α·v                        # ordinary steering
δ     = D(h_s) − h_s                   # the correction the denoiser proposes
h*    = h_s + (I − v̂v̂ᵀ)·δ              # keep the steering, repair only the rest
```

We call this **orthogonal-correction denoising (OCD)**. It guarantees
`⟨h* − h, v̂⟩ = α` exactly, at every token, for any denoiser
(`tests/test_core.py::test_ocd_preserves_the_injected_component_exactly`).
With the parallel component pinned, the denoiser can be trained on an objective
that would otherwise be degenerate: **minimise the frozen LM's cross-entropy on
natural text while a random rank-1 spike is being injected.** It cannot cheat by
removing the spike, so the only way down is to repair the collateral damage.

It is a clean guarantee — and §6.2 of the report shows it is a weaker one than it
looks. Ideas that did not make it into the main method: [`IDEAS.md`](IDEAS.md).

## What is in here

```
src/steerdn/
  model.py        one forward hook on resid_post(L) of a HF causal LM
  vectors.py      SAE decoder directions + difference-of-means persona vectors,
                  with a strict train/val firewall on the directions
  activations.py  activation cache, per-dim statistics, PCA basis of the manifold
  denoisers.py    architectures + apply_denoiser(): naive / OCD / OCD+gain / norm
  train.py        four objectives: l2_gauss, l2_flow, l2_spike, lm_constrained
  steering.py     baselines: raw, norm-preserving, ablate-then-add
  metrics.py      external-model perplexity, dist-1/2/3, KL vs clean, concept probes
  evaluate.py     α sweep, Pareto fronts, concept@fluency, AUC
  analysis.py     effective-α falsification test, off-manifold geometry,
                  SAE feature-interference study
scripts/          01 collect → 02 train → 03 evaluate → 04 analyse → 05 push to HF
notebooks/        colab_upload_ru.ipynb (upload-a-zip) and colab_run.ipynb (git clone)
report/           report.md, figures/, make_report_figures.py
tests/            unit tests that need no model download
```

## Setup

```bash
git clone https://github.com/YOURNAME/steer-denoise && cd steer-denoise
pip install -r requirements.txt
python tests/test_core.py            # ~2 s, no downloads
bash scripts/run_all.sh --smoke-test # ~1 min, tiny random-weight model
```

## Run

```bash
bash scripts/run_all.sh              # full pipeline, ≈2 h on a T4
```

or stage by stage:

```bash
python scripts/01_collect_activations.py --config configs/colab_t4.yaml
python scripts/02_train_denoiser.py --config configs/colab_t4.yaml --objective lm_constrained --tag lmc
python scripts/03_eval_pareto.py    --config configs/colab_t4.yaml --ckpts lmc --tag main
python scripts/04_analysis.py       --config configs/colab_t4.yaml --ckpts lmc \
                                    --eval-rows results/eval_rows_main.json
```

Everything lands in `results/` (JSON + CSV + `figures/`); `python report/make_report_figures.py`
rebuilds every figure in the report from those files.

## Experimental setup

| | |
|---|---|
| model | `gpt2` (12 blocks, d=768) |
| intervention site | residual stream after block 6 (`resid_post(6) = resid_pre(7)`) |
| steering vectors | SAE decoder rows (`gpt2-small-res-jb`) + difference-of-means persona vectors |
| α units | multiples of `E‖h‖` at the site, so sweeps are comparable across vectors |
| fluency | perplexity under **`gpt2-large`** (never the steered model), dist-1/2/3, KL(clean‖steered) |
| concept | target SAE feature re-encoded from the generated text **and** a logit-lens keyword probe that uses no SAE |
| firewall | the denoiser only ever sees random directions or the *train* half of the feature split; every evaluated vector is held out |

Generation is seeded per batch, so every method sees the same prompts and the
same sampling noise — the comparison is paired.

## Publishing a checkpoint

```bash
huggingface-cli login
python scripts/05_push_to_hub.py --ckpt lmc --repo YOURNAME/gpt2-steering-denoiser
```

## References

* [1] Luo, Feng, Darrell, Radford, Steinhardt. *Learning a Generative Meta-Model of LLM Activations* (GLP). [glp]
* [2] OpenAI, [`sparse_autoencoder`](https://github.com/openai/sparse_autoencoder); Bloom, `gpt2-small-res-jb` SAEs via [SAELens](https://github.com/decoderesearch/SAELens).
* [3] Turner et al., *Activation Addition* (ActAdd); Rimsky et al., *Contrastive Activation Addition*.
* [4] [`safety-research/persona_vectors`](https://github.com/safety-research/persona_vectors) — the fluency/expression evaluation protocol this repo imitates without an API judge.

[glp]: https://arxiv.org/abs/2602.06964

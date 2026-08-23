#!/usr/bin/env bash
# Full pipeline. On a Colab T4 the whole thing takes roughly 35-50 minutes.
#
#   bash scripts/run_all.sh              # full run
#   bash scripts/run_all.sh --smoke-test # ~1 minute sanity check of the plumbing
set -euo pipefail

EXTRA="${*:-}"
cd "$(dirname "$0")/.."

echo "=== 1/4 collect activations, statistics and steering vectors ==="
python scripts/01_collect_activations.py $EXTRA

echo "=== 2/4 train the denoiser variants (ablation over the objective) ==="
# (a) the objective proposed in the task: isotropic Gaussian noise, naive application
python scripts/02_train_denoiser.py --objective l2_gauss --apply-mode naive --tag l2gauss $EXTRA
# (b) flow-matching-style interpolation noising
python scripts/02_train_denoiser.py --objective l2_flow  --apply-mode naive --tag l2flow  $EXTRA
# (c) matched corruption: a single random rank-1 spike, trained under the OCD rule
python scripts/02_train_denoiser.py --objective l2_spike --apply-mode ocd   --tag l2spike $EXTRA
# (d) ours: constrained LM-loss objective.
#     The first run of this diverged (correction norm 35x E||h||); these are the
#     stabilised settings recommended in report/report.md section 9.
python scripts/02_train_denoiser.py --objective lm_constrained --apply-mode ocd \
      --lr 2e-4 --trust-weight 1e-3 --alpha-max 3 --tag lmc $EXTRA
# (e) same objective, but the denoiser *is* the model's own MLP + LoRA
python scripts/02_train_denoiser.py --objective lm_constrained --apply-mode ocd \
      --lr 2e-4 --trust-weight 1e-3 --alpha-max 3 \
      --denoiser-kind model_mlp --rank 16 --tag lora $EXTRA

echo "=== 3/4 alpha sweep / Pareto fronts ==="
python scripts/03_eval_pareto.py --ckpts l2gauss,l2flow,l2spike,lmc,lora --tag main $EXTRA

echo "=== 4/4 mechanistic analysis ==="
python scripts/04_analysis.py --ckpts lmc,l2gauss --max-vectors 3 \
      --eval-rows results/eval_rows_main.json --tag main $EXTRA

echo "done -- see results/ and results/figures/"

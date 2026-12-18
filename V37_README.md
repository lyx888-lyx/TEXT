# V37: Negative Sentiment Underestimation-aware Learning (MOSI only)

Implemented, not trained. V36 failed both Outer folds despite better Selection MAE; pooled MAE worsened from 0.667678 to 0.678404. Return to the original scalar v3.4a+Shared+PBR architecture, with no V35 ordinal BCE or V36 seven-bin head.

Historical motivation: V27 D/E pooled three-seed negative MAE 0.753622 vs positive 0.590282, signed negative bias +0.560785, upward error accounts for ~87.2% of negative absolute error (mean of per-seed shares). V28 Valid also exhibited higher negative MAE in all three seeds. V33 correct-vs-exchanged audio-clue comparison showed strong-negative gains +0.14454 (D) and +0.12259 (E) across three seeds; this motivates checking but does not establish that the new general loss enhances audio clue utilization.

## Fixed candidate

L = original V27 MSE + PBR + 0.25 * mean(1[y<0] * relu(p-y)^2).

Full batch denominator; no normalization by active count. Positive, neutral, correctly estimated and excessively negative examples have zero new penalty. No change to the 113432226 parameters, inference, optimizer, data order, or PBR cap/lambda. This may shift overall predictions downward, potentially harming positive examples. No test or outcome-driven hyperparameter sweep.

## Safe deployment

Keep V28 tracked HEAD; export the fixed new script without checkout or deletion.

```bash
cd /code/TEXT-audit
conda activate cmdpad
(
set -e
test "$(git rev-parse HEAD)" = "5a17ae9ed747d1444373bd5d9195d82bb3a0ad14"
test -z "$(git status --porcelain --untracked-files=no)"
git fetch origin research/text-eaca-negative-underestimation-v37
tmp=$(mktemp)
git show 655e8a64e0a9fb02b1d30b052dbb92dcb42e5400:TEXT_train_v37.py > "$tmp"
test "$(git hash-object "$tmp")" = "23ea2db11a7779f0e0fe33bcb7f9af2e32fecace"
if test -e TEXT_train_v37.py; then
  cmp "$tmp" TEXT_train_v37.py
else
  cp --no-clobber "$tmp" TEXT_train_v37.py
fi
unset CUDA_VISIBLE_DEVICES
export PYTHONHASHSEED=18 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -u TEXT_train_v37.py self-test
python -u TEXT_train_v37.py preflight
python -u TEXT_train_v37.py run --gpus 1,2
)
```

V28, V35, V36 key artifacts and weights are checked and preserved, never loaded for internal-fold training.

## Locked protocol and interpretation

Historical V27 Shared+PBR seed18 paired D/E; two 200-epoch jobs. Earliest exact minimum Selection MAE. Both jobs locked and exact replayed before Outer scoring. Unchanged pre-registered gate: pooled MAE gain >= .003, both fold MAEs improve, seven other pooled metrics nondecrease, Acc5/Acc7 at least one strict increase. Polarity and intensity diagnostics are not alternative selection rules: negative/positive/neutral MAE, weak/mid/strong per sign, signed residual, over/under direction frequency and absolute error mass, sign recall (legacy Non0 >0 rule), total magnitude and extra polarity. Record actual fit batch scalar gradient ratio in smoke, not param-level causal attribution. Pass permits additional D/E seeds only; no official Valid/Test access or automatic full-train promotion.

Outputs: audit_outputs/v37_negative_underestimation, audit_logs/v37, TEXT_v37_negative_underestimation_results.tar.gz (weights excluded from delivery package, preserved on server). If failure, existing files must not be overwritten.

Validation in current workspace: Python syntax, independent NumPy finite-difference gradient test (1700 cases), diagnostic function against archived predictions, archive SHA checks. No PyTorch/server GPU here; server CPU self-test, GPU smoke and replay have not yet run.

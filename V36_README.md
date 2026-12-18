# V36: Shared+PBR + V17.1 expectation regression (MOSI only)

Implemented, not trained. V35 failed both development folds, with all eight pooled metrics worse. V17.1 historical D-fold three-seed expectation head showed MAE 0.626343 versus V27 Shared+PBR 0.630245; two of three matching seeds improved. Its strong-region MAE (|y|>2) was 0.688936 versus 0.726317, but the extra polarity error increased and the other seven metrics were lower. This historical comparison is descriptive, not a causal combination ablation.

## Fixed candidate

Keep the EACA v3.4a + Shared query patch and the exact V27 objective (MSE + PBR; lambda 1, margin cap 0.25). Replace only the original Linear(64,1) final layer with the historical V17.1 Linear(64,7) / softmax / fixed centers -3,...,3 expectation. Added trainable parameters: 390. The seven weights are not separately label-supervised or calibrated probabilities. No CDF, ordinal BCE, ranking, extra loss or trained initialization. Use V17 audited build; verify the seed18 initialization canonical JSON matches archived V17.1 exactly and V27 initial shared tensors / RNG / optimizer group names and counts except the extra 390 parameters.

## Server

Keep V28 tracked HEAD. Do not checkout the new branch into TEXT-audit; export only the pinned script. Preserve historical data and weights (including V35).

```bash
cd /code/TEXT-audit
conda activate cmdpad
(
set -e
test "$(git rev-parse HEAD)" = "5a17ae9ed747d1444373bd5d9195d82bb3a0ad14"
test -z "$(git status --porcelain --untracked-files=no)"
git fetch origin research/text-eaca-expectation-regression-v36
tmp=$(mktemp)
git show 19fbb44e7cf9d41403a753785b93badf96124fae:TEXT_train_v36.py > "$tmp"
test "$(git hash-object "$tmp")" = "cd051622f2853057200678fcd98c07fcc0b89111"
if test -e TEXT_train_v36.py; then
  cmp "$tmp" TEXT_train_v36.py
else
  cp --no-clobber "$tmp" TEXT_train_v36.py
fi
unset CUDA_VISIBLE_DEVICES
export PYTHONHASHSEED=18 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -u TEXT_train_v36.py self-test
python -u TEXT_train_v36.py preflight
python -u TEXT_train_v36.py run --gpus 1,2
)
```

## Locked development protocol

D/E seed18, 200 epochs, historical V27 comparator, fixed training data/order and learning rates, same primary selection rule (earliest exact minimum selection MAE). The pooled gate is unchanged from V35: MAE gain >= .003, both folds strictly improve MAE, other seven pooled metrics nondecrease, Acc5 or Acc7 strictly improve. Strict replay checks both continuous predictions and seven weights. Intensity-stratified MAE and magnitude/extra polarity error are diagnostic only. No original Valid or Test evaluation. A pass only permits additional seeds on D/E; no automatic full-train/Test promotion.

Artifacts: audit_outputs/v36_expectation_regression, audit_logs/v36, TEXT_v36_expectation_regression_results.tar.gz. Weights are preserved on the server, excluded from the results archive. Existing files cause a safe stop.

Checks completed here: syntax compilation; historical D/E initialization comparison from archived results; independent NumPy mathematical expectation derivative, normalization and range checks (100 cases). PyTorch and server GPU unavailable here; the server CPU self-test, GPU smoke and deterministic replay are required and not yet verified.

# V35: scalar soft ordinal boundary pilot (MOSI only)

Status: implemented, not trained. Derived from historical V32 orchestration and pinned V27 / V28 controls. No existing branch, weight, or result modified.

## Motivation and fixed hypothesis

Keep v3.4a EACA + normalized Shared Query + PBR intact. Historical clean-vs-donor indicates that correctly matched explanations may help strong-sentiment magnitude; magnitude error accounts for most residual MAE. V35 tests if training on the six soft Acc7 boundaries improves the same scalar prediction without new parameters. It is a general loss modification; any EACA-specific effect requires later controlled experiments.

Old V17 used a seven-bin softmax expectation head plus squared CDF; V17.1 expectation MSE only improved D-fold three-seed MAE by 0.019326 vs scalar (3/3 seeds), with modest binary regression. Adding CDF back worsened MAE by 0.000728 and all four binary metrics. V32 rank loss failed. V35 uses neither seven-bin head nor rank pairs. V17.1 architecture remains a separate evidence-backed fallback, not an automatically selected model.

Fixed auxiliary weight 0.2, tau 0.5, six thresholds -2.5, -1.5, -0.5, 0.5, 1.5, 2.5. The scalar gradient of BCE aligns with MSE per sample, but this does not imply improved generalization. BCE is not zero at p=y (soft target entropy); its gradient is zero there.

## Safe deployment

Keep existing server tracked HEAD exactly 5a17ae9ed747d1444373bd5d9195d82bb3a0ad14 (V28). Do NOT checkout this new branch in TEXT-audit, reset, clean, or overwrite any different local file. Export only TEXT_train_v35.py from code commit bbfa55132973fbe986df59486fac874667bd3150 (blob 008dc19b35cd74b936835ab1d7bda19b81bcee64). Run preflight before training. V28 weights are hashed for preservation only; never used to initialize D/E.

```bash
cd /code/TEXT-audit
conda activate cmdpad
(
set -e
test "$(git rev-parse HEAD)" = "5a17ae9ed747d1444373bd5d9195d82bb3a0ad14"
test -z "$(git status --porcelain --untracked-files=no)"
git fetch origin research/text-eaca-ordinal-boundary-v35
tmp=$(mktemp)
git show bbfa55132973fbe986df59486fac874667bd3150:TEXT_train_v35.py > "$tmp"
test "$(git hash-object "$tmp")" = "008dc19b35cd74b936835ab1d7bda19b81bcee64"
if test -e TEXT_train_v35.py; then
  cmp "$tmp" TEXT_train_v35.py
else
  cp --no-clobber "$tmp" TEXT_train_v35.py
fi
unset CUDA_VISIBLE_DEVICES
export PYTHONHASHSEED=18 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -u TEXT_train_v35.py self-test
python -u TEXT_train_v35.py preflight
python -u TEXT_train_v35.py run --gpus 1,2
)
```
Use available GPU indices on the same machine. Do not bypass any mismatch. Existing V35 outputs trigger safe stop. Keep even failed runs and their diagnostics.

## Locked development gate

Seed18 D/E original-Train splits only, same historical V27 Shared+PBR initialization/ordering/optimizer and selection minimum exact MAE (earliest tie). D/E comparator epochs 57/116, Outer exact MAE 0.630841/0.708075, pooled ~0.667678. Need pooled gain >= .003, both folds strictly improve, all seven other pooled metrics nondecrease, either Acc5 or Acc7 strictly improves. Group intensity/magnitude/extra polarity diagnostics are not selection rules. Both new jobs locked and replayed before either Outer is scored. Pass allows additional D/E seeds; not full-train or original Test automatically. D/E are repeatedly inspected development folds, not independent tests.

Output: audit_outputs/v35_ordinal_boundary, audit_logs/v35, TEXT_v35_ordinal_boundary_results.tar.gz (weights excluded from upload but preserved on server). Upload archive for analysis; if execution error, upload failure archive and full terminal error.

## Validation status

Python syntax compiled; a standalone pure Python mathematical finite-difference/direction test passed (90 points). No installed PyTorch or server GPU here. The server script must pass CPU self-test, GPU smoke, historical data/environment/hash preflight, strict training lock/replay/score before results can be interpreted. No new metrics claimed.

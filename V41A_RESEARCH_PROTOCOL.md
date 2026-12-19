# V41A: Shared BERT role-gradient audit

## Rationale and non-repetition

Keep v3.4a/EACA + Shared + PBR. V40A's true input validity mask provided only
about 0.001117 Outer mean MAE gain; a constant shift provided about 0.001119
and centered gain was near zero. Its screen failed. Do not retune that mask,
routing capacity (V39), audio-only probes (V38A/V381), negative-underestimation
(V37), expectation regression (V36), or ordinal boundary (V35) here.
V14's global BERT learning rate and V30C's MSE/PBR gradient analyses are not
the same as decomposing the three invocations of the shared BERT under a fixed
joint objective. V41A tests whether text-aligned role gradients are disrupted
by explanation gradients and whether protecting them helps held-out metrics.

## Frozen protocol

- V28 clean tracked runtime commit 5a17ae9ed747d1444373bd5d9195d82bb3a0ad14.
- Six V27 Shared+PBR earliest minimum Selection MAE checkpoints; D/E and
  seeds 18, 1111, 1112. Only original Train-derived indices.
- Deterministic first 256 Fit IDs by SHA256 rank, batches of 32. The exact same
  subset is used across seeds within each fold.
- BERT encoder layers 1, 6, 12. The historical objective is unchanged.
  Deterministic no-drop routing, eval mode, gradients enabled.
- Use chain rule: output cotangent of each call (text / audio clue / visual clue)
  and its parameter vector-Jacobian product. Compare their sum with the
  direct loss gradient. Require per-layer relative parity <= 0.0005.
- Let T, A, V be mean Fit role parameter gradients and U=A+V. Compare native,
  joint T+U, text-only T, and text-protected T+U-min(0,<T,U>/||T||^2)*T.
  Apply equal RMS parameter displacement 0.00005 per active layer, no optimizer.
  Restore original tensors in finally and check the full model state hash.
  Native predictions must exactly replay historical Selection and Outer.
- All six Fit plans and Selection predictions locked before Outer. Recompute
  Fit plans on the same assigned GPU and verify direction and array hashes.
- No permanent checkpoint is generated, no formal Valid/Test release. Existing
  artifacts and historical weights are never deleted or overwritten.

## Screen

For each fold at least 2/3 seeds must have a selected layer with aggregate
T-versus-(A+V) cosine <= -0.05, norm ratio >= 0.1 and negative cosine on at
least four Fit batches. Protected Selection mean MAE must not worsen native
and must beat joint and text-only. Outer MAE gain >=0.001 vs native and >=0.0005
vs joint, >0 vs text-only; both fold means positive vs native/joint, and at
least two pooled seeds positive against both. Corr may not drop more than
0.0005; any acc/F1 may not drop more than 0.002 vs native. These tolerances
are diagnostic only; the ultimate formal MOSI Test three-seed average target
remains strict eight-metric improvement vs TEXT paper. This is a local
intervention, not trained candidate evidence. A pass authorizes only
consideration of V41B. A failure stops this route without Test.

## Artifacts

audit_outputs/v41a_bert_role_gradient/:
- locked_manifest.json, selection_lock.json, report.json;
- each job's Fit probe NPZ, Selection and Outer NPZ/JSON: role Gram statistics,
  parity, direction fingerprints, subgroup cotangent norms, actual movement
  RMS and historical replay proof;
- comparison_per_seed.csv (180 rows), comparison_mean.csv (60 rows),
  metric_gain.csv (216 rows), cumulative V40A and all 3 new controls.

Selection D/E uses arithmetic fold mean; Outer D/E concatenates the disjoint
Outer samples for each seed, then averages independent seed metrics. Compare
only identical split and seed. Do not pool seeds as an ensemble. Historical
formal Test V172 v3.4a and V281 Shared+PBR, including the requested historical
best single-seed comparator, are held separately for future formal Test.

## Execution and validation

Keep HEAD on V28; extract only TEXT_diagnose_v41a.py from the V41A research
branch without overwriting a nonidentical nonempty local file. Requires
existing TEXT_diagnose_v40a.py and TEXT_probe_v38a.py plus prior historical
results and weights. Set PYTHONHASHSEED=18, CUBLAS_WORKSPACE_CONFIG=:4096:8,
unset CUDA_VISIBLE_DEVICES. Run preflight and then run --gpus 1,2,3.
Results archive: TEXT_v41a_bert_role_gradient_results.tar.gz. If a phase
fails, upload the automatically named failed archive and do not delete logs.

Local verification: Python compilation, NumPy synthetic gradient controls,
and mock no-intervention merge using real V40A prediction artifacts, with
strict failed-screen decision and expected CSV row counts. No local PyTorch/
CUDA or historical checkpoint execution; the user's GPU run remains the
first end-to-end gradient/replay verification.

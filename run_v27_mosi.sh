#!/usr/bin/env bash
# V27: fixed D/E paired training, no original Valid/Test.
set -Eeuo pipefail
cd "$(dirname "$(realpath "$0")")"
unset CUDA_VISIBLE_DEVICES
export PYTHONHASHSEED=18
export CUBLAS_WORKSPACE_CONFIG=:4096:8

DATA=/data4t/lyx/datasets/TEXT/mosi_unaligned_50_reason.pkl
BERT=/code/AAAI/DLF/bert-base-uncased
PRIOR=audit_outputs/v163_mosi_strict_baseline
V25=audit_outputs/v25_mosi_eaca_normalized_query
V26=audit_outputs/v26_mosi_eaca_summary_factorial
OUT=audit_outputs/v27_mosi_eaca_polarity_boundary
LOG=audit_logs/v27
ARCHIVE=TEXT_v27_mosi_eaca_polarity_boundary_results.tar.gz
PY=TEXT_train_v27.py
for p in "$OUT" "$LOG" "$ARCHIVE" "$ARCHIVE.tmp"; do
    if [[ -e "$p" ]]; then
        echo "STOP_SAFE_PATH_EXISTS: $p" >&2
        exit 1
    fi
done
mkdir -p "$OUT" "$LOG"
on_exit() {
    local rc=$?
    if [[ "$rc" -ne 0 ]]; then
        set +e
        local failed="TEXT_v27_failed_$(date +%Y%m%d_%H%M%S)_$$.tar.gz"
        echo "V27_FAILED exit=$rc; preserving all trained weights" >&2
        tar --exclude='*.pth' --exclude='*.tmp' -czf "$failed" "$OUT" "$LOG"
        echo "Failure archive: $failed"
    fi
}
trap on_exit EXIT
trap 'echo "V27_COMMAND_FAILED line=$LINENO command=$BASH_COMMAND" >&2' ERR
python -c "import torch; assert torch.cuda.is_available(); assert torch.cuda.device_count()==4; print('V27_CUDA_CHECK_PASS')"
git log -1 --oneline
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    echo "STOP_SAFE_TRACKED_FILES_CHANGED" >&2
    exit 1
fi
df -h .
test -s "$V25/report.json"
test -s "$V26/report.json"
test -s "$PRIOR/report.json"
python -m py_compile "$PY"
python -u "$PY" self-test 2>&1 | tee "$LOG/self_test.log"

for fold in D E; do
    python -u "$PY" prepare --fold "$fold" --data "$DATA" --bert-path "$BERT" --prior "$PRIOR" --v25-prior "$V25" --v26-prior "$V26" --out "$OUT/$fold" 2>&1 | tee "$LOG/prepare_$fold.log"
    python -u "$PY" smoke --fold "$fold" --out "$OUT/$fold" --device 1 2>&1 | tee "$LOG/smoke_$fold.log"
done
phase() {
    local stage="$1" fold="$2" variant="$3"
    local seeds=(s18a s1111 s1112) pids=() files=() index job gpu log rc=0
    for index in 0 1 2; do
        gpu=$((index+1))
        job="${variant}_${seeds[$index]}"
        log="$LOG/${stage}_${fold}_${job}.log"
        echo "START: $stage | $fold | $job | GPU $gpu"
        python -u "$PY" "$stage" --fold "$fold" --out "$OUT/$fold" --job "$job" --device "$gpu" > "$log" 2>&1 &
        pids+=("$!")
        files+=("$log")
    done
    for index in 0 1 2; do
        if ! wait "${pids[$index]}"; then
            rc=1
            echo "FAILED: ${files[$index]}" >&2
            tail -n 50 "${files[$index]}" >&2
        fi
    done
    if [[ "$rc" -ne 0 ]]; then
        echo "STOP_SAFE_V27_PHASE_FAILED: $stage $fold $variant" >&2
        return 1
    fi
}

# Focus on Shared+PBR first, while still completing the full factorial design.
for variant in shared_pbr base_pbr; do
    for fold in D E; do phase train "$fold" "$variant"; done
done
for fold in D E; do
    python -u "$PY" lock-training --fold "$fold" --out "$OUT/$fold" 2>&1 | tee "$LOG/lock_training_$fold.log"
done
for fold in D E; do
    for variant in shared_pbr base_pbr; do phase replay "$fold" "$variant"; done
done
# Both folds must have complete replay reports before either fold can release.
for fold in D E; do
    python -u "$PY" release --fold "$fold" --out "$OUT/$fold" 2>&1 | tee "$LOG/release_$fold.log"
done
for fold in D E; do
    for variant in shared_pbr base_pbr; do phase score "$fold" "$variant"; done
done
python -u "$PY" merge --out "$OUT" 2>&1 | tee "$LOG/merge.log"
test -s "$OUT/report.json"
tar --exclude='*.pth' --exclude='*.tmp' -czf "$ARCHIVE.tmp" "$OUT" "$LOG"
tar -tzf "$ARCHIVE.tmp" >/dev/null
mv "$ARCHIVE.tmp" "$ARCHIVE"
ls -lh "$ARCHIVE"
echo "V27_ARCHIVE_CHECK_PASS"
echo "========== V27 FINISHED =========="

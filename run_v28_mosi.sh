#!/usr/bin/env bash
# V28 original MOSI Train/Valid; no Test command.
set -Eeuo pipefail
cd "$(dirname "$(realpath "$0")")"
unset CUDA_VISIBLE_DEVICES
export PYTHONHASHSEED=18
export CUBLAS_WORKSPACE_CONFIG=:4096:8
DATA=/data4t/lyx/datasets/TEXT/mosi_unaligned_50_reason.pkl
BERT=/code/AAAI/DLF/bert-base-uncased
PRIOR=audit_outputs/v163_mosi_strict_baseline
V172=audit_outputs/v172_mosi_locked_test
V27=audit_outputs/v27_mosi_eaca_polarity_boundary
OUT=audit_outputs/v28_mosi_eaca_full_train
LOG=audit_logs/v28
ARCHIVE=TEXT_v28_mosi_eaca_full_train_results.tar.gz
PY=TEXT_train_v28.py

for p in "$OUT" "$LOG" "$ARCHIVE" "$ARCHIVE.tmp"; do
    if [[ -e "$p" ]]; then
        echo "STOP_SAFE_PATH_EXISTS: $p" >&2
        exit 1
    fi
done
mkdir -p "$LOG"
on_exit() {
    local rc=$?
    if [[ "$rc" -ne 0 ]]; then
        set +e
        local failed="TEXT_v28_failed_$(date +%Y%m%d_%H%M%S)_$$.tar.gz"
        echo "V28_FAILED exit=$rc; preserving all trained weights" >&2
        if [[ -d "$OUT" ]]; then
            tar --exclude='*.pth' --exclude='*.tmp' -czf "$failed" "$OUT" "$LOG"
        else
            tar -czf "$failed" "$LOG"
        fi
        echo "Failure archive: $failed"
    fi
}
trap on_exit EXIT
trap 'echo "V28_COMMAND_FAILED line=$LINENO command=$BASH_COMMAND" >&2' ERR
python -c "import torch; assert torch.cuda.is_available(); assert torch.cuda.device_count()==4; print('V28_CUDA_CHECK_PASS')"
git log -1 --oneline
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    echo "STOP_SAFE_TRACKED_FILES_CHANGED" >&2
    exit 1
fi
df -h .
test -s "$PRIOR/locked_manifest.json"
test -s "$V172/locked_manifest.json"
test -s "$V27/report.json"
python -m py_compile "$PY"
python -u "$PY" self-test 2>&1 | tee "$LOG/self_test.log"
python -u "$PY" prepare --data "$DATA" --bert-path "$BERT" --prior "$PRIOR" --v172-prior "$V172" --v27-prior "$V27" --out "$OUT" 2>&1 | tee "$LOG/prepare.log"
python -u "$PY" smoke --out "$OUT" --device 1 2>&1 | tee "$LOG/smoke.log"

phase() {
    local stage="$1" model="$2"
    local seeds=(18 1111 1112) pids=() files=() index job gpu log rc=0
    for index in 0 1 2; do
        gpu=$((index+1))
        job="${model}${seeds[$index]}"
        log="$LOG/${stage}_${job}.log"
        echo "START: $stage | $job | GPU $gpu"
        python -u "$PY" "$stage" --out "$OUT" --job "$job" --device "$gpu" > "$log" 2>&1 &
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
        echo "STOP_SAFE_V28_PHASE_FAILED: $stage $model" >&2
        return 1
    fi
}
phase train shared_pbr
phase train shared
python -u "$PY" lock-training --out "$OUT" 2>&1 | tee "$LOG/lock_training.log"
phase replay shared_pbr
phase replay shared
python -u "$PY" merge --out "$OUT" 2>&1 | tee "$LOG/merge.log"
test -s "$OUT/report.json"
tar --exclude='*.pth' --exclude='*.tmp' -czf "$ARCHIVE.tmp" "$OUT" "$LOG"
tar -tzf "$ARCHIVE.tmp" >/dev/null
mv "$ARCHIVE.tmp" "$ARCHIVE"
ls -lh "$ARCHIVE"
echo "V28_ARCHIVE_CHECK_PASS"
echo "========== V28 VALID STAGE FINISHED =========="

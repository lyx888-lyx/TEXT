#!/usr/bin/env bash
# Run from /code/TEXT-audit with cmdpad activated. No original Valid/Test scoring.
set -Eeuo pipefail
cd "$(dirname "$(realpath "$0")")"
unset CUDA_VISIBLE_DEVICES
export PYTHONHASHSEED=18
export CUBLAS_WORKSPACE_CONFIG=:4096:8

DATA=/data4t/lyx/datasets/TEXT/mosi_unaligned_50_reason.pkl
BERT=/code/AAAI/DLF/bert-base-uncased
PRIOR=audit_outputs/v163_mosi_strict_baseline
V25=audit_outputs/v25_mosi_eaca_normalized_query
OUT=audit_outputs/v26_mosi_eaca_summary_factorial
LOG=audit_logs/v26
ARCHIVE=TEXT_v26_mosi_eaca_summary_factorial_results.tar.gz
PY=TEXT_train_v26.py

for p in "$OUT" "$LOG" "$ARCHIVE"; do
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
        local failed="TEXT_v26_failed_$(date +%Y%m%d_%H%M%S)_$$.tar.gz"
        echo "V26_FAILED exit=$rc; keeping all existing files" >&2
        if [[ -d "$OUT" ]]; then
            tar --exclude='*.pth' --exclude='*.tmp' -czf "$failed" "$OUT" "$LOG"
        else
            tar -czf "$failed" "$LOG"
        fi
        echo "Failure archive: $failed"
    fi
}
trap on_exit EXIT
trap 'echo "V26_COMMAND_FAILED line=$LINENO command=$BASH_COMMAND" >&2' ERR

echo "========== V26 CUDA CHECK =========="
python -c "import torch; assert torch.cuda.is_available(); assert torch.cuda.device_count()==4; print('V26_CUDA_CHECK_PASS')"
git log -1 --oneline
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    echo "STOP_SAFE_TRACKED_FILES_CHANGED" >&2
    exit 1
fi
df -h .
test -s "$V25/report.json"
test -s "$V25/locked_manifest.json"

echo "========== COMPILE / SELF TEST =========="
python -m py_compile "$PY"
python -u "$PY" self-test 2>&1 | tee "$LOG/self_test.log"
python -u "$PY" prepare --data "$DATA" --bert-path "$BERT" --prior "$PRIOR" --v25-prior "$V25" --out "$OUT" 2>&1 | tee "$LOG/prepare.log"
python -u "$PY" smoke --out "$OUT" --device 1 2>&1 | tee "$LOG/smoke.log"

# Wait for every job in a phase even if one fails; no subsequent phase on failure.
phase() {
    local stage="$1" variant="$2" arg=--job
    local seeds=(s18a s1111 s1112) pids=() files=() index job gpu log rc=0
    if [[ "$stage" == baseline ]]; then arg=--ref; fi
    for index in 0 1 2; do
        gpu=$((index+1))
        job="${seeds[$index]}"
        if [[ "$stage" != baseline ]]; then job="${variant}_${job}"; fi
        log="$LOG/${stage}_${job}.log"
        echo "START: $stage | $job | GPU $gpu"
        python -u "$PY" "$stage" --out "$OUT" "$arg" "$job" --device "$gpu" > "$log" 2>&1 &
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
        echo "STOP_SAFE_V26_PHASE_FAILED: $stage $variant" >&2
        return 1
    fi
}

for variant in base shared eas shared_eas; do
    echo "========== TRAIN $variant =========="
    phase train "$variant"
done
python -u "$PY" lock-training --out "$OUT" 2>&1 | tee "$LOG/lock_training.log"
for variant in base shared eas shared_eas; do phase replay "$variant"; done
python -u "$PY" release --out "$OUT" 2>&1 | tee "$LOG/release.log"
for variant in base shared eas shared_eas; do phase score "$variant"; done
python -u "$PY" merge --out "$OUT" 2>&1 | tee "$LOG/merge.log"

echo "========== ARCHIVE =========="
test -s "$OUT/report.json"
tar --exclude='*.pth' --exclude='*.tmp' -czf "$ARCHIVE.tmp" "$OUT" "$LOG"
tar -tzf "$ARCHIVE.tmp" >/dev/null
mv "$ARCHIVE.tmp" "$ARCHIVE"
ls -lh "$ARCHIVE"
echo "V26_ARCHIVE_CHECK_PASS"
echo "========== V26 FINISHED =========="

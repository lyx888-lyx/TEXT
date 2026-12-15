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
V24=audit_outputs/v24_mosi_eaca_query_residual
OUT=audit_outputs/v25_mosi_eaca_normalized_query
LOG=audit_logs/v25
ARCHIVE=TEXT_v25_mosi_eaca_normalized_query_results.tar.gz
PY=TEXT_train_v25.py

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
        local failed="TEXT_v25_failed_$(date +%Y%m%d_%H%M%S)_$$.tar.gz"
        echo "V25_FAILED exit=$rc; keeping all existing files" >&2
        if [[ -d "$OUT" ]]; then
            tar --exclude='*.pth' --exclude='*.tmp' -czf "$failed" "$OUT" "$LOG"
        else
            tar -czf "$failed" "$LOG"
        fi
        echo "Failure archive: $failed"
    fi
}
trap on_exit EXIT
trap 'echo "V25_COMMAND_FAILED line=$LINENO command=$BASH_COMMAND" >&2' ERR

echo "========== V25 CUDA CHECK =========="
python -c "import torch; assert torch.cuda.is_available(); assert torch.cuda.device_count()==4; print('V25_CUDA_CHECK_PASS')"
git log -1 --oneline
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    echo "STOP_SAFE_TRACKED_FILES_CHANGED" >&2
    exit 1
fi
df -h .
for s in s18a s1111 s1112; do
    test -s "$PRIOR/jobs/$s/single.pth"
done
test -s "$V24/report.json"
test -s "$V24/manifest.json"

echo "========== COMPILE / SELF TEST =========="
python -m py_compile "$PY"
python -u "$PY" self-test 2>&1 | tee "$LOG/self_test.log"
python -u "$PY" prepare --data "$DATA" --bert-path "$BERT" --prior "$PRIOR" --v24-prior "$V24" --out "$OUT" 2>&1 | tee "$LOG/prepare.log"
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
        echo "STOP_SAFE_V25_PHASE_FAILED: $stage $variant" >&2
        return 1
    fi
}

echo "========== TRAIN SHARED =========="
phase train shared
echo "========== TRAIN NORMALIZED =========="
phase train normalized
python -u "$PY" lock-training --out "$OUT" 2>&1 | tee "$LOG/lock_training.log"
phase replay shared
phase replay normalized
python -u "$PY" release --out "$OUT" 2>&1 | tee "$LOG/release.log"
phase score shared
phase score normalized
phase baseline base
python -u "$PY" merge --out "$OUT" 2>&1 | tee "$LOG/merge.log"

echo "========== ARCHIVE =========="
test -s "$OUT/report.json"
tar --exclude='*.pth' --exclude='*.tmp' -czf "$ARCHIVE.tmp" "$OUT" "$LOG"
tar -tzf "$ARCHIVE.tmp" >/dev/null
mv "$ARCHIVE.tmp" "$ARCHIVE"
ls -lh "$ARCHIVE"
echo "V25_ARCHIVE_CHECK_PASS"
echo "========== V25 FINISHED =========="

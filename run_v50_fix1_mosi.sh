#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
[[ "$(git rev-parse HEAD)" == 5a17ae9ed747d1444373bd5d9195d82bb3a0ad14 ]] || { echo 'V50 Fix1 requires unchanged V28 runtime; no checkout performed.' >&2; exit 1; }
export PYTHONHASHSEED=18 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset CUDA_VISIBLE_DEVICES
printf '%s  %s\n' ed7944511f670178f5f8b5642dc4a48bbc3478797ee20afcc2ab6f69a05a0d96 TEXT_probe_v38a.py | sha256sum -c -
script=$(mktemp ./TEXT_train_v50_fix1_XXXXXXXX.py)
git show d875093a7b27e540cb585469a4e25d63152619b4:TEXT_train_v50_fix1.py > "$script"
test -s "$script"
printf '%s  %s\n' fe97af547dd8811bb3df4ed367351b210120da3582bd22e753988d6624f9fc61 "$script" | sha256sum -c -
mkdir -p audit_logs
result_log=$(mktemp audit_logs/v50_fix1_terminal_XXXXXXXX.log)
printf 'V50 Fix1 script %s, GPUs %s, result log %s\n' "$script" "${V50_GPUS:-1,2}" "$result_log"
{
  python -u "$script" preflight &&
  python -u "$script" run --gpus "${V50_GPUS:-1,2}"
} 2>&1 | tee "$result_log"

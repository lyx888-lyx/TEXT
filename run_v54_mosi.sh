#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
[[ "$(git rev-parse HEAD)" == 5a17ae9ed747d1444373bd5d9195d82bb3a0ad14 ]] || { echo 'V54 requires unchanged V28 runtime; no checkout performed.' >&2; exit 1; }
export PYTHONHASHSEED=18 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset CUDA_VISIBLE_DEVICES
printf '%s  %s\n' ed7944511f670178f5f8b5642dc4a48bbc3478797ee20afcc2ab6f69a05a0d96 TEXT_probe_v38a.py | sha256sum -c -
script=$(mktemp ./TEXT_train_v54_XXXXXXXX.py)
git show b9ac7343cc856da4ce8ae47399a435f29c8266be:TEXT_train_v54.py > "$script"
test -s "$script"
printf '%s  %s\n' 147259f8700f20e16bbc7ea763f6437cdce7625ecde5c0c01df0618636fd888b "$script" | sha256sum -c -
mkdir -p audit_logs
result_log=$(mktemp audit_logs/v54_terminal_XXXXXXXX.log)
printf 'V54 Seed18 script %s, GPUs %s, result log %s\n' "$script" "${V54_GPUS:-1,2}" "$result_log"
{
  python -u "$script" self-test &&
  python -u "$script" preflight &&
  python -u "$script" run --gpus "${V54_GPUS:-1,2}"
} 2>&1 | tee "$result_log"

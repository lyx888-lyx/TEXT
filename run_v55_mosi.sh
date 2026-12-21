#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
[[ "$(git rev-parse HEAD)" == 5a17ae9ed747d1444373bd5d9195d82bb3a0ad14 ]] || { echo 'V55 requires unchanged V28 runtime; no checkout performed.' >&2; exit 1; }
export PYTHONHASHSEED=18 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset CUDA_VISIBLE_DEVICES
printf '%s  %s\n' ed7944511f670178f5f8b5642dc4a48bbc3478797ee20afcc2ab6f69a05a0d96 TEXT_probe_v38a.py | sha256sum -c -
script=$(mktemp ./TEXT_train_v55_XXXXXXXX.py)
git show 2f35d810b0e6d9bce7a271d7cb5f9cbf90c1b531:TEXT_train_v55.py > "$script"
test -s "$script"
printf '%s  %s\n' 0658cbca2bea55e4a2a59db840b12a4cddc769094b3b7c64f3ac1119426d6cd7 "$script" | sha256sum -c -
mkdir -p audit_logs
result_log=$(mktemp audit_logs/v55_terminal_XXXXXXXX.log)
printf 'V55 Seed18 script %s, GPUs %s, result log %s\n' "$script" "${V55_GPUS:-1,2}" "$result_log"
{
  python -u "$script" self-test &&
  python -u "$script" preflight &&
  python -u "$script" run --gpus "${V55_GPUS:-1,2}"
} 2>&1 | tee "$result_log"

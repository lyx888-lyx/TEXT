#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
[[ "$(git rev-parse HEAD)" == 5a17ae9ed747d1444373bd5d9195d82bb3a0ad14 ]] || { echo 'V49B Fix1 requires V28 runtime; no checkout performed.' >&2; exit 1; }
export PYTHONHASHSEED=18 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset CUDA_VISIBLE_DEVICES
printf '%s  %s\n' ed7944511f670178f5f8b5642dc4a48bbc3478797ee20afcc2ab6f69a05a0d96 TEXT_probe_v38a.py | sha256sum -c -
script=$(mktemp ./TEXT_probe_v49b_fix1_XXXXXXXX.py)
git show e77f66b99f0941d8dbe90201ee6583f7d1c95c62:TEXT_probe_v49b_fix1.py > "$script"
test -s "$script"
printf '%s  %s\n' e67fca068cdcf94a031f79cd93dfef81ae10eb105da9c003119edcc5bb118e5d "$script" | sha256sum -c -
mkdir -p audit_logs
result_log=$(mktemp audit_logs/v49b_fix1_terminal_XXXXXXXX.log)
printf 'V49B Fix1 script %s, GPUs %s, result log %s\n' "$script" "${V49B_GPUS:-1,2}" "$result_log"
{
  python -u "$script" self-test &&
  python -u "$script" preflight &&
  python -u "$script" run --gpus "${V49B_GPUS:-1,2}"
} 2>&1 | tee "$result_log"

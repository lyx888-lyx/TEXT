#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
[[ "$(git rev-parse HEAD)" == 5a17ae9ed747d1444373bd5d9195d82bb3a0ad14 ]] || { echo 'V49B requires V28 runtime; no checkout performed.' >&2; exit 1; }
export PYTHONHASHSEED=18 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset CUDA_VISIBLE_DEVICES
printf '%s  %s\n' ed7944511f670178f5f8b5642dc4a48bbc3478797ee20afcc2ab6f69a05a0d96 TEXT_probe_v38a.py | sha256sum -c -
script=$(mktemp ./TEXT_probe_v49b_XXXXXXXX.py)
git show 37cdcc8bdfd737688bed79766f07b0aee63aea02:TEXT_probe_v49b.py > "$script"
test -s "$script"
printf '%s  %s\n' 114dc4c7d9749571e050865a2f6a6a8afcf607935e1263449e56d98847097ebb "$script" | sha256sum -c -
mkdir -p audit_logs
result_log=$(mktemp audit_logs/v49b_terminal_XXXXXXXX.log)
printf 'V49B script %s, GPUs %s, result log %s\n' "$script" "${V49B_GPUS:-1,2}" "$result_log"
python -u "$script" self-test
python -u "$script" preflight
python -u "$script" run --gpus "${V49B_GPUS:-1,2}" 2>&1 | tee "$result_log"

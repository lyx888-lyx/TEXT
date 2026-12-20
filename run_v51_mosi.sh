#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
[[ "$(git rev-parse HEAD)" == 5a17ae9ed747d1444373bd5d9195d82bb3a0ad14 ]] || { echo 'V51 requires unchanged V28 runtime; no checkout performed.' >&2; exit 1; }
export PYTHONHASHSEED=18 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset CUDA_VISIBLE_DEVICES
printf '%s  %s\n' ed7944511f670178f5f8b5642dc4a48bbc3478797ee20afcc2ab6f69a05a0d96 TEXT_probe_v38a.py | sha256sum -c -
helper=$(mktemp ./TEXT_v51_helper_v50_XXXXXXXX.py)
script=$(mktemp ./TEXT_probe_v51_XXXXXXXX.py)
git show d875093a7b27e540cb585469a4e25d63152619b4:TEXT_train_v50_fix1.py > "$helper"
git show 1d3304e7581bd225c82b8503f93bb46c16ec0c22:TEXT_probe_v51.py > "$script"
test -s "$helper"; test -s "$script"
printf '%s  %s\n' fe97af547dd8811bb3df4ed367351b210120da3582bd22e753988d6624f9fc61 "$helper" | sha256sum -c -
printf '%s  %s\n' df075724ae5bb963fd24a342b2f045cc369a2220e67b70727f116e1320039094 "$script" | sha256sum -c -
export V51_V50_HELPER="$PWD/${helper#./}"
mkdir -p audit_logs
result_log=$(mktemp audit_logs/v51_terminal_XXXXXXXX.log)
printf 'V51 CPU script %s, result log %s\n' "$script" "$result_log"
python -u "$script" run 2>&1 | tee "$result_log"

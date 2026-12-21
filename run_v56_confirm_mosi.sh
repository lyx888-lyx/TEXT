#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
[[ "$(git rev-parse HEAD)" == 5a17ae9ed747d1444373bd5d9195d82bb3a0ad14 ]] || { echo 'V56C requires unchanged V28 runtime; no checkout performed.' >&2; exit 1; }
export PYTHONHASHSEED=18 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset CUDA_VISIBLE_DEVICES
printf '%s  %s\n' ed7944511f670178f5f8b5642dc4a48bbc3478797ee20afcc2ab6f69a05a0d96 TEXT_probe_v38a.py | sha256sum -c -
pilot=$(mktemp ./TEXT_v56_pilot_XXXXXXXX.py)
git show 543b9fddf227b344e40d8b33c98a5e2027c7fa5e:TEXT_train_v56.py > "$pilot"
test -s "$pilot"
printf '%s  %s\n' 704ec56a8010c7d4d11051bc5b0ca245550419131483214c64f9224a13876a30 "$pilot" | sha256sum -c -
export V56_SEED18_SCRIPT="$(realpath "$pilot")"
script=$(mktemp ./TEXT_train_v56_confirm_XXXXXXXX.py)
git show 652b5fd1c058dd6043174f29a066ae4a32735a74:TEXT_train_v56_confirm.py > "$script"
test -s "$script"
printf '%s  %s\n' 6c59cb4ce3371593639401daa4c9bafb155378241724e66151809ec221823af7 "$script" | sha256sum -c -
mkdir -p audit_logs
result_log=$(mktemp audit_logs/v56c_terminal_XXXXXXXX.log)
printf 'V56C seeds1111/1112 script %s, GPUs %s, result log %s\n' "$script" "${V56C_GPUS:-1,2,3}" "$result_log"
{
  python -u "$script" self-test &&
  python -u "$script" preflight &&
  python -u "$script" run --gpus "${V56C_GPUS:-1,2,3}"
} 2>&1 | tee "$result_log"

#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
[[ "$(git rev-parse HEAD)" == 5a17ae9ed747d1444373bd5d9195d82bb3a0ad14 ]] || { echo 'V48 requires V28 runtime; no checkout was performed.' >&2; exit 1; }
export PYTHONHASHSEED=18 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset CUDA_VISIBLE_DEVICES
printf '%s  %s\n' ed7944511f670178f5f8b5642dc4a48bbc3478797ee20afcc2ab6f69a05a0d96 TEXT_probe_v38a.py | sha256sum -c -
script=$(mktemp ./TEXT_train_v48_XXXXXXXX.py)
git show 6f4d7405e873168f74e31aa9e8fb6319127defb2:TEXT_train_v48.py > "$script"
test -s "$script"
printf '%s  %s\n' 190fd84b80feef0089e6eec294bdf71a7c663b85af16fd9828ce30131e28c75d "$script" | sha256sum -c -
printf 'V48 script %s, GPUs %s\n' "$script" "${V48_GPUS:-1,2,3}"
python -u "$script" self-test
python -u "$script" preflight
exec python -u "$script" run --gpus "${V48_GPUS:-1,2,3}"

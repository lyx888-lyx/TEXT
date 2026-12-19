#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
if [[ "$(git rev-parse HEAD)" != 5a17ae9ed747d1444373bd5d9195d82bb3a0ad14 ]]; then
    echo 'V45 requires existing V28 runtime; no checkout was performed.' >&2
    exit 1
fi
export PYTHONHASHSEED=18 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset CUDA_VISIBLE_DEVICES
test -s TEXT_probe_v38a.py || { echo 'Missing TEXT_probe_v38a.py' >&2; exit 1; }
printf '%s  %s\n' ed7944511f670178f5f8b5642dc4a48bbc3478797ee20afcc2ab6f69a05a0d96 TEXT_probe_v38a.py | sha256sum -c -
script=$(mktemp ./TEXT_train_v45_XXXXXXXX.py)
git show 9e2798ce16a281a8ab31ff4613e908f8b94be1a3:TEXT_train_v45.py > "$script"
test -s "$script"
printf '%s  %s\n' d28938f59fb04c24dc98f4318d655acd63642a5bb3b09c5d66264861a6022677 "$script" | sha256sum -c -
printf 'V45 script %s, GPUs %s\n' "$script" "${V45_GPUS:-1,2,3}"
python -u "$script" preflight
exec python -u "$script" run --gpus "${V45_GPUS:-1,2,3}"

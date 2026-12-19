#!/usr/bin/env bash
# Run at the original V28 working directory, without changing tracked files.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
if [[ "$(git rev-parse HEAD)" != 5a17ae9ed747d1444373bd5d9195d82bb3a0ad14 ]]; then
    echo 'V43 needs the existing V28 runtime in /code/TEXT-audit. No checkout was performed.' >&2
    exit 1
fi
export PYTHONHASHSEED=18 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset CUDA_VISIBLE_DEVICES
test -s TEXT_probe_v38a.py || { echo 'Missing historical TEXT_probe_v38a.py' >&2; exit 1; }
printf '%s  %s\n' ed7944511f670178f5f8b5642dc4a48bbc3478797ee20afcc2ab6f69a05a0d96 TEXT_probe_v38a.py | sha256sum -c -
script=$(mktemp ./TEXT_train_v43_XXXXXXXX.py)
git show 4806b3b23b1d055498f663aa2cfa5413f722524c:TEXT_train_v43.py > "$script"
test -s "$script"
printf '%s  %s\n' 15c348e5fd4f0e03a7da1963867053f38bf3588b844afb6e5923f6a64110f3cf "$script" | sha256sum -c -
printf 'V43 script %s, GPUs %s\n' "$script" "${V43_GPUS:-1,2,3}"
python -u "$script" preflight
args=()
if [[ "${V43_AUDIT_ONLY:-0}" != 1 ]]; then args+=(--train-if-pass); fi
exec python -u "$script" run --gpus "${V43_GPUS:-1,2,3}" "${args[@]}"

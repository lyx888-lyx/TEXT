#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
if [[ "$(git rev-parse HEAD)" != 5a17ae9ed747d1444373bd5d9195d82bb3a0ad14 ]]; then
    echo 'V44 requires existing V28 runtime; no checkout was performed.' >&2; exit 1
fi
export PYTHONHASHSEED=18 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset CUDA_VISIBLE_DEVICES
test -s TEXT_probe_v38a.py || { echo 'Missing TEXT_probe_v38a.py' >&2; exit 1; }
printf '%s  %s\n' ed7944511f670178f5f8b5642dc4a48bbc3478797ee20afcc2ab6f69a05a0d96 TEXT_probe_v38a.py | sha256sum -c -
helper=$(mktemp ./TEXT_v44_helper_v43_XXXXXXXX.py)
script=$(mktemp ./TEXT_probe_v44_XXXXXXXX.py)
git show 4806b3b23b1d055498f663aa2cfa5413f722524c:TEXT_train_v43.py > "$helper"
git show e0b089679636a503ac3be38484b11a5733af987a:TEXT_probe_v44.py > "$script"
test -s "$helper" && test -s "$script"
printf '%s  %s\n' 15c348e5fd4f0e03a7da1963867053f38bf3588b844afb6e5923f6a64110f3cf "$helper" 5c5b0f36df9d3a19bc0838e49252bf7e2a843eb89dc994d75f7b72628cc3c787 "$script" | sha256sum -c -
export V44_V43_SOURCE="$helper"
printf 'V44 script %s, GPUs %s\n' "$script" "${V44_GPUS:-1,2,3}"
python -u "$script" preflight
exec python -u "$script" run --gpus "${V44_GPUS:-1,2,3}"

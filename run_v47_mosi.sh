#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
if [[ "$(git rev-parse HEAD)" != 5a17ae9ed747d1444373bd5d9195d82bb3a0ad14 ]]; then
    echo 'V47 requires unchanged V28 runtime; no checkout performed.' >&2; exit 1
fi
export PYTHONHASHSEED=18 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset CUDA_VISIBLE_DEVICES
test -s TEXT_probe_v38a.py
printf '%s  %s\n' ed7944511f670178f5f8b5642dc4a48bbc3478797ee20afcc2ab6f69a05a0d96 TEXT_probe_v38a.py | sha256sum -c -
helper=$(mktemp ./TEXT_v47_helper_v46_XXXXXXXX.py)
git show eda106839a9955c81b82edcbff3beba688d67ec0:TEXT_train_v46.py > "$helper"
printf '%s  %s\n' 39632d7374e1969951ed0d8eb976432602f0ea53b5497b666cd3f248718cdf4d "$helper" | sha256sum -c -
export V47_V46_SOURCE="$(realpath "$helper")"
script=$(mktemp ./TEXT_train_v47_XXXXXXXX.py)
git show 8fff9674a8a77e93f177cb0bacd690454c432528:TEXT_train_v47.py > "$script"
printf '%s  %s\n' a7bf1b55d519fed80ec330da0a3370fdcbed127e1acd852a48c71ad6761c898d "$script" | sha256sum -c -
printf 'V47 script %s, GPUs %s\n' "$script" "${V47_GPUS:-1,2,3}"
python -u "$script" preflight
exec python -u "$script" run --gpus "${V47_GPUS:-1,2,3}"

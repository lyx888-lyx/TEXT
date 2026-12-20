#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
if [[ "$(git rev-parse HEAD)" != 5a17ae9ed747d1444373bd5d9195d82bb3a0ad14 ]]; then
    echo 'V46 requires existing V28 runtime; no checkout was performed.' >&2
    exit 1
fi
export PYTHONHASHSEED=18 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset CUDA_VISIBLE_DEVICES
test -s TEXT_probe_v38a.py || { echo 'Missing TEXT_probe_v38a.py' >&2; exit 1; }
printf '%s  %s\n' ed7944511f670178f5f8b5642dc4a48bbc3478797ee20afcc2ab6f69a05a0d96 TEXT_probe_v38a.py | sha256sum -c -
script=$(mktemp ./TEXT_train_v46_XXXXXXXX.py)
git show eda106839a9955c81b82edcbff3beba688d67ec0:TEXT_train_v46.py > "$script"
test -s "$script"
printf '%s  %s\n' 39632d7374e1969951ed0d8eb976432602f0ea53b5497b666cd3f248718cdf4d "$script" | sha256sum -c -
printf 'V46 script %s, GPUs %s\n' "$script" "${V46_GPUS:-1,2,3}"
python -u "$script" preflight
exec python -u "$script" run --gpus "${V46_GPUS:-1,2,3}"

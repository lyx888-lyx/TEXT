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
script=$(mktemp ./TEXT_probe_v44_fix1_XXXXXXXX.py)
git show 4806b3b23b1d055498f663aa2cfa5413f722524c:TEXT_train_v43.py > "$helper"
git show 1b9a1ae5d40ffbb2406851ceb1084f355a2f7d4e:TEXT_probe_v44_fix1.py > "$script"
test -s "$helper" && test -s "$script"
printf '%s  %s\n' 15c348e5fd4f0e03a7da1963867053f38bf3588b844afb6e5923f6a64110f3cf "$helper" 26b9130e899a131cffe651d8f846c82c30cff49db42de3fd3ff323881e655d3c "$script" | sha256sum -c -
export V44_V43_SOURCE="$helper"
printf 'V44.1 replay fix script %s, GPUs %s\n' "$script" "${V44_GPUS:-1,2,3}"
python -u "$script" preflight
exec python -u "$script" run --gpus "${V44_GPUS:-1,2,3}"

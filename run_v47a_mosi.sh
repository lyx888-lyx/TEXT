#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
[[ "$(git rev-parse HEAD)" == 5a17ae9ed747d1444373bd5d9195d82bb3a0ad14 ]] || { echo 'V47A requires V28 runtime'; exit 1; }
export PYTHONHASHSEED=18 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset CUDA_VISIBLE_DEVICES
printf '%s  %s\n' ed7944511f670178f5f8b5642dc4a48bbc3478797ee20afcc2ab6f69a05a0d96 TEXT_probe_v38a.py | sha256sum -c -
h46=$(mktemp ./TEXT_v47a_helper_v46_XXXXXXXX.py)
git show eda106839a9955c81b82edcbff3beba688d67ec0:TEXT_train_v46.py > "$h46"
printf '%s  %s\n' 39632d7374e1969951ed0d8eb976432602f0ea53b5497b666cd3f248718cdf4d "$h46" | sha256sum -c -
export V47_V46_SOURCE="$(realpath "$h46")"
h47=$(mktemp ./TEXT_v47a_helper_v47_XXXXXXXX.py)
git show 8fff9674a8a77e93f177cb0bacd690454c432528:TEXT_train_v47.py > "$h47"
printf '%s  %s\n' a7bf1b55d519fed80ec330da0a3370fdcbed127e1acd852a48c71ad6761c898d "$h47" | sha256sum -c -
export V47A_SOURCE="$(realpath "$h47")"
script=$(mktemp ./TEXT_diagnose_v47a_XXXXXXXX.py)
git show d2debca678faedd7dde26746edfb2c4f269acb11:TEXT_diagnose_v47a.py > "$script"
printf '%s  %s\n' 0998e06aab2a8dcf441a95a8a52e9e0a3ccf95b53861b357b193c14f00681ce7 "$script" | sha256sum -c -
exec python -u "$script" run --gpus "${V47A_GPUS:-1,2,3}"

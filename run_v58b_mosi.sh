#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
[[ "$(git rev-parse HEAD)" == 5a17ae9ed747d1444373bd5d9195d82bb3a0ad14 ]] || { echo 'V58B requires unchanged V28 runtime HEAD. No checkout performed.' >&2; exit 1; }
export PYTHONHASHSEED=18 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_DEVICE_ORDER=PCI_BUS_ID
unset CUDA_VISIBLE_DEVICES
parallel="${V58B_PARALLEL:-2}"
[[ "$parallel" == 1 || "$parallel" == 2 ]] || { echo 'V58B_PARALLEL must be 1 or 2' >&2; exit 1; }
script=$(mktemp ./TEXT_train_v58b_XXXXXXXX.py)
git show d1f9d4fa993ca1187668f10ce2583f3c0ca1e051:TEXT_train_v58b.py > "$script"
test -s "$script"
printf '%s  %s\n' 1e3a5b98ac7a95d5e0db55fe1a2ff3bfcc986948c4a2625e52a0dd0f107e6efc "$script" | sha256sum -c -
mkdir -p audit_logs
log=$(mktemp audit_logs/v58b_terminal_XXXXXXXX.log)
echo "V58B Seed18 physical GPU3, max concurrency=$parallel, terminal log $log"
{
  nvidia-smi -i 3 --query-gpu=index,name,memory.free,memory.total --format=csv
  python -u "$script" preflight
  python -u "$script" run --parallel "$parallel"
} 2>&1 | tee "$log"

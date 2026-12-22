#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
[[ "$(git rev-parse HEAD)" == 5a17ae9ed747d1444373bd5d9195d82bb3a0ad14 ]] || { echo 'V63 requires unchanged V28 runtime HEAD. No checkout performed.' >&2; exit 1; }
export PYTHONHASHSEED=18 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_DEVICE_ORDER=PCI_BUS_ID
unset CUDA_VISIBLE_DEVICES
parallel="${V63_PARALLEL:-2}"
[[ "$parallel" == 1 || "$parallel" == 2 ]] || { echo 'V63_PARALLEL must be 1 or 2' >&2; exit 1; }
mkdir -p audit_logs
exec 9>audit_logs/v63_gpu3.lock
flock -n 9 || { echo 'Another V63 launcher is active; no duplicate launch.' >&2; exit 1; }
script=$(mktemp ./TEXT_train_v63_fix1_XXXXXXXX.py)
helper=$(mktemp ./TEXT_v63_helper_XXXXXXXX.py)
git show 7dcd0445d2a7054d122d13192f71e2a0f3ced8b3:TEXT_train_v63_fix1.py > "$script"
git show 9ba849f1a41b881c396b0bbc8566d087241f1caf:TEXT_v59a_history_helper.py > "$helper"
test -s "$script" && test -s "$helper"
printf '%s  %s\n' 3f35f34fe5b7ac61cdf492a4987f2481c367c7357ade44d483ec53b28ca50207 "$script" 1e3a5b98ac7a95d5e0db55fe1a2ff3bfcc986948c4a2625e52a0dd0f107e6efc "$helper" | sha256sum -c -
export V63_HELPER="$helper"
log=$(mktemp audit_logs/v63_fix1_terminal_XXXXXXXX.log)
echo "V63 Fix1 Seed18 physical GPU3; requested concurrency=$parallel; terminal log $log"
{
  python -u "$script" preflight
  if [[ "${V63_PREFLIGHT_ONLY:-0}" == 1 ]]; then exit 0; fi
  nvidia-smi -i 3 --query-gpu=index,name,memory.free,memory.total --format=csv
  free=$(nvidia-smi -i 3 --query-gpu=memory.free --format=csv,noheader,nounits)
  [[ "$free" -ge 12000 ]] || { echo "Insufficient GPU3 free memory for safe smoke: $free MiB"; exit 1; }
  python -u "$script" run --parallel "$parallel"
} 2>&1 | tee "$log"

#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
[[ "$(git rev-parse HEAD)" == 5a17ae9ed747d1444373bd5d9195d82bb3a0ad14 ]] || { echo 'V62A requires unchanged V28 runtime HEAD; no checkout performed.' >&2; exit 1; }
export PYTHONHASHSEED=18 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_DEVICE_ORDER=PCI_BUS_ID
unset CUDA_VISIBLE_DEVICES
mkdir -p audit_logs
exec 9>audit_logs/v62a_gpu3.lock
flock -n 9 || { echo 'V62A already active; no duplicate launch.' >&2; exit 1; }
script=$(mktemp ./TEXT_probe_v62a_fix1_XXXXXXXX.py)
helper=$(mktemp ./TEXT_v62a_helper_XXXXXXXX.py)
git show bf8076179559534dfae9cdcce05a186fb2ba3754:TEXT_probe_v62a_fix1.py > "$script"
git show 9ba849f1a41b881c396b0bbc8566d087241f1caf:TEXT_v59a_history_helper.py > "$helper"
test -s "$script" && test -s "$helper"
printf '%s  %s\n' d677ffa0ad99d32e49fdeb37d2163e567ea0493ade36bd8f05d5c605c9349775 "$script" 1e3a5b98ac7a95d5e0db55fe1a2ff3bfcc986948c4a2625e52a0dd0f107e6efc "$helper" | sha256sum -c -
export V62_HELPER="$helper"
log=$(mktemp audit_logs/v62a_fix1_terminal_XXXXXXXX.log)
echo "V62A FIX1 frozen inference physical GPU3 (serial), CPU ridge probes; terminal log $log"
{
  python -u "$script" preflight
  if [[ "${V62_PREFLIGHT_ONLY:-0}" == 1 ]]; then exit 0; fi
  nvidia-smi -i 3 --query-gpu=index,name,memory.free,memory.total --format=csv
  free=$(nvidia-smi -i 3 --query-gpu=memory.free --format=csv,noheader,nounits)
  [[ "$free" -ge 10000 ]] || { echo "V62A requires 10000 MiB free on physical GPU3; currently $free MiB" >&2; exit 1; }
  python -u "$script" run
} 2>&1 | tee "$log"

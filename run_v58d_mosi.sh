#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
[[ "$(git rev-parse HEAD)" == 5a17ae9ed747d1444373bd5d9195d82bb3a0ad14 ]] || { echo 'V58D requires unchanged V28 runtime; no checkout performed.' >&2; exit 1; }
export PYTHONHASHSEED=18 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_DEVICE_ORDER=PCI_BUS_ID
unset CUDA_VISIBLE_DEVICES
helper=$(mktemp ./TEXT_v58d_helper_XXXXXXXX.py)
cscript=$(mktemp ./TEXT_v58d_v58c_XXXXXXXX.py)
script=$(mktemp ./TEXT_probe_v58d_XXXXXXXX.py)
git show d1f9d4fa993ca1187668f10ce2583f3c0ca1e051:TEXT_train_v58b.py > "$helper"
git show f2a57b89fa56feaa20e82d1b33c4b2388ba29b48:TEXT_probe_v58c.py > "$cscript"
git show 1965ddce6c26982437d613701c3c46b6b488367f:TEXT_probe_v58d.py > "$script"
test -s "$helper" && test -s "$cscript" && test -s "$script"
printf '%s  %s\n' 1e3a5b98ac7a95d5e0db55fe1a2ff3bfcc986948c4a2625e52a0dd0f107e6efc "$helper" 8cb66c31b549c4d7eacf8d5dd1928ecd4df95aef18c946cfa4df92fe885df50f "$cscript" ca1c39529fb67f244ad1b240f6449f121f30aaeb0fb03db6b764c2419639fc2c "$script" | sha256sum -c -
export V58C_V58B_SOURCE="$(realpath "$helper")" V58D_V58C_SOURCE="$(realpath "$cscript")"
mkdir -p audit_logs
log=$(mktemp audit_logs/v58d_terminal_XXXXXXXX.log)
echo "V58D CPU only, cached prediction action-risk screening; terminal log $log"
python -u "$script" run 2>&1 | tee "$log"

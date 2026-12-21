#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
[[ "$(git rev-parse HEAD)" == 5a17ae9ed747d1444373bd5d9195d82bb3a0ad14 ]] || { echo 'V57B requires unchanged V28 runtime; no checkout performed.' >&2; exit 1; }
export PYTHONHASHSEED=18 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_DEVICE_ORDER=PCI_BUS_ID
unset CUDA_VISIBLE_DEVICES
printf '%s  %s\n' ed7944511f670178f5f8b5642dc4a48bbc3478797ee20afcc2ab6f69a05a0d96 TEXT_probe_v38a.py | sha256sum -c -
script=$(mktemp ./TEXT_train_v57b_XXXXXXXX.py)
git show 86743b2baade1d3d07edc3710bf779b1ab78477e:TEXT_train_v57b.py > "$script"
test -s "$script"
printf '%s  %s\n' 3f92e3b7d8b154e80f3a32e6a638bef67872480b6e00d0167fe49d82592baa0c "$script" | sha256sum -c -
mkdir -p audit_logs
log=$(mktemp audit_logs/v57b_terminal_XXXXXXXX.log)
echo "V57B Seed18, GPU 3 only, log $log"
{
  python - <<'PY'
import torch,sys
if torch.cuda.device_count()<=3:
    sys.exit("GPU 3 unavailable")
free,_=torch.cuda.mem_get_info(3)
mb=free//1024**2
print("GPU 3 free MiB",mb)
if mb<15000:
    sys.exit("GPU 3 requires 15000 MiB free at start")
PY
  python -u "$script" self-test &&
  python -u "$script" preflight &&
  python -u "$script" run --gpus 3
} 2>&1 | tee "$log"

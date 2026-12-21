#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
[[ "$(git rev-parse HEAD)" == 5a17ae9ed747d1444373bd5d9195d82bb3a0ad14 ]] || { echo 'V57A requires unchanged V28 runtime' >&2; exit 1; }
export PYTHONHASHSEED=18 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_DEVICE_ORDER=PCI_BUS_ID
unset CUDA_VISIBLE_DEVICES
printf '%s  %s\n' ed7944511f670178f5f8b5642dc4a48bbc3478797ee20afcc2ab6f69a05a0d96 TEXT_probe_v38a.py | sha256sum -c -
pilot=$(mktemp ./TEXT_v56_pilot_XXXXXXXX.py)
git show 543b9fddf227b344e40d8b33c98a5e2027c7fa5e:TEXT_train_v56.py > "$pilot"
printf '%s  %s\n' 704ec56a8010c7d4d11051bc5b0ca245550419131483214c64f9224a13876a30 "$pilot" | sha256sum -c -
export V56_SEED18_SCRIPT="$(realpath "$pilot")"
confirm=$(mktemp ./TEXT_v56c_locked_XXXXXXXX.py)
git show 652b5fd1c058dd6043174f29a066ae4a32735a74:TEXT_train_v56_confirm.py > "$confirm"
printf '%s  %s\n' 6c59cb4ce3371593639401daa4c9bafb155378241724e66151809ec221823af7 "$confirm" | sha256sum -c -
export V56C_SCRIPT="$(realpath "$confirm")"
script=$(mktemp ./TEXT_probe_v57a_XXXXXXXX.py)
git show e469166d3cb002a4c54b2646f8d4e55bd82370dc:TEXT_probe_v57a.py > "$script"
printf '%s  %s\n' 8c6ec95c7eed5148c0720755b23f298c9f258a478ce6d5552098ed3ed2aed002 "$script" | sha256sum -c -
GPU=$(python - <<'PY'
import torch,sys
cards=[]
for i in range(torch.cuda.device_count()):
    free,_=torch.cuda.mem_get_info(i)
    mb=free//1024**2
    print(f"GPU {i}: {mb} MiB free",file=sys.stderr)
    cards.append((mb,i))
if not cards or max(cards)[0]<10000:
    sys.exit("No GPU with 10000 MiB free; wait for an available GPU")
print(max(cards)[1])
PY
)
mkdir -p audit_logs
log=$(mktemp audit_logs/v57a_terminal_XXXXXXXX.log)
echo "V57A read-only inference, GPU $GPU, log $log"
{
  python -u "$script" --self-test &&
  python -u "$script" --device "$GPU"
} 2>&1 | tee "$log"

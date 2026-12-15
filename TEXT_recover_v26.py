"""V26 recovery only: preserve original HEAD/manifest/checkpoints, exact replay.
Run with cmdpad and original V26 commit checked out. No training or original Test.
"""
import os
os.environ["PYTHONHASHSEED"]="18"
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
os.environ.pop("CUDA_VISIBLE_DEVICES",None)
import sys, subprocess, tarfile, hashlib, json
from pathlib import Path
from types import SimpleNamespace
import TEXT_train_v26 as v

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"audit_outputs/v26_mosi_eaca_summary_factorial"
LOG=ROOT/"audit_logs/v26"
REC=ROOT/"audit_logs/v26_recovery"
ARCHIVE=ROOT/"TEXT_v26_mosi_eaca_summary_factorial_results.tar.gz"
HEAD="6276bc942d1005681e143400ab360bafb94b1fc1"
PINS={"locked_manifest.json":"c4287aafa9c5bdbebc08b102a1ae09210e58536b3cda42c41e3149d844b1b98d",
"training_lock.json":"f7b663b1fca4d49ad1c4c89b337980ea7cacf039c66aae49880d57646f054264"}

def check():
    v.require(v.v15.head()==HEAD,"Keep original V26 HEAD; do not switch to recovery commit")
    v.require(not subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],text=True).strip(),"Tracked files changed")
    for k,h in PINS.items(): v.require(v.sha256(OUT/k)==h,"Pinned artifact changed: "+k)
    l=v.manifest(OUT); v.locked(OUT)
    return l

def worker(stage,job,gpu):
    check()
    original=v.v25.load_weights
    def load(*args,**kwargs):
        model=original(*args,**kwargs)
        # Training-time evaluation used eval() + no_grad(), NOT parameter freezing.
        # Keep the same requires_grad flags for all trainable tensors.
        model.requires_grad_(True)
        v.require(sum(p.numel() for p in model.parameters() if p.requires_grad)==v.v15.PARAMS,"Unexpected parameter count")
        v.require(not model.training,"Model not in eval mode")
        print("V26_RECOVERY_LOAD",job,"requires_grad=True; original state hash already verified",flush=True)
        return model
    v.v25.load_weights=load
    try:
        v.score(SimpleNamespace(out=str(OUT),job=job,device=int(gpu)),outer=(stage=="score"))
    finally:
        v.v25.load_weights=original

def run():
    l=check()
    v.require(v.torch.cuda.is_available() and v.torch.cuda.device_count()==4,"Expected four visible GPUs")
    v.require(not ARCHIVE.exists(),"Final archive already exists")
    # Archive inspected here contained zero replay reports and no release/Outer.
    for name in ("release.json","report.json","summary.csv"):
        v.require(not (OUT/name).exists(),"Existing evaluation artifact: "+name)
    for j in v.JOBS:
        d=OUT/"jobs"/j
        for name in ("replay.json","outer_report.json","single_outer.npz","smooth5_outer.npz"):
            v.require(not (d/name).exists(),"Existing evaluation artifact: "+j+"/"+name)
        v.verify(OUT,l,j)
    REC.mkdir(parents=True,exist_ok=False)
    v.atomic(REC/"recovery.json",dict(protocol="V26 evaluation-path recovery; no training changes",
        original_head=HEAD,pins=PINS,script_sha256=v.sha256(Path(__file__)),
        change="Restore requires_grad=True after verified checkpoint load, use original eval plus no_grad",
        tolerance="max_abs == 0; unchanged",selection_rules=list(v.RULES),
        outer_allowed_only_after_all_12_replays=True,original_test_release=False))
    def phase(stage,variant):
        ps=[]
        for gpu,j in enumerate(v.SEEDS,1):
            job=variant+"_"+j; path=REC/(stage+"_"+job+".log")
            f=path.open("w")
            try:
                p=subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),stage,job,str(gpu)],stdout=f,stderr=subprocess.STDOUT)
            finally:
                f.close()
            ps.append((p,path)); print("START:",stage,job,"GPU",gpu,flush=True)
        bad=[]
        for p,path in ps:
            if p.wait()!=0: bad.append(path)
        if bad:
            for path in bad: print("FAILED:",path,"\n"+"\n".join(path.read_text(errors="replace").splitlines()[-40:]),flush=True)
            raise RuntimeError("STOP_SAFE_V26_RECOVERY_PHASE_FAILED "+stage+" "+variant)
    for m in v.VARIANTS: phase("replay",m)
    v.replay_hashes(OUT)  # requires exact zero for every checkpoint
    v.release(SimpleNamespace(out=str(OUT)))
    for m in v.VARIANTS: phase("score",m)
    v.merge(SimpleNamespace(out=str(OUT)))
    r=v.read(OUT/"report.json")
    v.require(r["status"]=="complete" and r["original_test_release"] is False,"Report invalid")
    v.atomic(REC/"complete.json",dict(status="complete",report_sha256=v.sha256(OUT/"report.json"),
        release_sha256=v.sha256(OUT/"release.json"),replays=v.replay_hashes(OUT)))
    tmp=Path(str(ARCHIVE)+".tmp")
    with tarfile.open(tmp,"w:gz") as t:
        def filt(info):
            return None if info.name.endswith((".pth",".tmp")) else info
        for d in (OUT,LOG,REC): t.add(d,arcname=str(d.relative_to(ROOT)),filter=filt)
    with tarfile.open(tmp,"r:gz") as t:
        v.require(str((OUT/"report.json").relative_to(ROOT)) in t.getnames(),"Archive missing report")
    tmp.rename(ARCHIVE)
    print("V26_ARCHIVE_CHECK_PASS",ARCHIVE,flush=True)
    print("========== V26 RECOVERY FINISHED ==========",flush=True)

if __name__=="__main__":
    os.chdir(ROOT)
    v.require(os.environ.get("PYTHONHASHSEED")=="18","Set PYTHONHASHSEED before launching Python")
    if len(sys.argv)==1: run()
    elif len(sys.argv)==4 and sys.argv[1] in ("replay","score"): worker(*sys.argv[1:])
    else: raise SystemExit("Usage: python TEXT_recover_v26.py")

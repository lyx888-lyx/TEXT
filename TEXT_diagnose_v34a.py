"""V34A: fixed visual-clue cross-attention attenuation, full-Train V28 weights.
One candidate vs native, Original Valid only, no training, no Test scoring.
Keep V28 tracked HEAD; copy only this script from the V34A branch.
"""
import argparse, os, sys, subprocess, tarfile, time
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import torch
import TEXT_eval_v281 as lock
import TEXT_train_v28 as v

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"audit_outputs/v34a_visual_clue_attenuation"
LOG=ROOT/"audit_logs/v34a"
ARCHIVE=ROOT/"TEXT_v34a_visual_clue_attenuation_results.tar.gz"
V33=ROOT/"audit_outputs/v33_modality_diagnostic/report.json"
V33_SHA="bbd8c24208b76da134e192f19d7adf56e7929612e6dfc5ea34db248bd4470d6c"
HELPER_BLOB="59754731d53ee650336284f83cb1beb5912c0647"
JOBS=tuple(lock.JOBS)
BASE="native"
CAND="visual_clue_update_half"
METRICS=("MAE_exact","Corr","Mult_acc_7","Mult_acc_5","Has0_acc_2","Has0_F1_score","Non0_acc_2","Non0_F1_score")
SPEC=dict(protocol="V34A fixed visual clue attenuation on V28 original Valid",model="v3.4a reverse alignment + Shared Query + PBR",
    reference=BASE,candidate=CAND,checkpoints=lock.CHOICES,visual_scale=.5,audio_scale=1.,
    hook="corss_fusion_visual.CrossTransformerEncoder.layers[0][0] output before residual addition",
    split="original Valid",n=229,groups=10,optimizer_steps=0,original_test_release=False,
    historical_v33_case="raw_update_v_half (historical name; actually clue update on reverse alignment)",
    gate=dict(min_average_mae_gain=.003,min_positive_seed_count=2,all_other_seven_mean_metrics_nondecrease=True))
LIMITS=[
 "Frozen one-candidate screen only; no new training; no formal Test score.",
 "Original Valid is reused, including checkpoint selection; not independent confirmation.",
 "V33 visual-only intervention was an exploratory Outer contrast, not the preselected successful candidate.",
 "V33's raw_update name is misleading: v3.4a uses explanation K/V and raw-modality Q, so this scales only the projected visual explanation attention update before adding it to raw visual target.",
 "All three seeds use the same validation samples; their metrics are averaged, not ensembled.",
 "Original Test has been previously inspected; this run neither scores nor uses Test for selection.",
 "Even a passing screen is not automatic Test authorization or a claim of paper improvement."
]
require,read,atomic,sha=v.require,v.read,v.atomic,v.sha256

def check():
    require(subprocess.check_output(["git","hash-object",str(ROOT/"TEXT_eval_v281.py")],text=True).strip()==HELPER_BLOB,"V28.1 helper changed")
    require(sha(V33)==V33_SHA,"V33 report changed")
    r=read(V33)
    require(r["status"]=="complete" and r["original_test_release"] is False and r["original_valid_access"] is False
        and r["selected_case"]=="raw_update_av_half"
        and r["decision"]=="STOP_SAFE_V33_FIXED_ATTENUATION_NOT_CONFIRMED","V33 historical binding")
    return lock.check()

@contextmanager
def attenuation(model):
    require(model.alignment=="reverse","v3.4a reverse alignment required")
    a=model.corss_fusion_audio.CrossTransformerEncoder.layers
    z=model.corss_fusion_visual.CrossTransformerEncoder.layers
    require(len(a)==len(z)==1 and not model.training,"Unexpected model depth or training mode")
    pre=z[0][0]
    calls=[]
    def scale(mod,args,p):
        require(p.ndim==3 and tuple(p.shape[1:])==(51,128) and bool(torch.isfinite(p).all()),"Cross attention shape/finite")
        calls.append(int(p.shape[0]))
        return p*.5
    h=pre.register_forward_hook(scale)
    try: yield calls
    finally: h.remove()

def screen(rows):
    stats={c:{k:dict(mean=float(np.mean([r[c][k] for r in rows])),sd=float(np.std([r[c][k] for r in rows],ddof=1))) for k in METRICS} for c in (BASE,CAND)}
    delta={k:(stats[BASE][k]["mean"]-stats[CAND][k]["mean"]) if k=="MAE_exact"
             else (stats[CAND][k]["mean"]-stats[BASE][k]["mean"]) for k in METRICS}
    d=[r[BASE]["MAE_exact"]-r[CAND]["MAE_exact"] for r in rows]
    checks=dict(mae_gain=delta["MAE_exact"]>=SPEC["gate"]["min_average_mae_gain"],
        positive_seed_count=sum(x>0. for x in d)>=SPEC["gate"]["min_positive_seed_count"],
        **{k+"_nondecrease":delta[k]>=-1e-12 for k in METRICS if k!="MAE_exact"})
    return dict(summary=stats,gains_positive_is_better=delta,seed_mae_gains=dict(zip(JOBS,d)),
        checks=checks,passed=all(checks.values()))

def self_test():
    from types import SimpleNamespace
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.alignment="reverse"
            self.a=torch.nn.Identity(); self.z=torch.nn.Identity()
            self.corss_fusion_audio=SimpleNamespace(CrossTransformerEncoder=SimpleNamespace(layers=[[self.a]]))
            self.corss_fusion_visual=SimpleNamespace(CrossTransformerEncoder=SimpleNamespace(layers=[[self.z]]))
    m=Toy().eval(); x=torch.arange(2*51*128,dtype=torch.float32).reshape(2,51,128)
    with attenuation(m) as calls:
        require(torch.equal(m.z(x),x*.5) and torch.equal(m.a(x),x),"Visual-only scaling")
        require(calls==[2],"Hook call count")
    require(torch.equal(m.z(x),x),"Hook removal")
    try:
        with attenuation(m): raise ValueError("test")
    except ValueError: pass
    require(torch.equal(m.z(x),x),"Exception hook removal")
    b={k:.7 for k in METRICS}; c=dict(b,MAE_exact=.695)
    require(screen([{BASE:b,CAND:c}]*3)["passed"],"Positive screen")
    require(not screen([{BASE:b,CAND:dict(c,Non0_acc_2=.69)}]*3)["passed"],"Binary screen")
    require(not screen([{BASE:b,CAND:dict(c,MAE_exact=.698)}]*3)["passed"],"MAE screen")
    print("V34A_CPU_SELF_TEST_PASS",flush=True)

def worker(j,gpu):
    l=check(); d=OUT/"jobs"/j
    require(d.is_dir() and not (d/"report.json").exists(),"Job output exists")
    ma,model,state,replay=lock.prepare_model(l,j,gpu)
    _,_,x,y,ids,g,info=v.load_train_valid(ma)
    require(info==l["splits"] and len(y)==229 and len(set(g))==10,"Valid binding")
    require(model.alignment=="reverse","Not v3.4a")
    with np.load(lock.TRAIN/"valid_predictions.npz",allow_pickle=False) as f:
        v.dual.paired(dict(ids=ids,groups=g,labels=y.numpy()),dict(ids=f["ids"],groups=f["groups"],labels=f["labels"]))
        archived=f["shared_pbr_"+str(lock.JOBS[j])+"_mae"]
    with v.v25.patch(model,"shared"):
        native_m,native=v.evaluate(model,x,y,ma)
        require(np.array_equal(native,archived) and native_m==replay["metrics"],"Native exact parity")
        with attenuation(model) as calls: candidate_m,candidate=v.evaluate(model,x,y,ma)
        require(len(calls)>0 and sum(calls)==len(y),"Visual attention hook not called once per sample")
        restored_m,restored=v.evaluate(model,x,y,ma)
    require(np.array_equal(native,restored) and restored_m==native_m and v.det.full_state(model)==state,"Restoration failed")
    require(candidate.shape==native.shape==(len(y),) and np.isfinite(candidate).all(),"Invalid predictions")
    path=d/"valid_predictions.npz"
    np.savez_compressed(path,labels=y.numpy(),ids=ids,groups=g,**{BASE:native,CAND:candidate})
    atomic(d/"report.json",dict(job=j,seed=lock.JOBS[j],choice=lock.CHOICES[j],spec=SPEC,
        script_sha256=sha(Path(__file__)),predictions_sha256=sha(path),fresh_replay=replay,
        native_parity=True,restored_parity=True,state_unchanged=True,hook_samples=sum(calls),
        mean_abs_change=float(np.abs(candidate.astype(float)-native).mean()),
        metrics={BASE:native_m,CAND:candidate_m}))
    print("V34A_JOB_COMPLETE",j,native_m,candidate_m,flush=True)

def merge():
    l=check(); rows=[]; all_arrays={}; ref=None; pins={}; ds=[]
    s=l["splits"]["valid"]
    with np.load(lock.TRAIN/"valid_predictions.npz",allow_pickle=False) as f:
        archived={j:f["shared_pbr_"+str(lock.JOBS[j])+"_mae"] for j in JOBS}
    for j in JOBS:
        d=OUT/"jobs"/j; p=d/"valid_predictions.npz"; r=read(d/"report.json")
        require(r["job"]==j and r["choice"]==lock.CHOICES[j] and r["spec"]==SPEC and r["script_sha256"]==sha(Path(__file__)),"Job binding")
        require(all(r[k] is True for k in ("native_parity","restored_parity","state_unchanged")) and r["fresh_replay"]["max_abs"]==0. and r["hook_samples"]==229,"Replay binding")
        require(sha(p)==r["predictions_sha256"],"Prediction hash")
        with np.load(p,allow_pickle=False) as f: z={k:f[k] for k in f.files}
        require(z["ids"].tolist()==s["ids"] and z["groups"].tolist()==s["groups"]
            and v.det.array_hash(z["labels"])==s["labels_sha256"],"Split binding")
        require(np.array_equal(z[BASE],archived[j]),"Archived native parity")
        if ref is None: ref=z
        else: v.dual.paired(ref,z)
        for c in (BASE,CAND):
            require(v.v15.both_metrics(z[c],z["labels"])==r["metrics"][c],"Metric binding")
            all_arrays[j+"_"+c]=z[c]
        rows.append(r["metrics"]); pins[j]=sha(d/"report.json")
        y=z["labels"].astype(float)
        ds.append(np.abs(z[BASE].astype(float)-y)-np.abs(z[CAND].astype(float)-y))
    q=screen(rows); q["by_seed"]=dict(zip(JOBS,rows))
    d=np.stack(ds).mean(0); q["conditional_video_ci"]=v.v15.v7.interval(d,ref["groups"])
    p=OUT/"valid_predictions.npz"
    np.savez_compressed(p,ids=ref["ids"],labels=ref["labels"],groups=ref["groups"],**all_arrays)
    decision="V34A_VALID_SCREEN_PASS_CONFIRMATION_REQUIRED" if q["passed"] else "STOP_SAFE_V34A_VALID_SCREEN_FAILED"
    atomic(OUT/"report.json",dict(status="complete",spec=SPEC,limitations=LIMITS,v28_pins=lock.PINS,
        v33_report_sha256=V33_SHA,script_sha256=sha(Path(__file__)),job_reports=pins,
        valid_predictions_sha256=sha(p),screen=q,original_test_release=False,optimizer_steps=0,decision=decision))
    print(decision,q,flush=True)

def pack(path):
    tmp=Path(str(path)+".tmp"); require(not path.exists() and not tmp.exists(),"Archive exists")
    with tarfile.open(tmp,"w:gz") as t:
        for d in (OUT,LOG):
            if d.exists(): t.add(d,arcname=str(d.relative_to(ROOT)),filter=lambda i:None if i.name.endswith((".pth",".tmp")) else i)
        t.add(Path(__file__),arcname=Path(__file__).name)
    with tarfile.open(tmp,"r:gz") as t:
        if path==ARCHIVE: require(str((OUT/"report.json").relative_to(ROOT)) in t.getnames(),"Archive missing report")
    tmp.rename(path)

def run(gpus):
    self_test(); check()
    require(torch.cuda.is_available() and len(gpus)>0 and len(set(gpus))==len(gpus) and all(0<=i<torch.cuda.device_count() for i in gpus),"Invalid GPUs")
    require(not any(p.exists() for p in (OUT,LOG,ARCHIVE,Path(str(ARCHIVE)+".tmp"))),"Existing V34A output; preserve it")
    OUT.mkdir(parents=True); LOG.mkdir(parents=True)
    try:
        atomic(OUT/"protocol.json",dict(spec=SPEC,limitations=LIMITS,v28_pins=lock.PINS,v33_report_sha256=V33_SHA,
            script_sha256=sha(Path(__file__)),gpus=gpus))
        for start in range(0,len(JOBS),len(gpus)):
            ps=[]
            for j,gpu in zip(JOBS[start:start+len(gpus)],gpus):
                (OUT/"jobs"/j).mkdir(parents=True); path=LOG/(j+".log")
                with path.open("w") as f:
                    p=subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),"worker","--job",j,"--device",str(gpu)],stdout=f,stderr=subprocess.STDOUT)
                ps.append((p,path)); print("START V34A",j,"GPU",gpu,flush=True)
            failed=[]
            for p,path in ps:
                if p.wait()!=0: failed.append(path)
            for path in failed: print("FAILED",path,"\n"+"\n".join(path.read_text(errors="replace").splitlines()[-50:]),flush=True)
            require(not failed,"STOP_SAFE_V34A_WORKER_FAILED")
        merge(); pack(ARCHIVE); print("V34A_ARCHIVE_CHECK_PASS",ARCHIVE,flush=True)
    except Exception:
        p=ROOT/("TEXT_v34a_failed_"+time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid())+".tar.gz")
        try: pack(p); print("Failure archive",p,flush=True)
        except Exception as e: print("Failure archive error",e,flush=True)
        raise

def main():
    os.chdir(ROOT)
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test")
    q=sub.add_parser("run"); q.add_argument("--gpus",default="1,2,3")
    q=sub.add_parser("worker"); q.add_argument("--job",choices=JOBS,required=True); q.add_argument("--device",type=int,required=True)
    a=p.parse_args()
    if a.mode=="self-test": self_test()
    elif a.mode=="run": run([int(x) for x in a.gpus.split(",")])
    else: worker(a.job,a.device)
if __name__=="__main__": main()

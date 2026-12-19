"""V44 MOSI: test complete visual-clue contextual encoding, fixed 50 downstream slots.
Frozen V27 weights, development D/E only. No training / official Valid / Test.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import hashlib
import importlib.util
import pickle
import subprocess
import sys
import tarfile
import time
from contextlib import contextmanager
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
V43_SHA = "15c348e5fd4f0e03a7da1963867053f38bf3588b844afb6e5923f6a64110f3cf"
ARMS = ("native", "masked_tail", "sep_only", "reverse_tail", "complete_context")
SPEC = dict(version="44.1", arms=list(ARMS), train=False, official_valid=False, official_test=False,
    support="contiguous binary BERT attention mask, CLS=101, exactly one valid SEP=102 at final active position >=50; at least two real tail tokens",
    intervention="visual clue only; full BERT context then retain original first 50 outputs; no new parameters",
    controls="same-width masked tail; SEP at prefix position 49; reverse actual tail words keeping final SEP",
    gate="complete_context only; D/E Selection and Outer mean MAE improve vs native, masked_tail, sep_only; Outer mean gain >=0.003, >=2 seeds improve, other seven historical metrics and standard F1 nondecrease; both Selection and Outer pooled classification nondecrease; reverse_tail descriptive, not a candidate",
    note="D/E repeatedly reviewed: retrospective development; a pass is not formal performance evidence")

def req(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1<<20), b""):
            h.update(block)
    return h.hexdigest()

def variants(raw):
    """Never use labels. Validate stored BERT sequences rather than infer missing content."""
    a = np.asarray(raw)
    req(a.ndim == 3 and a.shape[1] == 3 and 50 < a.shape[2] <= 512, "BERT input shape")
    req(np.isfinite(a).all() and np.array_equal(a, np.rint(a)), "Token values")
    req(np.isin(a[:, 1, :], [0, 1]).all(), "Attention mask values")
    a = a.astype(np.float32, copy=True)
    n = a[:, 1].sum(1).astype(int)
    active = a[:, 1] == 1
    pos = np.arange(a.shape[2])
    is_sep = (a[:, 0] == 102) & active
    clipped = active[:, 50:].any(1)
    safe = (n >= 53) & (a[:, 0, 0] == 101) & (active == (pos[None, :] < n[:, None])).all(1)
    safe &= (is_sep.sum(1) == 1) & is_sep[np.arange(len(n)), np.maximum(n-1,0)]
    safe &= ~(is_sep[:, :50].any(1))
    ok = clipped & safe
    # Controls use the exact same eligible rows and retain all original prefix tokens except SEP-only.
    masked = a.copy(); masked[:, :, 50:] = 0
    sep = a[:, :, :50].copy()
    rev = a.copy()
    for i in np.flatnonzero(ok):
        sep[i, :, 49] = a[i, :, n[i]-1]
        rev[i, :, 50:n[i]-1] = a[i, :, 50:n[i]-1][:, ::-1]
    return ok, clipped, dict(masked_tail=masked, sep_only=sep, reverse_tail=rev, complete_context=a)

def self_test():
    a = np.zeros((5,3,64), np.float32)
    for i,n in enumerate((55,50,51,60,55)):
        a[i,0,:n] = np.arange(n)+200
        a[i,0,0] = 101; a[i,0,n-1] = 102; a[i,1,:n] = 1
    a[3,1,12] = 0  # broken mask
    a[4,0,20] = 102  # extra SEP
    ok, clip, z = variants(a)
    req(ok.tolist() == [True,False,False,False,False], "Support test")
    req(clip.tolist() == [True,False,True,True,True], "Clipping test")
    req(np.array_equal(z["complete_context"], a), "Full content")
    req(np.array_equal(z["masked_tail"][:,:,:50],a[:,:,:50]) and not z["masked_tail"][:,:,50:].any(), "Masked control")
    req(np.array_equal(z["reverse_tail"][0,:,50:54],a[0,:,50:54][:,::-1]) and z["reverse_tail"][0,0,54]==102,"Tail reversal")
    req(np.array_equal(z["sep_only"][0,:,:49],a[0,:,:49]) and z["sep_only"][0,0,49]==102,"SEP control")
    print("V44_NUMPY_SELF_TEST_PASS",flush=True)

def runtime():
    global q, torch
    import torch
    path=Path(os.environ["V44_V43_SOURCE"]).resolve()
    req(path.parent==ROOT and sha(path)==V43_SHA,"V43 helper fingerprint")
    mod=importlib.util.spec_from_file_location("_v44_v43_helper",path)
    q=importlib.util.module_from_spec(mod); mod.loader.exec_module(q); q.runtime()

def data_catalog(data):
    req(sha(data)==q.v15.DATA_SHA,"Dataset fingerprint")
    with open(data,"rb") as f:
        train=pickle.load(f)["train"]
    ids=np.asarray([str(x) for x in train["id"]])
    w,_=q.catalog()
    req(np.array_equal(ids,w["ids"]),"Train ID order")
    ok,clip,arms=variants(train["visual_clue_bert"])
    req(np.array_equal(clip,w["visual_clue_bert_clipped_active"]>0) and int(clip.sum())==861,"Clipping audit mismatch")
    # Verify model positional capacity in worker before forward.
    req(ok.sum()>0,"No safe clipped visual clues")
    return ids,ok,clip,arms

def manifest():
    q.prev.preserve_check()
    m=q.manifest_record()
    data=q.read(q.PRIOR/"D/locked_manifest.json")["data"]
    ids,ok,clip,arms=data_catalog(data)
    counts={}
    for f in q.FOLDS:
        ix={k:i for i,k in enumerate(ids)}
        fold=m["refs"][f+"_s18a"]["fold"]
        for st in ("selection","outer"):
            sel=[ix[k] for k in fold["ids"][st]]
            counts[f+"_"+st]=dict(total=len(sel),clipped=int(clip[sel].sum()),eligible=int(ok[sel].sum()))
            req(ok[sel].sum()>0,"No eligible "+f+" "+st)
    return dict(spec=SPEC,script=sha(__file__),helper=m,counts=counts,
        support=dict(total=len(ids),clipped=int(clip.sum()),eligible=int(ok.sum())),
        eligible_ids=ids[ok].tolist(), source=data)

@contextmanager
def patch_visual(model, arm, full_data, eligible):
    """Only the third BERT encoder input is changed. Keep original native calls and batch rows."""
    if arm=="native":
        yield
        return
    original=q.tr.make_batch
    encoder=model.bertmodel
    state={"batches":0,"visits":0,"eligible":0}
    def batch(data,y,ix,device):
        b,t=original(data,y,ix,device)
        ii=np.flatnonzero(eligible[ix])
        state.update(original_visual=b["visual_clue"], ii=ii,
            extra=torch.as_tensor(full_data[ix[ii]],device=device))
        state["batches"]+=1; state["eligible"]+=len(ii)
        return b,t
    def hook(mod,args,output):
        if args[0] is not state["original_visual"]:
            return None
        state["visits"]+=1
        ii=state["ii"]
        if not len(ii):
            return None
        # Calling forward directly avoids recursive forward hooks, with original no_grad semantics.
        extra=mod.forward(state["extra"])[:, :50, :]
        req(extra.shape==(len(ii),50,output.shape[-1]) and torch.isfinite(extra).all(),"Context output")
        out=output.clone()
        out[torch.as_tensor(ii,device=out.device)] = extra
        return out
    q.tr.make_batch=batch
    handle=encoder.register_forward_hook(hook)
    try:
        yield
        req(state["batches"]==state["visits"] and state["visits"]>0 and state["eligible"]==int(eligible.sum()),"Visual hook coverage")
    finally:
        handle.remove(); q.tr.make_batch=original

def locations(tag):
    global OUT,LOG,ARCHIVE
    req(tag.isascii() and tag.replace("_","").isalnum(),"Invalid run name")
    OUT=ROOT/"audit_outputs"/("v44_"+tag)
    LOG=ROOT/"audit_logs"/("v44_"+tag)
    ARCHIVE=ROOT/("TEXT_v44_"+tag+"_results.tar.gz")

def worker(job,device,stage):
    m=q.read(OUT/"manifest.json")
    req(m["script"]==sha(__file__) and m["spec"]==SPEC,"Manifest changed")
    if stage=="outer":
        req(q.read(OUT/"selection_lock.json")==record("selection"),"Selection lock")
    l,d,r,meta=q.reference(job)
    ref=q.JOBS[job]["ref"]
    req(meta==m["helper"]["refs"][job],"Historical reference changed")
    ma,full,ix,_=q.old.setup(l,ref,device)
    ids,ok,clip,arms=data_catalog(m["source"])
    req(np.array_equal(ids,full[2]) and np.array_equal(full[0]["visual_clue"].numpy(),arms["complete_context"][:,:,:50]),"Raw prefix mismatch")
    req(ids[ok].tolist()==m["eligible_ids"],"Support changed")
    x,y,ii,g=q.prev.source_part(q.old,full,ix,l,stage)
    index=ix[stage]; req(np.array_equal(ii,ids[index]),"Subset ID mismatch")
    active=ok[index]; clipped=clip[index]
    h=q.det.lines(d/"epoch_trace.jsonl"); best=r["best"]["single"]
    # V25 load_weights disables requires_grad. V27's strict replay and V43's
    # successful audit restore the original trainability flags before eval/no_grad.
    # This is NOT training and must not be replaced by inference_mode or relaxed equality.
    req(q.old.FOLD==q.JOBS[job]["fold"],"Fold configuration changed")
    req(ma.batch_size==64 and ma.seed==q.JOBS[job]["seed"],"Batch/seed mismatch")
    model=q.v25.load_weights(l,ref,ma,d,r,h,"single").requires_grad_(True)
    req(sum(p.numel() for p in model.parameters() if p.requires_grad)==q.v15.PARAMS,
        "Historical trainability mismatch")
    req(not model.training,"Expected evaluation mode")
    req(arms["complete_context"].shape[-1]<=model.bertmodel.model.config.max_position_embeddings,"BERT positional capacity")
    z=q.load_npz(d/("single_outer.npz" if stage=="outer" else "selection_epochs.npz"))
    q.dual.paired(z,dict(labels=y.numpy(),ids=ii,groups=g))
    expect=z["pred"] if stage=="outer" else z["pred"][best["epoch"]-1]
    preds={}
    metric=q.MetricsTop().getMetics("mosi")
    with q.old.patch(model,"shared_pbr"):
        for arm in ARMS+("native",):
            with patch_visual(model,arm,arms[arm][index] if arm!="native" else None,active):
                _,p,_=q.tr.evaluate(model,x,y,ma,metric)
            req(np.isfinite(p).all(),"Nonfinite prediction "+arm)
            if arm=="native":
                delta=np.abs(p.astype(np.float64)-expect.astype(np.float64))
                print("V44_NATIVE_REPLAY",stage,job,"fold",q.old.FOLD,
                    "epoch",best["epoch"],"max_abs",float(delta.max()),
                    "different_rows",int(np.count_nonzero(p!=expect)),
                    "trainable",q.v15.PARAMS,flush=True)
                req(np.array_equal(p,expect),"Native historical replay failed "+job)
            untouched=p[~active]; baseline=expect[~active]
            req(np.array_equal(untouched,baseline),
                "Unmodified sample drift "+job+" "+arm+" max_abs="+
                str(float(np.max(np.abs(untouched.astype(np.float64)-baseline.astype(np.float64)),initial=0.0))))
            preds[arm]=p
            print(stage,job,arm,"MAE",float(np.mean(abs(p.astype(float)-y.numpy()))),flush=True)
    req(q.det.full_state(model)==h[best["epoch"]-1]["full_state"],"Checkpoint state changed")
    path=OUT/(job+"_"+stage+".npz")
    req(not path.exists(),"Archive exists")
    q.save_npz(path,labels=y.numpy(),ids=ii,groups=g,eligible=active,clipped=clipped,**preds)
    q.atomic(path.with_suffix(".json"),dict(job=job,stage=stage,arrays=sha(path),manifest=sha(OUT/"manifest.json"),
        state_unchanged=True,native_exact=True,selection=sha(OUT/"selection_lock.json") if stage=="outer" else None))

def record(stage):
    manifest=q.read(OUT/"manifest.json")
    out={}
    for job in q.JOBS:
        path=OUT/(job+"_"+stage+".npz")
        meta=q.read(path.with_suffix(".json"))
        req(meta["job"]==job and meta["stage"]==stage and meta["arrays"]==sha(path)
            and meta["manifest"]==sha(OUT/"manifest.json") and meta["state_unchanged"] and meta["native_exact"],"Array binding")
        if stage=="outer":
            req(meta["selection"]==sha(OUT/"selection_lock.json"),"Outer lock")
        z=q.load_npz(path)
        req(np.array_equal(z["eligible"],np.isin(z["ids"],manifest["eligible_ids"])),"Saved support")
        for arm in ARMS:
            q.dual.check_array(dict(z,pred=z[arm]),manifest["helper"]["refs"][job],stage)
        out[job]=sha(path.with_suffix(".json"))
    return out

def phase(stage,gpus,tag):
    jobs=list(q.JOBS)
    for start in range(0,len(jobs),len(gpus)):
        ps=[]
        for j,gpu in zip(jobs[start:start+len(gpus)],gpus):
            p=LOG/(stage+"_"+j+".log")
            with p.open("x") as f:
                proc=subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),stage,"--tag",tag,"--job",j,"--device",str(gpu)],stdout=f,stderr=subprocess.STDOUT)
            ps.append((proc,p)); print("START",stage,j,"GPU",gpu,flush=True)
        failed=[p for proc,p in ps if proc.wait()!=0]
        for p in failed:
            print("FAILED",p,"\n"+"\n".join(p.read_text(errors="replace").splitlines()[-50:]),flush=True)
        req(not failed,"Worker failed "+stage)

def finish():
    stages={s:{j:q.load_npz(OUT/(j+"_"+s+".npz")) for j in q.JOBS} for s in ("selection","outer")}
    # Reuse V43 per-seed / D,E / DE scoring, historical comparison, and standard weighted F1.
    q.OUT=OUT
    v=q.summarize(stages,ARMS,"context")
    # V43 comparisons checks native under the historical name for non-overlap arms.
    hist=dict(v)
    for (st,f,arm,seed),value in v.items():
        if arm=="native":hist[st,f,"shared_pbr",seed]=value
    q.comparisons(hist,"complete_context","context")
    checks={}
    def score(st,f,arm,seed="mean"):
        return v[st,f,arm,seed]
    key="MAE_exact"; candidate="complete_context"
    for st in stages:
        for f in q.FOLDS:
            for arm in ("native","masked_tail","sep_only"):
                checks[st+"_"+f+"_vs_"+arm]=score(st,f,candidate)[key]<score(st,f,arm)[key]
        base=score(st,"DE","native"); s=score(st,"DE",candidate)
        checks[st+"_other_metrics"]=all(s[k]>=base[k]-1e-12 for k in q.METRICS[1:])
    base=score("outer","DE","native"); s=score("outer","DE",candidate)
    checks["outer_gain"]=base[key]-s[key]>=0.003
    checks["outer_seeds"]=sum(score("outer","DE","native",i)[key]>score("outer","DE",candidate,i)[key] for i in q.SEEDS.values())>=2
    rows=[]
    for st,jobs in stages.items():
        for j,z in jobs.items():
            y=z["labels"]; p=z["native"]
            for arm in ARMS[1:]:
                for name,mask in (("eligible",z["eligible"]),("other",~z["eligible"])):
                    if mask.any():
                        a=z[arm]; rows.append(dict(stage=st,job=j,variant=arm,group=name,n=int(mask.sum()),
                            pred_mean_abs=float(np.abs(a[mask].astype(float)-p[mask]).mean()),
                            mae_gain=float((abs(y[mask]-p[mask].astype(float))-abs(y[mask]-a[mask].astype(float))).mean())))
    q.write_csv(OUT/"effect_by_seed.csv",rows)
    return dict(checks=checks,passed=all(checks.values()),note="reverse_tail is descriptive; no candidate selection from controls")

def archive(path):
    req(not path.exists(),"Archive exists")
    tmp=Path(str(path)+".tmp")
    with tarfile.open(tmp,"w:gz") as t:
        for d in (OUT,LOG):
            if d.exists(): t.add(d,arcname=str(d.relative_to(ROOT)))
        t.add(__file__,arcname=Path(__file__).name)
    with tarfile.open(tmp,"r:gz") as t:
        req(bool(t.getnames()),"Empty archive")
    tmp.rename(path)

def run(gpus,tag):
    req(torch.cuda.is_available() and gpus and len(set(gpus))==len(gpus) and all(0<=i<torch.cuda.device_count() for i in gpus),"GPU list")
    req(not any(p.exists() for p in (OUT,LOG,ARCHIVE)),"Existing run")
    OUT.mkdir(parents=True); LOG.mkdir(parents=True)
    print("V44_RUN",OUT,"LOG",LOG,"RESULT",ARCHIVE,flush=True)
    try:
        m=manifest(); q.atomic(OUT/"manifest.json",m)
        print("V44_SUPPORT",m["support"],m["counts"],flush=True)
        phase("selection",gpus,tag); q.atomic(OUT/"selection_lock.json",record("selection"))
        phase("outer",gpus,tag); record("outer")
        result=finish()
        req(manifest()==m,"Historical files changed")
        decision="V44_CONTEXT_PASS_REVIEW_ONLY" if result["passed"] else "STOP_SAFE_V44_CONTEXT_SCREEN_FAILED"
        q.atomic(OUT/"report.json",dict(status="complete",spec=SPEC,decision=decision,result=result,files={p.name:sha(p) for p in OUT.glob("*.csv")}))
        archive(ARCHIVE);print(decision,ARCHIVE,flush=True)
    except Exception:
        import traceback
        (LOG/"failure.txt").write_text(traceback.format_exc())
        failed=ARCHIVE.with_name(ARCHIVE.name[:-7]+"_failed.tar.gz")
        try:
            archive(failed); print("V44_FAILURE_ARCHIVE",failed,flush=True)
        except Exception as exc: print("Failure packaging error",exc,flush=True)
        raise

def main():
    os.chdir(ROOT)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("self-test","preflight","run","selection","outer"))
    p.add_argument("--tag",default=time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid()))
    p.add_argument("--job");p.add_argument("--device",type=int);p.add_argument("--gpus",default="1,2,3")
    a=p.parse_args(); self_test()
    if a.stage=="self-test":return
    runtime();locations(a.tag)
    if a.stage=="preflight":
        m=manifest(); print("V44_PREFLIGHT_PASS",m["support"],m["counts"],flush=True)
    elif a.stage=="run":run([int(i) for i in a.gpus.split(",")],a.tag)
    else:
        req(a.job in q.JOBS and a.device is not None,"Worker arguments")
        worker(a.job,a.device,a.stage)

if __name__=="__main__":main()

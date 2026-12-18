"""V39: capacity-consistent training of the unchanged v3.4a Shared+PBR model.
Train-derived D/E, 3 fixed seeds, no original Valid/Test scoring.
Audit native noisy routing, then remove training-only overflow; identical inference.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse,csv,gc,sys,subprocess,tarfile,time,tempfile
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
import TEXT_probe_v38a as prev
import TEXT_train_v27 as old
from TEXT_train_v27 import (v25,v15,dual,tr,det,strict,seed_all,sha256,
    metric_dict,MetricsTop,require,read,atomic)

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"audit_outputs/v39_routing_capacity"
LOG=ROOT/"audit_logs/v39"
ARCHIVE=ROOT/"TEXT_v39_routing_capacity_results.tar.gz"
PRIOR=prev.PRIOR
HEAD=prev.HEAD
FOLDS=prev.FOLDS
SEEDS=prev.SEEDS
JOBS={j:dict(fold=f,ref=s,seed=SEEDS[s]) for j,(f,s) in prev.JOBS.items()}
EPOCHS=old.EPOCHS
NEW_CAP=6.
PREV_SHA="ed7944511f670178f5f8b5642dc4a48bbc3478797ee20afcc2ab6f69a05a0d96"
V381_SHA="13917042301ea2070e52232c3b90c90d7956a043c0d27a54d7fd31d9a1296cb1"
METRICS=("MAE_exact","Corr","Mult_acc_7","Mult_acc_5")+old.BINARY
MODES=("base","shared","base_pbr","shared_pbr","v39")
SPEC=dict(protocol="V39 noisy train-route capacity consistency, v34a Shared+PBR",
    original_capacity=1.,training_capacity=NEW_CAP,inference_capacity=6.,
    top_k=3,num_experts=5,loss=old.LOSS,lambda_pbr=1.,pbr_cap=.25,
    epochs=EPOCHS,batch_size=64,parameters=v15.PARAMS,jobs=JOBS,
    audit="historical single checkpoint, train mode, noisy router, one fixed shuffled fit pass, no gradients or updates",
    audit_gate="at least 2/3 seeds in EACH fold have >=5% dropped assignments and positive dropped routing mass",
    selection="earliest exact minimum Selection MAE; lock all six before Outer; strict replay",
    gate=dict(outer_mean_mae_gain=.003,each_fold_mae_gain_strict=True,min_positive_seeds=2,
      selection_mean_mae_gain_min=0.,other_seven_mean_nondecrease=True,acc5_or_acc7_strict=True),
    original_valid_access=False,original_test_access=False)
LIMITS=[
 "D/E are repeatedly inspected Train-derived development partitions. No original Valid or Test evaluation.",
 "Nothing in historical checkpoint or full-Train weight storage is overwritten or reused as initialization.",
 "The native audit is on trained historical weights under noisy train routing, not a reconstruction of every historical training step.",
 "Factor 6 is fixed to the original inference policy, not tuned. With unique top-k indices, capacity >= batch size prevents overflow.",
 "Changing capacity changes gradients and optimization; mechanistic audit alone does not establish metric improvement.",
 "Per-seed D/E pooled metrics concatenate disjoint video groups before computing metrics; three-seed mean is arithmetic mean of three individual metric rows, not a pooled seed ensemble.",
 "Pass permits separately designed full-Train/Valid confirmation; no automatic Test release.",
 "Historical Test benchmarks are reported separately, never used in this development gate.",
]

def context():
    require(sha256(ROOT/"TEXT_probe_v38a.py")==PREV_SHA,"V38A dependency changed")
    require(sha256(ROOT/"audit_outputs/v381_audio_evidence_identifiability/report.json")==V381_SHA,"V381 report changed")
    return prev.context()

def preserve_check():
    prev.preserve_check()

def reference(job):
    return prev.reference(job,context())

def manifest_record():
    h=context()
    refs={j:prev.reference(j,h)[3] for j in JOBS}
    require(not set(refs["D_s18a"]["fold"]["groups"]["outer"])&set(refs["E_s18a"]["fold"]["groups"]["outer"]),"Outer overlap")
    return dict(spec=SPEC,limitations=LIMITS,refs=refs,head=HEAD,script_sha256=sha256(__file__),
        previous_script_sha256=PREV_SHA,v381_report_sha256=V381_SHA,v28_weights=prev.V28_WEIGHTS)

def get_lock():
    l=read(OUT/"locked_manifest.json")
    require(l["head"]==HEAD and l["spec"]==SPEC and l["script_sha256"]==sha256(__file__) and l["previous_script_sha256"]==PREV_SHA,"Manifest changed")
    return l

def setup(job,gpu):
    l,d,r,meta=reference(job)
    require(meta==get_lock()["refs"][job],"Reference changed")
    c=JOBS[job]
    ma,full,ix,env=old.setup(l,c["ref"],gpu)
    require(ma.seed==c["seed"] and ma.batch_size==64,"Setup protocol")
    return l,ma,full,ix,env

def layers(model):
    found={n:m for n,m in model.named_modules() if isinstance(m,tr.Sample_SparseMoE)}
    require(found and all(m.num_experts==5 and m.top_k==3 for m in found.values()),"Unexpected MoE architecture")
    return found

@contextmanager
def capacity(model):
    ms=layers(model)
    require(all(m.capacity_factor==1. for m in ms.values()),"Native capacity")
    try:
        for m in ms.values(): m.capacity_factor=NEW_CAP
        yield
    finally:
        for m in ms.values(): m.capacity_factor=1.

def capacity_counts(indices,weights,sort_idx,factor,n_experts=5):
    # sort_idx comes from the actual device's torch.sort, matching original masking.
    ix=np.asarray(indices); w=np.asarray(weights,dtype=float); order=np.asarray(sort_idx)
    b,k=ix.shape
    require(w.shape==ix.shape and np.isfinite(w).all() and np.all(w>=0) and np.all(np.sort(ix,axis=1)[:,1:]!=np.sort(ix,axis=1)[:,:-1]),"Invalid routes")
    require(np.allclose(w.sum(1),1.,atol=1e-5,rtol=1e-5),"Router mass")
    cap=max(1,int((b*k/n_experts)*factor)); flat=ix.reshape(-1)
    require(np.array_equal(np.sort(order),np.arange(b*k)) and np.all(np.diff(flat[order])>=0),"Router order")
    keep=np.zeros(b*k,dtype=bool); counts=np.bincount(flat,minlength=n_experts)
    ptr=0
    for n in counts:
        keep[order[ptr:ptr+min(int(n),cap)]]=True
        ptr+=int(n)
    lost=~keep.reshape(b,k)
    return np.array([b*k,int(lost.sum()),float(w.sum()),float(w[lost].sum()),b,
        int(lost.any(1).sum()),int(lost.all(1).sum())],dtype=float)

def audit(job,gpu):
    l,ma,full,ix,env=setup(job,gpu)
    _,d,r,_=reference(job)
    h=det.lines(d/"epoch_trace.jsonl"); z=dual.load_npz(d/"selection_epochs.npz")
    b=r["best"]["single"]; ref=JOBS[job]["ref"]
    model=v25.load_weights(l,ref,ma,d,r,h,"single").requires_grad_(True)
    state=det.full_state(model)
    fit,fy,_,_=v15.subset(*full,ix["fit"]); sel,sy,si,sg=v15.subset(*full,ix["selection"])
    dual.paired(dict(ids=si,groups=sg,labels=sy.numpy()),z)
    ms=layers(model); totals={n:np.zeros(7) for n in ms}; calls={n:0 for n in ms}
    require(all(m.capacity_factor==1. for m in ms.values()),"Native capacity")
    def hook(name):
        def record(mod,inputs,outputs):
            weights,idx=outputs
            gathered=weights.gather(1,idx).detach()
            _,order=torch.sort(idx.reshape(-1))
            args=(idx.detach().cpu().numpy(),gathered.cpu().numpy(),order.detach().cpu().numpy())
            totals[name]+=capacity_counts(*args,1.)
            require(capacity_counts(*args,NEW_CAP)[1]==0,"Capacity 6 overflow")
            calls[name]+=1
        return record
    with old.patch(model,"shared_pbr"):
        mm,p,_=tr.evaluate(model,sel,sy,ma,MetricsTop().getMetics("mosi"))
        require(mm==b["metrics"] and np.array_equal(p,z["pred"][b["epoch"]-1]),"Historical replay")
        seed_all(ma.seed+300000); model.train()
        order=np.random.default_rng(ma.seed+100001).permutation(len(fy))
        hs=[m.router.register_forward_hook(hook(n)) for n,m in ms.items()]
        try:
            with torch.no_grad():
                for start in range(0,len(order),ma.batch_size):
                    inp,_=tr.make_batch(fit,fy,order[start:start+ma.batch_size],ma.device_obj)
                    require(torch.isfinite(model(**inp)).all(),"Nonfinite audit prediction")
        finally:
            for handle in hs: handle.remove()
    require(det.full_state(model)==state,"Historical state changed during audit")
    require(all(x==(len(fy)+ma.batch_size-1)//ma.batch_size for x in calls.values()),"Missing MoE calls")
    names=("assignments","dropped","mass","dropped_mass","sample_layers","affected","all_dropped")
    def record(x):
        require(x[0]>0 and x[2]>0 and x[4]>0,"Empty audit")
        return dict(zip(names,x.tolist()),drop_fraction=float(x[1]/x[0]),dropped_mass_fraction=float(x[3]/x[2]),affected_fraction=float(x[5]/x[4]))
    q=dict(job=job,manifest_sha256=sha256(OUT/"locked_manifest.json"),historical_choice=b,
        layer={n:record(t) for n,t in totals.items()},total=record(sum(totals.values())),calls=calls,state_unchanged=True)
    atomic(OUT/"audit"/(job+".json"),q)
    print("V39_AUDIT",job,q["total"],flush=True)

def audit_record():
    get_lock(); a={}
    for j in JOBS:
        p=OUT/"audit"/(j+".json"); q=read(p)
        require(q["job"]==j and q["manifest_sha256"]==sha256(OUT/"locked_manifest.json") and q["state_unchanged"] is True,"Audit binding")
        a[j]=dict(total=q["total"],sha256=sha256(p))
    passed={f:sum(a[j]["total"]["drop_fraction"]>=.05 and a[j]["total"]["dropped_mass_fraction"]>0 for j,c in JOBS.items() if c["fold"]==f)>=2 for f in FOLDS}
    return dict(passed=all(passed.values()),fold_checks=passed,jobs=a,manifest_sha256=sha256(OUT/"locked_manifest.json"))

def gate_audit():
    a=audit_record()
    require(read(OUT/"audit_lock.json")==a and a["passed"],"Mechanism screen did not pass")

def smoke(job,gpu):
    gate_audit(); l,ma,full,ix,env=setup(job,gpu); ref=JOBS[job]["ref"]
    fit,fy,_,_=v15.subset(*full,ix["fit"]); sel,sy,_,_=v15.subset(*full,ix["selection"])
    model,opt,sch,init=v25.build(l,ref,ma)
    order=np.random.default_rng(ma.seed+100001).permutation(len(fy))
    b,y=tr.make_batch(fit,fy,order[:ma.batch_size],ma.device_obj); model.train()
    ms=layers(model); seen=set()
    def check(n):
        def hook(mod,inputs,outputs):
            w,idx=outputs; b,k=idx.shape
            require(int(b*k/5*ms[n].capacity_factor)>=b,"Capacity not sufficient")
            require(torch.isfinite(w).all() and idx.shape[1]==3,"Router output")
            seen.add(n)
        return hook
    with old.patch(model,"shared_pbr"),capacity(model):
        hs=[m.router.register_forward_hook(check(n)) for n,m in ms.items()]
        try:
            opt.zero_grad(set_to_none=True); p=model(**b).reshape(-1)
            loss,mse,pen=old.objective(p,y)
            require(torch.isfinite(loss),"Smoke loss")
            loss.backward()
            require(all(any(t.grad is not None and torch.isfinite(t.grad).all() and t.grad.abs().sum()>0 for t in m.experts.parameters()) for m in ms.values()),"Missing expert gradient")
            opt.step()
        finally:
            for handle in hs: handle.remove()
        require(seen==set(ms),"Missing smoke MoE layer")
        mm,p,_=tr.evaluate(model,sel,sy,ma,MetricsTop().getMetics("mosi"))
    loss_value=float(loss.detach()); del loss,mse,pen
    state=det.full_state(model)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        path=Path(tmp)/"smoke.pth"; torch.save(model.state_dict(),path)
        del model,opt,sch,b,y,ms; gc.collect(); torch.cuda.empty_cache()
        model,opt,sch,init2=v25.build(l,ref,ma); require(init2==init,"Smoke init mismatch")
        ck=torch.load(path,map_location="cpu"); model.load_state_dict(ck,strict=True); del ck
        with old.patch(model,"shared_pbr"):
            mm2,p2,_=tr.evaluate(model,sel,sy,ma,MetricsTop().getMetics("mosi"))
        require(mm==mm2 and np.array_equal(p,p2) and det.full_state(model)==state,"Smoke replay")
    atomic(OUT/"smoke"/(job+".json"),dict(status="pass",job=job,manifest_sha256=sha256(OUT/"locked_manifest.json"),
        audit_sha256=sha256(OUT/"audit_lock.json"),init=init,loss=loss_value,layers=sorted(seen),max_abs=0.))
    print("V39_GPU_SMOKE_PASS",job,flush=True)

def train(job,gpu):
    gate_audit(); c=JOBS[job]; ref=c["ref"]; d=OUT/"jobs"/job
    sm=read(OUT/"smoke"/(job+".json")); require(sm["status"]=="pass" and sm["job"]==job and sm["manifest_sha256"]==sha256(OUT/"locked_manifest.json") and sm["audit_sha256"]==sha256(OUT/"audit_lock.json"),"Smoke binding")
    l,ma,full,ix,env=setup(job,gpu)
    fit,fy,_,fg=v15.subset(*full,ix["fit"]); sel,sy,si,sg=v15.subset(*full,ix["selection"]); del full
    model,opt,sch,init=v25.build(l,ref,ma); require(init==sm["init"],"Train init mismatch")
    d.mkdir(exist_ok=False)
    cfg=dict(job=job,**c,spec=SPEC,parameters=v15.PARAMS,manifest_sha256=sha256(OUT/"locked_manifest.json"),group_params=init["group_params"])
    for name,obj in (("config",cfg),("initial",init),("environment",env)): atomic(d/(name+".json"),obj)
    best=None; preds=[]; metric=MetricsTop().getMetics("mosi")
    with old.patch(model,"shared_pbr"),capacity(model):
        for e in range(1,EPOCHS+1):
            bl,ol=v15.check_lr(opt,"v34a")
            require(all(m.capacity_factor==NEW_CAP for m in layers(model).values()),"Training capacity changed")
            loss,mse,pen=old.train_epoch(model,opt,fit,fy,ma,e)
            mm,p,_=tr.evaluate(model,sel,sy,ma,metric); preds.append(p.copy())
            val=mm["MAE_exact"]
            det.append(d/"epoch_trace.jsonl",dict(epoch=e,bert_lr=bl,other_lr=ol,
                train_loss=loss,train_mse=mse,train_pbr=pen,capacity_factor=NEW_CAP,metrics=mm,
                selection_sha256=det.array_hash(p),full_state=det.full_state(model),rng=det.rng_state(ma.device_obj)))
            if best is None or val<best["criterion"]:
                best=dict(epoch=e,criterion=val,metrics=mm); tr.atomic_checkpoint(d/"single.pth",model,e,mm,cfg)
            sch.step(); atomic(d/"progress.json",dict(completed_epochs=e,best=best))
            print("V39_EPOCH",job,e,val,"capacity",NEW_CAP,"best",best["epoch"],flush=True)
    np.savez_compressed(d/"selection_epochs.npz",pred=np.stack(preds),labels=sy.numpy(),ids=si,groups=sg)
    best["checkpoint_sha256"]=sha256(d/"single.pth")
    files={n:sha256(d/n) for n in ("config.json","initial.json","environment.json","epoch_trace.jsonl","selection_epochs.npz","progress.json")}
    atomic(d/"training_report.json",dict(status="complete",config=cfg,best={"single":best},files=files))
    print("V39_TRAIN_COMPLETE",job,flush=True)

def verify(job):
    c=JOBS[job]; l,ref,rr,meta=reference(job); require(meta==get_lock()["refs"][job],"Reference metadata changed"); d=OUT/"jobs"/job
    r=read(d/"training_report.json"); cfg=read(d/"config.json")
    require(r["status"]=="complete" and cfg==r["config"] and cfg==dict(job=job,**c,spec=SPEC,parameters=v15.PARAMS,
        manifest_sha256=sha256(OUT/"locked_manifest.json"),group_params=read(d/"initial.json")["group_params"]),"Training config")
    require(set(r["files"])=={"config.json","initial.json","environment.json","epoch_trace.jsonl","selection_epochs.npz","progress.json"},"File set")
    for n,v in r["files"].items(): require(sha256(d/n)==v,"Artifact changed")
    require(read(d/"initial.json")==read(ref/"initial.json"),"Init mismatch")
    en,be=read(d/"environment.json"),read(ref/"environment.json")
    require(all(en[k]==be[k] for k in strict.ENV_KEYS),"Environment mismatch")
    h=det.lines(d/"epoch_trace.jsonl"); bh=det.lines(ref/"epoch_trace.jsonl")
    z=dual.load_npz(d/"selection_epochs.npz")
    require(len(h)==len(bh)==EPOCHS and [x["epoch"] for x in h]==list(range(1,EPOCHS+1)) and z["pred"].shape==(EPOCHS,l["fold"]["counts"]["selection"]),"Incomplete trajectory")
    metric=MetricsTop().getMetics("mosi")
    for row,base,p in zip(h,bh,z["pred"]):
        require(all(row[k]==base[k] for k in ("epoch","bert_lr","other_lr")) and all(np.isfinite(row[k]) and row[k]>=0 for k in ("train_loss","train_mse","train_pbr"))
            and abs(row["train_loss"]-row["train_mse"]-row["train_pbr"])<1e-5,"LR/loss mismatch")
        require(row["capacity_factor"]==NEW_CAP,"Training capacity invalid")

        dual.check_array(dict(z,pred=p),l,"selection")
        require(det.array_hash(p)==row["selection_sha256"] and metric_dict(metric,p,z["labels"])==row["metrics"],"Selection metric")
    b=r["best"]["single"]; e=int(np.argmin([x["metrics"]["MAE_exact"] for x in h]))+1
    require(b["epoch"]==e and b["criterion"]==h[e-1]["metrics"]["MAE_exact"] and b["metrics"]==h[e-1]["metrics"],"Selection")
    require(read(d/"progress.json")==dict(completed_epochs=EPOCHS,best={k:b[k] for k in ("epoch","criterion","metrics")})
        and sha256(d/"single.pth")==b["checkpoint_sha256"],"Checkpoint binding")
    return r,h,z

def lock_training():
    gate_audit(); histories={}
    for j in JOBS:
        r,h,z=verify(j); histories[j]=h
    # All six fixed jobs must verify before releasing any new Outer predictions.

    atomic(OUT/"training_lock.json",dict(manifest_sha256=sha256(OUT/"locked_manifest.json"),
        reports={j:sha256(OUT/"jobs"/j/"training_report.json") for j in JOBS}))
    print("V39_TRAINING_LOCK_COMPLETE",flush=True)

def locked():
    t=read(OUT/"training_lock.json")
    require(t["manifest_sha256"]==sha256(OUT/"locked_manifest.json") and set(t["reports"])==set(JOBS),"Training lock")
    for j,h in t["reports"].items(): require(sha256(OUT/"jobs"/j/"training_report.json")==h,"Report changed")

def release_record():
    locked(); hashes={}
    for j in JOBS:
        d=OUT/"jobs"/j; q=read(d/"replay.json"); b=read(d/"training_report.json")["best"]["single"]
        require(q["job"]==j and q["choice"]==b and q["max_abs"]==0. and q["state_unchanged"] is True and q["lock_sha256"]==sha256(OUT/"training_lock.json"),"Replay binding")
        hashes[j]=sha256(d/"replay.json")
    return dict(lock_sha256=sha256(OUT/"training_lock.json"),replays=hashes)

def score(job,gpu,outer):
    gate_audit(); locked()
    if outer: require(read(OUT/"release.json")==release_record(),"Outer release mismatch")
    d=OUT/"jobs"/job; filename="outer_report.json" if outer else "replay.json"
    require(not (d/filename).exists(),"Already scored")
    r,h,z=verify(job); l,ma,full,ix,env=setup(job,gpu)
    sel,sy,si,sg=v15.subset(*full,ix["selection"]); dual.paired(dict(ids=si,groups=sg,labels=sy.numpy()),z)
    b=r["best"]["single"]; model=v25.load_weights(l,JOBS[job]["ref"],ma,d,r,h,"single").requires_grad_(True)
    metric=MetricsTop().getMetics("mosi")
    with old.patch(model,"shared_pbr"):
        mm,p,_=tr.evaluate(model,sel,sy,ma,metric)
        require(np.array_equal(p,z["pred"][b["epoch"]-1]) and mm==b["metrics"],"Strict replay")
        q=dict(job=job,choice=b,max_abs=0.,lock_sha256=sha256(OUT/"training_lock.json"),state_unchanged=True)
        if outer:
            x,y,i,g=v15.subset(*full,ix["outer"]); _,p,_=tr.evaluate(model,x,y,ma,metric)
            ar=dict(pred=p,labels=y.numpy(),ids=i,groups=g); dual.check_array(ar,l,"outer")
            path=d/"single_outer.npz"; np.savez_compressed(path,**ar)
            q.update(metrics=v15.both_metrics(p,y.numpy()),predictions_sha256=sha256(path),release_sha256=sha256(OUT/"release.json"))
    require(det.full_state(model)==h[b["epoch"]-1]["full_state"],"State changed")
    atomic(d/filename,q)
    print("V39_OUTER_COMPLETE" if outer else "V39_REPLAY_PASS",job,flush=True)


def gain(a,b):
    return {k:float(a[k]-b[k] if k=="MAE_exact" else b[k]-a[k]) for k in METRICS}

def mean(rows):
    return {k:float(np.mean([r[k] for r in rows])) for k in METRICS}

def write_csv(path,rows):
    require(rows and not path.exists(),"CSV exists or empty")
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def merge():
    gate_audit(); require(read(OUT/"release.json")==release_record(),"Release binding")
    arr={}; epochs={}
    for job,c in JOBS.items():
        f,ref,seed=c["fold"],c["ref"],c["seed"]
        l,d,r,meta=reference(job)
        require(meta==get_lock()["refs"][job],"Reference changed")
        root=PRIOR/f; cand=OUT/"jobs"/job
        nr,_,zs=verify(job); q=read(cand/"outer_report.json")
        require(q["job"]==job and q["choice"]==nr["best"]["single"] and q["release_sha256"]==sha256(OUT/"release.json")
            and q["state_unchanged"] is True and q["max_abs"]==0. and q["predictions_sha256"]==sha256(cand/"single_outer.npz"),"Outer binding")
        za=dual.load_npz(cand/"single_outer.npz"); dual.check_array(za,l,"outer")
        require(v15.both_metrics(za["pred"],za["labels"])==q["metrics"],"Outer metrics")
        epochs[f,seed,"v39"]=nr["best"]["single"]["epoch"]
        arr["outer",f,seed,"v39"]=za
        arr["selection",f,seed,"v39"]=dict(zs,pred=zs["pred"][epochs[f,seed,"v39"]-1])
        # Retrieve validated historical controls using native V27 functions.
        for m in ("base","shared"):
            aa,ss,e=old.control(l,ref,m)["single"]
            for split,z in (("outer",aa),("selection",ss)):
                dual.check_array(z,l,split); dual.paired(arr[split,f,seed,"v39"],z)
                arr[split,f,seed,m]=z
            epochs[f,seed,m]=e
        bind=context()["bindings"][f]
        t=read(root/"training_lock.json"); rel=read(root/"release.json")
        for m in ("base_pbr","shared_pbr"):
            j=m+"_"+ref; dd=root/"jobs"/j
            rr=read(dd/"training_report.json"); oo=read(dd/"outer_report.json")["rules"]["single"]
            require(sha256(dd/"training_report.json")==t["reports"][j] and sha256(dd/"replay.json")==rel["replays"][j]
                and sha256(dd/"outer_report.json")==bind["outer_reports"][j],"Historical PBR binding")
            require(rr["config"]["variant"]==m and rr["config"]["seed"]==seed and rr["status"]=="complete","PBR config")
            for name,h in rr["files"].items(): require(sha256(dd/name)==h,"PBR artifact changed")
            bb=rr["best"]["single"]; zz=dual.load_npz(dd/"selection_epochs.npz")
            require(bb["epoch"]==oo["epoch"] and bb["checkpoint_sha256"]==oo["checkpoint_sha256"] and oo["max_abs"]==0.
                and sha256(dd/"single_outer.npz")==oo["predictions_sha256"],"Historical PBR choice")
            aa=dual.load_npz(dd/"single_outer.npz"); ss=dict(zz,pred=zz["pred"][bb["epoch"]-1])
            require(v15.both_metrics(aa["pred"],aa["labels"])==oo["metrics"],"Historical PBR metrics")
            for split,z in (("outer",aa),("selection",ss)):
                dual.check_array(z,l,split); dual.paired(arr[split,f,seed,"v39"],z)
                arr[split,f,seed,m]=z
            epochs[f,seed,m]=bb["epoch"]
    # Both folds are disjoint in Outer only; Selection is reported per fold and mean of fold metrics.
    rows=[]; mr={}; means=[]; gains=[]
    for split in ("selection","outer"):
        for seed in SEEDS.values():
            for m in MODES:
                for f in FOLDS:
                    z=arr[split,f,seed,m]; mm=v15.both_metrics(z["pred"],z["labels"]); mm={k:mm[k] for k in METRICS}
                    mr[split,f,seed,m]=mm
                    rows.append(dict(split=split,fold=f,seed=seed,variant=m,epoch=epochs[f,seed,m],**mm))
                if split=="outer":
                    require(not set(arr[split,"D",seed,m]["groups"])&set(arr[split,"E",seed,m]["groups"]),"Outer overlap")
                    a={k:np.concatenate([arr[split,f,seed,m][k] for f in FOLDS]) for k in ("pred","labels","ids","groups")}
                    raw=v15.both_metrics(a["pred"],a["labels"]); mm={k:raw[k] for k in METRICS}
                else:
                    mm=mean([mr[split,f,seed,m] for f in FOLDS])
                mr[split,"DE",seed,m]=mm
                rows.append(dict(split=split,fold="DE_pooled" if split=="outer" else "DE_fold_mean",seed=seed,variant=m,epoch="",**mm))
        for f in (*FOLDS,"DE"):
            for m in MODES:
                v=mean([mr[split,f,s,m] for s in SEEDS.values()])
                means.append(dict(split=split,fold=f,variant=m,**v))
                if m!="v39":
                    for s in SEEDS.values():
                        gains.append(dict(split=split,fold=f,seed=s,reference=m,**gain(mr[split,f,s,m],mr[split,f,s,"v39"])))
                    gains.append(dict(split=split,fold=f,seed="mean",reference=m,**gain(v,mean([mr[split,f,s,"v39"] for s in SEEDS.values()]))))
    def g(split,f,s):
        return gain(mr[split,f,s,"shared_pbr"],mr[split,f,s,"v39"])
    def avg(split,f):
        return mean([g(split,f,s) for s in SEEDS.values()])
    outer=avg("outer","DE"); selection=avg("selection","DE")
    checks=dict(outer_mean_mae=outer["MAE_exact"]>=.003,each_fold_mae=all(avg("outer",f)["MAE_exact"]>0 for f in FOLDS),
        positive_seeds=sum(g("outer","DE",s)["MAE_exact"]>0 for s in SEEDS.values())>=2,
        selection_mean_mae=selection["MAE_exact"]>=0.,
        other_seven_nondecrease=all(outer[k]>=-1e-12 for k in METRICS if k!="MAE_exact"),
        acc5_or_acc7_strict=max(outer["Mult_acc_5"],outer["Mult_acc_7"])>1e-12)
    write_csv(OUT/"comparison_per_seed.csv",rows); write_csv(OUT/"comparison_mean.csv",means); write_csv(OUT/"metric_gain.csv",gains)
    result="V39_DE_SCREEN_PASS" if all(checks.values()) else "STOP_SAFE_V39_SCREEN_FAILED"
    atomic(OUT/"report.json",dict(status="complete",decision=result,spec=SPEC,limitations=LIMITS,audit=read(OUT/"audit_lock.json"),
        screen=dict(passed=all(checks.values()),checks=checks,outer_mean_gain=outer,selection_mean_gain=selection),
        comparison_sha256={n:sha256(OUT/n) for n in ("comparison_per_seed.csv","comparison_mean.csv","metric_gain.csv")},
        original_valid_access=False,original_test_release=False))
    print(result,checks,"Outer mean gains",outer,"Selection mean gains",selection,flush=True)

def self_test():
    old.self_test()
    # All four examples choose same three experts: native cap 2 drops 6/12; factor 6 drops none.
    ix=np.tile(np.arange(3),(4,1)); w=np.tile(np.array([.5,.3,.2]),(4,1)); order=np.argsort(ix.reshape(-1),kind="stable")
    a=capacity_counts(ix,w,order,1.); b=capacity_counts(ix,w,order,6.)
    require(a[1]==6 and a[3]>0 and a[6]==2 and b[1]==0 and b[3]==0,"Synthetic routing audit")
    for n in range(1,65):
        require(int((n*3/5)*NEW_CAP)>=n,"Capacity proof")
    print("V39_CPU_SELF_TEST_PASS",flush=True)
def phase(stage,gpus):
    jobs=list(JOBS)
    for start in range(0,len(jobs),len(gpus)):
        ps=[]
        for j,gpu in zip(jobs[start:start+len(gpus)],gpus):
            path=LOG/(stage+"_"+j+".log")
            with path.open("w") as f:
                p=subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),stage,"--job",j,"--device",str(gpu)],stdout=f,stderr=subprocess.STDOUT)
            ps.append((p,path)); print("START",stage,j,"GPU",gpu,flush=True)
        bad=[]
        for p,path in ps:
            if p.wait()!=0: bad.append(path)
        for path in bad: print("FAILED",path,"\n"+"\n".join(path.read_text(errors="replace").splitlines()[-60:]),flush=True)
        require(not bad,"STOP_SAFE_V39_PHASE_FAILED "+stage)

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
    context(); self_test(); preserve_check()
    require(torch.cuda.is_available() and len(gpus)>0 and len(set(gpus))==len(gpus) and all(0<=i<torch.cuda.device_count() for i in gpus),"GPU list")
    require(not any(p.exists() for p in (OUT,LOG,ARCHIVE,Path(str(ARCHIVE)+".tmp"))),"Existing output; preserve it")
    l=manifest_record(); OUT.mkdir(parents=True); (OUT/"jobs").mkdir(); (OUT/"smoke").mkdir(); (OUT/"audit").mkdir(); LOG.mkdir(parents=True)
    try:
        atomic(OUT/"locked_manifest.json",l)
        phase("audit",gpus); a=audit_record(); atomic(OUT/"audit_lock.json",a)
        if not a["passed"]:
            atomic(OUT/"report.json",dict(status="complete",decision="STOP_SAFE_V39_AUDIT_FAILED",audit=a,spec=SPEC,limitations=LIMITS,original_valid_access=False,original_test_release=False))
            pack(ARCHIVE); print("STOP_SAFE_V39_AUDIT_FAILED",a,flush=True); return
        phase("smoke",gpus); phase("train",gpus); lock_training(); phase("replay",gpus)
        atomic(OUT/"release.json",release_record()); phase("score",gpus); merge()
        preserve_check(); pack(ARCHIVE); print("V39_ARCHIVE_CHECK_PASS",ARCHIVE,flush=True)
    except Exception:
        p=ROOT/("TEXT_v39_failed_"+time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid())+".tar.gz")
        try: pack(p); print("Failure archive",p,flush=True)
        except Exception as e: print("Failure archive error",e,flush=True)
        raise

def main():
    os.chdir(ROOT); p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test"); sub.add_parser("preflight")
    q=sub.add_parser("run"); q.add_argument("--gpus",default="1,2,3")
    for mode in ("audit","smoke","train","replay","score"):
        q=sub.add_parser(mode); q.add_argument("--job",choices=JOBS,required=True); q.add_argument("--device",type=int,required=True)
    a=p.parse_args()
    if a.mode=="self-test": self_test()
    elif a.mode=="preflight":
        preserve_check(); l=manifest_record()
        print("V39_PREFLIGHT_PASS", {f:dict(manifest_sha256=r["manifest_sha256"],counts=r["fold"]["counts"],choice=r["choice"]["epoch"]) for f,r in l["refs"].items()},flush=True)
    elif a.mode=="run": run([int(x) for x in a.gpus.split(",")])
    elif a.mode=="audit": audit(a.job,a.device)
    elif a.mode=="smoke": smoke(a.job,a.device)
    elif a.mode=="train": train(a.job,a.device)
    else: score(a.job,a.device,a.mode=="score")
if __name__=="__main__": main()


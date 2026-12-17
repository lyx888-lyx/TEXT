"""V31B pilot: boundary-aware latent interpolation vs random latent Mixup.
Fixed D/E Train-derived splits, seed18, four new full trainings.
Shared+PBR architecture and real loss unchanged. No original Valid or Test.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse,gc,sys,subprocess,tarfile,time,tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import TEXT_train_v27 as old
from TEXT_train_v27 import (v25,v15,dual,tr,det,strict,seed_all,sha256,
    metric_dict,MetricsTop,require,read,atomic)

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"audit_outputs/v31b_boundary_interpolation"
LOG=ROOT/"audit_logs/v31b"
ARCHIVE=ROOT/"TEXT_v31b_boundary_interpolation_results.tar.gz"
PRIOR=ROOT/"audit_outputs/v27_mosi_eaca_polarity_boundary"
V31A=ROOT/"audit_outputs/v31a_mosi_global_residual/report.json"
V27_PIN="f45c3c2de0df27d5fa4b2fd4a591ae2c5b605bc0c5be5fba82002641fefe2459"
V31A_PIN="e7148a6160ac7a203766e85ef5ef877a3b1ff3ced7e457620c2c5a7cfcbe6a17"
HEAD="5a17ae9ed747d1444373bd5d9195d82bb3a0ad14"
V27_HEAD="bc474a18ef1e1efd98adaaf68e0657567c3924be"
V27_MANIFEST_PINS={"D":"fc899989ab578f9274b7bc5b72c5a11cc14b8f84ebf34bd14c10d84dfb9f85af",
                   "E":"8aaaa159ed33f9f3bf922648db1dd43bb72582c37bed28824d38a82e0c40aff0"}
REF="s18a"; SEED=18; FOLDS=("D","E"); MODES=("random","boundary")
JOBS={f+"_"+m:dict(fold=f,mode=m,seed=SEED,ref=REF) for f in FOLDS for m in MODES}
EPOCHS=old.EPOCHS
WEIGHT=.2; MAX_PAIRS=16
SPEC=dict(protocol="V31B fixed seed18 D/E pilot",baseline="historical V27 shared_pbr_s18a",
    variants=list(MODES),epochs=EPOCHS,batch_size=64,seed=SEED,
    real_loss=old.LOSS,pbr_lambda=1.,pbr_cap=.25,
    auxiliary="MSE of mixed latent prediction and mixed label; no virtual PBR",
    auxiliary_weight=WEIGHT,max_pairs_per_batch=MAX_PAIRS,
    latent="128-dimensional post-gated-fusion vector, input of model.cls_head.cls_head",
    gradient="no detach of latent endpoints, no extra encoder forward",
    endpoints="distinct samples in same real batch, different videos, .5<=abs(y)<=2",
    boundary="opposite signs and absolute magnitude difference <=1; uniform target in [-.5,.5]; solve alpha exactly",
    random="same endpoint strength range and cross-video condition, random unordered pair and uniform alpha in [0,1]",
    count="min(16, eligible boundary unordered pairs); identical count for both variants, skip if zero",
    rng="independent local NumPy generator; auxiliary MLP dropout in fork_rng, restore original train RNG",
    selection="single minimum exact selection MAE; earliest tie; all four locked and replayed before Outer",
    gate=dict(pooled_mae_gain=.005,each_fold_mae_gain=0.,pooled_weak_mae_gain=0.,
        pooled_weak_acc_gain_strictly_positive=True,pooled_binary_nondecrease=True,
        max_acc5_acc7_drop=.005,max_corr_drop=.002,
        boundary_vs_random_pooled_mae_gain=.002,boundary_vs_random_weak_acc_nondecrease=True),
    original_valid_access=False,original_test_access=False)
LIMITS=[
 "Seed18 pilot only; not a multi-seed efficacy result. A pass permits follow-up on seeds1111/1112, not full-Train/Test promotion.",
 "D/E are repeatedly inspected development partitions from original Train; their training sets overlap, Outer groups are disjoint.",
 "All parameters and real forward routing retained. Auxiliary MLP uses independent dropout RNG; no new parameters or inference work.",
 "Random control is endpoint-restricted, cross-video random latent Mixup, not every possible Mixup implementation.",
 "Boundary condition combines opposite-sign pairing, magnitude matching and target-controlled alpha; no separation of individual effects.",
 "Linear interpolation of latent features/labels is a regularization hypothesis, not a verified real utterance or causal sentiment intervention.",
 "Fixed .2 weight and 16 pairs; no weight search. Loss averaged over virtual pairs per batch then added to original loss.",
 "Historical V27 comparator has matched init, schedule, selection and inference; not newly retrained in this run.",
 "One seed and small video/weak groups; bootstrap conditional and descriptive. A failure is a stop for this configuration, not all interpolation methods.",
 "No original Valid or Test scoring, no automatic promotion. Trusted pickle deserializes container."
]

def context():
    require(v15.head()==HEAD and not subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],text=True).strip(),"Keep V28 tracked HEAD")
    require(os.environ.get("PYTHONHASHSEED")=="18" and os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8" and "CUDA_VISIBLE_DEVICES" not in os.environ,"Launch environment")
    require(sha256(PRIOR/"report.json")==V27_PIN and sha256(V31A)==V31A_PIN,"Historical report changed")
    h=read(PRIOR/"report.json"); a=read(V31A)
    require(h["status"]==a["status"]=="complete" and h["original_test_release"] is False and a["original_test_release"] is False and a["screen"]["passed"] is False,"History binding")
    require(old.CAP==.25 and old.LAMBDA==1. and old.SEEDS[REF]==SEED and v15.BATCH==64,"Protocol changed")
    return h

def historical_manifest(root,f):
    # Archived V27 commit is distinct from current V31B runtime HEAD.
    l=read(root/"locked_manifest.json")
    base=old.historical(l)
    expected=base["fold"] if f=="D" else read(Path(l["v26_prior"])/"locked_manifest.json")["fold"]
    checks=dict(protocol=l["protocol"]==old.PROTOCOL,
        historical_commit=l["git_commit"]==V27_HEAD,
        jobs=l["jobs"]==old.JOBS,rules=l["rules"]==list(old.RULES),
        epochs=l["epochs"]==old.EPOCHS,spec=l["spec"]==old.SPEC,gate=l["gate"]==old.GATE,
        v25_pins=l["v25_pins"]==old.v26.V25_PINS,v26_pins=l["v26_pins"]==old.V26_PINS,
        bert_hashes=l["bert_hashes"]==base["bert_hashes"],fold=l["fold"]==expected,
        manifest_pin=sha256(root/"locked_manifest.json")==V27_MANIFEST_PINS[f])
    require(all(checks.values()),"Historical V27 manifest mismatch "+f+": "+str([k for k,x in checks.items() if not x]))
    require(sha256(l["data"])==l["data_sha256"]==v15.DATA_SHA,"Data changed")
    return l

def reference(f):
    h=context(); old.configure(f); root=PRIOR/f; binding=h["bindings"][f]
    for name,key in (("locked_manifest.json","manifest"),("training_lock.json","lock"),("release.json","release")):
        require(sha256(root/name)==binding[key],"V27 fold artifact changed")
    l=historical_manifest(root,f); j="shared_pbr_"+REF; d=root/"jobs"/j
    t=read(root/"training_lock.json"); rel=read(root/"release.json")
    require(sha256(d/"training_report.json")==t["reports"][j] and sha256(d/"replay.json")==rel["replays"][j]
        and sha256(d/"outer_report.json")==binding["outer_reports"][j],"V27 reference report changed")
    r=read(d/"training_report.json"); q=read(d/"outer_report.json")["rules"]["single"]; b=r["best"]["single"]
    require(r["status"]=="complete" and r["config"]["variant"]=="shared_pbr" and r["config"]["seed"]==SEED
        and r["config"]["manifest_sha256"]==binding["manifest"] and q["epoch"]==b["epoch"]
        and q["checkpoint_sha256"]==b["checkpoint_sha256"] and q["max_abs"]==0.,"Reference metadata")
    for n,v in r["files"].items(): require(sha256(d/n)==v,"V27 reference file changed "+n)
    require(sha256(d/"single_outer.npz")==q["predictions_sha256"],"V27 outer prediction changed")
    z=dual.load_npz(d/"single_outer.npz"); dual.check_array(z,l,"outer")
    require(v15.both_metrics(z["pred"],z["labels"])==q["metrics"],"Reference metrics")
    return l,d,r,z

def manifest_record():
    h=context(); refs={}
    for f in FOLDS:
        l,d,r,z=reference(f)
        refs[f]=dict(manifest_sha256=sha256(PRIOR/f/"locked_manifest.json"),training_report_sha256=sha256(d/"training_report.json"),
            outer_report_sha256=sha256(d/"outer_report.json"),outer_predictions_sha256=sha256(d/"single_outer.npz"),
            fold=l["fold"],choice=r["best"]["single"])
    require(not set(refs["D"]["fold"]["groups"]["outer"])&set(refs["E"]["fold"]["groups"]["outer"]),"Outer overlap")
    return dict(spec=SPEC,jobs=JOBS,head=HEAD,v27_head=V27_HEAD,v27_manifest_pins=V27_MANIFEST_PINS,v27_pin=V27_PIN,v31a_pin=V31A_PIN,refs=refs,
        limitations=LIMITS,script_sha256=sha256(Path(__file__)))

def get_lock():
    l=read(OUT/"locked_manifest.json")
    require(l==manifest_record(),"Manifest changed")
    return l

def pairs(y,g,mode,rng):
    y=np.asarray(y,dtype=np.float64); g=np.asarray(g)
    require(y.ndim==1 and g.shape==y.shape,"Pair shape")
    i,j=np.triu_indices(len(y),1)
    valid=(g[i]!=g[j])&(np.abs(y[i])>=.5)&(np.abs(y[i])<=2)&(np.abs(y[j])>=.5)&(np.abs(y[j])<=2)
    near=valid&(y[i]*y[j]<0)&(np.abs(np.abs(y[i])-np.abs(y[j]))<=1.)
    n=min(MAX_PAIRS,int(near.sum()))
    if n==0: return np.empty((0,2),dtype=np.int64),np.empty(0),np.empty(0)
    eligible=np.flatnonzero(near if mode=="boundary" else valid)
    sel=rng.choice(eligible,size=n,replace=False); a,b=i[sel],j[sel]
    if mode=="boundary":
        target=rng.uniform(-.5,.5,n); alpha=(target-y[a])/(y[b]-y[a])
    else:
        alpha=rng.uniform(0.,1.,n); target=(1-alpha)*y[a]+alpha*y[b]
    require(np.all((alpha>=0)&(alpha<=1)) and np.all(g[a]!=g[b]),"Invalid pair")
    require(np.allclose((1-alpha)*y[a]+alpha*y[b],target,atol=1e-12,rtol=0),"Mixed target")
    return np.stack((a,b),1),alpha,target

def mixed_loss(head,z,indices,alpha,targets,seed):
    if len(indices)==0: return z.sum()*0.
    a=torch.as_tensor(alpha,dtype=z.dtype,device=z.device).reshape(-1,1)
    i=torch.as_tensor(indices[:,0].copy(),dtype=torch.long,device=z.device)
    j=torch.as_tensor(indices[:,1].copy(),dtype=torch.long,device=z.device)
    target=torch.as_tensor(targets,dtype=z.dtype,device=z.device)
    zm=(1-a)*z[i]+a*z[j]
    # The aux dropout consumes no RNG from the real-data stream.
    devs=[z.device.index] if z.is_cuda else []
    with torch.random.fork_rng(devices=devs):
        torch.random.default_generator.manual_seed(seed)
        if z.is_cuda:
            with torch.cuda.device(z.device): torch.cuda.manual_seed(seed)
        p=head(zm).reshape(-1)
    return F.mse_loss(p,target)

def step(model,opt,b,target,g,mode,e,bi):
    head=model.cls_head.cls_head
    require(isinstance(head,nn.Sequential),"Unexpected scalar head")
    captured=[]
    hook=head.register_forward_pre_hook(lambda mod,args:captured.append(args[0]))
    opt.zero_grad(set_to_none=True)
    try: p=model(**b).reshape(-1)
    finally: hook.remove()
    require(len(captured)==1 and captured[0].shape==(len(target),128) and captured[0].requires_grad,"Latent capture")
    real,mse,pen=old.objective(p,target)
    rng=np.random.default_rng(310018+1000*e+bi)
    ix,a,t=pairs(target.detach().cpu().numpy(),g,mode,rng)
    mix=mixed_loss(head,captured[0],ix,a,t,410018+1000*e+bi)
    loss=real+WEIGHT*mix
    require(all(bool(torch.isfinite(x)) for x in (loss,mse,pen,mix)),"Nonfinite loss")
    loss.backward(); opt.step()
    counts=dict(pairs=len(t),weak=int((np.abs(t)<=.5).sum()),negative=int((t<0).sum()),positive=int((t>0).sum()),
        opposite=int((target.detach().cpu().numpy()[ix[:,0]]*target.detach().cpu().numpy()[ix[:,1]]<0).sum()) if len(t) else 0)
    return [float(x.detach()) for x in (loss,mse,pen,mix)],counts

def setup(job,gpu):
    c=JOBS[job]; l,d,r,z=reference(c["fold"])
    ma,full,ix,env=old.setup(l,REF,gpu)
    require(ma.seed==SEED and ma.batch_size==64,"Setup protocol")
    return l,ma,full,ix,env

def train_epoch(model,opt,fit,fy,fg,ma,mode,e):
    model.train(); order=np.random.default_rng(ma.seed+100000+e).permutation(len(fy))
    total=np.zeros(4,dtype=np.float64); counts=dict(pairs=0,weak=0,negative=0,positive=0,opposite=0)
    for bi,start in enumerate(range(0,len(order),ma.batch_size)):
        ix=order[start:start+ma.batch_size]; b,target=tr.make_batch(fit,fy,ix,ma.device_obj)
        losses,q=step(model,opt,b,target,fg[ix],mode,e,bi)
        total+=np.asarray(losses)*len(ix)
        for k in counts: counts[k]+=q[k]
    return (total/len(fy)).tolist(),counts

def smoke(job,gpu):
    get_lock(); c=JOBS[job]; l,ma,full,ix,env=setup(job,gpu)
    fit,fy,_,fg=v15.subset(*full,ix["fit"]); sel,sy,_,_=v15.subset(*full,ix["selection"])
    model,opt,sch,init=v25.build(l,REF,ma)
    order=np.random.default_rng(SEED+100001).permutation(len(fy))
    # First feasible real training batch, fixed order.
    for bi,start in enumerate(range(0,len(order),ma.batch_size)):
        ii=order[start:start+ma.batch_size]
        if len(pairs(fy[ii].numpy(),fg[ii],c["mode"],np.random.default_rng(1))[0]): break
    else: raise RuntimeError("No feasible boundary pair")
    b,y=tr.make_batch(fit,fy,ii,ma.device_obj)
    model.train()
    with old.patch(model,"shared_pbr"):
        loss,count=step(model,opt,b,y,fg[ii],c["mode"],1,bi)
        require(count["pairs"]>0,"Smoke no aux pairs")
        m,p,_=tr.evaluate(model,sel,sy,ma,MetricsTop().getMetics("mosi"))
    state=det.full_state(model)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        path=Path(tmp)/"smoke.pth"; torch.save(model.state_dict(),path)
        del model,opt,sch,b,y; gc.collect(); torch.cuda.empty_cache()
        model,opt,sch,init2=v25.build(l,REF,ma); require(init2==init,"Smoke init mismatch")
        ck=torch.load(path,map_location="cpu"); model.load_state_dict(ck,strict=True); del ck
        with old.patch(model,"shared_pbr"):
            m2,p2,_=tr.evaluate(model,sel,sy,ma,MetricsTop().getMetics("mosi"))
        require(m==m2 and np.array_equal(p,p2) and det.full_state(model)==state,"Smoke replay mismatch")
    atomic(OUT/"smoke"/(job+".json"),dict(status="pass",job=job,manifest_sha256=sha256(OUT/"locked_manifest.json"),
        init=init,loss=loss,counts=count,max_abs=0.))
    print("V31B_GPU_SMOKE_PASS",job,flush=True)

def train(job,gpu):
    get_lock(); c=JOBS[job]; d=OUT/"jobs"/job
    sm=read(OUT/"smoke"/(job+".json")); require(sm["status"]=="pass" and sm["job"]==job and sm["manifest_sha256"]==sha256(OUT/"locked_manifest.json"),"Smoke binding")
    l,ma,full,ix,env=setup(job,gpu)
    fit,fy,_,fg=v15.subset(*full,ix["fit"]); sel,sy,si,sg=v15.subset(*full,ix["selection"]); del full
    model,opt,sch,init=v25.build(l,REF,ma); require(init==sm["init"],"Train init mismatch")
    d.mkdir(exist_ok=False)
    cfg=dict(job=job,**c,spec=SPEC,parameters=v15.PARAMS,manifest_sha256=sha256(OUT/"locked_manifest.json"),group_params=init["group_params"])
    for name,obj in (("config",cfg),("initial",init),("environment",env)): atomic(d/(name+".json"),obj)
    best=None; preds=[]; metric=MetricsTop().getMetics("mosi")
    with old.patch(model,"shared_pbr"):
        for e in range(1,EPOCHS+1):
            bl,ol=v15.check_lr(opt,"v34a")
            (loss,mse,pen,mix),counts=train_epoch(model,opt,fit,fy,fg,ma,c["mode"],e)
            mm,p,_=tr.evaluate(model,sel,sy,ma,metric); preds.append(p.copy())
            val=mm["MAE_exact"]
            det.append(d/"epoch_trace.jsonl",dict(epoch=e,bert_lr=bl,other_lr=ol,
                train_loss=loss,train_mse=mse,train_pbr=pen,train_mix=mix,counts=counts,metrics=mm,
                selection_sha256=det.array_hash(p),full_state=det.full_state(model),rng=det.rng_state(ma.device_obj)))
            if best is None or val<best["criterion"]:
                best=dict(epoch=e,criterion=val,metrics=mm); tr.atomic_checkpoint(d/"single.pth",model,e,mm,cfg)
            sch.step(); atomic(d/"progress.json",dict(completed_epochs=e,best=best))
            print("V31B_EPOCH",job,e,val,"mix",mix,"pairs",counts,"best",best["epoch"],flush=True)
    np.savez_compressed(d/"selection_epochs.npz",pred=np.stack(preds),labels=sy.numpy(),ids=si,groups=sg)
    best["checkpoint_sha256"]=sha256(d/"single.pth")
    files={n:sha256(d/n) for n in ("config.json","initial.json","environment.json","epoch_trace.jsonl","selection_epochs.npz","progress.json")}
    atomic(d/"training_report.json",dict(status="complete",config=cfg,best={"single":best},files=files))
    print("V31B_TRAIN_COMPLETE",job,flush=True)

def verify(job):
    c=JOBS[job]; l,ref,rr,_=reference(c["fold"]); d=OUT/"jobs"/job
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
        require(all(row[k]==base[k] for k in ("epoch","bert_lr","other_lr")) and all(np.isfinite(row[k]) and row[k]>=0 for k in ("train_loss","train_mse","train_pbr","train_mix"))
            and abs(row["train_loss"]-row["train_mse"]-row["train_pbr"]-WEIGHT*row["train_mix"])<1e-5,"LR/loss mismatch")
        count=row["counts"]
        require(count["pairs"]>=count["weak"]>=0 and count["pairs"]>=count["opposite"]>=0,"Pair counts")
        if c["mode"]=="boundary": require(count["weak"]==count["opposite"]==count["pairs"],"Boundary pair violation")
        dual.check_array(dict(z,pred=p),l,"selection")
        require(det.array_hash(p)==row["selection_sha256"] and metric_dict(metric,p,z["labels"])==row["metrics"],"Selection metric")
    b=r["best"]["single"]; e=int(np.argmin([x["metrics"]["MAE_exact"] for x in h]))+1
    require(b["epoch"]==e and b["criterion"]==h[e-1]["metrics"]["MAE_exact"] and b["metrics"]==h[e-1]["metrics"],"Selection")
    require(read(d/"progress.json")==dict(completed_epochs=EPOCHS,best={k:b[k] for k in ("epoch","criterion","metrics")})
        and sha256(d/"single.pth")==b["checkpoint_sha256"],"Checkpoint binding")
    return r,h,z

def lock_training():
    get_lock(); histories={}
    for j in JOBS:
        r,h,z=verify(j); histories[j]=h
    for f in FOLDS:
        require([x["counts"]["pairs"] for x in histories[f+"_random"]]==[x["counts"]["pairs"] for x in histories[f+"_boundary"]],"Auxiliary dose differs")
    atomic(OUT/"training_lock.json",dict(manifest_sha256=sha256(OUT/"locked_manifest.json"),
        reports={j:sha256(OUT/"jobs"/j/"training_report.json") for j in JOBS}))
    print("V31B_TRAINING_LOCK_COMPLETE",flush=True)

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
    get_lock(); locked()
    if outer: require(read(OUT/"release.json")==release_record(),"Outer release mismatch")
    d=OUT/"jobs"/job; filename="outer_report.json" if outer else "replay.json"
    require(not (d/filename).exists(),"Already scored")
    r,h,z=verify(job); l,ma,full,ix,env=setup(job,gpu)
    sel,sy,si,sg=v15.subset(*full,ix["selection"]); dual.paired(dict(ids=si,groups=sg,labels=sy.numpy()),z)
    b=r["best"]["single"]; model=v25.load_weights(l,REF,ma,d,r,h,"single").requires_grad_(True)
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
    print("V31B_OUTER_COMPLETE" if outer else "V31B_REPLAY_PASS",job,flush=True)

def stats(ar):
    p=ar["pred"]; y=ar["labels"]; mask=(np.abs(y)<=.5)&(y!=0)
    require(mask.any(),"Weak group absent")
    mag=np.abs(np.abs(p.astype(float))-np.abs(y)); err=np.abs(p.astype(float)-y)
    return dict(metrics=v15.both_metrics(p,y),weak_n=int(mask.sum()),weak_mae=float(err[mask].mean()),
        weak_acc=float(((p[mask]>0)==(y[mask]>0)).mean()),magnitude=float(mag.mean()),extra_polarity=float((err-mag).mean()))

def contrast(a,b):
    dual.paired(a,b); x=stats(a); y=stats(b); g=a["groups"]
    d=np.abs(a["pred"].astype(float)-a["labels"])-np.abs(b["pred"].astype(float)-b["labels"])
    return dict(mae_gain=float(d.mean()),conditional_video_ci=v15.v7.interval(d,g),
        weak_mae_gain=x["weak_mae"]-y["weak_mae"],weak_acc_gain=y["weak_acc"]-x["weak_acc"],
        metric_gains={k:y["metrics"][k]-x["metrics"][k] for k in old.BINARY+old.OTHER})

def merge():
    get_lock(); require(read(OUT/"release.json")==release_record(),"Release binding")
    arr={}; refs={}; per_fold={}
    for f in FOLDS:
        l,d,r,z=reference(f); arr[f,"shared_pbr"]=z
        refs[f]=dict(epoch=r["best"]["single"]["epoch"],sha256=sha256(d/"single_outer.npz"))
        for m in MODES:
            j=f+"_"+m; p=OUT/"jobs"/j; q=read(p/"outer_report.json"); r,h,s=verify(j)
            require(q["job"]==j and q["choice"]==r["best"]["single"] and q["release_sha256"]==sha256(OUT/"release.json")
                and q["state_unchanged"] is True and q["max_abs"]==0. and q["predictions_sha256"]==sha256(p/"single_outer.npz"),"Outer binding")
            a=dual.load_npz(p/"single_outer.npz"); dual.check_array(a,l,"outer"); dual.paired(z,a)
            require(v15.both_metrics(a["pred"],a["labels"])==q["metrics"],"Outer metrics")
            arr[f,m]=a
        per_fold[f]=dict(stats={m:stats(arr[f,m]) for m in ("shared_pbr",)+MODES},
            contrasts={m:contrast(arr[f,"shared_pbr"],arr[f,m]) for m in MODES},
            boundary_vs_random=contrast(arr[f,"random"],arr[f,"boundary"]))
    require(not set(arr["D","shared_pbr"]["groups"])&set(arr["E","shared_pbr"]["groups"]),"Outer overlap")
    pooled={m:{k:np.concatenate([arr[f,m][k] for f in FOLDS]) for k in ("pred","labels","ids","groups")} for m in ("shared_pbr",)+MODES}
    con={m:contrast(pooled["shared_pbr"],pooled[m]) for m in MODES}; br=contrast(pooled["random"],pooled["boundary"])
    screens={}
    for m in MODES:
        q=con[m]; mg=q["metric_gains"]
        checks=dict(pooled_mae=q["mae_gain"]>=.005,each_fold_mae=all(per_fold[f]["contrasts"][m]["mae_gain"]>=0 for f in FOLDS),
            weak_mae=q["weak_mae_gain"]>=0,weak_acc=q["weak_acc_gain"]>0,
            **{k:mg[k]>=-1e-12 for k in old.BINARY},
            acc5=mg["Mult_acc_5"]>=-.005-1e-12,acc7=mg["Mult_acc_7"]>=-.005-1e-12,corr=mg["Corr"]>=-.002-1e-12)
        if m=="boundary": checks.update(vs_random_mae=br["mae_gain"]>=.002,vs_random_weak_acc=br["weak_acc_gain"]>=0)
        screens[m]=dict(passed=all(checks.values()),checks=checks)
    ref=pooled["shared_pbr"]
    np.savez_compressed(OUT/"outer_predictions.npz",labels=ref["labels"],ids=ref["ids"],groups=ref["groups"],
        **{m:ar["pred"] for m,ar in pooled.items()})
    atomic(OUT/"report.json",dict(status="complete",spec=SPEC,limitations=LIMITS,manifest_sha256=sha256(OUT/"locked_manifest.json"),
        release_sha256=sha256(OUT/"release.json"),references=refs,folds=per_fold,
        pooled=dict(stats={m:stats(a) for m,a in pooled.items()},contrasts=con,boundary_vs_random=br),
        screen=screens,outer_predictions_sha256=sha256(OUT/"outer_predictions.npz"),original_valid_access=False,original_test_release=False,
        decision="pilot only; boundary pass permits two additional seeds on D/E; random pass alone supports generic regularization only; no automatic promotion"))
    print("V31B_SCREEN",screens,"gains", {m:q["mae_gain"] for m,q in con.items()},flush=True)
    print("V31B_COMPLETE",flush=True)

def self_test():
    old.self_test()
    y=np.array([-1.,1.5,-.5,.5,0.,3.]); g=np.array(["a","b","c","d","e","f"])
    a,w,t=pairs(y,g,"boundary",np.random.default_rng(1))
    b,v,u=pairs(y,g,"random",np.random.default_rng(1))
    require(len(a)==len(b)>0 and np.all(np.abs(t)<=.5) and np.all(y[a[:,0]]*y[a[:,1]]<0),"Pair self-test")
    require(len(pairs(np.ones(4),np.arange(4),"boundary",np.random.default_rng(1))[0])==0,"Empty pairs")
    head=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,1))
    z=torch.randn(6,128,requires_grad=True); state=torch.get_rng_state()
    loss=mixed_loss(head,z,a,w,t,13); require(torch.equal(state,torch.get_rng_state()),"Aux RNG changed")
    loss.backward(); require(z.grad is not None and z.grad.abs().sum()>0 and all(p.grad is not None for p in head.parameters()),"Aux gradient")
    print("V31B_CPU_SELF_TEST_PASS",flush=True)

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
        require(not bad,"STOP_SAFE_V31B_PHASE_FAILED "+stage)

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
    context(); self_test()
    require(torch.cuda.is_available() and len(gpus)>0 and len(set(gpus))==len(gpus) and all(0<=i<torch.cuda.device_count() for i in gpus),"GPU list")
    require(not any(p.exists() for p in (OUT,LOG,ARCHIVE,Path(str(ARCHIVE)+".tmp"))),"Existing output; preserve it")
    l=manifest_record(); OUT.mkdir(parents=True); (OUT/"jobs").mkdir(); (OUT/"smoke").mkdir(); LOG.mkdir(parents=True)
    try:
        atomic(OUT/"locked_manifest.json",l)
        phase("smoke",gpus); phase("train",gpus); lock_training(); phase("replay",gpus)
        atomic(OUT/"release.json",release_record()); phase("score",gpus); merge()
        pack(ARCHIVE); print("V31B_ARCHIVE_CHECK_PASS",ARCHIVE,flush=True)
    except Exception:
        p=ROOT/("TEXT_v31b_failed_"+time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid())+".tar.gz")
        try: pack(p); print("Failure archive",p,flush=True)
        except Exception as e: print("Failure archive error",e,flush=True)
        raise

def main():
    os.chdir(ROOT); p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test"); sub.add_parser("preflight")
    q=sub.add_parser("run"); q.add_argument("--gpus",default="1,2,3")
    for mode in ("smoke","train","replay","score"):
        q=sub.add_parser(mode); q.add_argument("--job",choices=JOBS,required=True); q.add_argument("--device",type=int,required=True)
    a=p.parse_args()
    if a.mode=="self-test": self_test()
    elif a.mode=="preflight":
        l=manifest_record()
        print("V31B_PREFLIGHT_PASS", {f:dict(manifest_sha256=r["manifest_sha256"],counts=r["fold"]["counts"],choice=r["choice"]["epoch"]) for f,r in l["refs"].items()},flush=True)
    elif a.mode=="run": run([int(x) for x in a.gpus.split(",")])
    elif a.mode=="smoke": smoke(a.job,a.device)
    elif a.mode=="train": train(a.job,a.device)
    else: score(a.job,a.device,a.mode=="score")
if __name__=="__main__": main()

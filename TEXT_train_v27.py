"""V27: fixed label-capped polarity-boundary loss, paired D/E, original scalar head.
Historical Base/Shared MSE controls reused. No original Valid/Test evaluation.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse,csv,gc
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
import TEXT_train_v26 as v26
import TEXT_train_v25 as v25
import TEXT_train_v17 as hist
import TEXT_train_v171 as agg
import TEXT_train_v163 as strict
import TEXT_train_v15 as v15
import TEXT_train_v161 as dual
import TEXT_train_v3 as tr
import TEXT_determinism_audit_v162 as det
import TEXT_mechanism_audit_v19 as mech
from TEXT_valid_audit import seed_all,sha256,metric_dict
from core.metric import MetricsTop

require,read,atomic=v15.require,v15.read,v15.atomic
SEEDS=v26.SEEDS
VARIANTS=("base_pbr","shared_pbr")
JOBS={m+"_"+j:dict(variant=m,ref=j,seed=s) for m in VARIANTS for j,s in SEEDS.items()}
RULES=v26.RULES
EPOCHS=v26.EPOCHS
FOLDS=("D","E")
CAP=.25
LAMBDA=1.
LOSS="mse_plus_label_capped_squared_polarity_margin"
V26_PINS={
 "locked_manifest.json":"c4287aafa9c5bdbebc08b102a1ae09210e58536b3cda42c41e3149d844b1b98d",
 "training_lock.json":"f7b663b1fca4d49ad1c4c89b337980ea7cacf039c66aae49880d57646f054264",
 "release.json":"46d4a7a88916a2a58bc032f48744ba860ecd680d008606cb4b7bc7ab6c660c52",
 "report.json":"f8bc9a93ae391598eecd8f7d5c768807af80932c5f9c6ed93639e1268be18492"}
BINARY=("Has0_acc_2","Has0_F1_score","Non0_acc_2","Non0_F1_score")
OTHER=("Mult_acc_5","Mult_acc_7","Corr")
GATE=dict(pooled_mae_gain=.005,each_fold_mae_gain=0.,each_fold_positive_seeds=2,
          each_fold_binary_gain=0.,pooled_other_gain=0.,each_fold_magnitude_gain=0.,
          shared_increment_pooled_mae=.001,shared_increment_each_fold_binary_gain=0.)
LIMITS=[
 "D and E are previously inspected development partitions derived from Train; neither is an independent test.",
 "Historical Base/Shared MSE controls were selected before V27; identical per-fold initialization, data order, MSE part and optimizer.",
 "PBR is a conventional squared margin regularizer applied to the same scalar, not an additional prediction head or standalone novelty claim.",
 "Fixed margin cap .25 and lambda 1, full batch mean including neutral zero penalty; no hyperparameter search.",
 "Label cap prevents a margin larger than true magnitude; pointwise optimum remains y, no guarantee of better generalization.",
 "No EAS, no normalization, no new parameters. All original model weights trainable as before.",
 "Exact replay uses eval plus no_grad without changing requires_grad flags, as in training.",
 "Single primary; Smooth5 supplementary. Both folds' new trajectories locked and replayed before either Outer score.",
 "Pooled metrics concatenate nonoverlapping Outer predictions per seed, with overlapping training sets; descriptive only.",
 "Gate requires per-fold binary preservation and magnitude gain, plus pooled regression and ordinal performance. Shared+PBR must also improve Shared.",
 "Conditional video bootstrap fixes seeds and fold models; no independent population claim. No original Valid/Test or MOSEI."
]

def configure(fold):
    global FOLD,COUNTS,PROTOCOL,SPEC
    require(fold in FOLDS,"Unknown fold")
    FOLD=fold
    COUNTS=dict(fit=850,selection=173,outer=261) if fold=="D" else dict(v26.COUNTS)
    PROTOCOL="V27 fixed PBR paired training; fold "+fold
    SPEC=dict(fold=fold,counts=COUNTS,variants=list(VARIANTS),loss=LOSS,margin_cap=CAP,
        lambda_pbr=LAMBDA,aggregation="mean over full batch",neutral_penalty=0.,
        shared="exact V25 shared normalized-tail Query",rules=list(RULES),
        replay="eval and no_grad, original requires_grad flags",primary="single")

def historical(l):
    old=v26.historical(l); root=Path(l["v26_prior"])
    for k,h in V26_PINS.items(): require(sha256(root/k)==h,"V26 artifact changed "+k)
    m=read(root/"locked_manifest.json"); t=read(root/"training_lock.json"); rel=read(root/"release.json"); r=read(root/"report.json")
    require(m["protocol"]==v26.PROTOCOL and m["spec"]==v26.SPEC and m["fold"]["counts"]==v26.COUNTS
      and m["data_sha256"]==v15.DATA_SHA and m["bert_hashes"]==old["bert_hashes"]
      and t["manifest_sha256"]==V26_PINS["locked_manifest.json"] and rel["lock_sha256"]==V26_PINS["training_lock.json"]
      and r["status"]=="complete" and r["original_test_release"] is False,"Historical V26 mismatch")
    return old

def fold_for(ids,groups,old):
    return dual.plan_for(ids,groups) if FOLD=="D" else v26.fold_for(ids,groups,old)

def patch(model,m):
    return v26.patch(model,{"base_pbr":"base","shared_pbr":"shared"}[m])

def objective(p,y):
    p=p.reshape(-1); y=y.reshape(-1)
    mse=F.mse_loss(p,y)
    delta=y.abs().clamp(max=CAP)
    margin=(delta-y.sign()*p).clamp_min(0.).square()
    penalty=(margin*(y!=0).to(p.dtype)).mean()
    return mse+LAMBDA*penalty,mse,penalty

def train_epoch(model,opt,data,y,ma,e):
    model.train()
    order=np.random.default_rng(ma.seed+100000+e).permutation(len(y))
    total=np.zeros(3,dtype=np.float64)
    for start in range(0,len(order),ma.batch_size):
        ix=order[start:start+ma.batch_size]; b,target=tr.make_batch(data,y,ix,ma.device_obj)
        opt.zero_grad(set_to_none=True)
        p=model(**b).reshape(-1)
        loss,mse,pen=objective(p,target)
        require(torch.isfinite(loss) and torch.isfinite(mse) and torch.isfinite(pen),"Nonfinite objective")
        loss.backward(); opt.step()
        total+=np.array([float(x.detach()) for x in (loss,mse,pen)])*len(ix)
    return (total/len(y)).tolist()

def prepare(a):
    l=dict(prior=str(Path(a.prior).resolve()),v25_prior=str(Path(a.v25_prior).resolve()),
           v26_prior=str(Path(a.v26_prior).resolve()))
    old=historical(l); data=str(Path(a.data).resolve()); bert=str(Path(a.bert_path).resolve())
    require(sha256(data)==v15.DATA_SHA and det.fingerprint_bert(bert)==old["bert_hashes"],"Data/BERT changed")
    ma=v15.args_for(data,bert,-1); _,_,ids,g=v15.dataset(ma)
    fold=fold_for(ids,g,old)
    expected=old["fold"] if FOLD=="D" else read(Path(l["v26_prior"])/"locked_manifest.json")["fold"]
    require(fold==expected and fold["counts"]==COUNTS,"Historical fold mismatch")
    out=Path(a.out); out.mkdir(parents=True,exist_ok=False); (out/"jobs").mkdir()
    l.update(protocol=PROTOCOL,git_commit=v15.head(),jobs=JOBS,rules=list(RULES),epochs=EPOCHS,
       data=data,data_sha256=v15.DATA_SHA,bert_path=bert,bert_hashes=old["bert_hashes"],fold=fold,
       v25_pins=v26.V25_PINS,v26_pins=V26_PINS,spec=SPEC,gate=GATE,limitations=LIMITS)
    atomic(out/"locked_manifest.json",l)
    # Verify MSE controls on selection and Outer before training. No original Test.
    for j in SEEDS:
        for m in ("base","shared"): control(l,j,m)
    print("V27_PREPARE_COMPLETE",FOLD,fold["counts"],flush=True)

def manifest(out):
    l=read(out/"locked_manifest.json"); old=historical(l)
    expected=old["fold"] if FOLD=="D" else read(Path(l["v26_prior"])/"locked_manifest.json")["fold"]
    require(l["protocol"]==PROTOCOL and l["git_commit"]==v15.head() and l["jobs"]==JOBS
       and l["rules"]==list(RULES) and l["epochs"]==EPOCHS and l["spec"]==SPEC and l["gate"]==GATE
       and l["v25_pins"]==v26.V25_PINS and l["v26_pins"]==V26_PINS
       and l["bert_hashes"]==old["bert_hashes"] and l["fold"]==expected,"Manifest changed")
    require(sha256(l["data"])==l["data_sha256"]==v15.DATA_SHA,"Data changed")
    return l

def setup(l,j,device):
    require(device>=0 and os.environ.get("PYTHONHASHSEED")=="18"
      and os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8","Launch env")
    require(det.fingerprint_bert(l["bert_path"])==l["bert_hashes"],"BERT changed")
    torch.use_deterministic_algorithms(True,warn_only=False); seed_all(SEEDS[j])
    ma=v15.args_for(l["data"],l["bert_path"],device); ma.seed=SEEDS[j]
    full=v15.dataset(ma); old=historical(l)
    require(fold_for(full[2],full[3],old)==l["fold"],"Fold changed")
    ix=v15.partition(full[2],full[3],l["fold"]["groups"])
    torch.cuda.set_device(ma.device_obj); env=det.environment(ma.device_obj,True)
    ref=read(Path(l["prior"])/"jobs"/j/"environment.json")
    require(all(env[k]==ref[k] for k in strict.ENV_KEYS),"Environment mismatch: "+str([k for k in strict.ENV_KEYS if env[k]!=ref[k]]))
    return ma,full,ix,env

def smoke(a):
    out=Path(a.out); l=manifest(out); require(not (out/"smoke.json").exists(),"Smoke exists")
    records={}
    for m in VARIANTS:
        ma,full,ix,_=setup(l,"s18a",a.device)
        fit,fy,_,_=v15.subset(*full,ix["fit"]); sel,sy,_,_=v15.subset(*full,ix["selection"])
        model,opt,sch,init=v25.build(l,"s18a",ma); model.train()
        with patch(model,m):
            order=np.random.default_rng(ma.seed+100001).permutation(len(fy))
            b,target=tr.make_batch(fit,fy,order[:ma.batch_size],ma.device_obj)
            opt.zero_grad(set_to_none=True); p=model(**b).reshape(-1); loss,mse,pen=objective(p,target)
            require(torch.isfinite(loss),"Smoke loss"); loss.backward()
            for block in (model.corss_fusion_audio,model.corss_fusion_visual):
                fn=block.CrossTransformerEncoder.layers[0][0].fn
                for layer in (fn.to_q,fn.to_k,fn.to_v):
                    g=layer.weight.grad
                    require(g is not None and torch.isfinite(g).all() and g.abs().sum()>0,"Gradient absent")
            opt.step(); mm,_,_=tr.evaluate(model,sel,sy,ma,MetricsTop().getMetics("mosi"))
        records[m]=dict(initial=init,loss=float(loss.detach()),metrics=mm,mse=float(mse.detach()),pbr=float(pen.detach()))
        del model,opt,sch,full,fit,sel,b,p,loss; gc.collect(); torch.cuda.empty_cache()
    atomic(out/"smoke.json",dict(status="pass",manifest_sha256=sha256(out/"locked_manifest.json"),variants=records))
    print("V27_GPU_SMOKE_PASS",flush=True)

def train(a):
    out=Path(a.out); l=manifest(out); job=a.job; c=JOBS[job]; j=c["ref"]; m=c["variant"]; d=out/"jobs"/job
    sm=read(out/"smoke.json"); require(sm["status"]=="pass" and sm["manifest_sha256"]==sha256(out/"locked_manifest.json") and set(sm["variants"])==set(VARIANTS),"Smoke missing")
    ma,full,ix,env=setup(l,j,a.device)
    fit,fy,_,_=v15.subset(*full,ix["fit"]); sel,sy,si,sg=v15.subset(*full,ix["selection"]); del full
    model,opt,sch,init=v25.build(l,j,ma)
    d.mkdir(exist_ok=False); atomic(d/"initial.json",init); atomic(d/"environment.json",env)
    cfg=dict(protocol=PROTOCOL,job=job,ref=j,seed=c["seed"],variant=m,manifest_sha256=sha256(out/"locked_manifest.json"),
      epochs=EPOCHS,batch_size=v15.BATCH,strict=True,loss=LOSS,parameters=v15.PARAMS,group_params=init["group_params"],spec=SPEC)
    atomic(d/"config.json",cfg); curve=[]; preds=[]; best={}; metric=MetricsTop().getMetics("mosi")
    with patch(model,m):
        for e in range(1,EPOCHS+1):
            bl,ol=v15.check_lr(opt,"v34a")
            loss,mse,pen=train_epoch(model,opt,fit,fy,ma,e)
            mm,p,_=tr.evaluate(model,sel,sy,ma,metric); curve.append(mm["MAE_exact"]); preds.append(p.copy())
            vals={"single":curve[-1]}
            if e>=5: vals["smooth5"]=float(dual.rolling(curve)[-1])
            det.append(d/"epoch_trace.jsonl",dict(epoch=e,bert_lr=bl,other_lr=ol,train_loss=loss,train_mse=mse,train_pbr=pen,metrics=mm,
              selection_sha256=det.array_hash(p),full_state=det.full_state(model),rng=det.rng_state(ma.device_obj)))
            for k,value in vals.items():
                if k not in best or value<best[k]["criterion"]:
                    best[k]=dict(epoch=e,criterion=value,metrics=mm); tr.atomic_checkpoint(d/(k+".pth"),model,e,mm,cfg)
            sch.step(); atomic(d/"progress.json",dict(completed_epochs=e,best=best))
            print("V27_EPOCH",job,e,mm["MAE_exact"],loss,mse,pen,{k:b["epoch"] for k,b in best.items()},flush=True)
    np.savez_compressed(d/"selection_epochs.npz",pred=np.stack(preds),labels=sy.numpy(),ids=si,groups=sg)
    for k,b in best.items(): b["checkpoint_sha256"]=sha256(d/(k+".pth"))
    files={n:sha256(d/n) for n in ("config.json","initial.json","environment.json","epoch_trace.jsonl","selection_epochs.npz","progress.json")}
    atomic(d/"training_report.json",dict(status="complete",config=cfg,best=best,files=files))
    print("V27_TRAIN_COMPLETE",job,flush=True)

def verify(out,l,job):
    d=out/"jobs"/job; c=JOBS[job]; j=c["ref"]; r=read(d/"training_report.json"); cfg=read(d/"config.json")
    require(r["status"]=="complete" and cfg==r["config"] and cfg["protocol"]==PROTOCOL and cfg["job"]==job
      and cfg["ref"]==j and cfg["seed"]==c["seed"] and cfg["variant"]==c["variant"] and cfg["loss"]==LOSS
      and cfg["strict"] is True and cfg["parameters"]==v15.PARAMS and cfg["epochs"]==EPOCHS
      and cfg["batch_size"]==v15.BATCH and cfg["spec"]==SPEC and cfg["manifest_sha256"]==sha256(out/"locked_manifest.json"),"Training configuration")
    require(set(r["files"])=={"config.json","initial.json","environment.json","epoch_trace.jsonl","selection_epochs.npz","progress.json"},"File set")
    for n,h in r["files"].items(): require(sha256(d/n)==h,"Artifact changed "+job+"/"+n)
    ref=Path(l["prior"])/"jobs"/j; br=read(ref/"training_report.json")
    require(read(d/"initial.json")==read(ref/"initial.json") and cfg["group_params"]==read(ref/"initial.json")["group_params"],"Init mismatch")
    en,be=read(d/"environment.json"),read(ref/"environment.json")
    require(all(en[k]==be[k] for k in strict.ENV_KEYS),"Environment changed")
    require(sha256(ref/"epoch_trace.jsonl")==br["files"]["epoch_trace.jsonl"],"Reference LR trace changed")
    h=det.lines(d/"epoch_trace.jsonl"); bh=det.lines(ref/"epoch_trace.jsonl"); z=dual.load_npz(d/"selection_epochs.npz")
    require([x["epoch"] for x in h]==list(range(1,EPOCHS+1)) and len(bh)==EPOCHS and z["pred"].shape==(EPOCHS,COUNTS["selection"]),"Incomplete training")
    metric=MetricsTop().getMetics("mosi")
    for x,b,p in zip(h,bh,z["pred"]):
        require(all(x[k]==b[k] for k in ("epoch","bert_lr","other_lr")) and all(np.isfinite(x[n]) and x[n]>=0 for n in ("train_loss","train_mse","train_pbr")) and abs(x["train_loss"]-x["train_mse"]-LAMBDA*x["train_pbr"])<1e-5,"LR/loss mismatch")
        dual.check_array(dict(z,pred=p),l,"selection")
        require(det.array_hash(p)==x["selection_sha256"] and metric_dict(metric,p,z["labels"])==x["metrics"],"Selection metrics")
    ch=dual.choices([x["metrics"]["MAE_exact"] for x in h]); pr=read(d/"progress.json")
    require(pr["completed_epochs"]==EPOCHS and set(r["best"])==set(RULES),"Choices incomplete")
    for k,b in r["best"].items():
        require({n:b[n] for n in ("epoch","criterion")}==ch[k] and b["metrics"]==h[b["epoch"]-1]["metrics"]
          and pr["best"][k]=={n:b[n] for n in ("epoch","criterion","metrics")} and sha256(d/(k+".pth"))==b["checkpoint_sha256"],"Selection/checkpoint mismatch")
    return r,h,z

def lock(a):
    out=Path(a.out); l=manifest(out); require(not (out/"training_lock.json").exists(),"Already locked"); ref=None
    for j in JOBS:
        _,_,z=verify(out,l,j)
        if ref is None: ref=z
        else: dual.paired(ref,z)
    atomic(out/"training_lock.json",dict(protocol=PROTOCOL,manifest_sha256=sha256(out/"locked_manifest.json"),
      reports={j:sha256(out/"jobs"/j/"training_report.json") for j in JOBS}))
    print("V27_TRAINING_LOCK_COMPLETE",flush=True)

def locked(out):
    t=read(out/"training_lock.json")
    require(t["protocol"]==PROTOCOL and t["manifest_sha256"]==sha256(out/"locked_manifest.json") and set(t["reports"])==set(JOBS),"Lock mismatch")
    for j,h in t["reports"].items(): require(sha256(out/"jobs"/j/"training_report.json")==h,"Report changed")

def replay_hashes(out):
    hashes={}
    for j in JOBS:
        d=out/"jobs"/j; r=read(d/"replay.json"); b=read(d/"training_report.json")["best"]
        require(r["job"]==j and r["lock_sha256"]==sha256(out/"training_lock.json") and set(r["rules"])==set(RULES),"Replay binding")
        for k,q in r["rules"].items(): require(q["epoch"]==b[k]["epoch"] and q["checkpoint_sha256"]==b[k]["checkpoint_sha256"] and q["max_abs"]==0.,"Replay failed")
        hashes[j]=sha256(d/"replay.json")
    return hashes

def release(a):
    out=Path(a.out); manifest(out); locked(out); require(not (out/"release.json").exists(),"Already released")
    verify_other_fold(out)
    atomic(out/"release.json",dict(lock_sha256=sha256(out/"training_lock.json"),replays=replay_hashes(out)))
    print("V27_E_OUTER_RELEASE_COMPLETE",flush=True)

def released(out):
    locked(out); r=read(out/"release.json")
    require(r["lock_sha256"]==sha256(out/"training_lock.json") and r["replays"]==replay_hashes(out),"Release mismatch")

def score(a,outer=False):
    out=Path(a.out); l=manifest(out); locked(out)
    if outer: released(out)
    job=a.job; c=JOBS[job]; j=c["ref"]; m=c["variant"]; d=out/"jobs"/job
    filename="outer_report.json" if outer else "replay.json"; require(not (d/filename).exists(),"Already evaluated")
    r,h,z=verify(out,l,job); ma,full,ix,_=setup(l,j,a.device)
    sel,sy,si,sg=v15.subset(*full,ix["selection"]); dual.paired(dict(ids=si,groups=sg,labels=sy.numpy()),z)
    result={}; metric=MetricsTop().getMetics("mosi")
    for k,b in r["best"].items():
        model=v25.load_weights(l,j,ma,d,r,h,k).requires_grad_(True)
        require(sum(p.numel() for p in model.parameters() if p.requires_grad)==v15.PARAMS,"Trainability changed")
        with patch(model,m):
            _,p,_=tr.evaluate(model,sel,sy,ma,metric)
            diff=float(np.abs(p.astype(float)-z["pred"][b["epoch"]-1]).max())
            require(diff==0.,"Strict replay failed")
            q=dict(epoch=b["epoch"],checkpoint_sha256=b["checkpoint_sha256"],max_abs=diff)
            if outer:
                x,y,i,g=v15.subset(*full,ix["outer"]); _,p,_=tr.evaluate(model,x,y,ma,metric)
                ar=dict(pred=p,labels=y.numpy(),ids=i,groups=g); dual.check_array(ar,l,"outer")
                path=d/(k+"_outer.npz"); np.savez_compressed(path,**ar)
                q.update(metrics=v15.both_metrics(p,y.numpy()),predictions_sha256=sha256(path))
        require(det.full_state(model)==h[b["epoch"]-1]["full_state"],"Frozen state changed")
        result[k]=q; del model; gc.collect(); torch.cuda.empty_cache()
    atomic(d/filename,dict(job=job,lock_sha256=sha256(out/"training_lock.json"),
      release_sha256=sha256(out/"release.json") if outer else None,rules=result))
    print("V27_OUTER_SCORE_COMPLETE" if outer else "V27_REPLAY_PASS",job,flush=True)

def abs_err(z): return np.abs(z["pred"].astype(float)-z["labels"].astype(float))

def verify_other_fold(out):
    current=FOLD
    other="E" if current=="D" else "D"
    try:
        configure(other)
        p=out.parent/other
        manifest(p); locked(p); replay_hashes(p)
    finally:
        configure(current)

def control(l,j,m):
    if FOLD=="D" and m=="base":
        root=Path(l["prior"]); job=j; old=hist.history_root(root)
        r,h,z,_=strict.verify(root,old,j,weights=False)
        outer=agg.outer_arrays(root,old,j,r,False)
        return {k:(outer[k][0],dict(z,pred=z["pred"][r["best"][k]["epoch"]-1]),r["best"][k]["epoch"]) for k in RULES}
    root=Path(l["v25_prior"] if FOLD=="D" else l["v26_prior"]); job=m+"_"+j; d=root/"jobs"/job
    t=read(root/"training_lock.json"); rel=read(root/"release.json")
    require(sha256(d/"training_report.json")==t["reports"][job] and sha256(d/"replay.json")==rel["replays"][job],"Control report/replay changed")
    r=read(d/"training_report.json"); cfg=r["config"]
    require(r["status"]=="complete" and cfg["variant"]==m and cfg["seed"]==SEEDS[j] and cfg["loss"]=="mse"
       and cfg["manifest_sha256"]==sha256(root/"locked_manifest.json"),"Control config")
    for k,h in r["files"].items(): require(sha256(d/k)==h,"Control file changed")
    z=dual.load_npz(d/"selection_epochs.npz"); o=read(d/"outer_report.json")
    require(o["job"]==job and o["lock_sha256"]==sha256(root/"training_lock.json")
       and o["release_sha256"]==sha256(root/"release.json") and set(o["rules"])==set(RULES),"Control outer binding")
    result={}
    for k,q in o["rules"].items():
        b=r["best"][k]; path=d/(k+"_outer.npz")
        require(q["epoch"]==b["epoch"] and q["checkpoint_sha256"]==b["checkpoint_sha256"]
           and q["max_abs"]==0. and sha256(path)==q["predictions_sha256"],"Control outer artifact")
        zz=dual.load_npz(path); dual.check_array(zz,l,"outer")
        require(v15.both_metrics(zz["pred"],zz["labels"])==q["metrics"],"Control metrics")
        ss=dict(z,pred=z["pred"][b["epoch"]-1]); dual.check_array(ss,l,"selection")
        result[k]=(zz,ss,b["epoch"])
    return result

def magnitude(z):
    return np.abs(np.abs(z["pred"].astype(float))-np.abs(z["labels"].astype(float)))

def collect(out):
    l=manifest(out); released(out); arrays={}; sels={}; rows=[]
    archive=out/"controls"; archive.mkdir(exist_ok=False)
    ref=None
    for j,s in SEEDS.items():
        for m in ("base","shared"):
            dd=control(l,j,m)
            for k,(zz,ss,e) in dd.items():
                dual.check_array(zz,l,"outer"); dual.check_array(ss,l,"selection")
                arrays[m,j,k]=zz; sels[m,j,k]=ss
                for kind,ar in (("outer",zz),("selection",ss)):
                    np.savez_compressed(archive/(m+"_"+j+"_"+k+"_"+kind+".npz"),**ar)
                rows.append(dict(fold=FOLD,variant=m,seed=s,rule=k,epoch=e,**v15.both_metrics(zz["pred"],zz["labels"])))
                if ref is None: ref=zz
                else: dual.paired(ref,zz)
    for job,c in JOBS.items():
        j,m,s=c["ref"],c["variant"],c["seed"]; d=out/"jobs"/job; r,h,z=verify(out,l,job)
        o=read(d/"outer_report.json")
        require(o["job"]==job and o["lock_sha256"]==sha256(out/"training_lock.json")
           and o["release_sha256"]==sha256(out/"release.json") and set(o["rules"])==set(RULES),"Outer binding")
        for k,q in o["rules"].items():
            b=r["best"][k]; path=d/(k+"_outer.npz")
            require(q["epoch"]==b["epoch"] and q["checkpoint_sha256"]==b["checkpoint_sha256"]
              and q["max_abs"]==0. and sha256(path)==q["predictions_sha256"],"Outer artifact")
            zz=dual.load_npz(path); dual.check_array(zz,l,"outer"); dual.paired(ref,zz)
            require(v15.both_metrics(zz["pred"],zz["labels"])==q["metrics"],"Outer metrics")
            arrays[m,j,k]=zz; sels[m,j,k]=dict(z,pred=z["pred"][b["epoch"]-1])
            rows.append(dict(fold=FOLD,variant=m,seed=s,rule=k,epoch=b["epoch"],**q["metrics"]))
    return arrays,sels,rows

NAMES=("base","shared")+VARIANTS
PAIRS=(("base","shared"),("base","base_pbr"),("base","shared_pbr"),("shared","shared_pbr"),("base_pbr","shared_pbr"))

def analyze(arr):
    y=arr["base","s18a","single"]["labels"]; g=arr["base","s18a","single"]["groups"]
    means={}; con={}; decom={}; transitions={}
    for m in NAMES:
        means[m]={}; decom[m]={}
        for k in RULES:
            rr=[v15.both_metrics(arr[m,j,k]["pred"],y) for j in SEEDS]
            means[m][k]={n:dict(mean=float(np.mean([r[n] for r in rr])),sd=float(np.std([r[n] for r in rr],ddof=1))) for n in rr[0]}
            mag=[magnitude(arr[m,j,k]) for j in SEEDS]
            pol=[abs_err(arr[m,j,k])-v for j,v in zip(SEEDS,mag)]
            decom[m][k]=dict(magnitude=float(np.stack(mag).mean()),extra_polarity=float(np.stack(pol).mean()))
    for a,b in PAIRS:
        name=b+"_vs_"+a; con[name]={}; transitions[name]={}
        for k in RULES:
            pairs=[(arr[a,j,k],arr[b,j,k]) for j in SEEDS]
            cc=[dual.contrast(x,z) for x,z in pairs]; ds=[abs_err(x)-abs_err(z) for x,z in pairs]
            q=agg.aggregate(ds,cc,g)
            q["magnitude_gain"]=float(np.stack([magnitude(x)-magnitude(z) for x,z in pairs]).mean())
            q["extra_polarity_gain"]=q["mae_gain"]-q["magnitude_gain"]
            con[name][k]=q
            nz=y!=0
            for label,mask,positive in (("Has0",np.ones(len(y),dtype=bool),lambda t:t>=0),("Non0",nz,lambda t:t>0)):
                rr={}
                for j,(x,z) in zip(SEEDS,pairs):
                    bc=positive(x["pred"])[mask]==positive(y)[mask]; ac=positive(z["pred"])[mask]==positive(y)[mask]
                    rr[j]=dict(n=int(mask.sum()),fixed=int((~bc&ac).sum()),new_errors=int((bc&~ac).sum()))
                transitions[name].setdefault(k,{})[label]=rr
    interaction={k:mech.effect([abs_err(arr["shared",j,k])+abs_err(arr["base_pbr",j,k])-
             abs_err(arr["base",j,k])-abs_err(arr["shared_pbr",j,k]) for j in SEEDS],g) for k in RULES}
    return dict(metrics=means,contrasts=con,error_decomposition=decom,binary_transitions=transitions,factorial_interaction=interaction)

def final_merge(a):
    root=Path(a.out); require(not (root/"report.json").exists(),"Already merged")
    allarr={}; allsel={}; reports={}; rows=[]; bindings={}
    for f in FOLDS:
        configure(f); out=root/f
        arr,sel,rr=collect(out); allarr[f]=arr; allsel[f]=sel; rows+=rr
        reports[f]=analyze(arr); reports[f]["selection"]=analyze(sel)
        bindings[f]=dict(manifest=sha256(out/"locked_manifest.json"),lock=sha256(out/"training_lock.json"),
             release=sha256(out/"release.json"),outer_reports={j:sha256(out/"jobs"/j/"outer_report.json") for j in JOBS},
             controls={p.name:sha256(p) for p in sorted((out/"controls").glob("*.npz"))})
    a0=allarr["D"]["base","s18a","single"]; b0=allarr["E"]["base","s18a","single"]
    require(not set(a0["groups"])&set(b0["groups"]) and not set(a0["ids"])&set(b0["ids"]),"Outer overlap")
    pooled={k:{n:np.concatenate([allarr[f][k][n] for f in FOLDS]) for n in ("pred","labels","ids","groups")} for k in allarr["D"]}
    p=analyze(pooled); screens={}
    for m in VARIANTS:
        name=m+"_vs_base"; q=p["contrasts"][name]["single"]; gm=q["metric_gains"]
        checks=dict(pooled_mae=q["mae_gain"]>=GATE["pooled_mae_gain"])
        checks.update({n:gm[n]>=-1e-12 for n in OTHER})
        for f in FOLDS:
            c=reports[f]["contrasts"][name]["single"]
            checks[f+"_mae"]=c["mae_gain"]>0.
            checks[f+"_seeds"]=c["positive_seeds"]>=GATE["each_fold_positive_seeds"]
            checks[f+"_magnitude"]=c["magnitude_gain"]>0.
            for n in BINARY: checks[f+"_"+n]=c["metric_gains"][n]>=-1e-12
        if m=="shared_pbr":
            inc=p["contrasts"]["shared_pbr_vs_shared"]["single"]
            checks["shared_increment_mae"]=inc["mae_gain"]>=GATE["shared_increment_pooled_mae"]
            for f in FOLDS:
                c=reports[f]["contrasts"]["shared_pbr_vs_shared"]["single"]
                for n in BINARY: checks[f+"_shared_increment_"+n]=c["metric_gains"][n]>=-1e-12
        screens[m]=dict(passed=all(checks.values()),checks=checks,pooled_mae_gain=q["mae_gain"])
    passing=[m for m in VARIANTS if screens[m]["passed"]]
    chosen=max(passing,key=lambda m:screens[m]["pooled_mae_gain"]) if passing else None
    screen=dict(passed=bool(passing),candidate=chosen,candidates=screens,thresholds=GATE,
       decision="Development gate only; no original Valid/Test release.")
    with (root/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    atomic(root/"report.json",dict(status="complete",protocol="V27 fixed PBR D/E",git_commit=v15.head(),
        bindings=bindings,folds=reports,pooled=p,screen=screen,original_test_release=False,limitations=LIMITS))
    print("V27_DE_SCREEN_PASS" if screen["passed"] else "STOP_SAFE_V27_DE_SCREEN_FAILED",screen,flush=True)
    print("V27_COMPLETE",flush=True)

def self_test():
    p=torch.tensor([-.1,.1,.8,-.8,.6],requires_grad=True)
    y=torch.tensor([.6,-.6,.6,-.6,0.])
    loss,mse,pen=objective(p,y)
    expected=torch.tensor([.35**2,.35**2,0.,0.,0.]).mean()
    require(torch.allclose(pen,expected) and torch.allclose(loss,mse+pen),"Margin formula")
    grad=torch.autograd.grad(pen,p)[0]
    require(grad[0]<0 and grad[1]>0 and torch.count_nonzero(grad[2:])==0,"Penalty gradient direction")
    y=torch.tensor([-.1,0.,.1,-2.,2.]); loss,mse,pen=objective(y,y)
    require(loss==mse==pen==0.,"True-label optimum")
    v26.self_test()
    print("V27_CPU_SELF_TEST_PASS",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True); sub.add_parser("self-test")
    q=sub.add_parser("prepare")
    for k in ("data","bert-path","prior","v25-prior","v26-prior","out"): q.add_argument("--"+k,required=True)
    q.add_argument("--fold",choices=FOLDS,required=True)
    q=sub.add_parser("smoke"); q.add_argument("--out",required=True); q.add_argument("--fold",choices=FOLDS,required=True); q.add_argument("--device",type=int,required=True)
    for m in ("train","replay","score"):
        q=sub.add_parser(m); q.add_argument("--out",required=True); q.add_argument("--fold",choices=FOLDS,required=True); q.add_argument("--job",choices=JOBS,required=True); q.add_argument("--device",type=int,required=True)
    for m in ("lock-training","release"):
        q=sub.add_parser(m); q.add_argument("--out",required=True); q.add_argument("--fold",choices=FOLDS,required=True)
    q=sub.add_parser("merge"); q.add_argument("--out",required=True)
    a=p.parse_args()
    if a.mode=="self-test": return self_test()
    if a.mode=="merge": return final_merge(a)
    configure(a.fold)
    {"prepare":prepare,"smoke":smoke,"train":train,"lock-training":lock,
      "replay":lambda a:score(a),"release":release,"score":lambda a:score(a,True)}[a.mode](a)
if __name__=="__main__": main()

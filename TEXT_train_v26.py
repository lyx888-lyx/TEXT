"""V26: Shared-EACA and evidence-anchored summary residual, full 2x2 paired training.
Fixed Train-derived fold E (new video grouping, not independent data).
No original Valid/Test access. Scalar MSE, no new parameters.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse,csv,gc,hashlib
from pathlib import Path
from types import MethodType,SimpleNamespace
from contextlib import contextmanager,nullcontext
import numpy as np
import torch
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
PROTOCOL="V26 EACA shared query x evidence summary residual; fixed E, four cells, three seeds"
SEEDS=v25.SEEDS
VARIANTS=("base","shared","eas","shared_eas")
JOBS={m+"_"+j:dict(variant=m,ref=j,seed=s) for m in VARIANTS for j,s in SEEDS.items()}
RULES=v25.RULES
EPOCHS=v25.EPOCHS
SALT="V26-FOLD-E-20261215:"
COUNTS=dict(fit=849,selection=197,outer=238)
V25_PINS={
 "report.json":"edc46a4301641f5f311b7c790ae52fa766c9f5c801b8b73bdf55373c162e514a",
 "locked_manifest.json":"903e8ded12639289f2779f8a9d791e66b639a5dfd9a551de99586e4af3e6f4c2",
 "training_lock.json":"8adad7338259bc569a292a6707a0be7f24b1842050e614d657e09a62ef857e3c",
 "release.json":"6fd055bd03f4f5890ba0c6ac83ce471fb7cac7d769a9581d06335a94d235cdec"}
SPEC=dict(shared="exact V25 shared normalized-tail query, summary preserved",
 eas="replace only first attention residual summary with .5*target[:,0]+.5*mean(target[:,1:]); Q unchanged; FFN skip unchanged",
 residual_weight=.5,summary="encoded target after CrossTransformer positional embedding",
 variants=list(VARIANTS),fold_salt=SALT,fold_counts=COUNTS,loss="mse",
 rules=list(RULES),primary="single",secondary="smooth5")
BINARY=("Has0_acc_2","Has0_F1_score","Non0_acc_2","Non0_F1_score")
OTHER=("Mult_acc_5","Mult_acc_7","Corr")
GATE=dict(min_mae_gain=.005,min_positive_seeds=2,min_binary_gain=0.,
 min_other_gain=0.,min_joint_increment=.001,min_joint_increment_seeds=2)
LIMITS=[
 "V25 Shared D result is historical exploratory motivation, not independent confirmation.",
 "Fold E label-free fixed SHA256 ordering within old D-fit groups; no overlap with D selection/outer for E selection/outer.",
 "All 52 Train videos have been used in previous work; E is a new split, not a fresh independent test.",
 "All four cells retrained from identical per-seed initialization; no weights transferred.",
 "EAS changes only first attention residual summary, including target positional features. It is not raw-frame pooling.",
 "Mean over all 50 encoded tail positions; no verified physical-time/padding masks.",
 "Shared is V25 shared Query; EAS is fixed .5 blending, not selected by temperature/weight search.",
 "Factorial contrasts describe trained models under this protocol; no claim of universal mechanism or novelty.",
 "Single is primary, Smooth5 supplementary. No rule switching; no original Valid/Test release.",
 "Conditional video bootstrap fixes seeds; ten Outer videos, exploratory inference without multiplicity correction.",
 "A candidate must improve MAE, preserve all four binary and three other metrics; joint also improve Shared.",
 "No MOSEI; trusted pickle deserializes full container."
]

def historical(l):
    old=hist.history_root(l["prior"]); root=Path(l["v25_prior"])
    for k,h in V25_PINS.items(): require(sha256(root/k)==h,"V25 artifact changed "+k)
    m=read(root/"locked_manifest.json"); r=read(root/"report.json"); t=read(root/"training_lock.json"); rel=read(root/"release.json")
    require(m["protocol"]==v25.PROTOCOL and m["fold"]==old["fold"] and m["spec"]==v25.SPEC
        and m["data_sha256"]==v15.DATA_SHA and m["bert_hashes"]==old["bert_hashes"]
        and r["status"]=="complete" and r["original_test_release"] is False
        and t["manifest_sha256"]==V25_PINS["locked_manifest.json"] and rel["lock_sha256"]==V25_PINS["training_lock.json"],"Historical V25 mismatch")
    require(r["contrasts"]["shared_vs_base"]["single"]["positive_seeds"]==3
        and r["contrasts"]["shared_vs_base"]["single"]["mae_gain"]>.018,"Historical motivation mismatch")
    return old

def fold_for(ids,groups,old):
    d=old["fold"]["groups"]
    allg=set().union(*[set(v) for v in d.values()])
    require(set(groups)==allg and len(allg)==52 and len(d["fit"])==34,"D groups changed")
    order=sorted(d["fit"],key=lambda s:hashlib.sha256((SALT+s).encode()).hexdigest())
    outer=order[:10]; sel=order[10:18]; fit=sorted(allg-set(outer+sel))
    gs=dict(fit=fit,selection=sel,outer=outer)
    ix=v15.partition(ids,groups,gs)
    require({k:len(v) for k,v in ix.items()}==COUNTS,"E count mismatch")
    require(not set(outer+sel)&set(d["selection"]+d["outer"]),"E heldout overlap")
    return dict(groups=gs,counts=COUNTS,ids={k:ids[v].tolist() for k,v in ix.items()})

def prepare(a):
    l=dict(prior=str(Path(a.prior).resolve()),v25_prior=str(Path(a.v25_prior).resolve()))
    old=historical(l); data=str(Path(a.data).resolve()); bert=str(Path(a.bert_path).resolve())
    require(sha256(data)==v15.DATA_SHA and det.fingerprint_bert(bert)==old["bert_hashes"],"Data/BERT changed")
    ma=v15.args_for(data,bert,-1); _,_,ids,g=v15.dataset(ma)
    fold=fold_for(ids,g,old)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=False); (out/"jobs").mkdir()
    l.update(protocol=PROTOCOL,git_commit=v15.head(),jobs=JOBS,rules=list(RULES),epochs=EPOCHS,
      data=data,data_sha256=v15.DATA_SHA,bert_path=bert,bert_hashes=old["bert_hashes"],fold=fold,
      v25_pins=V25_PINS,spec=SPEC,gate=GATE,limitations=LIMITS)
    atomic(out/"locked_manifest.json",l)
    print("V26_PREPARE_COMPLETE",fold["counts"],fold["groups"],flush=True)

def manifest(out):
    l=read(out/"locked_manifest.json"); old=historical(l)
    require(l["protocol"]==PROTOCOL and l["git_commit"]==v15.head() and l["jobs"]==JOBS
      and l["rules"]==list(RULES) and l["epochs"]==EPOCHS and l["spec"]==SPEC and l["gate"]==GATE
      and l["v25_pins"]==V25_PINS and l["bert_hashes"]==old["bert_hashes"]
      and l["fold"]["counts"]==COUNTS,"Manifest changed")
    require(sha256(l["data"])==l["data_sha256"]==v15.DATA_SHA,"Data changed")
    return l

def setup(l,j,device):
    require(device>=0 and os.environ.get("PYTHONHASHSEED")=="18"
      and os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8","Launch env")
    require(det.fingerprint_bert(l["bert_path"])==l["bert_hashes"],"BERT changed")
    torch.use_deterministic_algorithms(True,warn_only=False); seed_all(SEEDS[j])
    ma=v15.args_for(l["data"],l["bert_path"],device); ma.seed=SEEDS[j]
    full=v15.dataset(ma); old=historical(l)
    require(fold_for(full[2],full[3],old)==l["fold"],"E fold changed")
    ix=v15.partition(full[2],full[3],l["fold"]["groups"])
    torch.cuda.set_device(ma.device_obj); env=det.environment(ma.device_obj,True)
    ref=read(Path(l["prior"])/"jobs"/j/"environment.json")
    require(all(env[k]==ref[k] for k in strict.ENV_KEYS),"Environment mismatch: "+str([k for k in strict.ENV_KEYS if env[k]!=ref[k]]))
    return ma,full,ix,env

def summary_residual(target):
    require(target.ndim==3 and target.shape[1]>1,"Target shape")
    return torch.cat([.5*target[:,:1]+.5*target[:,1:].mean(1,keepdim=True),target[:,1:]],dim=1)

def eas_forward(enc,source,target):
    require(len(enc.layers)==1,"Expected one cross layer")
    attn,ff=enc.layers[0]
    update=attn(target,source,source)
    z=update+summary_residual(target)
    return ff(z)+z

@contextmanager
def patch(model,variant):
    require(variant in VARIANTS,"Unknown variant")
    saved=[]
    qpatch=v25.patch(model,"shared") if variant in ("shared","shared_eas") else nullcontext()
    try:
        with qpatch:
            if variant in ("eas","shared_eas"):
                for b in (model.corss_fusion_audio,model.corss_fusion_visual):
                    enc=b.CrossTransformerEncoder; old=enc.forward; had="forward" in enc.__dict__
                    def forward(self,source_x,target_x): return eas_forward(self,source_x,target_x)
                    saved.append((enc,old,had)); enc.forward=MethodType(forward,enc)
            yield
    finally:
        for enc,old,had in saved:
            if had: enc.forward=old
            else: del enc.forward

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
            opt.zero_grad(set_to_none=True); p=model(**b).reshape(-1); loss=torch.nn.functional.mse_loss(p,target)
            require(torch.isfinite(loss),"Smoke loss"); loss.backward()
            for block in (model.corss_fusion_audio,model.corss_fusion_visual):
                fn=block.CrossTransformerEncoder.layers[0][0].fn
                for layer in (fn.to_q,fn.to_k,fn.to_v):
                    g=layer.weight.grad
                    require(g is not None and torch.isfinite(g).all() and g.abs().sum()>0,"Gradient absent")
            opt.step(); mm,_,_=tr.evaluate(model,sel,sy,ma,MetricsTop().getMetics("mosi"))
        records[m]=dict(initial=init,loss=float(loss.detach()),metrics=mm)
        del model,opt,sch,full,fit,sel,b,p,loss; gc.collect(); torch.cuda.empty_cache()
    atomic(out/"smoke.json",dict(status="pass",manifest_sha256=sha256(out/"locked_manifest.json"),variants=records))
    print("V26_GPU_SMOKE_PASS",flush=True)

def train(a):
    out=Path(a.out); l=manifest(out); job=a.job; c=JOBS[job]; j=c["ref"]; m=c["variant"]; d=out/"jobs"/job
    sm=read(out/"smoke.json"); require(sm["status"]=="pass" and sm["manifest_sha256"]==sha256(out/"locked_manifest.json") and set(sm["variants"])==set(VARIANTS),"Smoke missing")
    ma,full,ix,env=setup(l,j,a.device)
    fit,fy,_,_=v15.subset(*full,ix["fit"]); sel,sy,si,sg=v15.subset(*full,ix["selection"]); del full
    model,opt,sch,init=v25.build(l,j,ma)
    d.mkdir(exist_ok=False); atomic(d/"initial.json",init); atomic(d/"environment.json",env)
    cfg=dict(protocol=PROTOCOL,job=job,ref=j,seed=c["seed"],variant=m,manifest_sha256=sha256(out/"locked_manifest.json"),
      epochs=EPOCHS,batch_size=v15.BATCH,strict=True,loss="mse",parameters=v15.PARAMS,group_params=init["group_params"],spec=SPEC)
    atomic(d/"config.json",cfg); curve=[]; preds=[]; best={}; metric=MetricsTop().getMetics("mosi")
    with patch(model,m):
        for e in range(1,EPOCHS+1):
            bl,ol=v15.check_lr(opt,"v34a")
            loss=tr.train_epoch(model,opt,fit,fy,ma,"mse",0.,e,None)
            mm,p,_=tr.evaluate(model,sel,sy,ma,metric); curve.append(mm["MAE_exact"]); preds.append(p.copy())
            vals={"single":curve[-1]}
            if e>=5: vals["smooth5"]=float(dual.rolling(curve)[-1])
            det.append(d/"epoch_trace.jsonl",dict(epoch=e,bert_lr=bl,other_lr=ol,train_loss=loss,metrics=mm,
              selection_sha256=det.array_hash(p),full_state=det.full_state(model),rng=det.rng_state(ma.device_obj)))
            for k,value in vals.items():
                if k not in best or value<best[k]["criterion"]:
                    best[k]=dict(epoch=e,criterion=value,metrics=mm); tr.atomic_checkpoint(d/(k+".pth"),model,e,mm,cfg)
            sch.step(); atomic(d/"progress.json",dict(completed_epochs=e,best=best))
            print("V26_EPOCH",job,e,mm["MAE_exact"],loss,{k:b["epoch"] for k,b in best.items()},flush=True)
    np.savez_compressed(d/"selection_epochs.npz",pred=np.stack(preds),labels=sy.numpy(),ids=si,groups=sg)
    for k,b in best.items(): b["checkpoint_sha256"]=sha256(d/(k+".pth"))
    files={n:sha256(d/n) for n in ("config.json","initial.json","environment.json","epoch_trace.jsonl","selection_epochs.npz","progress.json")}
    atomic(d/"training_report.json",dict(status="complete",config=cfg,best=best,files=files))
    print("V26_TRAIN_COMPLETE",job,flush=True)

def verify(out,l,job):
    d=out/"jobs"/job; c=JOBS[job]; j=c["ref"]; r=read(d/"training_report.json"); cfg=read(d/"config.json")
    require(r["status"]=="complete" and cfg==r["config"] and cfg["protocol"]==PROTOCOL and cfg["job"]==job
      and cfg["ref"]==j and cfg["seed"]==c["seed"] and cfg["variant"]==c["variant"] and cfg["loss"]=="mse"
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
        require(all(x[k]==b[k] for k in ("epoch","bert_lr","other_lr")) and np.isfinite(x["train_loss"]),"LR/loss mismatch")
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
    print("V26_TRAINING_LOCK_COMPLETE",flush=True)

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
    atomic(out/"release.json",dict(lock_sha256=sha256(out/"training_lock.json"),replays=replay_hashes(out)))
    print("V26_E_OUTER_RELEASE_COMPLETE",flush=True)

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
        model=v25.load_weights(l,j,ma,d,r,h,k)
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
    print("V26_OUTER_SCORE_COMPLETE" if outer else "V26_REPLAY_PASS",job,flush=True)

def abs_err(z): return np.abs(z["pred"].astype(float)-z["labels"].astype(float))

def merge(a):
    out=Path(a.out); l=manifest(out); released(out); require(not (out/"report.json").exists(),"Already merged")
    arrays={}; sels={}; rows=[]; selrows=[]; ref=None
    for job,c in JOBS.items():
        j,m,s=c["ref"],c["variant"],c["seed"]; d=out/"jobs"/job; r,h,z=verify(out,l,job)
        rep=read(d/"outer_report.json")
        require(rep["job"]==job and rep["lock_sha256"]==sha256(out/"training_lock.json")
          and rep["release_sha256"]==sha256(out/"release.json") and set(rep["rules"])==set(RULES),"Outer binding")
        for k,q in rep["rules"].items():
            path=d/(k+"_outer.npz"); b=r["best"][k]
            require(q["epoch"]==b["epoch"] and q["checkpoint_sha256"]==b["checkpoint_sha256"] and q["max_abs"]==0.
              and sha256(path)==q["predictions_sha256"],"Outer artifact")
            zz=dual.load_npz(path); dual.check_array(zz,l,"outer")
            if ref is None: ref=zz
            else: dual.paired(ref,zz)
            require(v15.both_metrics(zz["pred"],zz["labels"])==q["metrics"],"Outer metrics")
            arrays[m,j,k]=zz; rows.append(dict(variant=m,seed=s,rule=k,epoch=q["epoch"],**q["metrics"]))
            ss=dict(z,pred=z["pred"][b["epoch"]-1]); sels[m,j,k]=ss
            selrows.append(dict(variant=m,seed=s,rule=k,epoch=b["epoch"],**v15.both_metrics(ss["pred"],ss["labels"])))
    y,g=ref["labels"],ref["groups"]; means={}; contrasts={}; selection_contrasts={}; errors={}; transition={}; video_rows=[]
    def stats(rr):
        return {n:dict(mean=float(np.mean([r[n] for r in rr])),sd=float(np.std([r[n] for r in rr],ddof=1))) for n in v15.both_metrics(ref["pred"],y)}
    for m in VARIANTS:
        means[m]={k:stats([r for r in rows if r["variant"]==m and r["rule"]==k]) for k in RULES}
        per=[]
        for j in SEEDS:
            z=arrays[m,j,"single"]; p=z["pred"].astype(float); yy=y.astype(float)
            mag=np.abs(np.abs(p)-np.abs(yy)); extra=np.abs(p-yy)-mag
            per.append(dict(magnitude_mae=float(mag.mean()),extra_polarity_mae=float(extra.mean())))
        errors[m]={k:float(np.mean([r[k] for r in per])) for k in per[0]}
        transition[m]={}
        for label,mask,positive in (("Has0",np.ones(len(y),dtype=bool),lambda t:t>=0),("Non0",y!=0,lambda t:t>0)):
            rr={}
            for j in SEEDS:
                b=positive(arrays["base",j,"single"]["pred"])[mask]==positive(y)[mask]
                p=positive(arrays[m,j,"single"]["pred"])[mask]==positive(y)[mask]
                rr[j]=dict(n=int(mask.sum()),base_correct=int(b.sum()),correct=int(p.sum()),fixed=int((~b&p).sum()),new_errors=int((b&~p).sum()))
            transition[m][label]=rr
    pairs=(("base","shared"),("base","eas"),("base","shared_eas"),("shared","shared_eas"),("eas","shared_eas"))
    for a0,b0 in pairs:
        name=b0+"_vs_"+a0; contrasts[name]={}; selection_contrasts[name]={}
        for k in RULES:
            for store,dest in ((arrays,contrasts),(sels,selection_contrasts)):
                cc=[dual.contrast(store[a0,j,k],store[b0,j,k]) for j in SEEDS]
                ds=[abs_err(store[a0,j,k])-abs_err(store[b0,j,k]) for j in SEEDS]
                gg=store[a0,"s18a",k]["groups"]
                dest[name][k]=agg.aggregate(ds,cc,gg)
                if store is arrays:
                    for j,dd in zip(SEEDS,ds):
                        for v in np.unique(gg): video_rows.append(dict(comparison=name,rule=k,seed=SEEDS[j],group=str(v),n=int((gg==v).sum()),gain=float(dd[gg==v].mean())))
    interactions={}
    for k in RULES:
        dd=[abs_err(arrays["shared",j,k])+abs_err(arrays["eas",j,k])-abs_err(arrays["base",j,k])-abs_err(arrays["shared_eas",j,k]) for j in SEEDS]
        interactions[k]=mech.effect(dd,g)
    screens={}
    for m in VARIANTS[1:]:
        c=contrasts[m+"_vs_base"]["single"]; gm=c["metric_gains"]
        checks=dict(mae=c["mae_gain"]>=GATE["min_mae_gain"],seeds=c["positive_seeds"]>=GATE["min_positive_seeds"])
        checks.update({k:gm[k]>=GATE["min_binary_gain"]-1e-12 for k in BINARY})
        checks.update({k:gm[k]>=GATE["min_other_gain"]-1e-12 for k in OTHER})
        if m=="shared_eas":
            inc=contrasts["shared_eas_vs_shared"]["single"]
            checks["increment_mae"]=inc["mae_gain"]>=GATE["min_joint_increment"]
            checks["increment_seeds"]=inc["positive_seeds"]>=GATE["min_joint_increment_seeds"]
            checks["increment_binary"]=all(inc["metric_gains"][k]>=-1e-12 for k in BINARY)
        screens[m]=dict(passed=all(checks.values()),checks=checks,mae_gain=c["mae_gain"],metric_gains=gm)
    passing=[m for m in VARIANTS[1:] if screens[m]["passed"]]
    candidate=max(passing,key=lambda m:screens[m]["mae_gain"]) if passing else None
    screen=dict(passed=bool(passing),candidate=candidate,candidates=screens,thresholds=GATE,
      decision="E fold development screen only. No automatic original Valid/Test scoring.")
    for name,table in (("summary.csv",rows),("selection_summary.csv",selrows),("video_gains.csv",video_rows)):
        with (out/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    atomic(out/"report.json",dict(status="complete",protocol=PROTOCOL,manifest_sha256=sha256(out/"locked_manifest.json"),
      training_lock_sha256=sha256(out/"training_lock.json"),release_sha256=sha256(out/"release.json"),
      metrics=means,contrasts=contrasts,selection_contrasts=selection_contrasts,factorial_interactions=interactions,
      error_decomposition=errors,binary_transitions=transition,screen=screen,original_test_release=False,limitations=LIMITS))
    print("V26_E_SCREEN_PASS" if screen["passed"] else "STOP_SAFE_V26_E_SCREEN_FAILED",screen,flush=True)
    print("V26_COMPLETE",flush=True)

def self_test():
    from model.module_layer import CrossTransformerEncoder
    torch.manual_seed(260018)
    enc=CrossTransformerEncoder(dim=8,depth=1,heads=2,dim_head=4,mlp_dim=8,dropout=0.).eval()
    x=torch.randn(3,7,8,requires_grad=True); s=torch.randn(3,7,8)
    r=summary_residual(x)
    require(torch.equal(r[:,1:],x[:,1:]) and torch.equal(r[:,:1],.5*x[:,:1]+.5*x[:,1:].mean(1,keepdim=True)),"Residual definition")
    gg=torch.autograd.grad(r[:,0].sum(),x,retain_graph=True)[0]
    require(torch.allclose(gg[:,0],torch.full_like(gg[:,0],.5)) and torch.allclose(gg[:,1:],torch.full_like(gg[:,1:],.5/6)),"Summary gradient")
    a,ff=enc.layers[0]; u=a(x,s,s); zz=u+r
    expected=ff(zz)+zz
    require(torch.equal(eas_forward(enc,s,x),expected),"EAS equation")
    other=CrossTransformerEncoder(8,1,2,4,8).eval()
    model=SimpleNamespace(corss_fusion_audio=SimpleNamespace(CrossTransformerEncoder=enc),
      corss_fusion_visual=SimpleNamespace(CrossTransformerEncoder=other))
    original=enc(s,x)
    with patch(model,"base"): require(torch.equal(enc(s,x),original),"Base unchanged")
    with patch(model,"eas"): require(torch.equal(enc(s,x),expected),"EAS patch")
    with patch(model,"shared_eas"):
        p=enc(s,x); require(torch.isfinite(p).all(),"Joint finite")
        p.square().mean().backward()
        require(x.grad is not None and torch.isfinite(x.grad).all(),"Joint gradient")
    require(torch.equal(enc(s,x),original) and "forward" not in enc.__dict__ and "forward" not in a.__dict__,"Restore")
    print("V26_CPU_SELF_TEST_PASS",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True); sub.add_parser("self-test")
    q=sub.add_parser("prepare")
    for k in ("data","bert-path","prior","v25-prior","out"): q.add_argument("--"+k,required=True)
    q=sub.add_parser("smoke"); q.add_argument("--out",required=True); q.add_argument("--device",type=int,required=True)
    for m in ("train","replay","score"):
        q=sub.add_parser(m); q.add_argument("--out",required=True); q.add_argument("--job",choices=JOBS,required=True); q.add_argument("--device",type=int,required=True)
    for m in ("lock-training","release","merge"):
        q=sub.add_parser(m); q.add_argument("--out",required=True)
    a=p.parse_args()
    {"self-test":lambda _:self_test(),"prepare":prepare,"smoke":smoke,"train":train,"lock-training":lock,
      "replay":lambda a:score(a),"release":release,"score":lambda a:score(a,True),"merge":merge}[a.mode](a)
if __name__=="__main__": main()

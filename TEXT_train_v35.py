"""V35 fixed scalar soft ordinal boundary pilot.
Two paired D/E seed18 trainings, historical V27 Shared+PBR comparator.
Original Train partitions only; no original Valid or Test scoring.
Derived from the historical V32 pilot infrastructure; no ranking or model changes.
"""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse,gc,sys,subprocess,tarfile,time,tempfile,hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import TEXT_train_v27 as old
from TEXT_train_v27 import (v25,v15,dual,tr,det,strict,seed_all,sha256,
    metric_dict,MetricsTop,require,read,atomic)

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"audit_outputs/v35_ordinal_boundary"
LOG=ROOT/"audit_logs/v35"
ARCHIVE=ROOT/"TEXT_v35_ordinal_boundary_results.tar.gz"
PRIOR=ROOT/"audit_outputs/v27_mosi_eaca_polarity_boundary"
V28=ROOT/"audit_outputs/v28_mosi_eaca_full_train"
V28_PINS={"locked_manifest.json":"6771dac9faf2333ec3713282ae52b62212a809220681187ef97f4349c4f036a8",
"training_lock.json":"e90a603c2aa733f880d6fd10597006a091f8d69915a0b7b1c4cb9835c77096fc",
"report.json":"a022892ac842ba6726b0283312dc070677616d6272137a80577ff38fe5feb80a",
"valid_predictions.npz":"6118528cbef3abfced030effe2b5e1977fe179dc74f0730110ec71713a306665"}
V28_WEIGHT_PINS={"shared_pbr18":"4cce5950bc0c651670a6130ffaa294b996cf825d191d71ad1721435c85fb6685",
"shared_pbr1111":"21fb9343c6e0bfddabc9022afd498659d73917e6f7836952d9bc3eaa4dde416e",
"shared_pbr1112":"caeac21543ee390738e098cd2a57b1fc5e0724fd21496f84215ad16a146d4a4a"}
V27_PIN="f45c3c2de0df27d5fa4b2fd4a591ae2c5b605bc0c5be5fba82002641fefe2459"

HEAD="5a17ae9ed747d1444373bd5d9195d82bb3a0ad14"
V27_HEAD="bc474a18ef1e1efd98adaaf68e0657567c3924be"
V27_MANIFEST_PINS={"D":"fc899989ab578f9274b7bc5b72c5a11cc14b8f84ebf34bd14c10d84dfb9f85af",
                   "E":"8aaaa159ed33f9f3bf922648db1dd43bb72582c37bed28824d38a82e0c40aff0"}
REF="s18a"; SEED=18; FOLDS=("D","E"); MODES=("ordinal",)
JOBS={f+"_ordinal":dict(fold=f,mode="ordinal",seed=SEED,ref=REF) for f in FOLDS}
EPOCHS=old.EPOCHS
WEIGHT=.2; TAU=.5; BOUNDARIES=(-2.5,-1.5,-.5,.5,1.5,2.5)
SPEC=dict(protocol="V35 fixed seed18 scalar soft ordinal boundary pilot",baseline="historical V27 shared_pbr_s18a",
    variants=list(MODES),epochs=EPOCHS,batch_size=64,seed=SEED,
    real_loss=old.LOSS,pbr_lambda=1.,pbr_cap=.25,
    auxiliary="BCE-with-logits, soft cumulative thresholds from continuous labels",
    auxiliary_weight=WEIGHT,tau=TAU,boundaries=list(BOUNDARIES),reduction="mean over sample and boundary",
    selection="single minimum exact selection MAE; earliest tie; both locked and replayed before Outer",
    gate=dict(pooled_mae_gain=.003,each_fold_mae_gain_strict=True,pooled_other_seven_nondecrease=True,
        one_acc5_acc7_strict_increase=True),
    original_valid_access=False,original_test_access=False)
LIMITS=[
 "Seed18 pilot only. Pass permits follow-up seeds on D/E, not full-Train or Test promotion.",
 "D/E are repeatedly inspected development partitions from original Train; fit sets overlap, Outer groups are disjoint.",
 "No parameter or inference change. V28 full-train weights must never initialize an internal fold.",
 "Soft boundary targets are deterministic transforms of the single label, not annotator uncertainty.",
 "Fixed tau=.5 and weight=.2, no sweep. Historical V27 comparator not retrained.",
 "Auxiliary scalar gradient aligns with MSE for each sample, but parameter gradients need not align.",
 "No claim of novelty, enhancement of explanation utilization, or generalization before evidence.",
 "V17.1 7-bin expectation head previously improved D MAE; CDF increment did not. V35 does not use a seven-bin head or CDF squared loss.",
 "No original Valid or Test scoring; trusted pickle deserializes container."
]

def context():
    require(v15.head()==HEAD and not subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],text=True).strip(),"Keep V28 tracked HEAD")
    require(os.environ.get("PYTHONHASHSEED")=="18" and os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8" and "CUDA_VISIBLE_DEVICES" not in os.environ,"Launch environment")
    require(sha256(PRIOR/"report.json")==V27_PIN,"Historical report changed")
    h=read(PRIOR/"report.json")
    require(h["status"]=="complete" and h["original_test_release"] is False,"History binding")
    require(old.CAP==.25 and old.LAMBDA==1. and old.SEEDS[REF]==SEED and v15.BATCH==64,"Protocol changed")
    return h

def preserve_check():
    for n,h in V28_PINS.items(): require(sha256(V28/n)==h,"V28 preserved artifact mismatch "+n)
    for j,h in V28_WEIGHT_PINS.items(): require(sha256(V28/"jobs"/j/"mae.pth")==h,"V28 weight mismatch "+j)
    # These weights are checked for preservation only; never loaded by V35.


def historical_manifest(root,f):
    # Archived V27 commit is distinct from current V35 runtime HEAD.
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
    require(sha256(d/"single.pth")==b["checkpoint_sha256"],"V27 reference checkpoint changed")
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
    return dict(spec=SPEC,jobs=JOBS,head=HEAD,v27_head=V27_HEAD,v27_manifest_pins=V27_MANIFEST_PINS,v27_pin=V27_PIN,v28_pins=V28_PINS,v28_weight_pins=V28_WEIGHT_PINS,refs=refs,
        limitations=LIMITS,script_sha256=sha256(Path(__file__)))

def get_lock():
    l=read(OUT/"locked_manifest.json")
    require(l==manifest_record(),"Manifest changed")
    return l

def ordinal_loss(p,y):
    p=p.reshape(-1); y=y.reshape(-1)
    require(p.shape==y.shape and p.numel()>0,"Ordinal input shape")
    t=p.new_tensor(BOUNDARIES)
    z=(p[:,None]-t)/TAU
    with torch.no_grad():
        target=torch.sigmoid((y.to(p.dtype)[:,None]-t)/TAU)
    return F.binary_cross_entropy_with_logits(z,target,reduction="mean")

def objective(p,y,weight=WEIGHT):
    real,mse,pen=old.objective(p,y)
    aux=ordinal_loss(p,y)
    return (real if weight==0. else real+weight*aux),mse,pen,aux

def step(model,opt,b,target):
    opt.zero_grad(set_to_none=True)
    p=model(**b).reshape(-1); target=target.reshape(-1)
    loss,mse,pen,aux=objective(p,target)
    require(all(bool(torch.isfinite(x)) for x in (loss,mse,pen,aux)),"Nonfinite loss")
    loss.backward(); opt.step()
    return [float(x.detach()) for x in (loss,mse,pen,aux)]

def setup(job,gpu):
    c=JOBS[job]; l,d,r,z=reference(c["fold"])
    ma,full,ix,env=old.setup(l,REF,gpu)
    require(ma.seed==SEED and ma.batch_size==64,"Setup protocol")
    return l,ma,full,ix,env

def train_epoch(model,opt,fit,fy,ma,e):
    model.train(); order=np.random.default_rng(ma.seed+100000+e).permutation(len(fy))
    total=np.zeros(4,dtype=np.float64)
    for start in range(0,len(order),ma.batch_size):
        ix=order[start:start+ma.batch_size]; b,target=tr.make_batch(fit,fy,ix,ma.device_obj)
        total+=np.asarray(step(model,opt,b,target))*len(ix)
    return (total/len(fy)).tolist()

def smoke(job,gpu):
    get_lock(); c=JOBS[job]; l,ma,full,ix,env=setup(job,gpu)
    fit,fy,_,fg=v15.subset(*full,ix["fit"]); sel,sy,_,_=v15.subset(*full,ix["selection"])
    model,opt,sch,init=v25.build(l,REF,ma)
    order=np.random.default_rng(SEED+100001).permutation(len(fy))
    ii=order[:ma.batch_size]
    b,y=tr.make_batch(fit,fy,ii,ma.device_obj)
    model.train()
    with old.patch(model,"shared_pbr"):
        # Audit relative scalar gradient (not parameter gradient), then use a fresh ordinary forward for the actual step.
        # Do not consume model RNG for diagnostics: use synthetic scalar leaf at real labels from fit.
        yy=y.reshape(-1).detach()
        pp=torch.zeros_like(yy,requires_grad=True)
        base=old.objective(pp,yy)[0]
        aa=ordinal_loss(pp,yy)
        gb=torch.autograd.grad(base,pp)[0]; ga=torch.autograd.grad(aa,pp)[0]
        ratio=float((WEIGHT*ga.norm()/gb.norm().clamp_min(1e-12)).detach())
        require(np.isfinite(ratio),"Nonfinite gradient ratio")
        loss=step(model,opt,b,y)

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
        init=init,loss=loss,synthetic_zero_prediction_aux_to_base_grad_ratio=ratio,max_abs=0.))
    print("V35_GPU_SMOKE_PASS",job,flush=True)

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
            loss,mse,pen,aux=train_epoch(model,opt,fit,fy,ma,e)
            mm,p,_=tr.evaluate(model,sel,sy,ma,metric); preds.append(p.copy())
            val=mm["MAE_exact"]
            det.append(d/"epoch_trace.jsonl",dict(epoch=e,bert_lr=bl,other_lr=ol,
                train_loss=loss,train_mse=mse,train_pbr=pen,train_ordinal=aux,metrics=mm,
                selection_sha256=det.array_hash(p),full_state=det.full_state(model),rng=det.rng_state(ma.device_obj)))
            if best is None or val<best["criterion"]:
                best=dict(epoch=e,criterion=val,metrics=mm); tr.atomic_checkpoint(d/"single.pth",model,e,mm,cfg)
            sch.step(); atomic(d/"progress.json",dict(completed_epochs=e,best=best))
            print("V35_EPOCH",job,e,val,"ordinal",aux,"best",best["epoch"],flush=True)
    np.savez_compressed(d/"selection_epochs.npz",pred=np.stack(preds),labels=sy.numpy(),ids=si,groups=sg)
    best["checkpoint_sha256"]=sha256(d/"single.pth")
    files={n:sha256(d/n) for n in ("config.json","initial.json","environment.json","epoch_trace.jsonl","selection_epochs.npz","progress.json")}
    atomic(d/"training_report.json",dict(status="complete",config=cfg,best={"single":best},files=files))
    print("V35_TRAIN_COMPLETE",job,flush=True)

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
        require(all(row[k]==base[k] for k in ("epoch","bert_lr","other_lr")) and all(np.isfinite(row[k]) and row[k]>=0 for k in ("train_loss","train_mse","train_pbr","train_ordinal"))
            and abs(row["train_loss"]-row["train_mse"]-row["train_pbr"]-WEIGHT*row["train_ordinal"])<1e-5,"LR/loss mismatch")
        require(row["train_ordinal"]>=0,"Ordinal BCE invalid")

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
    # Both fixed jobs must verify before releasing any new Outer predictions.

    atomic(OUT/"training_lock.json",dict(manifest_sha256=sha256(OUT/"locked_manifest.json"),
        reports={j:sha256(OUT/"jobs"/j/"training_report.json") for j in JOBS}))
    print("V35_TRAINING_LOCK_COMPLETE",flush=True)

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
    print("V35_OUTER_COMPLETE" if outer else "V35_REPLAY_PASS",job,flush=True)

def stats(ar):
    p=np.asarray(ar["pred"],dtype=float).reshape(-1); y=np.asarray(ar["labels"],dtype=float).reshape(-1)
    require(p.shape==y.shape and np.isfinite(p).all() and np.isfinite(y).all(),"Stats array mismatch")
    mag=np.abs(np.abs(p)-np.abs(y)); err=np.abs(p-y); a=np.abs(y)
    regions={}
    for key,mask in (("neutral",a==0),("weak",(a>0)&(a<=1)),("medium",(a>1)&(a<=2)),("strong",a>2)):
        regions[key]=dict(n=int(mask.sum()),mae=float(err[mask].mean()) if mask.any() else None,
            magnitude_error=float(mag[mask].mean()) if mask.any() else None,
            signed_magnitude_bias=float((np.abs(p[mask])-a[mask]).mean()) if mask.any() else None,
            extra_polarity=float((err[mask]-mag[mask]).mean()) if mask.any() else None,
            nonzero_sign_errors=int(((p[mask]>0)!=(y[mask]>0)).sum()) if key!="neutral" else None)
    return dict(metrics=v15.both_metrics(ar["pred"],ar["labels"]),regions=regions,
        magnitude=float(mag.mean()),extra_polarity=float((err-mag).mean()))

def contrast(a,b):
    dual.paired(a,b); x=stats(a); y=stats(b); g=a["groups"]
    d=np.abs(a["pred"].astype(float)-a["labels"])-np.abs(b["pred"].astype(float)-b["labels"])
    return dict(mae_gain=float(d.mean()),conditional_video_ci=v15.v7.interval(d,g),
        magnitude_gain=x["magnitude"]-y["magnitude"],
        metric_gains={k:y["metrics"][k]-x["metrics"][k] for k in old.BINARY+old.OTHER})

def merge():
    get_lock(); require(read(OUT/"release.json")==release_record(),"Release binding")
    arr={}; refs={}; per_fold={}
    for f in FOLDS:
        l,d,r,z=reference(f); arr[f,"shared_pbr"]=z
        refs[f]=dict(epoch=r["best"]["single"]["epoch"],sha256=sha256(d/"single_outer.npz"))
        j=f+"_ordinal"; p=OUT/"jobs"/j; q=read(p/"outer_report.json"); r,h,s=verify(j)
        require(q["job"]==j and q["choice"]==r["best"]["single"] and q["release_sha256"]==sha256(OUT/"release.json")
            and q["state_unchanged"] is True and q["max_abs"]==0. and q["predictions_sha256"]==sha256(p/"single_outer.npz"),"Outer binding")
        a=dual.load_npz(p/"single_outer.npz"); dual.check_array(a,l,"outer"); dual.paired(z,a)
        require(v15.both_metrics(a["pred"],a["labels"])==q["metrics"],"Outer metrics")
        arr[f,"ordinal"]=a
        per_fold[f]=dict(stats={m:stats(arr[f,m]) for m in ("shared_pbr","ordinal")},
            contrast=contrast(z,a))
    require(not set(arr["D","shared_pbr"]["groups"])&set(arr["E","shared_pbr"]["groups"]),"Outer overlap")
    pooled={m:{k:np.concatenate([arr[f,m][k] for f in FOLDS]) for k in ("pred","labels","ids","groups")} for m in ("shared_pbr","ordinal")}
    q=contrast(pooled["shared_pbr"],pooled["ordinal"]); mg=q["metric_gains"]; tol=1e-12
    checks=dict(pooled_mae=q["mae_gain"]>=.003,each_fold_mae=all(per_fold[f]["contrast"]["mae_gain"]>0 for f in FOLDS),
        **{k:mg[k]>=-tol for k in old.BINARY+old.OTHER},
        acc5_or_acc7_strict=max(mg["Mult_acc_5"],mg["Mult_acc_7"])>tol)
    screen=dict(passed=all(checks.values()),checks=checks)
    ref=pooled["shared_pbr"]
    np.savez_compressed(OUT/"outer_predictions.npz",labels=ref["labels"],ids=ref["ids"],groups=ref["groups"],
        folds=np.concatenate([np.repeat(f,len(arr[f,"shared_pbr"]["labels"])) for f in FOLDS]),
        **{m:ar["pred"] for m,ar in pooled.items()})
    atomic(OUT/"report.json",dict(status="complete",spec=SPEC,limitations=LIMITS,manifest_sha256=sha256(OUT/"locked_manifest.json"),
        release_sha256=sha256(OUT/"release.json"),references=refs,folds=per_fold,
        pooled=dict(stats={m:stats(a) for m,a in pooled.items()},contrast=q),
        screen=screen,outer_predictions_sha256=sha256(OUT/"outer_predictions.npz"),original_valid_access=False,original_test_release=False,
        decision="V35_DE_PILOT_PASS: confirm additional seeds; no automatic promotion" if screen["passed"] else "STOP_SAFE_V35_SCREEN_FAILED"))
    print("V35_DE_PILOT_PASS" if screen["passed"] else "STOP_SAFE_V35_SCREEN_FAILED",screen,"gains",q,flush=True)
    print("V35_COMPLETE",flush=True)

def self_test():
    old.self_test()
    for dtype in (torch.float32,torch.float64):
        y=torch.tensor([-3.,-2.5,-1.4,-.5,0.,.5,1.8,2.5,3.],dtype=dtype)
        p=y.clone().requires_grad_(True)
        loss=ordinal_loss(p,y); g=torch.autograd.grad(loss,p)[0]
        require(torch.isfinite(loss) and g.abs().max().item()<1e-7,"Truth gradient")
        p=(y+torch.tensor([1.,-1.,.1,-.1,.3,-.3,2.,-2.,.5],dtype=dtype)).requires_grad_(True)
        aux=ordinal_loss(p,y); g=torch.autograd.grad(aux,p)[0]
        require(bool(((p.detach()-y)*g>0).all()),"Scalar gradient direction")
        require(torch.equal(ordinal_loss(p[:,None],y[:,None]),aux),"Column reshape parity")
        base=old.objective(p,y); zero=objective(p,y,0.)
        require(all(torch.equal(a,b) for a,b in zip(base,zero[:3])),"Lambda=0 parity")
        g0=torch.autograd.grad(base[0],p)[0]; gz=torch.autograd.grad(zero[0],p)[0]
        require(torch.equal(g0,gz),"Lambda=0 gradient parity")
        p=torch.tensor([-1e4,1e4],dtype=dtype,requires_grad=True)
        loss=ordinal_loss(p,y[:2]); loss.backward()
        require(torch.isfinite(loss) and torch.isfinite(p.grad).all(),"Extreme finite")
    print("V35_CPU_SELF_TEST_PASS",flush=True)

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
        require(not bad,"STOP_SAFE_V35_PHASE_FAILED "+stage)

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
    l=manifest_record(); OUT.mkdir(parents=True); (OUT/"jobs").mkdir(); (OUT/"smoke").mkdir(); LOG.mkdir(parents=True)
    try:
        atomic(OUT/"locked_manifest.json",l)
        phase("smoke",gpus); phase("train",gpus); lock_training(); phase("replay",gpus)
        atomic(OUT/"release.json",release_record()); phase("score",gpus); merge()
        pack(ARCHIVE); print("V35_ARCHIVE_CHECK_PASS",ARCHIVE,flush=True)
    except Exception:
        p=ROOT/("TEXT_v35_failed_"+time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid())+".tar.gz")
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
        preserve_check(); l=manifest_record()
        print("V35_PREFLIGHT_PASS", {f:dict(manifest_sha256=r["manifest_sha256"],counts=r["fold"]["counts"],choice=r["choice"]["epoch"]) for f,r in l["refs"].items()},flush=True)
    elif a.mode=="run": run([int(x) for x in a.gpus.split(",")])
    elif a.mode=="smoke": smoke(a.job,a.device)
    elif a.mode=="train": train(a.job,a.device)
    else: score(a.job,a.device,a.mode=="score")
if __name__=="__main__": main()


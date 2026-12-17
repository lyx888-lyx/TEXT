"""V32 pilot: same-polarity real-sample intensity ranking.
Fixed D/E Train-derived splits, seed18, four trainings.
Shared+PBR plus zero-margin or label-capped margin ranking. No virtual samples.
No original Valid or Test; this is a development-only screen.
"""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse,gc,sys,subprocess,tarfile,time,tempfile,hashlib
from pathlib import Path
import numpy as np
import torch
import TEXT_train_v27 as old
from TEXT_train_v27 import (v25,v15,dual,tr,det,strict,seed_all,sha256,
    metric_dict,MetricsTop,require,read,atomic)

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"audit_outputs/v32_intensity_ranking"
LOG=ROOT/"audit_logs/v32"
ARCHIVE=ROOT/"TEXT_v32_intensity_ranking_results.tar.gz"
PRIOR=ROOT/"audit_outputs/v27_mosi_eaca_polarity_boundary"
V31B_REPORT=ROOT/"audit_outputs/v31b_boundary_interpolation/report.json"
V31B_PIN="80498d146b209e6f737ef4609737f2ae8ea6a09bf396af3ab40a006b6ba85906"
V31A=ROOT/"audit_outputs/v31a_mosi_global_residual/report.json"
V27_PIN="f45c3c2de0df27d5fa4b2fd4a591ae2c5b605bc0c5be5fba82002641fefe2459"
V31A_PIN="e7148a6160ac7a203766e85ef5ef877a3b1ff3ced7e457620c2c5a7cfcbe6a17"
HEAD="5a17ae9ed747d1444373bd5d9195d82bb3a0ad14"
V27_HEAD="bc474a18ef1e1efd98adaaf68e0657567c3924be"
V27_MANIFEST_PINS={"D":"fc899989ab578f9274b7bc5b72c5a11cc14b8f84ebf34bd14c10d84dfb9f85af",
                   "E":"8aaaa159ed33f9f3bf922648db1dd43bb72582c37bed28824d38a82e0c40aff0"}
REF="s18a"; SEED=18; FOLDS=("D","E"); MODES=("order","margin")
JOBS={f+"_"+m:dict(fold=f,mode=m,seed=SEED,ref=REF) for f in FOLDS for m in MODES}
EPOCHS=old.EPOCHS
WEIGHT=.2; MAX_PAIRS=16; MIN_GAP=.5; MARGIN_SCALE=.25
GAP_TOL=1e-7
SPEC=dict(protocol="V32 fixed seed18 D/E intensity ranking pilot",baseline="historical V27 shared_pbr_s18a",
    variants=list(MODES),epochs=EPOCHS,batch_size=64,seed=SEED,
    real_loss=old.LOSS,pbr_lambda=1.,pbr_cap=.25,
    auxiliary="mean squared hinge of predicted signed intensity difference",
    auxiliary_weight=WEIGHT,max_pairs_per_batch=MAX_PAIRS,min_label_gap=MIN_GAP,gap_tolerance=GAP_TOL,
    endpoints="distinct real samples in same batch, different videos, same nonzero label sign, magnitude gap >= .5",
    intensity="label sign times ordinary scalar prediction; target ordering weak to strong",
    order="zero margin squared hinge",margin="positive margin .25 * min(abs(label magnitude difference),1.)",
    count="min(16, eligible unordered pairs), sample uniformly without replacement, same pairs in both variants",
    rng="independent local NumPy generator; no extra encoder/head forward, no virtual samples",
    selection="single minimum exact selection MAE; earliest tie; all four locked and replayed before Outer",
    gate=dict(pooled_mae_gain=.005,each_fold_mae_gain=0.,pooled_rank_error_gain=.01,
        each_fold_rank_error_gain=0.,pooled_magnitude_gain=0.,pooled_binary_nondecrease=True,
        pooled_acc5_acc7_nondecrease=True,one_acc5_acc7_strict_increase=True,max_corr_drop=.002,
        margin_vs_order_mae_gain_for_preference=.002,margin_vs_order_rank_nondecrease=True),
    original_valid_access=False,original_test_access=False)
LIMITS=[
 "Seed18 pilot only. Pass permits follow-up seeds on D/E, not full-Train or Test promotion.",
 "D/E are repeatedly inspected development partitions from original Train; fit sets overlap, Outer groups are disjoint.",
 "No parameter or inference change. Auxiliary loss uses the ordinary real scalar predictions without detaching.",
 "Same-label polarity restriction and cross-video restriction are common to both new variants. Zero-margin contrast isolates the effect of the positive margin, not every ranking implementation.",
 "Pairwise samples are correlated; pooled rank rates combine counts within each fold, never compare predictions across separately trained fold models.",
 "Inversion counts include exact ties. Positive-margin active rate is a diagnostic, not a second selection rule.",
 "Order loss alone has no incentive to separate already correctly ordered predictions. Positive margin stays below true label gap; no guarantee of generalization.",
 "Fixed .2 loss, .25 margin scale, 16 pairs, .5 gap; no sweep. Historical V27 comparator not retrained.",
 "A failure stops these configurations, not all ordinal approaches. Conditional video bootstrap for MAE is descriptive.",
 "No original Valid or Test scoring; trusted pickle deserializes container."
]

def context():
    require(v15.head()==HEAD and not subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],text=True).strip(),"Keep V28 tracked HEAD")
    require(os.environ.get("PYTHONHASHSEED")=="18" and os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8" and "CUDA_VISIBLE_DEVICES" not in os.environ,"Launch environment")
    require(sha256(PRIOR/"report.json")==V27_PIN and sha256(V31A)==V31A_PIN,"Historical report changed")
    require(sha256(V31B_REPORT)==V31B_PIN,"V31B report changed")
    h=read(PRIOR/"report.json"); a=read(V31A); b=read(V31B_REPORT)
    require(b["status"]=="complete" and b["original_test_release"] is False
        and b["original_valid_access"] is False and all(not b["screen"][m]["passed"] for m in ("random","boundary")),"V31B history binding")
    require(h["status"]==a["status"]=="complete" and h["original_test_release"] is False and a["original_test_release"] is False and a["screen"]["passed"] is False,"History binding")
    require(old.CAP==.25 and old.LAMBDA==1. and old.SEEDS[REF]==SEED and v15.BATCH==64,"Protocol changed")
    return h

def historical_manifest(root,f):
    # Archived V27 commit is distinct from current V32 runtime HEAD.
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
    return dict(spec=SPEC,jobs=JOBS,head=HEAD,v27_head=V27_HEAD,v27_manifest_pins=V27_MANIFEST_PINS,v27_pin=V27_PIN,v31a_pin=V31A_PIN,v31b_pin=V31B_PIN,refs=refs,
        limitations=LIMITS,script_sha256=sha256(Path(__file__)))

def get_lock():
    l=read(OUT/"locked_manifest.json")
    require(l==manifest_record(),"Manifest changed")
    return l

def eligible_pairs(y,g):
    y=np.asarray(y,dtype=np.float64); g=np.asarray(g)
    require(y.ndim==1 and g.shape==y.shape and np.isfinite(y).all(),"Pair input")
    i,j=np.triu_indices(len(y),1)
    gap=np.abs(np.abs(y[j])-np.abs(y[i]))
    valid=(g[i]!=g[j])&(y[i]*y[j]>0)&(gap>=MIN_GAP-GAP_TOL)
    i,j=i[valid],j[valid]
    asc=np.abs(y[i])<np.abs(y[j])
    w=np.where(asc,i,j); s=np.where(asc,j,i)
    return np.stack((w,s),1)

def pairs(y,g,rng):
    all_pairs=eligible_pairs(y,g)
    n=min(MAX_PAIRS,len(all_pairs))
    if not n: return np.empty((0,2),dtype=np.int64)
    return all_pairs[rng.choice(len(all_pairs),size=n,replace=False)]

def rank_loss(p,y,ix,mode):
    require(mode in MODES and p.shape==y.shape and p.ndim==1,"Rank input")
    counts=dict(pairs=len(ix),positive=0,negative=0,inversions=0,active=0)
    if not len(ix): return p.sum()*0.,counts
    w=torch.as_tensor(ix[:,0].copy(),dtype=torch.long,device=p.device)
    s=torch.as_tensor(ix[:,1].copy(),dtype=torch.long,device=p.device)
    sign=y[s].sign()
    gap64=y[s].double().abs()-y[w].double().abs()
    gap=gap64.to(p.dtype)
    require(bool((sign*y[w]>0).all()) and bool((gap64>=MIN_GAP-GAP_TOL).all()),"Invalid rank pair")
    diff=sign*(p[s]-p[w])
    margin=MARGIN_SCALE*gap.clamp(max=1.) if mode=="margin" else torch.zeros_like(gap)
    loss=(margin-diff).clamp_min(0.).square().mean()
    counts.update(positive=int((sign>0).sum().item()),negative=int((sign<0).sum().item()),
        inversions=int((diff<=0).sum().item()),active=int((diff<margin).sum().item()))
    return loss,counts

def step(model,opt,b,target,g,mode,e,bi):
    opt.zero_grad(set_to_none=True)
    target=target.reshape(-1)
    p=model(**b).reshape(-1)
    real,mse,pen=old.objective(p,target)
    rng=np.random.default_rng(320018+1000*e+bi)
    ix=pairs(target.detach().cpu().numpy(),g,rng)
    rank,counts=rank_loss(p,target,ix,mode)
    loss=real+WEIGHT*rank
    require(all(bool(torch.isfinite(x)) for x in (loss,mse,pen,rank)),"Nonfinite loss")
    loss.backward(); opt.step()
    return [float(x.detach()) for x in (loss,mse,pen,rank)],counts,ix

def setup(job,gpu):
    c=JOBS[job]; l,d,r,z=reference(c["fold"])
    ma,full,ix,env=old.setup(l,REF,gpu)
    require(ma.seed==SEED and ma.batch_size==64,"Setup protocol")
    return l,ma,full,ix,env

def train_epoch(model,opt,fit,fy,fg,ma,mode,e):
    model.train(); order=np.random.default_rng(ma.seed+100000+e).permutation(len(fy))
    total=np.zeros(4,dtype=np.float64); counts=dict(pairs=0,positive=0,negative=0,inversions=0,active=0)
    fingerprint=hashlib.sha256()
    for bi,start in enumerate(range(0,len(order),ma.batch_size)):
        ix=order[start:start+ma.batch_size]; b,target=tr.make_batch(fit,fy,ix,ma.device_obj)
        losses,q,pair_idx=step(model,opt,b,target,fg[ix],mode,e,bi)
        fingerprint.update(np.asarray([bi,len(pair_idx)],dtype="<i8").tobytes())
        fingerprint.update(np.asarray(ix[pair_idx],dtype="<i8").tobytes())
        total+=np.asarray(losses)*len(ix)
        for k in counts: counts[k]+=q[k]
    return (total/len(fy)).tolist(),counts,fingerprint.hexdigest()

def smoke(job,gpu):
    get_lock(); c=JOBS[job]; l,ma,full,ix,env=setup(job,gpu)
    fit,fy,_,fg=v15.subset(*full,ix["fit"]); sel,sy,_,_=v15.subset(*full,ix["selection"])
    model,opt,sch,init=v25.build(l,REF,ma)
    order=np.random.default_rng(SEED+100001).permutation(len(fy))
    # First feasible real training batch, fixed order.
    for bi,start in enumerate(range(0,len(order),ma.batch_size)):
        ii=order[start:start+ma.batch_size]
        if len(pairs(fy[ii].numpy().reshape(-1),fg[ii],np.random.default_rng(1))): break
    else: raise RuntimeError("No feasible intensity pair")
    b,y=tr.make_batch(fit,fy,ii,ma.device_obj)
    model.train()
    with old.patch(model,"shared_pbr"):
        loss,count,_=step(model,opt,b,y,fg[ii],c["mode"],1,bi)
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
    print("V32_GPU_SMOKE_PASS",job,flush=True)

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
            (loss,mse,pen,rank),counts,pair_sha=train_epoch(model,opt,fit,fy,fg,ma,c["mode"],e)
            mm,p,_=tr.evaluate(model,sel,sy,ma,metric); preds.append(p.copy())
            val=mm["MAE_exact"]
            det.append(d/"epoch_trace.jsonl",dict(epoch=e,bert_lr=bl,other_lr=ol,
                train_loss=loss,train_mse=mse,train_pbr=pen,train_rank=rank,counts=counts,pair_sha256=pair_sha,metrics=mm,
                selection_sha256=det.array_hash(p),full_state=det.full_state(model),rng=det.rng_state(ma.device_obj)))
            if best is None or val<best["criterion"]:
                best=dict(epoch=e,criterion=val,metrics=mm); tr.atomic_checkpoint(d/"single.pth",model,e,mm,cfg)
            sch.step(); atomic(d/"progress.json",dict(completed_epochs=e,best=best))
            print("V32_EPOCH",job,e,val,"rank",rank,"pairs",counts,"best",best["epoch"],flush=True)
    np.savez_compressed(d/"selection_epochs.npz",pred=np.stack(preds),labels=sy.numpy(),ids=si,groups=sg)
    best["checkpoint_sha256"]=sha256(d/"single.pth")
    files={n:sha256(d/n) for n in ("config.json","initial.json","environment.json","epoch_trace.jsonl","selection_epochs.npz","progress.json")}
    atomic(d/"training_report.json",dict(status="complete",config=cfg,best={"single":best},files=files))
    print("V32_TRAIN_COMPLETE",job,flush=True)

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
        require(all(row[k]==base[k] for k in ("epoch","bert_lr","other_lr")) and all(np.isfinite(row[k]) and row[k]>=0 for k in ("train_loss","train_mse","train_pbr","train_rank"))
            and abs(row["train_loss"]-row["train_mse"]-row["train_pbr"]-WEIGHT*row["train_rank"])<1e-5,"LR/loss mismatch")
        count=row["counts"]
        require(count["pairs"]==count["positive"]+count["negative"] and all(count["pairs"]>=count[k]>=0 for k in ("inversions","active")),"Pair counts")
        if c["mode"]=="order": require(count["active"]<=count["inversions"],"Order count violation")
        else: require(count["active"]>=count["inversions"],"Margin count violation")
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
        require([(x["pair_sha256"],tuple(x["counts"][k] for k in ("pairs","positive","negative"))) for x in histories[f+"_order"]]
            ==[(x["pair_sha256"],tuple(x["counts"][k] for k in ("pairs","positive","negative"))) for x in histories[f+"_margin"]],"Auxiliary pairs/dose differs")
    atomic(OUT/"training_lock.json",dict(manifest_sha256=sha256(OUT/"locked_manifest.json"),
        reports={j:sha256(OUT/"jobs"/j/"training_report.json") for j in JOBS}))
    print("V32_TRAINING_LOCK_COMPLETE",flush=True)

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
    print("V32_OUTER_COMPLETE" if outer else "V32_REPLAY_PASS",job,flush=True)

def stats(ar):
    p=ar["pred"]; y=ar["labels"]; mask=(np.abs(y)<=.5)&(y!=0)
    require(mask.any(),"Weak group absent")
    mag=np.abs(np.abs(p.astype(float))-np.abs(y)); err=np.abs(p.astype(float)-y)
    return dict(metrics=v15.both_metrics(p,y),weak_n=int(mask.sum()),weak_mae=float(err[mask].mean()),
        weak_acc=float(((p[mask]>0)==(y[mask]>0)).mean()),magnitude=float(mag.mean()),extra_polarity=float((err-mag).mean()))

def rank_counts(ar):
    p=np.asarray(ar["pred"],dtype=float); y=np.asarray(ar["labels"],dtype=float)
    ix=eligible_pairs(y,ar["groups"]); w,s=ix.T
    gap=np.abs(y[s])-np.abs(y[w]); diff=np.sign(y[s])*(p[s]-p[w])
    correct=(p[s]*y[s]>0)&(p[w]*y[w]>0)
    return dict(pairs=len(ix),inversions=int((diff<=0).sum()),
        margin_violations=int((diff<MARGIN_SCALE*np.minimum(gap,1.)).sum()),
        both_correct_pairs=int(correct.sum()),both_correct_inversions=int(((diff<=0)&correct).sum()))

def rank_summary(counts):
    require(counts["pairs"]>0,"Insufficient rank pairs")
    return dict(**counts,rank_error=counts["inversions"]/counts["pairs"],
        margin_violation_rate=counts["margin_violations"]/counts["pairs"],
        rank_error_both_correct=counts["both_correct_inversions"]/counts["both_correct_pairs"] if counts["both_correct_pairs"] else None)

def contrast(a,b,ra,rb):
    dual.paired(a,b); x=stats(a); y=stats(b); g=a["groups"]
    d=np.abs(a["pred"].astype(float)-a["labels"])-np.abs(b["pred"].astype(float)-b["labels"])
    return dict(mae_gain=float(d.mean()),conditional_video_ci=v15.v7.interval(d,g),
        magnitude_gain=x["magnitude"]-y["magnitude"],weak_mae_gain=x["weak_mae"]-y["weak_mae"],
        weak_acc_gain=y["weak_acc"]-x["weak_acc"],rank_error_gain=ra["rank_error"]-rb["rank_error"],
        margin_violation_gain=ra["margin_violation_rate"]-rb["margin_violation_rate"],
        metric_gains={k:y["metrics"][k]-x["metrics"][k] for k in old.BINARY+old.OTHER})

def merge():
    get_lock(); require(read(OUT/"release.json")==release_record(),"Release binding")
    arr={}; refs={}; per_fold={}; ranks={}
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
        for m in ("shared_pbr",)+MODES: ranks[f,m]=rank_counts(arr[f,m])
        rr={m:rank_summary(ranks[f,m]) for m in ("shared_pbr",)+MODES}
        per_fold[f]=dict(stats={m:stats(arr[f,m]) for m in ("shared_pbr",)+MODES},ranking=rr,
            contrasts={m:contrast(arr[f,"shared_pbr"],arr[f,m],rr["shared_pbr"],rr[m]) for m in MODES},
            margin_vs_order=contrast(arr[f,"order"],arr[f,"margin"],rr["order"],rr["margin"]))
    require(not set(arr["D","shared_pbr"]["groups"])&set(arr["E","shared_pbr"]["groups"]),"Outer overlap")
    pooled={m:{k:np.concatenate([arr[f,m][k] for f in FOLDS]) for k in ("pred","labels","ids","groups")} for m in ("shared_pbr",)+MODES}
    rr={m:rank_summary({k:sum(ranks[f,m][k] for f in FOLDS) for k in ranks[FOLDS[0],m]}) for m in pooled}
    con={m:contrast(pooled["shared_pbr"],pooled[m],rr["shared_pbr"],rr[m]) for m in MODES}
    mo=contrast(pooled["order"],pooled["margin"],rr["order"],rr["margin"])
    screens={}
    for m in MODES:
        q=con[m]; mg=q["metric_gains"]; tol=1e-12
        checks=dict(pooled_mae=q["mae_gain"]>=.005,each_fold_mae=all(per_fold[f]["contrasts"][m]["mae_gain"]>=0 for f in FOLDS),
            pooled_rank=q["rank_error_gain"]>=.01,each_fold_rank=all(per_fold[f]["contrasts"][m]["rank_error_gain"]>=-tol for f in FOLDS),
            magnitude=q["magnitude_gain"]>=0,**{k:mg[k]>=-tol for k in old.BINARY},
            acc5=mg["Mult_acc_5"]>=-tol,acc7=mg["Mult_acc_7"]>=-tol,
            acc5_or_acc7_strict=max(mg["Mult_acc_5"],mg["Mult_acc_7"])>tol,corr=mg["Corr"]>=-.002-tol)
        screens[m]=dict(passed=all(checks.values()),checks=checks)
    margin_advantage=mo["mae_gain"]>=.002 and mo["rank_error_gain"]>=0
    if screens["order"]["passed"]:
        followup="margin" if screens["margin"]["passed"] and margin_advantage else "order"
    else: followup="margin" if screens["margin"]["passed"] else None
    ref=pooled["shared_pbr"]
    np.savez_compressed(OUT/"outer_predictions.npz",labels=ref["labels"],ids=ref["ids"],groups=ref["groups"],
        folds=np.concatenate([np.repeat(f,len(arr[f,"shared_pbr"]["labels"])) for f in FOLDS]),
        **{m:ar["pred"] for m,ar in pooled.items()})
    atomic(OUT/"report.json",dict(status="complete",spec=SPEC,limitations=LIMITS,manifest_sha256=sha256(OUT/"locked_manifest.json"),
        release_sha256=sha256(OUT/"release.json"),references=refs,folds=per_fold,
        pooled=dict(stats={m:stats(a) for m,a in pooled.items()},ranking=rr,contrasts=con,margin_vs_order=mo),
        screen=screens,outer_predictions_sha256=sha256(OUT/"outer_predictions.npz"),original_valid_access=False,original_test_release=False,
        margin_advantage=bool(margin_advantage),followup_candidate=followup,
        decision="pilot only; followup candidate allows additional seeds on D/E, no automatic promotion" if followup else "STOP_SAFE_V32_SCREEN_FAILED"))
    print("V32_SCREEN",screens,"gains", {m:q["mae_gain"] for m,q in con.items()},"followup",followup,flush=True)
    print("V32_COMPLETE",flush=True)

def self_test():
    old.self_test()
    y=np.array([.5,1.,2.,-.5,-1.5,0.,.6]); g=np.array(["a","b","c","d","e","f","a"])
    ix=pairs(y,g,np.random.default_rng(1)); ix2=pairs(y,g,np.random.default_rng(1))
    require(len(ix)>0 and np.array_equal(ix,ix2),"Pair self-test")
    w,s=ix.T
    require(np.all(y[w]*y[s]>0) and np.all(g[w]!=g[s]) and np.all(np.abs(y[s])-np.abs(y[w])>=MIN_GAP-GAP_TOL),"Pair eligibility")
    require(len(pairs(np.ones(4),np.arange(4),np.random.default_rng(1)))==0,"Empty pairs")
    yy=torch.tensor(y,dtype=torch.float64)
    for mode in MODES:
        p=yy.clone().requires_grad_(True); loss,q=rank_loss(p,yy,ix,mode)
        require(loss.item()==0. and q["inversions"]==q["active"]==0,"Truth must satisfy rank objective")
        p=(-yy).requires_grad_(True); loss,q=rank_loss(p,yy,ix,mode); loss.backward()
        require(loss.item()>0. and q["inversions"]==len(ix) and p.grad.abs().sum().item()>0,"Inversion gradient")
        p=torch.zeros_like(yy,requires_grad=True); loss,q=rank_loss(p,yy,ix,mode); loss.backward()
        require((loss.item()>0.)==(mode=="margin"),"Tie behavior")
        loss,q=rank_loss(p,yy,np.empty((0,2),dtype=np.int64),mode)
        require(loss.item()==0. and q["pairs"]==0,"Empty loss")
    print("V32_CPU_SELF_TEST_PASS",flush=True)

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
        require(not bad,"STOP_SAFE_V32_PHASE_FAILED "+stage)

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
        pack(ARCHIVE); print("V32_ARCHIVE_CHECK_PASS",ARCHIVE,flush=True)
    except Exception:
        p=ROOT/("TEXT_v32_failed_"+time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid())+".tar.gz")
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
        print("V32_PREFLIGHT_PASS", {f:dict(manifest_sha256=r["manifest_sha256"],counts=r["fold"]["counts"],choice=r["choice"]["epoch"]) for f,r in l["refs"].items()},flush=True)
    elif a.mode=="run": run([int(x) for x in a.gpus.split(",")])
    elif a.mode=="smoke": smoke(a.job,a.device)
    elif a.mode=="train": train(a.job,a.device)
    else: score(a.job,a.device,a.mode=="score")
if __name__=="__main__": main()

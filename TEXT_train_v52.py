"""V52: training-only shared-consistent channel dropout on EACA clue updates.
Preserve summary update, raw residual, entire inference graph, original PBR and optimizer.
Paired D/E Seed18 only. No original Valid/Test.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"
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
def locations(tag):
    global OUT,LOG,ARCHIVE,TAG
    require(tag.isascii() and tag.replace("_","").isalnum(),"Invalid run name")
    TAG=tag; OUT=ROOT/"audit_outputs"/("v52_"+tag)
    LOG=ROOT/"audit_logs"/("v52_"+tag)
    ARCHIVE=ROOT/("TEXT_v52_"+tag+"_results.tar.gz")
PRIOR=prev.PRIOR
HEAD=prev.HEAD
FOLDS=prev.FOLDS
SEEDS={"s18a":18}
JOBS={j:dict(fold=f,ref=s,seed=SEEDS[s]) for j,(f,s) in prev.JOBS.items() if s in SEEDS}
EPOCHS=old.EPOCHS
NATIVE_CAP=1.
PREV_SHA="ed7944511f670178f5f8b5642dc4a48bbc3478797ee20afcc2ab6f69a05a0d96"
V47_REPORT=ROOT/"audit_outputs/v47_20261220_090348_1744525/report.json"
V47_SHA="414b9bd7553e60655233d709eb62f4e43f77d2204b13c3d59bdd61b7f39d4623"
DROP=.10
METRICS=("MAE_exact","Corr","Mult_acc_7","Mult_acc_5")+old.BINARY+("Has0_F1_standard_weighted","Non0_F1_standard_weighted")
MODES=("base","shared","base_pbr","shared_pbr","v52")
SPEC=dict(protocol="V52 shared-consistent EACA attention-update channel dropout; Seed18 only",
    query="exact V25 shared tail on both branches; preserve 51 positions",
    dropout="train only on attention update into raw evidence residual; one independent channel mask per sample and branch, shared over tail positions 1..50; summary unchanged; inverted expectation",
    drop_probability=DROP,randomness="local NumPy generators per seed/epoch/branch; no consumption of torch model RNG",
    loss=old.LOSS,lambda_pbr=1.,pbr_cap=.25,capacity=1.,top_k=3,num_experts=5,
    epochs=EPOCHS,batch_size=64,parameters=v15.PARAMS,jobs=JOBS,
    audit="exact old shared_pbr checkpoint Selection replay with eval hooks; no inference change",
    selection="earliest exact minimum Selection MAE; lock two jobs then exact replay before Outer",
    gate=dict(selection_futility_both_fold_loss=.01,outer_mae_gain=.003,each_fold_mae_gain_strict=True,selection_mean_mae_gain_min=0.,
       better_base_shared_base_pbr_mae=True,other_seven_and_standard_f1_nondecrease=True,
       acc5_or_acc7_strict=True),
    original_valid_access=False,original_test_access=False)
LIMITS=[
    "One fixed probability .10, no sweep; this is a structured training regularization hypothesis, not a proven improvement or claimed new inference module.",
    "Prior V3 clue-drop blanked explanations in a different model; V33/V34A/V49B changed inference information. V52 never removes whole clues or changes inference.",
    "The tail shares Q in V25; using a common channel mask preserves this query consistency, and the summary/raw residual are undisturbed.",
    "Fit MSE is far below heldout MAE and V50 Fit nonzero sign errors were zero; evidence of train-fit saturation, not proof of why the model generalizes poorly.",
    "Historical seed18 best epochs 57 and 116; preserve 200-epoch budget to avoid premature rejection. Only Seed18 is trained.",
    "Train-derived D/E repeatedly reviewed, fit sets overlap. No original Valid or Test scoring, no automatic promotion.",
    "No input/model parameter, optimizer, LR schedule, batch order, capacity, PBR, or inference changes."
]

def context():
    require(sha256(ROOT/"TEXT_probe_v38a.py")==PREV_SHA,"V38A dependency changed")
    require(sha256(V47_REPORT)==V47_SHA and read(V47_REPORT)["decision"]=="STOP_SAFE_V47_VALID_SCREEN_FAILED","V47 report changed")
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
        previous_script_sha256=PREV_SHA,v47_report_sha256=V47_SHA,v28_weights=prev.V28_WEIGHTS)

def get_lock():
    l=read(OUT/"locked_manifest.json")
    require(l["head"]==HEAD and l["spec"]==SPEC and l["script_sha256"]==sha256(__file__) and l["previous_script_sha256"]==PREV_SHA,"Manifest changed")
    return l

def setup(job,gpu):
    l,d,r,meta=reference(job)
    require(meta==get_lock()["refs"][job],"Reference changed")
    c=JOBS[job]
    ma,full,ix,env=old.setup(l,c["ref"],gpu)
    require(ma.seed==c["seed"] and ma.batch_size==64 and old.FOLD==c["fold"],"Setup protocol")
    return l,ma,full,ix,env

def layers(model):
    found={n:m for n,m in model.named_modules() if isinstance(m,tr.Sample_SparseMoE)}
    require(found and all(m.num_experts==5 and m.top_k==3 for m in found.values()),"Unexpected MoE architecture")
    return found

def channel_mask(rng,n,channels=128,drop=DROP):
    req= require
    req(n>0 and 0<=drop<1 and channels>0,"Mask input")
    return (rng.random((n,1,channels))>=drop).astype(np.float32)/(1.-drop)

@contextmanager
def update_dropout(model,seed,epoch,stats):
    handles=[]
    stats.update(calls=[0,0],rows=[0,0],dropped=[0,0])
    try:
        for i,block in enumerate((model.corss_fusion_audio,model.corss_fusion_visual)):
            layers_=block.CrossTransformerEncoder.layers
            require(len(layers_)==1,"EACA depth changed")
            pre=layers_[0][0]
            rng=np.random.default_rng(seed+520000+100*epoch+i)
            def hook(module,args,output,i=i,rng=rng):
                if not module.training:return output
                require(output.ndim==3 and tuple(output.shape[1:])==(51,128),"Cross update shape")
                m=channel_mask(rng,len(output))
                stats["calls"][i]+=1;stats["rows"][i]+=len(output)
                stats["dropped"][i]+=int((m==0).sum())
                mt=torch.as_tensor(m,device=output.device,dtype=output.dtype)
                # The raw residual is added outside this hook and untouched.
                # The summary remains byte-identical; only tail update channels are dropped.
                return torch.cat((output[:,:1],output[:,1:]*mt),dim=1)
            handles.append(pre.register_forward_hook(hook))
        yield
    finally:
        for h in handles:h.remove()

def train_epoch(model,opt,data,y,ma,e):
    model.train();order=np.random.default_rng(ma.seed+100000+e).permutation(len(y))
    total=np.zeros(3,dtype=np.float64);stats={}
    with update_dropout(model,ma.seed,e,stats):
        for start in range(0,len(order),ma.batch_size):
            ix=order[start:start+ma.batch_size];b,target=tr.make_batch(data,y,ix,ma.device_obj)
            opt.zero_grad(set_to_none=True);p=model(**b).reshape(-1)
            loss,mse,pen=old.objective(p,target)
            require(all(bool(torch.isfinite(x)) for x in (loss,mse,pen)),"Nonfinite objective")
            loss.backward();opt.step()
            total+=np.array([float(x.detach()) for x in (loss,mse,pen)])*len(ix)
    require(stats["rows"]==[len(y),len(y)] and stats["calls"]==[int(np.ceil(len(y)/ma.batch_size))]*2,"Dropout hook coverage")
    fraction=sum(stats["dropped"])/(2*len(y)*128)
    require(.08<=fraction<=.12,"Unexpected dropout rate")
    return (*(total/len(y)).tolist(),fraction)

@contextmanager
def verify_queries(model):
    # Validate the exact inputs to both Q projections against their LayerNorm outputs.
    hs=[]; observed=set(); saved={}
    for name,block in (("audio",model.corss_fusion_audio),("visual",model.corss_fusion_visual)):
        pre=block.CrossTransformerEncoder.layers[0][0]
        def capture(mod,args,out,key=name):
            saved[key]=out.detach()
        def check(mod,args,key=name):
            raw=saved[key]; actual=args[0].detach()
            require(raw.ndim==3 and raw.shape[1]==51,"Query shape")
            expected=torch.cat((raw[:,:1],raw[:,1:].mean(1,keepdim=True).expand(-1,50,-1)),dim=1)
            require(torch.equal(actual,expected),"Incorrect "+key+" query path")
            observed.add(key)
        hs += [pre.norm_q.register_forward_hook(capture),pre.fn.to_q.register_forward_pre_hook(check)]
    try:
        yield
        require(observed=={"audio","visual"},"Query paths not both exercised")
    finally:
        for h in hs: h.remove()

def audit(job,gpu):
    l,ma,full,ix,_=setup(job,gpu); _,d,r,_=reference(job); ref=JOBS[job]["ref"]
    b=r["best"]["single"]; h=det.lines(d/"epoch_trace.jsonl")
    model=v25.load_weights(l,ref,ma,d,r,h,"single").requires_grad_(True)
    require(sum(p.numel() for p in model.parameters() if p.requires_grad)==v15.PARAMS,"Trainability")
    x,y,i,g=v15.subset(*full,ix["selection"]); z=dual.load_npz(d/"selection_epochs.npz")
    dual.paired(z,dict(ids=i,labels=y.numpy(),groups=g))
    metric=MetricsTop().getMetics("mosi")
    expected=z["pred"][b["epoch"]-1]
    with old.patch(model,"shared_pbr"):
        _,p,_=tr.evaluate(model,x,y,ma,metric)
    max_abs=float(np.abs(p.astype(float)-expected).max())
    print("V52_NATIVE_REPLAY",job,"epoch",b["epoch"],"max_abs",max_abs,flush=True)
    require(np.array_equal(p,expected),"Historical native replay failed")
    stats={}
    with old.patch(model,"shared_pbr"),verify_queries(model),update_dropout(model,18,1,stats):
        _,cand,_=tr.evaluate(model,x,y,ma,metric)
    require(stats["calls"]==[0,0],"Dropout active during evaluation")
    with old.patch(model,"shared_pbr"):
        _,again,_=tr.evaluate(model,x,y,ma,metric)
    require(np.array_equal(cand,expected) and np.array_equal(again,expected) and det.full_state(model)==h[b["epoch"]-1]["full_state"],"Unchanged inference/replay mismatch")
    path=OUT/"audit"/(job+".npz"); require(not path.exists(),"Existing audit"); np.savez_compressed(path,ids=i,groups=g,labels=y.numpy(),native=p,v52=cand)
    require(np.isfinite(cand).all(),"Nonfinite candidate")
    atomic(path.with_suffix(".json"),dict(job=job,manifest_sha256=sha256(OUT/"locked_manifest.json"),state_unchanged=True,
        native_max_abs=0.,candidate_sha256=sha256(path),native_mae=float(np.abs(y.numpy()-p.astype(float)).mean()),
        candidate_frozen_mae=float(np.abs(y.numpy()-cand.astype(float)).mean()),query_paths_verified=True))
    print("V52_AUDIT_COMPLETE",job,"candidate frozen MAE",float(np.abs(y.numpy()-cand.astype(float)).mean()),flush=True)

def audit_record():
    get_lock(); records={}
    for j in JOBS:
        path=OUT/"audit"/(j+".json"); q=read(path)
        require(q["job"]==j and q["manifest_sha256"]==sha256(OUT/"locked_manifest.json") and q["state_unchanged"]
            and q["native_max_abs"]==0. and q["query_paths_verified"] and q["candidate_sha256"]==sha256(path.with_suffix(".npz")),"Audit binding")
        records[j]=sha256(path)
    # This gate validates execution only. A frozen candidate may need re-training.
    return dict(passed=True,jobs=records,manifest_sha256=sha256(OUT/"locked_manifest.json"))

def gate_audit():
    require(read(OUT/"audit_lock.json")==audit_record(),"Audit binding changed")

def smoke(job,gpu):
    gate_audit(); l,ma,full,ix,_=setup(job,gpu); ref=JOBS[job]["ref"]
    fit,fy,_,_=v15.subset(*full,ix["fit"]); sel,sy,_,_=v15.subset(*full,ix["selection"])
    model,opt,sch,init=v25.build(l,ref,ma); model.train()
    order=np.random.default_rng(ma.seed+100001).permutation(len(fy))[:ma.batch_size]
    b,y=tr.make_batch(fit,fy,order,ma.device_obj)
    stats={}
    with old.patch(model,"shared_pbr"),verify_queries(model),update_dropout(model,ma.seed,1,stats):
        opt.zero_grad(set_to_none=True); pred=model(**b).reshape(-1)
        loss,mse,pen=old.objective(pred,y)
        require(torch.isfinite(loss),"Smoke loss")
        loss.backward()
        for block in (model.corss_fusion_audio,model.corss_fusion_visual):
            fn=block.CrossTransformerEncoder.layers[0][0].fn
            for lin in (fn.to_q,fn.to_k,fn.to_v):
                require(lin.weight.grad is not None and torch.isfinite(lin.weight.grad).all() and lin.weight.grad.abs().sum()>0,"Missing Q/K/V gradient")
        opt.step()
        mm,p,_=tr.evaluate(model,sel,sy,ma,MetricsTop().getMetics("mosi"))
    require(stats["calls"]==[1,1] and stats["rows"]==[len(y),len(y)] and all(n>0 for n in stats["dropped"]),"Smoke dropout coverage")
    value=float(loss.detach()); state=det.full_state(model)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        path=Path(tmp)/"smoke.pth"; torch.save(model.state_dict(),path)
        del model,opt,sch,b,y,loss,mse,pen,pred,block,fn,lin; gc.collect(); torch.cuda.empty_cache()
        model,opt,sch,init2=v25.build(l,ref,ma); require(init2==init,"Smoke init mismatch")
        ck=torch.load(path,map_location="cpu"); model.load_state_dict(ck,strict=True); del ck
        with old.patch(model,"shared_pbr"):
            mm2,p2,_=tr.evaluate(model,sel,sy,ma,MetricsTop().getMetics("mosi"))
        require(mm==mm2 and np.array_equal(p,p2) and det.full_state(model)==state,"Smoke replay")
    atomic(OUT/"smoke"/(job+".json"),dict(status="pass",job=job,manifest_sha256=sha256(OUT/"locked_manifest.json"),
        audit_sha256=sha256(OUT/"audit_lock.json"),init=init,loss=value,max_abs=0.))
    print("V52_GPU_SMOKE_PASS",job,flush=True)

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
    with old.patch(model,"shared_pbr"):
        for e in range(1,EPOCHS+1):
            bl,ol=v15.check_lr(opt,"v34a")
            require(all(m.capacity_factor==NATIVE_CAP for m in layers(model).values()),"Training capacity changed")
            loss,mse,pen,drop_fraction=train_epoch(model,opt,fit,fy,ma,e)
            mm,p,_=tr.evaluate(model,sel,sy,ma,metric); preds.append(p.copy())
            val=mm["MAE_exact"]
            det.append(d/"epoch_trace.jsonl",dict(epoch=e,bert_lr=bl,other_lr=ol,
                train_loss=loss,train_mse=mse,train_pbr=pen,drop_fraction=drop_fraction,capacity_factor=NATIVE_CAP,metrics=mm,
                selection_sha256=det.array_hash(p),full_state=det.full_state(model),rng=det.rng_state(ma.device_obj)))
            if best is None or val<best["criterion"]:
                best=dict(epoch=e,criterion=val,metrics=mm); tr.atomic_checkpoint(d/"single.pth",model,e,mm,cfg)
            sch.step(); atomic(d/"progress.json",dict(completed_epochs=e,best=best))
            print("V52_EPOCH",job,e,val,"drop_fraction",drop_fraction,"best",best["epoch"],flush=True)
    np.savez_compressed(d/"selection_epochs.npz",pred=np.stack(preds),labels=sy.numpy(),ids=si,groups=sg)
    best["checkpoint_sha256"]=sha256(d/"single.pth")
    files={n:sha256(d/n) for n in ("config.json","initial.json","environment.json","epoch_trace.jsonl","selection_epochs.npz","progress.json")}
    atomic(d/"training_report.json",dict(status="complete",config=cfg,best={"single":best},files=files))
    print("V52_TRAIN_COMPLETE",job,flush=True)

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
        require(row["capacity_factor"]==NATIVE_CAP and .08<=row["drop_fraction"]<=.12,"Training capacity or mask rate invalid")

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
    # Both fixed jobs must verify before releasing any new Outer predictions.

    atomic(OUT/"training_lock.json",dict(manifest_sha256=sha256(OUT/"locked_manifest.json"),
        reports={j:sha256(OUT/"jobs"/j/"training_report.json") for j in JOBS}))
    print("V52_TRAINING_LOCK_COMPLETE",flush=True)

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
    require(sum(p.numel() for p in model.parameters() if p.requires_grad)==v15.PARAMS,"Trainability")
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
            fit,fy,fi,fg=v15.subset(*full,ix["fit"])
            _,fp,_=tr.evaluate(model,fit,fy,ma,metric)
            yy=fy.numpy();nz=yy!=0
            q.update(fit_metrics=v15.both_metrics(fp,yy),fit_nonzero=int(nz.sum()),
                fit_wrong=int((nz&((fp>0)!=(yy>0))).sum()),
                selected_train_mse=h[b["epoch"]-1]["train_mse"],
                selected_train_pbr=h[b["epoch"]-1]["train_pbr"],
                selected_dropout_fraction=h[b["epoch"]-1]["drop_fraction"])
    require(det.full_state(model)==h[b["epoch"]-1]["full_state"],"State changed")
    atomic(d/filename,q)
    print("V52_OUTER_COMPLETE" if outer else "V52_REPLAY_PASS",job,flush=True)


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
        epochs[f,seed,"v52"]=nr["best"]["single"]["epoch"]
        arr["outer",f,seed,"v52"]=za
        arr["selection",f,seed,"v52"]=dict(zs,pred=zs["pred"][epochs[f,seed,"v52"]-1])
        # Retrieve validated historical controls using native V27 functions.
        for m in ("base","shared"):
            aa,ss,e=old.control(l,ref,m)["single"]
            for split,z in (("outer",aa),("selection",ss)):
                dual.check_array(z,l,split); dual.paired(arr[split,f,seed,"v52"],z)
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
                dual.check_array(z,l,split); dual.paired(arr[split,f,seed,"v52"],z)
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
                if m!="v52":
                    for s in SEEDS.values():
                        gains.append(dict(split=split,fold=f,seed=s,reference=m,**gain(mr[split,f,s,m],mr[split,f,s,"v52"])))
                    gains.append(dict(split=split,fold=f,seed="mean",reference=m,**gain(v,mean([mr[split,f,s,"v52"] for s in SEEDS.values()]))))
    def g(split,f,s):
        return gain(mr[split,f,s,"shared_pbr"],mr[split,f,s,"v52"])
    def avg(split,f):
        return mean([g(split,f,s) for s in SEEDS.values()])
    outer=avg("outer","DE"); selection=avg("selection","DE")
    checks=dict(outer_mean_mae=outer["MAE_exact"]>=.003,each_fold_mae=all(avg("outer",f)["MAE_exact"]>0 for f in FOLDS),
        
        selection_mean_mae=selection["MAE_exact"]>=0.,
        better_base_shared_base_pbr_mae=all(mean([gain(mr["outer","DE",seed,ref],mr["outer","DE",seed,"v52"]) for seed in SEEDS.values()])["MAE_exact"]>0 for ref in ("base","shared","base_pbr")),
        other_seven_and_standard_f1_nondecrease=all(outer[k]>=-1e-12 for k in METRICS if k!="MAE_exact"),
        acc5_or_acc7_strict=max(outer["Mult_acc_5"],outer["Mult_acc_7"])>1e-12)
    # Paired error decomposition on pooled Outer, separate per-seed and mean.
    diagnostic={}
    for seed in SEEDS.values():
        y=np.concatenate([arr["outer",f,seed,"shared_pbr"]["labels"] for f in FOLDS]).astype(float)
        p=np.concatenate([arr["outer",f,seed,"shared_pbr"]["pred"] for f in FOLDS]).astype(float)
        q=np.concatenate([arr["outer",f,seed,"v52"]["pred"] for f in FOLDS]).astype(float)
        err=abs(p-y)-abs(q-y); mag=abs(abs(p)-abs(y))-abs(abs(q)-abs(y)); nz=y!=0
        w=((p>0)!=(y>0))&nz; w2=((q>0)!=(y>0))&nz
        diagnostic[str(seed)]=dict(magnitude_gain=float(mag.mean()),extra_polarity_gain=float((err-mag).mean()),
            strength_gain={k:float(err[m].mean()) for k,m in (("neutral",y==0),("weak",nz&(abs(y)<=1)),("mid",(abs(y)>1)&(abs(y)<=2)),("strong",abs(y)>2))},
            fixed=int((w&~w2).sum()),introduced=int((~w&w2).sum()),mean_abs_p=[float(abs(p).mean()),float(abs(q).mean())])
    write_csv(OUT/"comparison_per_seed.csv",rows); write_csv(OUT/"comparison_mean.csv",means); write_csv(OUT/"metric_gain.csv",gains)
    result="V52_DE_SCREEN_PASS" if all(checks.values()) else "STOP_SAFE_V52_SCREEN_FAILED"
    atomic(OUT/"report.json",dict(status="complete",decision=result,spec=SPEC,limitations=LIMITS,audit=read(OUT/"audit_lock.json"),
        screen=dict(passed=all(checks.values()),checks=checks,outer_mean_gain=outer,selection_mean_gain=selection),diagnostic=diagnostic,
        comparison_sha256={n:sha256(OUT/n) for n in ("comparison_per_seed.csv","comparison_mean.csv","metric_gain.csv")},
        original_valid_access=False,original_test_release=False))
    print(result,checks,"Outer mean gains",outer,"Selection mean gains",selection,flush=True)
    print("=== V52_RESULT_BEGIN ===")
    print("RUN",OUT,"DECISION",result,"TEST_RELEASE=False")
    print("CHECKS",checks)
    print("METRICS MAE Corr Acc7 Acc5 Has0Acc Has0F1 Non0Acc Non0F1 (classification %)")
    def fmt(m):return " ".join([f"{m[METRICS[0]]:.6f}",f"{m[METRICS[1]]:.5f}"]+[f"{100*m[k]:.2f}" for k in METRICS[2:8]])
    for seed in SEEDS.values():
        for variant in ("base","shared_pbr","v52"):print("SEED",seed,variant,fmt(mr["outer","DE",seed,variant]))
        print("GAIN",seed,fmt(g("outer","DE",seed)))
    for variant in MODES:print("SEED18_POOLED",variant,fmt(mr["outer","DE",18,variant]))
    print("GAIN seed18_pooled",fmt(outer),"STD_F1_GAIN",*[round(100*outer[k],4) for k in METRICS[8:]])
    for split in ("selection","outer"):
        for fold in FOLDS:print("FOLD_MAE_GAIN",split,fold,[round(g(split,fold,seed)["MAE_exact"],6) for seed in SEEDS.values()])
    for job in JOBS:
        d=OUT/"jobs"/job;rr=read(d/"outer_report.json")
        print("JOB",job,"best",read(d/"training_report.json")["best"]["single"]["epoch"],"replay_max_abs",read(d/"replay.json")["max_abs"],
              "FIT_MAE",rr["fit_metrics"]["MAE_exact"],"FIT_WRONG",rr["fit_wrong"],"/",rr["fit_nonzero"],
              "train_mse",rr["selected_train_mse"],"train_pbr",rr["selected_train_pbr"],"drop_fraction",rr["selected_dropout_fraction"])
    print("DIAGNOSTIC",diagnostic)
    print("=== V52_RESULT_END ===",flush=True)

def self_test():
    old.self_test()
    a=channel_mask(np.random.default_rng(18),256)
    b=channel_mask(np.random.default_rng(18),256)
    require(a.shape==(256,1,128) and np.array_equal(a,b) and abs(float(a.mean())-1.)<.02,"Mask determinism or inverted mean")
    require(np.array_equal(channel_mask(np.random.default_rng(18),2,drop=0.),np.ones((2,1,128),np.float32)),"Zero dropout parity")
    # Test actual hook on local toy modules, including gradients and removal.
    class ToyCross(torch.nn.Module):
        def __init__(self):
            super().__init__();self.CrossTransformerEncoder=torch.nn.Module()
            self.CrossTransformerEncoder.layers=torch.nn.ModuleList([torch.nn.ModuleList([torch.nn.Identity()])])
        def forward(self,x):return self.CrossTransformerEncoder.layers[0][0](x)
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__();self.corss_fusion_audio=ToyCross();self.corss_fusion_visual=ToyCross()
    t=Toy();x=torch.ones(4,51,128,requires_grad=True);stats={}
    t.train()
    with update_dropout(t,18,1,stats):
        y=t.corss_fusion_audio(x);z=t.corss_fusion_visual(x)
        require(torch.equal(y[:,:1],x[:,:1]) and torch.equal(z[:,:1],x[:,:1]),"Summary changed")
        require(torch.equal(y[:,1:2].expand(-1,50,-1),y[:,1:]) and bool((y[:,1:]==0).any()),"Tail channel locking")
        require(not torch.equal(y,z),"Branch RNG collision")
        (y.sum()+z.sum()).backward()
        require(torch.isfinite(x.grad).all() and torch.equal(x.grad[:,:1],torch.full_like(x.grad[:,:1],2.)),"Gradient propagation")
        t.eval();require(torch.equal(t.corss_fusion_audio(x),x) and torch.equal(t.corss_fusion_visual(x),x),"Eval changed")
    require(stats["calls"]==[1,1] and stats["rows"]==[4,4],"Hook coverage")
    t.train();require(torch.equal(t.corss_fusion_audio(x),x),"Hook persisted")
    print("V52_CPU_SELF_TEST_PASS",flush=True)
def phase(stage,gpus):
    jobs=list(JOBS)
    for start in range(0,len(jobs),len(gpus)):
        ps=[]
        for j,gpu in zip(jobs[start:start+len(gpus)],gpus):
            path=LOG/(stage+"_"+j+".log")
            with path.open("w") as f:
                p=subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),stage,"--tag",TAG,"--job",j,"--device",str(gpu)],stdout=f,stderr=subprocess.STDOUT)
            ps.append((p,path)); print("START",stage,j,"GPU",gpu,flush=True)
        bad=[]
        for p,path in ps:
            if p.wait()!=0: bad.append(path)
        for path in bad: print("FAILED",path,"\n"+"\n".join(path.read_text(errors="replace").splitlines()[-60:]),flush=True)
        require(not bad,"STOP_SAFE_V52_PHASE_FAILED "+stage)

def pack(path):
    tmp=Path(str(path)+".tmp"); require(not path.exists() and not tmp.exists(),"Archive exists")
    with tarfile.open(tmp,"w:gz") as t:
        for d in (OUT,LOG):
            if d.exists(): t.add(d,arcname=str(d.relative_to(ROOT)),filter=lambda i:None if i.name.endswith((".pth",".tmp")) else i)
        t.add(Path(__file__),arcname=Path(__file__).name)
    with tarfile.open(tmp,"r:gz") as t:
        if path==ARCHIVE: require(str((OUT/"report.json").relative_to(ROOT)) in t.getnames(),"Archive missing report")
    tmp.rename(path)

def selection_futility():
    # Predeclared: stop before Outer only if BOTH folds lose >= .01 exact MAE.
    rows=[]
    for job in JOBS:
        _,rd,rr,_=reference(job); r=read(OUT/"jobs"/job/"training_report.json")
        a=rr["best"]["single"]["metrics"];b=r["best"]["single"]["metrics"]
        rows.append(dict(job=job,native_epoch=rr["best"]["single"]["epoch"],candidate_epoch=r["best"]["single"]["epoch"],native=a,candidate=b,mae_gain=a["MAE_exact"]-b["MAE_exact"]))
    if not all(r["mae_gain"]<=-.01 for r in rows):return False
    decision="STOP_SAFE_V52_SELECTION_FUTILITY"
    atomic(OUT/"report.json",dict(status="complete",decision=decision,spec=SPEC,selection=rows,original_valid_access=False,original_test_release=False))
    print("=== V52_RESULT_BEGIN ==="); print("RUN",OUT,"DECISION",decision,"TEST_RELEASE=False OUTER_SCORED=False")
    print("SELECTION",rows);print("=== V52_RESULT_END ===",flush=True)
    return True

def run(gpus):
    context(); self_test(); preserve_check()
    require(torch.cuda.is_available() and 1<=len(gpus)<=2 and len(set(gpus))==len(gpus) and all(0<=i<torch.cuda.device_count() for i in gpus),"GPU list")
    require(not any(p.exists() for p in (OUT,LOG,ARCHIVE,Path(str(ARCHIVE)+".tmp"))),"Existing output; preserve it")
    print("V52_RUN",OUT,"LOG",LOG,"RESULT",ARCHIVE,flush=True)
    l=manifest_record(); OUT.mkdir(parents=True); (OUT/"jobs").mkdir(); (OUT/"smoke").mkdir(); (OUT/"audit").mkdir(); LOG.mkdir(parents=True)
    try:
        atomic(OUT/"locked_manifest.json",l)
        phase("audit",gpus); a=audit_record(); atomic(OUT/"audit_lock.json",a)
        if not a["passed"]:
            atomic(OUT/"report.json",dict(status="complete",decision="STOP_SAFE_V52_AUDIT_FAILED",audit=a,spec=SPEC,limitations=LIMITS,original_valid_access=False,original_test_release=False))
            pack(ARCHIVE); print("STOP_SAFE_V52_AUDIT_FAILED",a,flush=True); return
        phase("smoke",gpus); phase("train",gpus); lock_training(); phase("replay",gpus)
        atomic(OUT/"release.json",release_record())
        if selection_futility():
            preserve_check();pack(ARCHIVE);print("V52_ARCHIVE_CHECK_PASS",ARCHIVE,flush=True);return
        phase("score",gpus); merge()
        preserve_check(); require(get_lock()==manifest_record(),"Historical references changed"); pack(ARCHIVE); print("V52_ARCHIVE_CHECK_PASS",ARCHIVE,flush=True)
    except Exception:
        p=ARCHIVE.with_name(ARCHIVE.name[:-7]+"_failed.tar.gz")
        try: pack(p); print("Failure archive",p,flush=True)
        except Exception as e: print("Failure archive error",e,flush=True)
        raise

def main():
    os.chdir(ROOT); p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test"); sub.add_parser("preflight")
    q=sub.add_parser("run"); q.add_argument("--gpus",default="1,2"); q.add_argument("--tag",default=time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid()))
    for mode in ("audit","smoke","train","replay","score"):
        q=sub.add_parser(mode); q.add_argument("--tag",required=True); q.add_argument("--job",choices=JOBS,required=True); q.add_argument("--device",type=int,required=True)
    a=p.parse_args()
    if hasattr(a,"tag"): locations(a.tag)
    if a.mode=="self-test": self_test()
    elif a.mode=="preflight":
        preserve_check(); l=manifest_record()
        print("V52_PREFLIGHT_PASS", {f:dict(manifest_sha256=r["manifest_sha256"],counts=r["fold"]["counts"],choice=r["choice"]["epoch"]) for f,r in l["refs"].items()},flush=True)
    elif a.mode=="run": run([int(x) for x in a.gpus.split(",")])
    elif a.mode=="audit": audit(a.job,a.device)
    elif a.mode=="smoke": smoke(a.job,a.device)
    elif a.mode=="train": train(a.job,a.device)
    else: score(a.job,a.device,a.mode=="score")
if __name__=="__main__": main()


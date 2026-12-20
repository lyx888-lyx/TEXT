"""V46: raw transcript anchored residual text, symmetric Shared Query + unchanged PBR.
One input-context variable, matched V27 training, both folds and 3 seeds. No official Valid/Test.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"
import argparse,csv,gc,sys,subprocess,tarfile,time,tempfile,pickle,hashlib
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
    TAG=tag; OUT=ROOT/"audit_outputs"/("v46_"+tag)
    LOG=ROOT/"audit_logs"/("v46_"+tag)
    ARCHIVE=ROOT/("TEXT_v46_"+tag+"_results.tar.gz")
PRIOR=prev.PRIOR
HEAD=prev.HEAD
FOLDS=prev.FOLDS
SEEDS=prev.SEEDS
JOBS={j:dict(fold=f,ref=s,seed=SEEDS[s]) for j,(f,s) in prev.JOBS.items()}
EPOCHS=old.EPOCHS
NATIVE_CAP=1.
PREV_SHA="ed7944511f670178f5f8b5642dc4a48bbc3478797ee20afcc2ab6f69a05a0d96"
V45_REPORT=ROOT/"audit_outputs/v45_20261219_154026_1737907/report.json"
V45_SHA="14492e4c287ef79de4d56c21dc76927f5eba44e95b59763690f876e66abf58bb"
METRICS=("MAE_exact","Corr","Mult_acc_7","Mult_acc_5")+old.BINARY+("Has0_F1_standard_weighted","Non0_F1_standard_weighted")
MODES=("base","shared","base_pbr","shared_pbr","v46")
SPEC=dict(protocol="V46 raw transcript anchored residual text, symmetric Shared+PBR",
    text="preserve native 50 slots; append raw_text re-tokenized without CLS (up to 49 slots); segment 1; return first 50 BERT outputs",
    width=100, source="dataset train raw_text; compare text_bert for provenance; no labels used in input construction",
    audio_query="native V25 Shared",visual_query="native V25 Shared",
    loss=old.LOSS,lambda_pbr=1.,pbr_cap=.25,capacity=1.,top_k=3,num_experts=5,
    epochs=EPOCHS,batch_size=64,parameters=v15.PARAMS,jobs=JOBS,
    audit="exact historical native replay, frozen raw-only, masked width, cross-video donor, matched transcript context; no performance-based skip",
    selection="earliest exact minimum Selection MAE; lock six jobs then exact replay before Outer",
    gate=dict(outer_mean_mae_gain=.003,each_fold_mae_gain_strict=True,min_positive_seeds=2,
      selection_mean_mae_gain_min=0.,better_shared_and_base_pbr_mae=True,other_seven_and_standard_f1_mean_nondecrease=True,acc5_or_acc7_strict=True),
    original_valid_access=False,original_test_access=False)
LIMITS=[
    "One predeclared candidate. Original residual token IDs, mask and segment IDs in first 50 slots unchanged; append transcript only at BERT input.",
    "V45 local audio query frozen changes negligible; V42A established raw/residual sequences differ, not that raw text is superior.",
    "Both AV Shared patches, PBR, data split, initialization, optimizer, capacity and scalar head retained.",
    "Text BERT width grows from 50 to 100; BERT dropout and compute graph differ. Frozen masked-width and donor controls do not isolate training-time RNG; matched versus donor training is needed for mechanism attribution after performance improvement.",
    "The full trusted pickle is deserialized but only Train is indexed; no original Valid/Test access or scoring.",
    "D/E repeatedly reviewed and fit groups overlap; no independent test claim.",
    "All six jobs locked before Outer; per-seed and arithmetic mean; no automatic formal Train or Test.",
    "Resume/inference requires re-creating contextual input and hook; weights alone do not implement new data path."
]
WIDTH=100

def clip50(a):
    a=np.asarray(a)
    require(a.ndim==3 and a.shape[1]==3,"Token tensor shape")
    out=np.zeros((len(a),3,50),dtype=np.float32)
    n=min(a.shape[-1],50); out[:,:,:n]=a[:,:,:n]
    require(np.isfinite(out).all() and np.array_equal(out,out.astype(np.int64)),"Invalid token data")
    require(np.isin(out[:,1],(0,1)).all() and np.isin(out[:,2],(0,1)).all(),"Invalid token masks")
    return out

def combined(native,raw,cls,sep,pad):
    require(native.shape==raw.shape and native.shape[1:]==(3,50),"Text shapes")
    n=len(native); out=np.zeros((n,3,WIDTH),np.float32);out[:,0,50:]=pad;out[:,:,:50]=native
    for i in range(n):
        live=np.flatnonzero(raw[i,1])
        require(len(live)>=2 and np.array_equal(live,np.arange(len(live))) and raw[i,0,0]==cls and raw[i,0,live[-1]]==sep,"Malformed transcript encoding")
        require(native[i,1,0]==1 and native[i,0,0]==cls,"Malformed native text")
        active=np.flatnonzero(native[i,1]);require(np.array_equal(active,np.arange(len(active))),"Noncontiguous historical mask")
        if len(active)==50 and native[i,0,49]!=sep:
            out[i,0,50]=sep;out[i,1,50]=1
        # Keep all 50 historical positions. Slot 50 reserved for missing residual SEP.
        k=len(live)-1; out[i,0,51:51+k]=raw[i,0,1:1+k];out[i,1,51:51+k]=1;out[i,2,51:51+k]=1
    require(np.array_equal(out[:,:,:50],native),"Native slots changed")
    return out

def cross_video(groups):
    groups=np.asarray(groups);order=np.argsort(groups,kind="stable")
    _,counts=np.unique(groups,return_counts=True)
    shift=int(counts.max())
    require(len(groups)>=2*shift,"No cross-video bijection")
    perm=np.empty(len(groups),dtype=np.int64);perm[order]=np.roll(order,shift)
    require(len(np.unique(perm))==len(groups) and np.all(groups!=groups[perm]),"Donor groups")
    return perm

def catalog(data,bert):
    from transformers import BertTokenizer
    require(sha256(data)==v15.DATA_SHA,"Dataset fingerprint mismatch")
    with open(data,"rb") as f: train=pickle.load(f)["train"]
    ids=np.asarray([str(i) for i in train["id"]]); native=clip50(train["text_residual_bert"]); stored=clip50(train["text_bert"])
    def normalize(x):
        if isinstance(x,str):return x
        if isinstance(x,bytes):return x.decode("utf-8")
        if isinstance(x,(tuple,list,np.ndarray)) and all(isinstance(t,str) for t in x):return " ".join(x)
        raise RuntimeError("Unsupported raw_text format: "+str(type(x)))
    texts=[normalize(x) for x in train["raw_text"]]
    require(len(ids)==len(texts)==len(native)==len(stored)==1284 and len(set(ids))==len(ids),"Raw transcript membership")
    tok=BertTokenizer.from_pretrained(bert,local_files_only=True)
    enc=tok(texts,max_length=50,padding="max_length",truncation=True,return_tensors="np")
    raw=np.stack([enc[k] for k in ("input_ids","attention_mask","token_type_ids")],1).astype(np.float32)
    pair=combined(native,raw,tok.cls_token_id,tok.sep_token_id,tok.pad_token_id)
    masked=pair.copy();masked[:,1,50:]=0
    def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
    def active(a,i):return tuple(a[i,0,a[i,1]>0].tolist())
    meta=dict(total=len(ids),raw_stored_active_equal=sum(active(raw,i)==active(stored,i) for i in range(len(ids))),
        raw_residual_active_equal=sum(active(raw,i)==active(native,i) for i in range(len(ids))),
        raw_payload_nonempty=int((raw[:,1].sum(1)>2).sum()),raw_fifty_slots=int((raw[:,1].sum(1)==50).sum()),
        raw_sha256=digest(raw),combined_sha256=digest(pair),native_sha256=digest(native))
    require(meta["raw_payload_nonempty"]>=1200,"Insufficient raw-text support")
    return ids,native,raw,pair,masked,meta

def text_arms(full,l):
    ids,native,raw,pair,masked,meta=catalog(l["data"],l["bert_path"])
    require(np.array_equal(ids,full[2]) and np.array_equal(native,full[0]["text"].numpy()),"Historical loader mismatch")
    require(meta==get_lock()["text_catalog"],"Text catalog changed")
    return {k:(dict(full[0],text=torch.from_numpy(v)),*full[1:]) for k,v in (("raw_only",raw),("matched",pair),("masked",masked))}

def context():
    require(sha256(ROOT/"TEXT_probe_v38a.py")==PREV_SHA,"V38A dependency changed")
    require(sha256(V45_REPORT)==V45_SHA and read(V45_REPORT)["decision"]=="STOP_SAFE_V45_SCREEN_FAILED","V45 report changed")
    return prev.context()

def preserve_check():
    prev.preserve_check()

def reference(job):
    return prev.reference(job,context())

def manifest_record():
    h=context()
    refs={j:prev.reference(j,h)[3] for j in JOBS}
    require(not set(refs["D_s18a"]["fold"]["groups"]["outer"])&set(refs["E_s18a"]["fold"]["groups"]["outer"]),"Outer overlap")
    l=read(PRIOR/"D"/"locked_manifest.json")
    _,_,_,_,_,catalog_meta=catalog(l["data"],l["bert_path"])
    return dict(spec=SPEC,limitations=LIMITS,refs=refs,head=HEAD,script_sha256=sha256(__file__),text_catalog=catalog_meta,
        previous_script_sha256=PREV_SHA,v45_report_sha256=V45_SHA,v28_weights=prev.V28_WEIGHTS)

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

@contextmanager
def contextual(model):
    visits=[0]
    def cut(mod,args,out):
        n=args[0].shape[-1]
        require(n in (50,WIDTH) and out.ndim==3 and out.shape[1]==n,"BERT width mismatch")
        if n==WIDTH:
            visits[0]+=1
            return out[:,:50,:]
        return None
    require(model.bertmodel.model.config.max_position_embeddings>=WIDTH,"BERT capacity")
    with old.patch(model,"shared_pbr"):
        handle=model.bertmodel.register_forward_hook(cut)
        try:
            yield
            require(visits[0]>0,"No extended text forward")
        finally:
            handle.remove()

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
    print("V46_NATIVE_REPLAY",job,"epoch",b["epoch"],"max_abs",max_abs,flush=True)
    require(np.array_equal(p,expected),"Historical native replay failed")
    arms=text_arms(full,l); preds={}
    with old.patch(model,"shared_pbr"):
        xx,yy,_,_=v15.subset(*arms["raw_only"],ix["selection"]); _,preds["raw_only"],_=tr.evaluate(model,xx,yy,ma,metric)
    for name in ("masked","matched"):
        xx,yy,_,_=v15.subset(*arms[name],ix["selection"])
        with contextual(model):
            _,preds[name],_=tr.evaluate(model,xx,yy,ma,metric)
    xx,yy,_,_=v15.subset(*arms["matched"],ix["selection"])
    perm=cross_video(g); donor=xx["text"].clone(); donor[:,:,51:]=xx["text"][perm,:,51:]
    require(torch.equal(donor[:,:,:51],xx["text"][:,:,:51]),"Donor changed native")
    with contextual(model):
        _,preds["donor"],_=tr.evaluate(model,dict(xx,text=donor),yy,ma,metric)
    require(all(np.isfinite(v).all() for v in preds.values()),"Nonfinite audit")
    with old.patch(model,"shared_pbr"):
        _,again,_=tr.evaluate(model,x,y,ma,metric)
    require(np.array_equal(again,expected) and det.full_state(model)==h[b["epoch"]-1]["full_state"],"Patch state/replay changed")
    path=OUT/"audit"/(job+".npz"); require(not path.exists(),"Existing audit"); np.savez_compressed(path,ids=i,groups=g,labels=y.numpy(),native=p,donor_perm=perm,**preds)
    atomic(path.with_suffix(".json"),dict(job=job,manifest_sha256=sha256(OUT/"locked_manifest.json"),state_unchanged=True,
        native_max_abs=0.,candidate_sha256=sha256(path),native_mae=float(np.abs(y.numpy()-p.astype(float)).mean()),
        candidate_frozen_mae=float(np.abs(y.numpy()-preds["matched"].astype(float)).mean()),context_verified=True,
        frozen_mae={k:float(np.abs(y.numpy()-v.astype(float)).mean()) for k,v in preds.items()}))
    print("V46_AUDIT_COMPLETE",job,{k:float(np.abs(y.numpy()-v.astype(float)).mean()) for k,v in preds.items()},flush=True)

def audit_record():
    get_lock(); records={}
    for j in JOBS:
        path=OUT/"audit"/(j+".json"); q=read(path)
        require(q["job"]==j and q["manifest_sha256"]==sha256(OUT/"locked_manifest.json") and q["state_unchanged"]
            and q["native_max_abs"]==0. and q["context_verified"] and q["candidate_sha256"]==sha256(path.with_suffix(".npz")),"Audit binding")
        records[j]=sha256(path)
    # This gate validates execution only. A frozen candidate may need re-training.
    return dict(passed=True,jobs=records,manifest_sha256=sha256(OUT/"locked_manifest.json"))

def gate_audit():
    require(read(OUT/"audit_lock.json")==audit_record(),"Audit binding changed")

def smoke(job,gpu):
    gate_audit(); l,ma,full,ix,_=setup(job,gpu); ref=JOBS[job]["ref"]
    full=text_arms(full,l)["matched"]; fit,fy,_,_=v15.subset(*full,ix["fit"]); sel,sy,_,_=v15.subset(*full,ix["selection"])
    model,opt,sch,init=v25.build(l,ref,ma); model.train()
    order=np.random.default_rng(ma.seed+100001).permutation(len(fy))[:ma.batch_size]
    b,y=tr.make_batch(fit,fy,order,ma.device_obj)
    with contextual(model):
        opt.zero_grad(set_to_none=True); pred=model(**b).reshape(-1)
        loss,mse,pen=old.objective(pred,y)
        require(torch.isfinite(loss),"Smoke loss")
        loss.backward()
        for block in (model.corss_fusion_audio,model.corss_fusion_visual):
            fn=block.CrossTransformerEncoder.layers[0][0].fn
            for lin in (fn.to_q,fn.to_k,fn.to_v):
                require(lin.weight.grad is not None and torch.isfinite(lin.weight.grad).all() and lin.weight.grad.abs().sum()>0,"Missing Q/K/V gradient")
        tg=model.proj_t0.weight.grad
        require(tg is not None and torch.isfinite(tg).all() and tg.abs().sum()>0,"Missing text projection gradient")
        del tg
        opt.step()
        mm,p,_=tr.evaluate(model,sel,sy,ma,MetricsTop().getMetics("mosi"))
    value=float(loss.detach()); state=det.full_state(model)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        path=Path(tmp)/"smoke.pth"; torch.save(model.state_dict(),path)
        del model,opt,sch,b,y,loss,mse,pen,pred,block,fn,lin; gc.collect(); torch.cuda.empty_cache()
        model,opt,sch,init2=v25.build(l,ref,ma); require(init2==init,"Smoke init mismatch")
        ck=torch.load(path,map_location="cpu"); model.load_state_dict(ck,strict=True); del ck
        with contextual(model):
            mm2,p2,_=tr.evaluate(model,sel,sy,ma,MetricsTop().getMetics("mosi"))
        require(mm==mm2 and np.array_equal(p,p2) and det.full_state(model)==state,"Smoke replay")
    atomic(OUT/"smoke"/(job+".json"),dict(status="pass",job=job,manifest_sha256=sha256(OUT/"locked_manifest.json"),
        audit_sha256=sha256(OUT/"audit_lock.json"),init=init,loss=value,max_abs=0.))
    print("V46_GPU_SMOKE_PASS",job,flush=True)

def train(job,gpu):
    gate_audit(); c=JOBS[job]; ref=c["ref"]; d=OUT/"jobs"/job
    sm=read(OUT/"smoke"/(job+".json")); require(sm["status"]=="pass" and sm["job"]==job and sm["manifest_sha256"]==sha256(OUT/"locked_manifest.json") and sm["audit_sha256"]==sha256(OUT/"audit_lock.json"),"Smoke binding")
    l,ma,full,ix,env=setup(job,gpu)
    full=text_arms(full,l)["matched"]; fit,fy,_,fg=v15.subset(*full,ix["fit"]); sel,sy,si,sg=v15.subset(*full,ix["selection"]); del full
    model,opt,sch,init=v25.build(l,ref,ma); require(init==sm["init"],"Train init mismatch")
    d.mkdir(exist_ok=False)
    cfg=dict(job=job,**c,spec=SPEC,parameters=v15.PARAMS,manifest_sha256=sha256(OUT/"locked_manifest.json"),group_params=init["group_params"])
    for name,obj in (("config",cfg),("initial",init),("environment",env)): atomic(d/(name+".json"),obj)
    best=None; preds=[]; metric=MetricsTop().getMetics("mosi")
    with contextual(model):
        for e in range(1,EPOCHS+1):
            bl,ol=v15.check_lr(opt,"v34a")
            require(all(m.capacity_factor==NATIVE_CAP for m in layers(model).values()),"Training capacity changed")
            loss,mse,pen=old.train_epoch(model,opt,fit,fy,ma,e)
            mm,p,_=tr.evaluate(model,sel,sy,ma,metric); preds.append(p.copy())
            val=mm["MAE_exact"]
            det.append(d/"epoch_trace.jsonl",dict(epoch=e,bert_lr=bl,other_lr=ol,
                train_loss=loss,train_mse=mse,train_pbr=pen,capacity_factor=NATIVE_CAP,metrics=mm,
                selection_sha256=det.array_hash(p),full_state=det.full_state(model),rng=det.rng_state(ma.device_obj)))
            if best is None or val<best["criterion"]:
                best=dict(epoch=e,criterion=val,metrics=mm); tr.atomic_checkpoint(d/"single.pth",model,e,mm,cfg)
            sch.step(); atomic(d/"progress.json",dict(completed_epochs=e,best=best))
            print("V46_EPOCH",job,e,val,"capacity",NATIVE_CAP,"best",best["epoch"],flush=True)
    np.savez_compressed(d/"selection_epochs.npz",pred=np.stack(preds),labels=sy.numpy(),ids=si,groups=sg)
    best["checkpoint_sha256"]=sha256(d/"single.pth")
    files={n:sha256(d/n) for n in ("config.json","initial.json","environment.json","epoch_trace.jsonl","selection_epochs.npz","progress.json")}
    atomic(d/"training_report.json",dict(status="complete",config=cfg,best={"single":best},files=files))
    print("V46_TRAIN_COMPLETE",job,flush=True)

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
        require(row["capacity_factor"]==NATIVE_CAP,"Training capacity invalid")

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
    print("V46_TRAINING_LOCK_COMPLETE",flush=True)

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
    full=text_arms(full,l)["matched"]; sel,sy,si,sg=v15.subset(*full,ix["selection"]); dual.paired(dict(ids=si,groups=sg,labels=sy.numpy()),z)
    b=r["best"]["single"]; model=v25.load_weights(l,JOBS[job]["ref"],ma,d,r,h,"single").requires_grad_(True)
    require(sum(p.numel() for p in model.parameters() if p.requires_grad)==v15.PARAMS,"Trainability")
    metric=MetricsTop().getMetics("mosi")
    with contextual(model):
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
    print("V46_OUTER_COMPLETE" if outer else "V46_REPLAY_PASS",job,flush=True)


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
        epochs[f,seed,"v46"]=nr["best"]["single"]["epoch"]
        arr["outer",f,seed,"v46"]=za
        arr["selection",f,seed,"v46"]=dict(zs,pred=zs["pred"][epochs[f,seed,"v46"]-1])
        # Retrieve validated historical controls using native V27 functions.
        for m in ("base","shared"):
            aa,ss,e=old.control(l,ref,m)["single"]
            for split,z in (("outer",aa),("selection",ss)):
                dual.check_array(z,l,split); dual.paired(arr[split,f,seed,"v46"],z)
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
                dual.check_array(z,l,split); dual.paired(arr[split,f,seed,"v46"],z)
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
                if m!="v46":
                    for s in SEEDS.values():
                        gains.append(dict(split=split,fold=f,seed=s,reference=m,**gain(mr[split,f,s,m],mr[split,f,s,"v46"])))
                    gains.append(dict(split=split,fold=f,seed="mean",reference=m,**gain(v,mean([mr[split,f,s,"v46"] for s in SEEDS.values()]))))
    def g(split,f,s):
        return gain(mr[split,f,s,"shared_pbr"],mr[split,f,s,"v46"])
    def avg(split,f):
        return mean([g(split,f,s) for s in SEEDS.values()])
    outer=avg("outer","DE"); selection=avg("selection","DE")
    checks=dict(outer_mean_mae=outer["MAE_exact"]>=.003,each_fold_mae=all(avg("outer",f)["MAE_exact"]>0 for f in FOLDS),
        positive_seeds=sum(g("outer","DE",s)["MAE_exact"]>0 for s in SEEDS.values())>=2,
        selection_mean_mae=selection["MAE_exact"]>=0.,
        better_shared_and_base_pbr_mae=all(mean([gain(mr["outer","DE",seed,ref],mr["outer","DE",seed,"v46"]) for seed in SEEDS.values()])["MAE_exact"]>0 for ref in ("shared","base_pbr")),
        other_seven_and_standard_f1_nondecrease=all(outer[k]>=-1e-12 for k in METRICS if k!="MAE_exact"),
        acc5_or_acc7_strict=max(outer["Mult_acc_5"],outer["Mult_acc_7"])>1e-12)
    write_csv(OUT/"comparison_per_seed.csv",rows); write_csv(OUT/"comparison_mean.csv",means); write_csv(OUT/"metric_gain.csv",gains)
    result="V46_DE_SCREEN_PASS" if all(checks.values()) else "STOP_SAFE_V46_SCREEN_FAILED"
    atomic(OUT/"report.json",dict(status="complete",decision=result,spec=SPEC,limitations=LIMITS,audit=read(OUT/"audit_lock.json"),
        screen=dict(passed=all(checks.values()),checks=checks,outer_mean_gain=outer,selection_mean_gain=selection),
        comparison_sha256={n:sha256(OUT/n) for n in ("comparison_per_seed.csv","comparison_mean.csv","metric_gain.csv")},
        original_valid_access=False,original_test_release=False))
    print(result,checks,"Outer mean gains",outer,"Selection mean gains",selection,flush=True)

def self_test():
    old.self_test()
    native=np.zeros((2,3,50),np.float32);native[:,0,:3]=[101,9,102];native[:,1,:3]=1
    raw=native.copy();raw[:,0,1]=19
    pair=combined(native,raw,101,102,0)
    require(np.array_equal(pair[:,:,:50],native) and np.array_equal(pair[:,0,51:53],raw[:,0,1:3]) and int(pair[:,1,50:].sum())==4,"Context packing self test")
    print("V46_CPU_SELF_TEST_PASS",flush=True)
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
        require(not bad,"STOP_SAFE_V46_PHASE_FAILED "+stage)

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
    print("V46_RUN",OUT,"LOG",LOG,"RESULT",ARCHIVE,flush=True)
    l=manifest_record(); OUT.mkdir(parents=True); (OUT/"jobs").mkdir(); (OUT/"smoke").mkdir(); (OUT/"audit").mkdir(); LOG.mkdir(parents=True)
    try:
        atomic(OUT/"locked_manifest.json",l)
        phase("audit",gpus); a=audit_record(); atomic(OUT/"audit_lock.json",a)
        if not a["passed"]:
            atomic(OUT/"report.json",dict(status="complete",decision="STOP_SAFE_V46_AUDIT_FAILED",audit=a,spec=SPEC,limitations=LIMITS,original_valid_access=False,original_test_release=False))
            pack(ARCHIVE); print("STOP_SAFE_V46_AUDIT_FAILED",a,flush=True); return
        phase("smoke",gpus); phase("train",gpus); lock_training(); phase("replay",gpus)
        atomic(OUT/"release.json",release_record()); phase("score",gpus); merge()
        preserve_check(); require(get_lock()==manifest_record(),"Historical references changed"); pack(ARCHIVE); print("V46_ARCHIVE_CHECK_PASS",ARCHIVE,flush=True)
    except Exception:
        p=ARCHIVE.with_name(ARCHIVE.name[:-7]+"_failed.tar.gz")
        try: pack(p); print("Failure archive",p,flush=True)
        except Exception as e: print("Failure archive error",e,flush=True)
        raise

def main():
    os.chdir(ROOT); p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test"); sub.add_parser("preflight")
    q=sub.add_parser("run"); q.add_argument("--gpus",default="1,2,3"); q.add_argument("--tag",default=time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid()))
    for mode in ("audit","smoke","train","replay","score"):
        q=sub.add_parser(mode); q.add_argument("--tag",required=True); q.add_argument("--job",choices=JOBS,required=True); q.add_argument("--device",type=int,required=True)
    a=p.parse_args()
    if hasattr(a,"tag"): locations(a.tag)
    if a.mode=="self-test": self_test()
    elif a.mode=="preflight":
        preserve_check(); l=manifest_record()
        print("V46_TEXT_CATALOG",l["text_catalog"],flush=True)
        print("V46_PREFLIGHT_PASS", {f:dict(manifest_sha256=r["manifest_sha256"],counts=r["fold"]["counts"],choice=r["choice"]["epoch"]) for f,r in l["refs"].items()},flush=True)
    elif a.mode=="run": run([int(x) for x in a.gpus.split(",")])
    elif a.mode=="audit": audit(a.job,a.device)
    elif a.mode=="smoke": smoke(a.job,a.device)
    elif a.mode=="train": train(a.job,a.device)
    else: score(a.job,a.device,a.mode=="score")
if __name__=="__main__": main()


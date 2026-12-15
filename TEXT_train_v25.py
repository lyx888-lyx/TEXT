"""V25 train-level EACA query study, strict D fold, three seeds per variant.
No original Valid or Test access. Scalar MSE and all parameters unchanged.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse,csv,math,gc
from pathlib import Path
from types import MethodType,SimpleNamespace
from contextlib import contextmanager
import numpy as np
import torch
import torch.nn.functional as F
import TEXT_train_v17 as prior17
import TEXT_train_v171 as prior171
import TEXT_train_v163 as base
import TEXT_train_v15 as v15
import TEXT_train_v161 as dual
import TEXT_train_v3 as tr
import TEXT_determinism_audit_v162 as det
import TEXT_mechanism_audit_v19 as mech
import TEXT_mechanism_audit_v24 as v24
from TEXT_valid_audit import sha256,seed_all,metric_dict
from core.metric import MetricsTop
from core.scheduler import get_scheduler
from model.module_layer import PreNormAttention,Attention

require,read,atomic=v15.require,v15.read,v15.atomic
PROTOCOL="V25 train-level EACA shared vs cosine query; strict D fold, three paired seeds"
SEEDS=prior17.JOBS
VARIANTS=("shared","normalized")
JOBS={m+"_"+j:dict(variant=m,ref=j,seed=s) for m in VARIANTS for j,s in SEEDS.items()}
RULES=base.RULES
EPOCHS=base.EPOCHS
SCALE=8.
EPS=1e-6
MODS=("audio","visual")
V24_PINS={"report.json":"d01b7de47d707ce2b01190ee9f041510926a7496f66a21f0130bb6b039165c8b",
          "manifest.json":"7d73c28e7db4f8704a0b846f7be897d48b435f9ea0d9159ba8f695d5bd01ff8e"}
SPEC=dict(scale=SCALE,eps=EPS,shared="mean normalized tail before Q projection; preserve summary",
          normalized="L2 normalize projected Q and K per head; fixed 8 cosine logits; unchanged V",
          diagnostic="single checkpoint; clean, within-tail shuffle, cross-video full Query donor",
          diag_columns=["normalized_attention_entropy","tail_attention_dispersion_rms"],
          plan_seed=v24.RNG_SEED,loss="scalar mse",rules=list(RULES))
GATE=dict(min_mae_gain=.005,min_positive_seeds=2,min_acc2_gain=0.,max_f1_drop=.005,
          max_mult_drop=.01,max_corr_drop=.005,min_vs_shared=.001,min_donor_penalty=.001,
          min_donor_penalty_increment=.001)
LIMITS=[
 "D is a previously inspected Train-derived fold, not independent confirmation.",
 "Three unique seeds per variant; V163 s18b is not counted twice.",
 "Shared preserves the summary query and changes tail query norms; not a fully query-free architecture.",
 "Normalized attention changes both Q and K direction scaling; not a novel standalone attention formula.",
 "Cosine scores do not guarantee semantic correctness. Greater intervention sensitivity alone is not a benefit.",
 "Donor also changes summary query; tail shuffle does not. No physical timing claim.",
 "Outer metrics use locked Single primary, Smooth5 supplementary; no re-selection after scoring.",
 "Baseline mechanism diagnostic requires its original Single checkpoint; historical replay tolerance is .002 max/.0002 mean.",
 "Conditional video bootstrap excludes seed-population variability. No original Valid/Test evaluation or MOSEI.",
 "Trusted pickle deserializes the container; only Train accessed."
]

def heads(t,h):
    b,n,c=t.shape
    return t.reshape(b,n,h,c//h).permute(0,2,1,3)

def cosine_attention(fn,q,k,v):
    q=F.normalize(heads(fn.to_q(q),fn.heads),p=2,dim=-1,eps=EPS)
    k=F.normalize(heads(fn.to_k(k),fn.heads),p=2,dim=-1,eps=EPS)
    v=heads(fn.to_v(v),fn.heads)
    p=fn.attend(torch.einsum("bhid,bhjd->bhij",q,k)*SCALE)
    z=torch.einsum("bhij,bhjd->bhid",p,v)
    return fn.to_out(z.permute(0,2,1,3).reshape(z.shape[0],z.shape[2],-1))

@contextmanager
def patch(model,variant,state=None):
    require(variant in ("base",)+VARIANTS,"Unknown variant")
    saved=[]; hooks=[]
    def attach(key,pre):
        require(isinstance(pre,PreNormAttention) and isinstance(pre.fn,Attention),"Unexpected attention module")
        old=pre.forward; had="forward" in pre.__dict__
        def forward(self,q,k,v,**kw):
            q=self.norm_q(q); k=self.norm_k(k); v=self.norm_v(v)
            if state is not None:
                if state["capture"]: state["q"][key].append(q.detach().cpu())
                mode=state["mode"]
                if mode=="shuffled": q=v24.query_variant(q,mode,perm=state["perm"][key])
                if mode=="donor": q=v24.query_variant(q,mode,donor=state["donor"][key])
            if variant=="shared": q=v24.query_variant(q,"shared")
            return cosine_attention(self.fn,q,k,v) if variant=="normalized" else self.fn(q,k,v)
        saved.append((pre,old,had)); pre.forward=MethodType(forward,pre)
        if state is not None and state["capture"]:
            def obs(mod,args,p):
                d=p.double()
                ent=-(d*d.clamp_min(1e-30).log()).sum(-1).mean((1,2))/math.log(d.shape[-1])
                tail=d[:,:,1:,:]
                spread=(tail-tail.mean(2,keepdim=True)).square().mean((1,2,3)).sqrt()
                state["obs"][key].append(torch.stack([ent,spread],1).cpu().numpy())
            hooks.append(pre.fn.attend.register_forward_hook(obs))
    try:
        for k,b in zip(MODS,(model.corss_fusion_audio,model.corss_fusion_visual)):
            layers=b.CrossTransformerEncoder.layers
            require(len(layers)==1,"Cross depth changed")
            attach(k,layers[0][0])
        yield
    finally:
        for h in hooks: h.remove()
        for pre,old,had in saved:
            if had: pre.forward=old
            else: del pre.forward

def historical(l):
    old=prior17.history_root(l["prior"])
    for k,h in V24_PINS.items(): require(sha256(Path(l["v24_prior"])/k)==h,"V24 artifact changed "+k)
    r=read(Path(l["v24_prior"])/"report.json")
    require(r["status"]=="complete" and r["decision"]["status"]=="diagnostic_only" and r["decision"]["test_release"] is False,"V24 decision mismatch")
    return old

def prepare(a):
    root=str(Path(a.prior).resolve()); v24root=str(Path(a.v24_prior).resolve())
    data=str(Path(a.data).resolve()); bert=str(Path(a.bert_path).resolve())
    old=historical(dict(prior=root,v24_prior=v24root))
    require(sha256(data)==v15.DATA_SHA and det.fingerprint_bert(bert)==old["bert_hashes"],"Data/BERT changed")
    ma=v15.args_for(data,bert,-1); _,_,ids,g=v15.dataset(ma); fold=dual.plan_for(ids,g)
    require(fold==old["fold"] and fold["counts"]==dict(fit=850,selection=173,outer=261),"D split mismatch")
    for j in SEEDS:
        r,_,_,_=base.verify(Path(root),old,j,weights=False)
        prior171.outer_arrays(root,old,j,r,False)
        require(sha256(Path(root)/"jobs"/j/"single.pth")==r["best"]["single"]["checkpoint_sha256"],"Missing/changed V163 Single weight "+j)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=False); (out/"jobs").mkdir(); (out/"baseline").mkdir()
    atomic(out/"locked_manifest.json",dict(protocol=PROTOCOL,git_commit=v15.head(),jobs=JOBS,
        rules=list(RULES),epochs=EPOCHS,prior=root,v24_prior=v24root,data=data,data_sha256=v15.DATA_SHA,
        bert_path=bert,bert_hashes=old["bert_hashes"],fold=fold,prior_pins=prior17.PINS,
        v24_pins=V24_PINS,spec=SPEC,gate=GATE,limitations=LIMITS))
    print("V25_PREPARE_COMPLETE",flush=True)

def get_lock(out):
    l=read(Path(out)/"locked_manifest.json"); old=historical(l)
    require(l["protocol"]==PROTOCOL and l["git_commit"]==v15.head() and l["jobs"]==JOBS
        and l["rules"]==list(RULES) and l["epochs"]==EPOCHS and l["spec"]==SPEC and l["gate"]==GATE
        and l["prior_pins"]==prior17.PINS and l["v24_pins"]==V24_PINS
        and l["fold"]==old["fold"] and l["bert_hashes"]==old["bert_hashes"],"Manifest mismatch")
    require(sha256(l["data"])==l["data_sha256"]==v15.DATA_SHA,"Data changed")
    return l

def build(l,j,ma):
    s=SEEDS[j]; seed_all(s); model=v15.model_for(ma,"v34a")
    initial=det.full_state(model); model=model.to(ma.device_obj); seed_all(s+300000)
    opt,gp=v15.make_optimizer(model,"v34a"); sch=get_scheduler(opt,SimpleNamespace(n_epochs=EPOCHS))
    require(sum(gp.values())==v15.PARAMS,"Parameter count changed")
    init=dict(full_state=initial,rng=det.rng_state(ma.device_obj),group_params=gp,
        torch_version=str(torch.__version__),first_lr=list(v15.check_lr(opt,"v34a")))
    require(init==read(Path(l["prior"])/"jobs"/j/"initial.json"),"V163 initialization/RNG/optimizer mismatch")
    return model,opt,sch,init

def smoke(a):
    out=Path(a.out); l=get_lock(out); require(not (out/"smoke.json").exists(),"Smoke exists")
    records={}
    for m in VARIANTS:
        ma,full,ix,env=prior17.setup(l,"s18a",a.device)
        fit,fy,_,_=v15.subset(*full,ix["fit"]); sel,sy,_,_=v15.subset(*full,ix["selection"])
        model,opt,sch,init=build(l,"s18a",ma); model.train()
        with patch(model,m):
            order=np.random.default_rng(ma.seed+100001).permutation(len(fy))
            b,target=tr.make_batch(fit,fy,order[:ma.batch_size],ma.device_obj)
            opt.zero_grad(set_to_none=True); p=model(**b).reshape(-1); loss=F.mse_loss(p,target)
            require(torch.isfinite(loss),"Nonfinite smoke loss"); loss.backward()
            for block in (model.corss_fusion_audio,model.corss_fusion_visual):
                fn=block.CrossTransformerEncoder.layers[0][0].fn
                for layer in (fn.to_q,fn.to_k,fn.to_v):
                    g=layer.weight.grad
                    require(g is not None and torch.isfinite(g).all() and g.abs().sum()>0,"Cross projection gradient absent")
            opt.step()
            metrics,_,_=tr.evaluate(model,sel,sy,ma,MetricsTop().getMetics("mosi"))
        records[m]=dict(loss=float(loss.detach()),metrics=metrics,initial=init)
        del model,opt,sch,full,fit,sel,b,loss,p; gc.collect(); torch.cuda.empty_cache()
    atomic(out/"smoke.json",dict(status="pass",manifest_sha256=sha256(out/"locked_manifest.json"),variants=records))
    print("V25_GPU_SMOKE_PASS",flush=True)

def train(a):
    out=Path(a.out); l=get_lock(out); job=a.job; cfg0=JOBS[job]; j=cfg0["ref"]; m=cfg0["variant"]; d=out/"jobs"/job
    sm=read(out/"smoke.json"); require(sm["status"]=="pass" and sm["manifest_sha256"]==sha256(out/"locked_manifest.json") and set(sm["variants"])==set(VARIANTS),"Smoke missing")
    ma,full,ix,env=prior17.setup(l,j,a.device)
    fit,fy,_,_=v15.subset(*full,ix["fit"]); sel,sy,si,sg=v15.subset(*full,ix["selection"]); del full
    model,opt,sch,init=build(l,j,ma)
    d.mkdir(exist_ok=False); atomic(d/"initial.json",init); atomic(d/"environment.json",env)
    cfg=dict(protocol=PROTOCOL,job=job,ref=j,seed=cfg0["seed"],variant=m,manifest_sha256=sha256(out/"locked_manifest.json"),
        epochs=EPOCHS,batch_size=v15.BATCH,strict=True,loss="mse",parameters=v15.PARAMS,group_params=init["group_params"],spec=SPEC)
    atomic(d/"config.json",cfg); curve=[]; preds=[]; best={}; metric=MetricsTop().getMetics("mosi")
    with patch(model,m):
        for e in range(1,EPOCHS+1):
            bl,ol=v15.check_lr(opt,"v34a"); loss=tr.train_epoch(model,opt,fit,fy,ma,"mse",0.,e,None)
            mm,p,_=tr.evaluate(model,sel,sy,ma,metric); curve.append(mm["MAE_exact"]); preds.append(p.copy())
            vals={"single":curve[-1]}
            if e>=5: vals["smooth5"]=float(dual.rolling(curve)[-1])
            det.append(d/"epoch_trace.jsonl",dict(epoch=e,bert_lr=bl,other_lr=ol,train_loss=loss,metrics=mm,
                selection_sha256=det.array_hash(p),full_state=det.full_state(model),rng=det.rng_state(ma.device_obj)))
            for k,value in vals.items():
                if k not in best or value<best[k]["criterion"]:
                    best[k]=dict(epoch=e,criterion=value,metrics=mm); tr.atomic_checkpoint(d/(k+".pth"),model,e,mm,cfg)
            sch.step(); atomic(d/"progress.json",dict(completed_epochs=e,best=best))
            print("V25_EPOCH",job,e,mm["MAE_exact"],loss,{k:b["epoch"] for k,b in best.items()},flush=True)
    np.savez_compressed(d/"selection_epochs.npz",pred=np.stack(preds),labels=sy.numpy(),ids=si,groups=sg)
    for k,b in best.items(): b["checkpoint_sha256"]=sha256(d/(k+".pth"))
    files={n:sha256(d/n) for n in ("config.json","initial.json","environment.json","epoch_trace.jsonl","selection_epochs.npz","progress.json")}
    atomic(d/"training_report.json",dict(status="complete",config=cfg,best=best,files=files))
    print("V25_TRAIN_COMPLETE",job,flush=True)

def verify(out,l,job):
    d=out/"jobs"/job; c=JOBS[job]; j=c["ref"]; r=read(d/"training_report.json"); cfg=read(d/"config.json")
    require(r["status"]=="complete" and cfg==r["config"] and cfg["protocol"]==PROTOCOL and cfg["job"]==job
        and cfg["ref"]==j and cfg["seed"]==c["seed"] and cfg["variant"]==c["variant"] and cfg["loss"]=="mse"
        and cfg["strict"] is True and cfg["parameters"]==v15.PARAMS and cfg["epochs"]==EPOCHS
        and cfg["batch_size"]==v15.BATCH and cfg["spec"]==SPEC and cfg["manifest_sha256"]==sha256(out/"locked_manifest.json"),"Training config")
    for n,h in r["files"].items(): require(sha256(d/n)==h,"Training artifact changed "+job+"/"+n)
    ref=Path(l["prior"])/"jobs"/j; br=read(ref/"training_report.json")
    require(read(d/"initial.json")==read(ref/"initial.json") and cfg["group_params"]==read(ref/"initial.json")["group_params"],"Init mismatch")
    en,be=read(d/"environment.json"),read(ref/"environment.json")
    require(all(en[k]==be[k] for k in base.ENV_KEYS),"Environment changed")
    require(sha256(ref/"epoch_trace.jsonl")==br["files"]["epoch_trace.jsonl"] and sha256(ref/"selection_epochs.npz")==br["files"]["selection_epochs.npz"],"Reference history changed")
    h=det.lines(d/"epoch_trace.jsonl"); bh=det.lines(ref/"epoch_trace.jsonl"); z=dual.load_npz(d/"selection_epochs.npz")
    dual.paired(z,dual.load_npz(ref/"selection_epochs.npz"))
    require([x["epoch"] for x in h]==list(range(1,EPOCHS+1)) and len(bh)==EPOCHS and z["pred"].shape==(EPOCHS,173),"Incomplete training")
    metric=MetricsTop().getMetics("mosi")
    for x,b,p in zip(h,bh,z["pred"]):
        require(all(x[k]==b[k] for k in ("epoch","bert_lr","other_lr")) and np.isfinite(x["train_loss"]),"LR/loss mismatch")
        dual.check_array(dict(z,pred=p),l,"selection")
        require(det.array_hash(p)==x["selection_sha256"] and metric_dict(metric,p,z["labels"])==x["metrics"],"Selection metrics mismatch")
    ch=dual.choices([x["metrics"]["MAE_exact"] for x in h]); pr=read(d/"progress.json")
    require(pr["completed_epochs"]==EPOCHS and set(r["best"])==set(RULES),"Selection incomplete")
    for k,b in r["best"].items():
        require({n:b[n] for n in ("epoch","criterion")}==ch[k] and b["metrics"]==h[b["epoch"]-1]["metrics"]
            and pr["best"][k]=={n:b[n] for n in ("epoch","criterion","metrics")} and sha256(d/(k+".pth"))==b["checkpoint_sha256"],"Selection/checkpoint mismatch")
    return r,h,z

def lock_training(a):
    out=Path(a.out); l=get_lock(out); require(not (out/"training_lock.json").exists(),"Already locked")
    for j in JOBS: verify(out,l,j)
    atomic(out/"training_lock.json",dict(protocol=PROTOCOL,manifest_sha256=sha256(out/"locked_manifest.json"),
        reports={j:sha256(out/"jobs"/j/"training_report.json") for j in JOBS}))
    print("V25_TRAINING_LOCK_COMPLETE",flush=True)

def locked(out):
    t=read(out/"training_lock.json")
    require(t["protocol"]==PROTOCOL and t["manifest_sha256"]==sha256(out/"locked_manifest.json") and set(t["reports"])==set(JOBS),"Lock mismatch")
    for j,h in t["reports"].items(): require(sha256(out/"jobs"/j/"training_report.json")==h,"Training report changed")

def replay_hashes(out):
    hashes={}
    for j in JOBS:
        d=out/"jobs"/j; r=read(d/"replay.json"); b=read(d/"training_report.json")["best"]
        require(r["job"]==j and r["lock_sha256"]==sha256(out/"training_lock.json") and set(r["rules"])==set(RULES),"Replay binding")
        for k,q in r["rules"].items():
            require(q["epoch"]==b[k]["epoch"] and q["checkpoint_sha256"]==b[k]["checkpoint_sha256"] and q["max_abs"]==0.,"Replay failure")
        hashes[j]=sha256(d/"replay.json")
    return hashes

def release(a):
    out=Path(a.out); get_lock(out); locked(out); require(not (out/"release.json").exists(),"Already released")
    atomic(out/"release.json",dict(lock_sha256=sha256(out/"training_lock.json"),replays=replay_hashes(out)))
    print("V25_D_OUTER_RELEASE_COMPLETE",flush=True)

def released(out):
    locked(out); r=read(out/"release.json")
    require(r["lock_sha256"]==sha256(out/"training_lock.json") and r["replays"]==replay_hashes(out),"Release mismatch")

def load_weights(l,j,ma,d,r,h,k):
    seed_all(SEEDS[j]); model=v15.model_for(ma,"v34a"); b=r["best"][k]
    require(sha256(d/(k+".pth"))==b["checkpoint_sha256"],"Checkpoint changed")
    ck=torch.load(d/(k+".pth"),map_location="cpu")
    require(ck["config"]==r["config"] and ck["epoch"]==b["epoch"] and ck["metrics"]==b["metrics"],"Checkpoint metadata")
    model.load_state_dict(ck["state_dict"],strict=True); del ck
    require(det.full_state(model)==h[b["epoch"]-1]["full_state"],"Checkpoint tensor hash")
    return model.to(ma.device_obj).eval().requires_grad_(False)

def diagnostic(model,ma,x,y,groups,variant):
    plans=v24.plans_for(groups); cache={}; predictions={}; obs={}
    for mode in ("clean","shuffled","donor"):
        state=dict(mode=mode,capture=(mode=="clean"),q={k:[] for k in MODS},obs={k:[] for k in MODS},perm={},donor={})
        pp=[]
        with torch.no_grad(),tr.validation_routing(model),patch(model,variant,state):
            for start in range(0,len(y),ma.batch_size):
                ix=np.arange(start,min(start+ma.batch_size,len(y)))
                if mode=="shuffled": state["perm"]={k:torch.as_tensor(plans[k+"_perm"][ix],device=ma.device_obj) for k in MODS}
                if mode=="donor": state["donor"]={k:cache[k][plans[k+"_donor"][ix]].to(ma.device_obj) for k in MODS}
                b,_=tr.make_batch(x,y,ix,ma.device_obj); pp.append(model(**b).reshape(-1).cpu().numpy())
        predictions[mode]=np.concatenate(pp)
        require(predictions[mode].shape==(len(y),) and np.isfinite(predictions[mode]).all(),"Diagnostic prediction")
        if mode=="clean":
            cache={k:torch.cat(v,0) for k,v in state["q"].items()}
            obs={k:np.concatenate(v,0) for k,v in state["obs"].items()}
            for k in MODS:
                require(cache[k].shape==(len(y),51,128) and obs[k].shape==(len(y),2) and np.isfinite(obs[k]).all(),"Diagnostic shape")
    return predictions,obs,plans

def save_diag(d,p,o,plans,expected,exact):
    diff=np.abs(p["clean"].astype(float)-expected)
    require((diff.max()==0.) if exact else (diff.max()<=.002 and diff.mean()<=.0002),"Clean diagnostic replay")
    np.savez_compressed(d/"diagnostics.npz",**p,**{"obs_"+k:v for k,v in o.items()},**plans)
    return dict(sha256=sha256(d/"diagnostics.npz"),clean_max_abs=float(diff.max()),clean_mean_abs=float(diff.mean()))

def evaluate(a,outer=False):
    out=Path(a.out); l=get_lock(out); locked(out)
    if outer: released(out)
    job=a.job; c=JOBS[job]; j=c["ref"]; m=c["variant"]; d=out/"jobs"/job
    filename="outer_report.json" if outer else "replay.json"; require(not (d/filename).exists(),"Already evaluated")
    r,h,z=verify(out,l,job); ma,full,ix,_=prior17.setup(l,j,a.device)
    sel,sy,si,sg=v15.subset(*full,ix["selection"]); dual.paired(dict(ids=si,groups=sg,labels=sy.numpy()),z)
    result={}; diagnostic_report=None; metric=MetricsTop().getMetics("mosi")
    for k,b in r["best"].items():
        model=load_weights(l,j,ma,d,r,h,k)
        with patch(model,m):
            _,p,_=tr.evaluate(model,sel,sy,ma,metric)
            diff=float(np.abs(p.astype(float)-z["pred"][b["epoch"]-1]).max())
            require(diff==0.,"Strict selection replay failed")
            q=dict(epoch=b["epoch"],checkpoint_sha256=b["checkpoint_sha256"],max_abs=diff)
            if outer:
                x,y,i,g=v15.subset(*full,ix["outer"]); _,p,_=tr.evaluate(model,x,y,ma,metric)
                ar=dict(pred=p,labels=y.numpy(),ids=i,groups=g); dual.check_array(ar,l,"outer")
                path=d/(k+"_outer.npz"); np.savez_compressed(path,**ar)
                q.update(metrics=v15.both_metrics(p,y.numpy()),predictions_sha256=sha256(path))
        if outer and k=="single":
            pp,oo,plans=diagnostic(model,ma,x,y,g,m); diagnostic_report=save_diag(d,pp,oo,plans,p,True)
        require(det.full_state(model)==h[b["epoch"]-1]["full_state"],"Frozen evaluation state changed")
        result[k]=q; del model; gc.collect(); torch.cuda.empty_cache()
    atomic(d/filename,dict(job=job,lock_sha256=sha256(out/"training_lock.json"),
        release_sha256=sha256(out/"release.json") if outer else None,rules=result,diagnostics=diagnostic_report))
    print("V25_OUTER_SCORE_COMPLETE" if outer else "V25_REPLAY_PASS",job,flush=True)

def baseline_diag(a):
    out=Path(a.out); l=get_lock(out); released(out); j=a.ref; d=out/"baseline"/j
    require(not d.exists(),"Baseline diagnostic exists")
    old=historical(l); root=Path(l["prior"]); r,h,z,_=base.verify(root,old,j,weights=False)
    saved=prior171.outer_arrays(root,old,j,r,False)["single"][0]
    ma,full,ix,_=prior17.setup(l,j,a.device); x,y,i,g=v15.subset(*full,ix["outer"])
    dual.paired(saved,dict(ids=i,groups=g,labels=y.numpy()))
    model=load_weights(l,j,ma,root/"jobs"/j,r,h,"single")
    pp,oo,plans=diagnostic(model,ma,x,y,g,"base")
    require(det.full_state(model)==h[r["best"]["single"]["epoch"]-1]["full_state"],"Baseline state changed")
    d.mkdir(); dx=save_diag(d,pp,oo,plans,saved["pred"],False)
    atomic(d/"report.json",dict(ref=j,checkpoint_sha256=r["best"]["single"]["checkpoint_sha256"],
        release_sha256=sha256(out/"release.json"),diagnostics=dx))
    print("V25_BASELINE_DIAG_COMPLETE",j,flush=True)

def check_diag(d,report,z,exact):
    require(sha256(d/"diagnostics.npz")==report["sha256"],"Diagnostic artifact changed")
    q=dual.load_npz(d/"diagnostics.npz"); expected=v24.plans_for(z["groups"])
    require(set(q)==set(expected)|{"clean","shuffled","donor","obs_audio","obs_visual"} and all(np.array_equal(q[k],v) for k,v in expected.items()),"Diagnostic plans mismatch")
    for k in ("clean","shuffled","donor"): require(q[k].shape==z["labels"].shape and np.isfinite(q[k]).all(),"Diagnostic prediction shape")
    for k in MODS: require(q["obs_"+k].shape==(len(z["labels"]),2) and np.isfinite(q["obs_"+k]).all(),"Diagnostic observation")
    diff=np.abs(q["clean"].astype(float)-z["pred"])
    require(float(diff.max())==report["clean_max_abs"] and float(diff.mean())==report["clean_mean_abs"],"Replay statistic changed")
    require(diff.max()==0. if exact else diff.max()<=.002 and diff.mean()<=.0002,"Diagnostic replay failure")
    return q

def merge(a):
    out=Path(a.out); l=get_lock(out); released(out); old=historical(l); require(not (out/"report.json").exists(),"Already merged")
    arrays={}; diag={}; rows=[]; baseline=Path(l["prior"]); ref=None
    for j,s in SEEDS.items():
        br,_,_,_=base.verify(baseline,old,j,weights=False)
        ba=prior171.outer_arrays(baseline,old,j,br,False)
        d=out/"baseline"/j; dr=read(d/"report.json")
        require(dr["ref"]==j and dr["release_sha256"]==sha256(out/"release.json") and dr["checkpoint_sha256"]==br["best"]["single"]["checkpoint_sha256"],"Baseline diagnostic binding")
        diag["base",j]=check_diag(d,dr["diagnostics"],ba["single"][0],False)
        for k,(z,mm,e) in ba.items():
            arrays["base",j,k]=z; rows.append(dict(variant="base",seed=s,rule=k,epoch=e,**mm))
            if ref is None: ref=z
            else: dual.paired(ref,z)
    for job,c in JOBS.items():
        j,m,s=c["ref"],c["variant"],c["seed"]; d=out/"jobs"/job; r,h,z=verify(out,l,job)
        rep=read(d/"outer_report.json")
        require(rep["job"]==job and rep["lock_sha256"]==sha256(out/"training_lock.json") and rep["release_sha256"]==sha256(out/"release.json") and set(rep["rules"])==set(RULES),"Outer report binding")
        for k,q in rep["rules"].items():
            p=d/(k+"_outer.npz"); b=r["best"][k]
            require(q["epoch"]==b["epoch"] and q["checkpoint_sha256"]==b["checkpoint_sha256"] and q["max_abs"]==0. and sha256(p)==q["predictions_sha256"],"Outer artifact binding")
            zz=dual.load_npz(p); dual.check_array(zz,l,"outer"); dual.paired(ref,zz)
            require(v15.both_metrics(zz["pred"],zz["labels"])==q["metrics"],"Outer metric mismatch")
            arrays[m,j,k]=zz; rows.append(dict(variant=m,seed=s,rule=k,epoch=q["epoch"],**q["metrics"]))
        diag[m,j]=check_diag(d,rep["diagnostics"],arrays[m,j,"single"],True)
    g,y=ref["groups"],ref["labels"]; means={}; contrasts={}; diagnostic_stats={}
    names=("base",)+VARIANTS
    for m in names:
        means[m]={}
        for k in RULES:
            rr=[r for r in rows if r["variant"]==m and r["rule"]==k]
            means[m][k]={n:dict(mean=float(np.mean([r[n] for r in rr])),sd=float(np.std([r[n] for r in rr],ddof=1))) for n in v15.both_metrics(ref["pred"],y)}
        diagnostic_stats[m]={}
        for kind in ("shuffled","donor"):
            ds=[np.abs(diag[m,j][kind].astype(float)-y)-np.abs(diag[m,j]["clean"].astype(float)-y) for j in SEEDS]
            diagnostic_stats[m][kind]=dict(penalty=mech.effect(ds,g),
                mean_abs_prediction_change=float(np.mean([np.abs(diag[m,j][kind].astype(float)-diag[m,j]["clean"]).mean() for j in SEEDS])))
        diagnostic_stats[m]["attention"]={k:np.stack([diag[m,j]["obs_"+k] for j in SEEDS]).mean((0,1)).tolist() for k in MODS}
    for a0,b0 in (("base","shared"),("base","normalized"),("shared","normalized")):
        key=b0+"_vs_"+a0; contrasts[key]={}
        for k in RULES:
            cc=[dual.contrast(arrays[a0,j,k],arrays[b0,j,k]) for j in SEEDS]
            ds=[np.abs(arrays[a0,j,k]["pred"].astype(float)-y)-np.abs(arrays[b0,j,k]["pred"].astype(float)-y) for j in SEEDS]
            contrasts[key][k]=prior171.aggregate(ds,cc,g)
    c=contrasts["normalized_vs_base"]["single"]; gm=c["metric_gains"]
    inc=mech.effect([(np.abs(diag["normalized",j]["donor"].astype(float)-y)-np.abs(diag["normalized",j]["clean"].astype(float)-y))-
        (np.abs(diag["base",j]["donor"].astype(float)-y)-np.abs(diag["base",j]["clean"].astype(float)-y)) for j in SEEDS],g)
    checks=dict(mae=c["mae_gain"]>=GATE["min_mae_gain"],seeds=c["positive_seeds"]>=GATE["min_positive_seeds"],
        has0=gm["Has0_acc_2"]>=GATE["min_acc2_gain"],non0=gm["Non0_acc_2"]>=GATE["min_acc2_gain"],
        has0_f1=gm["Has0_F1_score"]>=-GATE["max_f1_drop"],non0_f1=gm["Non0_F1_score"]>=-GATE["max_f1_drop"],
        acc5=gm["Mult_acc_5"]>=-GATE["max_mult_drop"],acc7=gm["Mult_acc_7"]>=-GATE["max_mult_drop"],corr=gm["Corr"]>=-GATE["max_corr_drop"],
        versus_shared=contrasts["normalized_vs_shared"]["single"]["mae_gain"]>=GATE["min_vs_shared"],
        donor_penalty=diagnostic_stats["normalized"]["donor"]["penalty"]["mean"]>=GATE["min_donor_penalty"],
        donor_increment=inc["mean"]>=GATE["min_donor_penalty_increment"] and inc["positive_seeds"]>=2)
    screen=dict(passed=all(checks.values()),checks=checks,thresholds=GATE,donor_increment=inc,
        decision="Normalized candidate only; Shared is a mechanism control, no automatic promotion.")
    with (out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    atomic(out/"report.json",dict(status="complete",protocol=PROTOCOL,manifest_sha256=sha256(out/"locked_manifest.json"),
        training_lock_sha256=sha256(out/"training_lock.json"),release_sha256=sha256(out/"release.json"),
        metrics=means,contrasts=contrasts,diagnostics=diagnostic_stats,screen=screen,original_test_release=False,limitations=LIMITS))
    print("V25_D_SCREEN_PASS" if screen["passed"] else "STOP_SAFE_V25_D_SCREEN_FAILED",screen,flush=True)
    print("V25_COMPLETE",flush=True)

def self_test():
    torch.manual_seed(250018)
    pre=PreNormAttention(8,Attention(8,heads=2,dim_head=4,dropout=0.)).eval()
    other=PreNormAttention(8,Attention(8,heads=2,dim_head=4,dropout=0.)).eval()
    def block(p): return SimpleNamespace(CrossTransformerEncoder=SimpleNamespace(layers=[(p,None)]))
    model=SimpleNamespace(corss_fusion_audio=block(pre),corss_fusion_visual=block(other))
    q=torch.randn(3,7,8); k=torch.randn(3,5,8); v=torch.randn_like(k)
    base_out=pre(q,k,v)
    with patch(model,"base"): require(torch.equal(pre(q,k,v),base_out),"Base parity")
    with patch(model,"shared"):
        p=pre(q,k,v); require(torch.allclose(p[:,1:],p[:,1:2].expand_as(p[:,1:]),atol=1e-6,rtol=1e-5),"Shared tail")
        require(torch.allclose(p[:,:1],base_out[:,:1],atol=1e-6,rtol=1e-5),"Summary changed")
    fn=pre.fn; qq=pre.norm_q(q); kk=pre.norm_k(k); vv=pre.norm_v(v)
    with patch(model,"normalized"):
        p=pre(q,k,v); require(torch.isfinite(p).all(),"Cosine nonfinite")
        p.square().mean().backward()
        for a in (fn.to_q,fn.to_k,fn.to_v): require(a.weight.grad is not None and torch.isfinite(a.weight.grad).all() and a.weight.grad.abs().sum()>0,"Gradient")
    with torch.no_grad():
        require(torch.allclose(cosine_attention(fn,qq,kk,vv),cosine_attention(fn,qq*3,kk*2,vv),atol=1e-6,rtol=1e-5),"Positive scale invariance")
        require(torch.isfinite(cosine_attention(fn,qq*0,kk*0,vv)).all(),"Zero norm")
        require(torch.equal(pre(q,k,v),base_out) and "forward" not in pre.__dict__,"Restore")
    print("V25_CPU_SELF_TEST_PASS",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True); sub.add_parser("self-test")
    q=sub.add_parser("prepare")
    for k in ("data","bert-path","prior","v24-prior","out"): q.add_argument("--"+k,required=True)
    q=sub.add_parser("smoke"); q.add_argument("--out",required=True); q.add_argument("--device",type=int,required=True)
    for m in ("train","replay","score"):
        q=sub.add_parser(m); q.add_argument("--out",required=True); q.add_argument("--job",choices=JOBS,required=True); q.add_argument("--device",type=int,required=True)
    q=sub.add_parser("baseline"); q.add_argument("--out",required=True); q.add_argument("--ref",choices=SEEDS,required=True); q.add_argument("--device",type=int,required=True)
    for m in ("lock-training","release","merge"):
        q=sub.add_parser(m); q.add_argument("--out",required=True)
    a=p.parse_args()
    {"self-test":lambda _:self_test(),"prepare":prepare,"smoke":smoke,"train":train,"lock-training":lock_training,
        "replay":lambda a:evaluate(a),"release":release,"score":lambda a:evaluate(a,True),"baseline":baseline_diag,"merge":merge}[a.mode](a)
if __name__=="__main__": main()

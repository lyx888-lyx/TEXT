"""V20 fixed step-EMA of V3.4a on original MOSI.
One training trajectory per seed, shadow model only. Raw trajectory must match
all V172 epoch records exactly. Valid gate before retrospective Test release.
No new parameters at inference, no objective change, no MOSEI.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, csv, gc, copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import TEXT_train_v18 as fair
import TEXT_train_v172 as source
import TEXT_train_v17 as ordinal
import TEXT_train_v163 as strict
import TEXT_train_v161 as dual
import TEXT_train_v15 as v15
import TEXT_determinism_audit_v162 as det
import TEXT_train_v3 as tr
import TEXT_test_v3 as test
import TEXT_utility_audit_v7 as v7
from TEXT_valid_audit import seed_all, sha256
from core.metric import MetricsTop
from core.scheduler import get_scheduler

PROTOCOL = "V20 step EMA of Full-EACA; strict V172 trajectory replay; Valid gate"
SEEDS = (18,1111,1112)
MODELS = ("v34a","ema")
JOBS = {"ema"+str(s):dict(model="ema",seed=s,ref="s18a" if s==18 else "s"+str(s)) for s in SEEDS}
OLD_PROTOCOL = "V172 MOSI original splits; strict paired scalar vs EM; locked Test"
RULES = ("mae","has0")
EPOCHS = 200
PAPER = test.PAPER
require,read,atomic = v15.require,v15.read,v15.atomic
PINS=fair.PINS
EMA=dict(beta=.99,update="after_each_optimizer_step",initial="exact_initial_model",parameters="all",buffers="copy_current",arithmetic="lerp_(raw,1-beta)",start_step=1)
GATE=dict(mean_mae_gain=.005,min_positive_seeds=2,min_non0_gain=0.,min_has0_gain=0.,max_has0_f1_drop=.005,max_non0_f1_drop=.005,max_corr_drop=.005,max_acc5_drop=.01,max_acc7_drop=.01)
LIMITS=["EMA beta fixed before training; not a search.",
 "Raw V3.4a and EMA share one training trajectory; raw epoch history and predictions must exactly replay V172.",
 "EMA shadow is separate, never used for optimization; non-parameter buffers copied after each step.",
 "EMA changes training memory/compute, not inference architecture or parameter count.",
 "Both checkpoint rules fixed; primary min Valid MAE, secondary max Valid Has0 latest tie.",
 "Valid used for checkpoint choice and gate; not a new independent holdout.",
 "Original MOSI Test previously inspected; gated evaluation retrospective, not blind.",
 "Conditional video bootstrap excludes seed-population uncertainty.",
 "No MOSEI. Trusted pickle deserializes container; only Train/Valid objects accessed before release."]

class ShadowEMA:
    def __init__(self,model,opt):
        self.model=model
        self.shadow=copy.deepcopy(model).eval().requires_grad_(False)
        self.steps=0
        self.raw_params=dict(model.named_parameters()); self.avg_params=dict(self.shadow.named_parameters())
        self.raw_buffers=dict(model.named_buffers()); self.avg_buffers=dict(self.shadow.named_buffers())
        require(self.raw_params.keys()==self.avg_params.keys() and self.raw_buffers.keys()==self.avg_buffers.keys(),"EMA tensor keys")
        for raw,avg in ((self.raw_params,self.avg_params),(self.raw_buffers,self.avg_buffers)):
            for k,p in raw.items():
                q=avg[k]; require(p.shape==q.shape and p.dtype==q.dtype and p.device==q.device and torch.equal(p,q),"EMA init mismatch "+k)
                if p.numel(): require(p.data_ptr()!=q.data_ptr(),"EMA storage alias "+k)
        require(all(p.is_floating_point() for p in self.raw_params.values()),"Unexpected non-floating parameter")
        self.handle=opt.register_step_post_hook(self.update)

    @torch.no_grad()
    def update(self,optimizer,args,kwargs):
        for k,p in self.raw_params.items(): self.avg_params[k].lerp_(p.detach(),1.-EMA["beta"])
        for k,p in self.raw_buffers.items(): self.avg_buffers[k].copy_(p)
        self.steps+=1

    def close(self):
        self.handle.remove()

def prior(root,v172_root):
    return fair.prior(root,v172_root)

def history(l,j):
    root=Path(l["v172_prior"]); m=dict(prior(l["prior"],root),prior=l["prior"])
    return fair.verify(root,m,"base"+str(JOBS[j]["seed"]),archived=True)


def partition_info(y,ids,g):
    require(torch.isfinite(y).all() and (y.abs()<=3).all(),"Invalid labels")
    return dict(n=len(y),ids=ids.tolist(),groups=g.tolist(),labels_sha256=det.array_hash(y.numpy()))

def bind(z,info):
    p,y,i,g=[z[k] for k in ("pred","labels","ids","groups")]
    require(i.tolist()==info["ids"] and g.tolist()==info["groups"] and det.array_hash(y)==info["labels_sha256"] and p.shape==y.shape==i.shape==g.shape==(info["n"],) and np.isfinite(p).all() and np.isfinite(y).all(),"Array binding failed")

def disjoint(a,b):
    require(not set(a["ids"])&set(b["ids"]) and not set(a["groups"])&set(b["groups"]),"Video/ID overlap")

def load_train_valid(ma):
    train,ty,ti,tg=v15.dataset(ma); valid,vy,vi,vg=tr.load_split(ma,"valid")
    require(len(vy)==229,"Unexpected Valid size")
    info={"train":partition_info(ty,ti,tg),"valid":partition_info(vy,vi,vg)}
    disjoint(info["train"],info["valid"])
    return train,ty,valid,vy,vi,vg,info

def get_lock(out):
    l=read(Path(out)/"locked_manifest.json")
    require(l["protocol"]==PROTOCOL and l["git_commit"]==v15.head() and l["jobs"]==JOBS and tuple(l["rules"])==RULES and l["epochs"]==EPOCHS and l["batch_size"]==v15.BATCH and l["prior_pins"]==PINS and l["ema"]==EMA and l["gate"]==GATE and l["paper"]==PAPER and l["selection"]=={"mae":"min exact Valid MAE; earliest tie","has0":"max Valid Has0 Acc2; latest tie"},"Manifest mismatch")
    old=prior(l["prior"],l["v172_prior"])
    require(l["bert_hashes"]==old["bert_hashes"] and l["splits"]==old["splits"] and sha256(l["data"])==l["data_sha256"]==v15.DATA_SHA,"Input changed")
    return l


def prepare(a):
    old=prior(a.prior,a.v172_prior)
    require(sha256(a.data)==v15.DATA_SHA and det.fingerprint_bert(a.bert_path)==old["bert_hashes"],"Data/BERT changed")
    ma=v15.args_for(a.data,a.bert_path,-1); *_,info=load_train_valid(ma)
    require(info==old["splits"],"Original Train/Valid differs from V172")
    for s in SEEDS:
        fair.verify(Path(a.v172_prior),dict(old,prior=str(Path(a.prior).resolve())),"base"+str(s),archived=True)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=False); (out/"jobs").mkdir()
    atomic(out/"locked_manifest.json",dict(protocol=PROTOCOL,git_commit=v15.head(),jobs=JOBS,rules=RULES,epochs=EPOCHS,batch_size=v15.BATCH,selection=old["selection"],paper=PAPER,prior_pins=PINS,ema=EMA,gate=GATE,prior=str(Path(a.prior).resolve()),v172_prior=str(Path(a.v172_prior).resolve()),data=str(Path(a.data).resolve()),data_sha256=v15.DATA_SHA,bert_path=str(Path(a.bert_path).resolve()),bert_hashes=old["bert_hashes"],splits=info,limitations=LIMITS))
    get_lock(out); print("V20_PREPARE_COMPLETE", {k:v["n"] for k,v in info.items()},flush=True)


def setup(l,j,device,load=True):
    require(os.environ.get("PYTHONHASHSEED")=="18" and os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8","Launch environment mismatch")
    require(det.fingerprint_bert(l["bert_path"])==l["bert_hashes"],"BERT files changed")
    torch.use_deterministic_algorithms(True,warn_only=False)
    s=JOBS[j]["seed"]; seed_all(s); ma=v15.args_for(l["data"],l["bert_path"],device); ma.seed=s
    torch.cuda.set_device(ma.device_obj)
    env=det.environment(ma.device_obj,True); ref=read(Path(l["prior"])/"jobs"/JOBS[j]["ref"]/"environment.json")
    require(all(env[k]==ref[k] for k in strict.ENV_KEYS),"Environment changed: "+str([k for k in strict.ENV_KEYS if env[k]!=ref[k]]))
    data=load_train_valid(ma) if load else None
    if load: require(data[-1]==l["splits"],"Original Train/Valid binding changed")
    return ma,env,data

def build(l,j,ma):
    ref=JOBS[j]["ref"]; seed=JOBS[j]["seed"]
    seed_all(seed); model=v15.model_for(ma,"v34a"); initial=det.full_state(model); model=model.to(ma.device_obj)
    seed_all(seed+300000); opt,gp=v15.make_optimizer(model,"v34a")
    init=dict(baseline_full_state=initial,full_state=initial,rng=det.rng_state(ma.device_obj),group_params=gp)
    historical=read(Path(l["v172_prior"])/"jobs"/("base"+str(seed))/"initial.json")
    require(init==historical,"Paired V172 initialization changed")
    require(sum(p.numel() for p in model.parameters() if p.requires_grad)==v15.PARAMS,"Parameter count changed")
    return model,opt,init


def evaluate(model,x,y,ma,j):
    _,p,_=tr.evaluate(model,x,y,ma,MetricsTop().getMetics("mosi"))
    return v15.both_metrics(p,y.numpy()),p,None


def epoch_train(model,opt,x,y,ma,j,e,smoke=False):
    if smoke:
        order=np.random.default_rng(ma.seed+100000+e).permutation(len(y))
        ix=np.concatenate([order[:ma.batch_size],order[(len(order)-1)//ma.batch_size*ma.batch_size:]])
        x={k:v[ix] for k,v in x.items()}; y=y[ix]
    return [tr.train_epoch(model,opt,x,y,ma,"mse",0.,e,None),None]

def criteria(m):
    return {"mae":float(m["MAE_exact"]),"has0":-float(m["Has0_acc_2"])}

def choices(h):
    return {k:min(h,key=lambda r:(criteria(r["metrics"])[k],r["epoch"] if k=="mae" else -r["epoch"]))["epoch"] for k in RULES}

def smoke(a):
    out=Path(a.out); l=get_lock(out); j="ema18"; ma,env,data=setup(l,j,a.device); x,y,v,vy,*_=data
    model,opt,init=build(l,j,ma); sch=get_scheduler(opt,SimpleNamespace(n_epochs=EPOCHS))
    state=det.rng_state(ma.device_obj); ema=ShadowEMA(model,opt)
    require(det.rng_state(ma.device_obj)==state and det.full_state(ema.shadow)==init["full_state"],"Shadow init changed RNG or state")
    loss,_=epoch_train(model,opt,x,y,ma,j,1,True)
    require(ema.steps==2,"Smoke step count mismatch")
    m,p,_=evaluate(model,v,vy,ma,j); state=det.rng_state(ma.device_obj); raw=det.full_state(model)
    with torch.random.fork_rng(devices=[ma.device_obj.index]):
        n,q,_=evaluate(ema.shadow,v,vy,ma,j)
    require(det.rng_state(ma.device_obj)==state and det.full_state(model)==raw,"Shadow eval altered raw state")
    ema.close()
    atomic(out/"smoke.json",dict(status="pass",manifest_sha256=sha256(out/"locked_manifest.json"),steps=2,raw_metrics=m,ema_metrics=n,initial=init,loss=loss))
    print("V20_GPU_SMOKE_PASS",flush=True)


def train(a):
    out=Path(a.out); l=get_lock(out); j=a.job; d=out/"jobs"/j
    sm=read(out/"smoke.json"); require(sm["status"]=="pass" and sm["manifest_sha256"]==sha256(out/"locked_manifest.json") and sm["steps"]==2,"Smoke missing")
    historical,rawh,rawz=history(l,j)
    ma,env,data=setup(l,j,a.device); x,y,v,vy,vi,vg,_=data
    dual.paired(dict(labels=vy.numpy(),ids=vi,groups=vg),rawz)
    model,opt,init=build(l,j,ma); sch=get_scheduler(opt,SimpleNamespace(n_epochs=EPOCHS))
    rng0=det.rng_state(ma.device_obj); ema=ShadowEMA(model,opt)
    require(det.rng_state(ma.device_obj)==rng0 and det.full_state(ema.shadow)==init["full_state"],"Shadow init changed RNG or state")
    steps=(len(y)+ma.batch_size-1)//ma.batch_size; d.mkdir(exist_ok=False)
    cfg=dict(protocol=PROTOCOL,job=j,**JOBS[j],manifest_sha256=sha256(out/"locked_manifest.json"),epochs=EPOCHS,batch_size=v15.BATCH,loss="mse",ema=EMA,strict=True,group_params=init["group_params"])
    atomic(d/"config.json",cfg); atomic(d/"initial.json",init); atomic(d/"environment.json",env)
    best={}; preds=[]; raws=[]
    try:
        for e in range(1,EPOCHS+1):
            bl,ol=v15.check_lr(opt,"v34a"); loss,_=epoch_train(model,opt,x,y,ma,j,e)
            rm,rp,_=evaluate(model,v,vy,ma,j); raws.append(rp.copy())
            raw=dict(epoch=e,bert_lr=bl,other_lr=ol,train_loss=loss,rps_diagnostic=None,metrics=rm,valid_sha256=det.array_hash(rp),prob_sha256=None,full_state=det.full_state(model),rng=det.rng_state(ma.device_obj))
            if raw!=rawh[e-1] or not np.array_equal(rp,rawz["pred"][e-1]):
                diffs=[k for k in raw if raw[k]!=rawh[e-1][k]]
                atomic(d/"trajectory_failure.json",dict(epoch=e,changed=diffs,current=raw,historical=rawh[e-1],max_prediction_difference=float(np.max(np.abs(rp.astype(float)-rawz["pred"][e-1])))))
                raise RuntimeError("STOP_SAFE_V20_RAW_TRAJECTORY_MISMATCH "+str(e)+" "+str(diffs))
            require(ema.steps==e*steps,"EMA update count mismatch")
            with torch.random.fork_rng(devices=[ma.device_obj.index]):
                m,p,_=evaluate(ema.shadow,v,vy,ma,j)
            require(det.rng_state(ma.device_obj)==raw["rng"],"EMA evaluation altered training RNG")
            preds.append(p.copy())
            det.append(d/"history.jsonl",dict(epoch=e,bert_lr=bl,other_lr=ol,train_loss=loss,metrics=m,valid_sha256=det.array_hash(p),full_state=det.full_state(ema.shadow),raw=raw,ema_steps=ema.steps))
            for k,c in criteria(m).items():
                if k not in best or c<best[k]["criterion"] or (k=="has0" and c==best[k]["criterion"]):
                    best[k]=dict(epoch=e,criterion=c,metrics=m); tr.atomic_checkpoint(d/(k+".pth"),ema.shadow,e,m,cfg)
            sch.step(); atomic(d/"progress.json",dict(completed_epochs=e,best=best,ema_steps=ema.steps,raw_exact=True))
            print("V20_EPOCH",j,e,"raw",rm["MAE_exact"],"ema",m["MAE_exact"],"steps",ema.steps,"RAW_EXACT",flush=True)
    finally: ema.close()
    np.savez_compressed(d/"valid_epochs.npz",pred=np.stack(preds),raw_pred=np.stack(raws),labels=vy.numpy(),ids=vi,groups=vg)
    for k,b in best.items(): b["checkpoint_sha256"]=sha256(d/(k+".pth"))
    files={n:sha256(d/n) for n in ("config.json","initial.json","environment.json","history.jsonl","valid_epochs.npz","progress.json")}
    atomic(d/"training_report.json",dict(status="complete",config=cfg,best=best,files=files,raw_exact=True,ema_steps=ema.steps,historical_report_sha256=sha256(Path(l["v172_prior"])/"jobs"/("base"+str(JOBS[j]["seed"]))/"training_report.json")))
    print("V20_TRAIN_COMPLETE",j,flush=True)


def verify(out,l,j,archived=False):
    d=out/"jobs"/j; r=read(d/"training_report.json"); cfg=read(d/"config.json")
    require(r["status"]=="complete" and r["raw_exact"] is True and cfg==r["config"] and cfg["protocol"]==PROTOCOL and cfg["job"]==j and all(cfg[k]==v for k,v in JOBS[j].items()) and cfg["epochs"]==EPOCHS and cfg["batch_size"]==v15.BATCH and cfg["manifest_sha256"]==sha256(out/"locked_manifest.json") and cfg["strict"] is True and cfg["loss"]=="mse" and cfg["ema"]==EMA,"Training binding mismatch")
    require(set(r["files"])=={"config.json","initial.json","environment.json","history.jsonl","valid_epochs.npz","progress.json"},"Training artifact set mismatch")
    for n,h in r["files"].items(): require(sha256(d/n)==h,"Artifact changed "+j+"/"+n)
    b=Path(l["v172_prior"])/"jobs"/("base"+str(JOBS[j]["seed"]))
    require(r["historical_report_sha256"]==sha256(b/"training_report.json") and read(d/"initial.json")==read(b/"initial.json") and cfg["group_params"]==read(d/"initial.json")["group_params"],"Historical initialization changed")
    env=read(d/"environment.json"); refenv=read(b/"environment.json"); require(all(env[k]==refenv[k] for k in strict.ENV_KEYS),"Environment mismatch")
    _,rawh,rawz=history(l,j); h=det.lines(d/"history.jsonl"); z=dual.load_npz(d/"valid_epochs.npz")
    dual.paired(z,rawz)
    require(set(z)=={"pred","raw_pred","ids","labels","groups"} and [row["epoch"] for row in h]==list(range(1,EPOCHS+1)) and z["pred"].shape==z["raw_pred"].shape==(EPOCHS,229) and np.array_equal(z["raw_pred"],rawz["pred"]),"Incomplete or changed raw trajectory")
    steps=(l["splits"]["train"]["n"]+v15.BATCH-1)//v15.BATCH
    require(r["ema_steps"]==EPOCHS*steps,"Incomplete EMA updates")
    for idx,(row,old,p) in enumerate(zip(h,rawh,z["pred"])):
        require(row["raw"]==old and all(row[k]==old[k] for k in ("epoch","bert_lr","other_lr","train_loss")) and row["ema_steps"]==(idx+1)*steps,"Raw or EMA trace mismatch")
        bind(dict(z,pred=p),l["splits"]["valid"])
        require(det.array_hash(p)==row["valid_sha256"] and v15.both_metrics(p,z["labels"])==row["metrics"],"EMA Valid prediction/metric mismatch")
    ch=choices(h); pr=read(d/"progress.json")
    require(pr["completed_epochs"]==EPOCHS and pr["ema_steps"]==EPOCHS*steps and pr["raw_exact"] is True and set(r["best"])==set(RULES),"Incomplete choices")
    for k,b in r["best"].items():
        row=h[b["epoch"]-1]; require(ch[k]==b["epoch"] and criteria(row["metrics"])[k]==b["criterion"] and row["metrics"]==b["metrics"] and pr["best"][k]=={n:b[n] for n in ("epoch","criterion","metrics")} and (archived or sha256(d/(k+".pth"))==b["checkpoint_sha256"]),"Checkpoint/selection mismatch")
    return r,h,z


def lock_training(a):
    out=Path(a.out); l=get_lock(out); require(not (out/"training_lock.json").exists(),"Already locked")
    for j in JOBS:
        verify(out,l,j)
        b=read(Path(l["v172_prior"])/"jobs"/("base"+str(JOBS[j]["seed"]))/"initial.json")
        e=read(out/"jobs"/j/"initial.json")
        require(b==e,"Paired initialization mismatch")
    atomic(out/"training_lock.json",dict(protocol=PROTOCOL,manifest_sha256=sha256(out/"locked_manifest.json"),reports={j:sha256(out/"jobs"/j/"training_report.json") for j in JOBS})); print("V20_TRAINING_LOCK_COMPLETE",flush=True)


def locked(out):
    t=read(out/"training_lock.json"); require(t["protocol"]==PROTOCOL and t["manifest_sha256"]==sha256(out/"locked_manifest.json") and set(t["reports"])==set(JOBS),"Training lock mismatch")
    for j,h in t["reports"].items(): require(sha256(out/"jobs"/j/"training_report.json")==h,"Training report changed")

def replay_hashes(out):
    result={}
    for j in JOBS:
        d=out/"jobs"/j; r=read(d/"replay.json"); b=read(d/"training_report.json")["best"]
        require(r["job"]==j and r["lock_sha256"]==sha256(out/"training_lock.json") and set(r["rules"])==set(RULES),"Replay binding mismatch")
        for k,q in r["rules"].items(): require(q["epoch"]==b[k]["epoch"] and q["checkpoint_sha256"]==b[k]["checkpoint_sha256"] and q["max_abs"]==0. and q["prob_max_abs"]==(0. if JOBS[j]["model"]=="em" else None),"Replay failed")
        result[j]=sha256(d/"replay.json")
    return result

def check_release(out):
    locked(out); rel=read(out/"release.json"); sc=read(out/"screen.json")
    require(sc["passed"] is True and sc["lock_sha256"]==sha256(out/"training_lock.json") and sc["replays"]==replay_hashes(out) and sc["gate"]==GATE,"Screen gate not passed")
    require(rel["explicit_test_authorization"] is True and rel["lock_sha256"]==sha256(out/"training_lock.json") and rel["replays"]==replay_hashes(out) and rel["screen_sha256"]==sha256(out/"screen.json"),"Test release mismatch")


def release(a):
    out=Path(a.out); l=get_lock(out); locked(out); require(a.release_test,"Explicit --release-test required"); require(not (out/"release.json").exists(),"Already released")
    sc=read(out/"screen.json"); require(sc==screen_result(out,l) and sc["passed"] is True,"STOP_SAFE_V20_VALID_SCREEN_FAILED")
    atomic(out/"release.json",dict(explicit_test_authorization=True,lock_sha256=sha256(out/"training_lock.json"),replays=replay_hashes(out),screen_sha256=sha256(out/"screen.json"))); print("V20_TEST_RELEASE_COMPLETE",flush=True)


def score(a,is_test=False):
    out=Path(a.out); l=get_lock(out); locked(out); j=a.job; d=out/"jobs"/j
    if is_test: check_release(out)
    filename="test_report.json" if is_test else "replay.json"; require(not (d/filename).exists(),"Already evaluated")
    r,h,z=verify(out,l,j); ma,env,data=setup(l,j,a.device); _,_,v,vy,vi,vg,_=data; dual.paired(dict(ids=vi,groups=vg,labels=vy.numpy()),z)
    if is_test:
        x,y,i,g=test.load_test(ma); info=partition_info(y,i,g)
        for part in l["splits"].values(): disjoint(info,part)
    result={}
    for k,b in r["best"].items():
        model,opt,_=build(l,j,ma); del opt; ck=torch.load(d/(k+".pth"),map_location="cpu")
        require(ck["config"]==r["config"] and ck["epoch"]==b["epoch"] and ck["metrics"]==b["metrics"] and ck["epoch_semantics"]=="actual completed epoch","Checkpoint metadata mismatch")
        model.load_state_dict(ck["state_dict"],strict=True); del ck
        require(det.full_state(model)==h[b["epoch"]-1]["full_state"],"Checkpoint tensor mismatch")
        model.eval().requires_grad_(False); _,p,q=evaluate(model,v,vy,ma,j); idx=b["epoch"]-1
        diff=float(np.max(np.abs(p-z["pred"][idx]))); pdiff=None if q is None else float(np.max(np.abs(q-z["prob"][idx])))
        require(diff==0. and pdiff in (None,0.),"Strict Valid replay failed")
        row=dict(epoch=b["epoch"],checkpoint_sha256=b["checkpoint_sha256"],max_abs=diff,prob_max_abs=pdiff)
        if is_test:
            m,p,q=evaluate(model,x,y,ma,j); arr=dict(pred=p,labels=y.numpy(),ids=i,groups=g)
            if q is not None: arr["prob"]=q
            bind(arr,info); path=d/(k+"_test.npz"); np.savez_compressed(path,**arr)
            row.update(metrics=m,predictions_sha256=sha256(path))
        result[k]=row; del model; gc.collect(); torch.cuda.empty_cache()
    atomic(d/filename,dict(job=j,lock_sha256=sha256(out/"training_lock.json"),release_sha256=sha256(out/"release.json") if is_test else None,test_info=info if is_test else None,rules=result)); print("V20_TEST_SCORE_COMPLETE" if is_test else "V20_REPLAY_PASS",j,flush=True)

def screen_result(out,l):
    locked(out); rh=replay_hashes(out); rows={}; arrays={}
    for j in JOBS:
        s=JOBS[j]["seed"]; r,h,z=verify(out,l,j); br,bh,bz=history(l,j)
        dual.paired(z,bz)
        for k in RULES:
            be,ee=br["best"][k]["epoch"],r["best"][k]["epoch"]
            b=dict(bz,pred=bz["pred"][be-1]); a=dict(z,pred=z["pred"][ee-1])
            arrays["base"+str(s),k]=b; arrays[j,k]=a
            for name,ep,ar in (("v34a",be,b),("ema",ee,a)):
                rows.setdefault(k,[]).append(dict(seed=s,model=name,epoch=ep,**v15.both_metrics(ar["pred"],ar["labels"])))
    stats,paired=summarize([r for k in RULES for r in (dict(row,rule=k) for row in rows[k])],arrays,paper=False)
    p=paired["mae"]; g=p["mean_metric_gains"]
    checks=dict(mae=p["mean_mae_gain"]>=GATE["mean_mae_gain"],seeds=p["positive_seeds"]>=GATE["min_positive_seeds"],non0=g["Non0_acc_2"]>=GATE["min_non0_gain"],has0=g["Has0_acc_2"]>=GATE["min_has0_gain"],has0_f1=g["Has0_F1_score"]>=-GATE["max_has0_f1_drop"],non0_f1=g["Non0_F1_score"]>=-GATE["max_non0_f1_drop"],corr=g["Corr"]>=-GATE["max_corr_drop"],acc5=g["Mult_acc_5"]>=-GATE["max_acc5_drop"],acc7=g["Mult_acc_7"]>=-GATE["max_acc7_drop"])
    # At the same raw-selected epoch: isolates smoothing without reselecting EMA.
    fixed={}
    for j in JOBS:
        r,h,z=verify(out,l,j); br,bh,bz=history(l,j); s=str(JOBS[j]["seed"]); fixed[s]={}
        for k in RULES:
            ep=br["best"][k]["epoch"]; b=dict(bz,pred=bz["pred"][ep-1]); a=dict(z,pred=z["pred"][ep-1])
            fixed[s][k]=dict(epoch=ep,contrast=dual.contrast(b,a))
    return dict(status="complete",passed=all(checks.values()),protocol=PROTOCOL,primary_rule="mae",gate=GATE,checks=checks,rows=rows,three_seed_stats=stats,paired=paired,same_raw_selected_epoch=fixed,mean_mae_gain=p["mean_mae_gain"],positive_seeds=p["positive_seeds"],lock_sha256=sha256(out/"training_lock.json"),replays=rh,limitations=LIMITS)

def screen(a):
    out=Path(a.out); l=get_lock(out); require(not (out/"screen.json").exists(),"Already screened")
    s=screen_result(out,l); atomic(out/"screen.json",s)
    print("V20_VALID_SCREEN_PASS" if s["passed"] else "STOP_SAFE_V20_VALID_SCREEN_FAILED",s["checks"],s["mean_mae_gain"],flush=True)

def paper_compare(metrics):
    # Use exact MAE against the paper's rounded reported number. Other metrics
    # retain the original TEXT metric implementation's rounding.
    m=dict(metrics); m["MAE"]=m["MAE_exact"]
    gain=test.improvements(PAPER,m)
    return dict(gains=gain,strictly_better=[k for k,v in gain.items() if v>1e-12],tied=[k for k,v in gain.items() if abs(v)<=1e-12],worse=[k for k,v in gain.items() if v< -1e-12],all_eight_better=all(v>1e-12 for v in gain.values()))

def summarize(rows,arrays,paper=True):
    stats={}; paired={}; ref=next(iter(arrays.values()))
    for rule in RULES:
        stats[rule]={}
        for model in MODELS:
            rs=[r for r in rows if r["rule"]==rule and r["model"]==model]
            require(len(rs)==3,"Missing independent seeds")
            metrics={k:dict(mean=float(np.mean([r[k] for r in rs])),sd=float(np.std([r[k] for r in rs],ddof=1))) for k in v15.both_metrics(ref["pred"],ref["labels"])}
            stats[rule][model]=dict(metrics=metrics)
            if paper: stats[rule][model]["paper"]=paper_compare({k:v["mean"] for k,v in metrics.items()})
        cc={}; ds=[]
        for s in SEEDS:
            b=arrays["base"+str(s),rule]; e=arrays["ema"+str(s),rule]; dual.paired(b,e)
            cc[str(s)]=dual.contrast(b,e); ds.append(np.abs(b["pred"].astype(float)-b["labels"])-np.abs(e["pred"].astype(float)-e["labels"]))
        d=np.stack(ds).mean(0); g=ref["groups"]; y=ref["labels"]
        masks={"weak":np.abs(y)<=.5,"medium":(np.abs(y)>.5)&(np.abs(y)<2),"strong_negative":y<=-2,"strong_positive":y>=2}
        paired[rule]=dict(by_seed=cc,mean_mae_gain=float(d.mean()),conditional_video_ci=v7.interval(d,g),positive_seeds=sum(c["mae_gain"]>0 for c in cc.values()),mean_metric_gains={k:float(np.mean([c["metric_gains"][k] for c in cc.values()])) for k in cc["18"]["metric_gains"]},subgroup_gains={k:float(d[m].mean()) for k,m in masks.items() if m.any()})
    return stats,paired

def merge(a):
    out=Path(a.out); l=get_lock(out); check_release(out); require(not (out/"report.json").exists(),"Already merged")
    oldroot=Path(l["v172_prior"]); old=prior(l["prior"],oldroot)
    for name,h in PINS.items(): require(sha256(oldroot/name)==h,"V172 final pin mismatch "+name)
    old=dict(old,prior=l["prior"])
    require(read(oldroot/"report.json")["status"]=="complete","V172 incomplete")
    rows=[]; arrays={}; ref=None; test_info=None
    for s in SEEDS:
        for root,manifest,j,model,archived in ((out,l,"ema"+str(s),"ema",False),(oldroot,old,"base"+str(s),"v34a",True)):
            d=root/"jobs"/j; r,h,z=(fair.verify(root,manifest,j,archived=True) if archived else verify(root,manifest,j)); q=read(d/"test_report.json")
            require(q["job"]==j and q["lock_sha256"]==sha256(root/"training_lock.json") and q["release_sha256"]==sha256(root/"release.json") and set(q["rules"])==set(RULES),"Test report binding mismatch")
            info=q["test_info"]; require(info["n"]==686,"Test size mismatch")
            for part in l["splits"].values(): disjoint(info,part)
            if test_info is None: test_info=info
            else: require(info==test_info,"Test samples changed")
            for k,b in q["rules"].items():
                p=d/(k+"_test.npz"); chosen=r["best"][k]
                require(b["epoch"]==chosen["epoch"] and b["checkpoint_sha256"]==chosen["checkpoint_sha256"] and b["max_abs"]==0. and b["prob_max_abs"] is None and b["predictions_sha256"]==sha256(p),"Test artifact changed")
                ar=dual.load_npz(p); bind(ar,info)
                if ref is None: ref=ar
                else: dual.paired(ref,ar)
                m=v15.both_metrics(ar["pred"],ar["labels"]); require(m==b["metrics"],"Test metrics mismatch")
                arrays[j,k]=ar; pc=paper_compare(m)
                rows.append(dict(job=j,model=model,seed=s,rule=k,epoch=b["epoch"],valid_mae=chosen["metrics"]["MAE_exact"],valid_has0=chosen["metrics"]["Has0_acc_2"],**m,paper_wins=len(pc["strictly_better"]),paper_all_eight=pc["all_eight_better"]))
    stats,paired=summarize(rows,arrays)
    with (out/"summary.csv").open("w",newline="") as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    combined={j+"_"+k:ar["pred"] for (j,k),ar in arrays.items()}
    np.savez_compressed(out/"test_predictions.npz",labels=ref["labels"],ids=ref["ids"],groups=ref["groups"],**combined)
    atomic(out/"report.json",dict(status="complete",protocol=PROTOCOL,primary_rule="mae",secondary_rule="has0",paper=PAPER,screen_sha256=sha256(out/"screen.json"),rows=rows,three_seed_stats=stats,paired=paired,seed18=[r for r in rows if r["seed"]==18],test_predictions_sha256=sha256(out/"test_predictions.npz"),n_test=686,n_test_groups=len(set(test_info["groups"])),limitations=LIMITS))
    print("V20_PRIMARY",stats["mae"],paired["mae"],flush=True); print("V20_COMPLETE",flush=True)


def self_test():
    fair.self_test()
    # Actual optimizer hook test: matched raw path, analytic EMA recurrence,
    # zero aliasing, frozen shadow, buffer copy, no RNG consumption.
    torch.manual_seed(2020)
    m=torch.nn.Sequential(torch.nn.Linear(3,4),torch.nn.Dropout(.1),torch.nn.Linear(4,1))
    m.register_buffer("counter",torch.zeros(1,dtype=torch.long))
    b=copy.deepcopy(m); o=torch.optim.AdamW(m.parameters(),lr=.01); ob=torch.optim.AdamW(b.parameters(),lr=.01)
    state=torch.random.get_rng_state().clone(); a=ShadowEMA(m,o); require(torch.equal(state,torch.random.get_rng_state()),"EMA constructor consumed RNG")
    expected={k:p.detach().clone() for k,p in m.named_parameters()}; x=torch.arange(12,dtype=torch.float32).reshape(4,3)/10.; y=torch.ones(4,1)
    for step in range(1,8):
        st=torch.random.get_rng_state().clone(); o.zero_grad(set_to_none=True); lm=(m(x)-y).square().mean(); lm.backward(); m.counter.fill_(step); o.step(); aft=torch.random.get_rng_state().clone()
        torch.random.set_rng_state(st); ob.zero_grad(set_to_none=True); lb=(b(x)-y).square().mean(); lb.backward(); b.counter.fill_(step); ob.step()
        require(torch.equal(aft,torch.random.get_rng_state()) and torch.equal(lm,lb) and det.full_state(m)==det.full_state(b),"Raw path changed")
        for k,p in m.named_parameters(): expected[k]=expected[k]*EMA["beta"]+p.detach()*(1-EMA["beta"])
        require(a.steps==step and int(a.shadow.counter)==step and not a.shadow.training and all(not p.requires_grad and p.grad is None and torch.allclose(p,expected[k],atol=1e-7,rtol=1e-6) for k,p in a.shadow.named_parameters()),"EMA recurrence or shadow state failed")
    a.close(); o.step(); require(a.steps==7,"Removed hook still active")
    h=[dict(epoch=1,metrics={"MAE_exact":.6,"Has0_acc_2":.85}),dict(epoch=2,metrics={"MAE_exact":.6,"Has0_acc_2":.86}),dict(epoch=3,metrics={"MAE_exact":.7,"Has0_acc_2":.86})]
    require(choices(h)=={"mae":1,"has0":3},"Selection tie rule failed")
    m=dict(PAPER,MAE_exact=PAPER["MAE"]); require(len(paper_compare(m)["tied"])==8,"Paper metric comparison failed")
    print("V20_SELF_TEST_PASS",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test"); q=sub.add_parser("prepare")
    for k in ("data","bert-path","prior","v172-prior","out"): q.add_argument("--"+k,required=True)
    q=sub.add_parser("smoke"); q.add_argument("--out",required=True); q.add_argument("--device",type=int,required=True)
    for mode in ("train","replay","score"):
        q=sub.add_parser(mode); q.add_argument("--out",required=True); q.add_argument("--job",choices=JOBS,required=True); q.add_argument("--device",type=int,required=True)
    for mode in ("lock-training","screen","release","merge"):
        q=sub.add_parser(mode); q.add_argument("--out",required=True)
        if mode=="release": q.add_argument("--release-test",action="store_true")
    a=p.parse_args()
    if a.mode=="self-test": self_test()
    else: {"prepare":prepare,"smoke":smoke,"train":train,"lock-training":lock_training,"replay":lambda a:score(a),"screen":screen,"release":release,"score":lambda a:score(a,True),"merge":merge}[a.mode](a)

if __name__=="__main__": main()

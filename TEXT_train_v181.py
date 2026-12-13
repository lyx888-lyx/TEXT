"""V181 factorial EACA direction ablation on original MOSI.
Four fixed cells: original, audio-only, visual-only, both (V3.4a).
Train six new single-direction runs; reuse V18/V172 historical predictions.
No Test-based model choice, no MOSEI.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, csv, gc
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import TEXT_train_v18 as v18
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

PROTOCOL = "V181 EACA audio x visual direction factorial; strict original MOSI"
SEEDS = (18,1111,1112)
MODELS = ("original","audio","visual","v34a")
JOBS = {m+str(s):dict(model=m,seed=s,ref="s18a" if s==18 else "s"+str(s)) for m in ("audio","visual") for s in SEEDS}
OLD_PROTOCOL = "V172 MOSI original splits; strict paired scalar vs EM; locked Test"
RULES = ("mae","has0")
EPOCHS = 200
PAPER = test.PAPER
require,read,atomic = v15.require,v15.read,v15.atomic
PINS = v18.PINS
PINS18 = {
    "locked_manifest.json":"48d8931fa6f6212b7a55716f71ddba9372dd11234e3007b2689b5552cc89c6c6",
    "training_lock.json":"12f5e10f61c32d9664fe56d17e91dcbd3ba17fedad6cfe004b22001ed86e703c",
    "release.json":"17300775755a376faa9204da9f77b7b452f5e3ee823fdab3d0bb273bfd0ce6c8",
    "report.json":"ef1b43fe77d3ba1cd0d5874a1079952103b4e69d252627ade36504a0249440b9",
    "jobs/orig18/test_report.json":"72f5e52cbf041917589912a0208c7c72c4ba94dd28d18dae19cd966ec3f0bb1d",
    "jobs/orig1111/test_report.json":"cbb21935b91ebbb2ca7f070d7d62d0b116369cddb4f091920b8c64e2e0390e25",
    "jobs/orig1112/test_report.json":"2972fefd29c09a573d9d7abad77cf33c89495ba97a41f1a2838a5f73186ab0b1",
}
LIMITS = ["Fixed factorial contrast, not a Test-based search for a new model.",
          "MOSI Test previously inspected; retrospective diagnostics, not independent blind test.",
          "Mixed anchors can differ in coordinate semantics; factorial interaction does not by itself prove temporal preservation.",
          "All four cells use the same strict training and deterministic inference protocol.",
          "Primary min Valid MAE, supplementary max Valid Has0 latest tie; no best-seed/rule choice.",
          "Conditional video bootstrap does not capture seed-population uncertainty.",
          "Original TEXT control is not a full upstream protocol replication.",
          "Trusted pickle deserializes entire container; only Train/Valid split objects accessed before release.",
          "V3.4a remains fixed core; no MOSEI."]

class DirectionControl(tr.TEXTV3):
    """Identical layers; two independent choices of source and target."""
    def __init__(self, ma, audio_reverse, visual_reverse):
        super().__init__(ma,"reverse")
        self.audio_reverse=audio_reverse
        self.visual_reverse=visual_reverse

    def forward(self,text,audio,visual,audio_clue,visual_clue):
        self.last_gate_stats=None
        t=self.proj_t(self.proj_t0(self.bertmodel(text)))
        a=self.proj_a_feat(self.proj_a0(audio))
        v=self.proj_v_feat(self.proj_v0(visual))
        ea=self.proj_a_clue(self.proj_a_clue0(self.bertmodel(audio_clue)))
        ev=self.proj_v_clue(self.proj_v_clue0(self.bertmodel(visual_clue)))
        sa,ta=(ea,a) if self.audio_reverse else (a,ea)
        sv,tv=(ev,v) if self.visual_reverse else (v,ev)
        ca=self.corss_fusion_audio(source_x=sa,target_x=ta)
        cv=self.corss_fusion_visual(source_x=sv,target_x=tv)
        av=self.cross_align_a_v(ca,cv)
        z=self.text_router_moe_trans(t,torch.cat((t,av),dim=1))
        return self.cls_head(z[:,0,:],z[:,51,:],z[:,102,:])

def prior(root,v172_root,v18_root):
    old=v18.prior(root,v172_root); ep=Path(v18_root)
    for n in ("locked_manifest.json","training_lock.json","release.json"):
        require(sha256(ep/n)==PINS18[n],"V18 pin mismatch "+n)
    m,t,rel=[read(ep/n) for n in ("locked_manifest.json","training_lock.json","release.json")]
    require(m["protocol"]==v18.PROTOCOL and m["git_commit"]=="b17c90165c440bf35c405590f0558da96c580ad5" and m["epochs"]==EPOCHS and m["jobs"]==v18.JOBS and m["splits"]==old["splits"] and m["bert_hashes"]==old["bert_hashes"] and m["data_sha256"]==old["data_sha256"] and m["selection"]==old["selection"] and m["prior_pins"]==PINS,"V18 manifest mismatch")
    require(t["manifest_sha256"]==PINS18["locked_manifest.json"] and rel["lock_sha256"]==PINS18["training_lock.json"] and rel["explicit_test_authorization"] is True,"V18 lock mismatch")
    for s in SEEDS:
        j="orig"+str(s); d=ep/"jobs"/j; a=read(d/"training_report.json")
        require(sha256(d/"training_report.json")==t["reports"][j] and sha256(d/"replay.json")==rel["replays"][j] and a["status"]=="complete" and a["config"]["seed"]==s and a["config"]["model"]=="original" and a["config"]["loss"]=="mse" and a["config"]["manifest_sha256"]==PINS18["locked_manifest.json"],"V18 original binding "+j)
        require(sha256(d/"initial.json")==a["files"]["initial.json"] and read(d/"initial.json")==read(Path(v172_root)/"jobs"/("base"+str(s))/"initial.json"),"Historical paired initial mismatch")
    return old,m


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
    require(l["protocol"]==PROTOCOL and l["git_commit"]==v15.head() and l["jobs"]==JOBS and tuple(l["rules"])==RULES and l["epochs"]==EPOCHS and l["batch_size"]==v15.BATCH and l["prior_pins"]==PINS and l["prior_pins_v18"]==PINS18 and l["paper"]==PAPER and l["selection"]=={"mae":"min exact Valid MAE; earliest tie","has0":"max Valid Has0 Acc2; latest tie"},"Manifest mismatch")
    old,_=prior(l["prior"],l["v172_prior"],l["v18_prior"])
    require(l["bert_hashes"]==old["bert_hashes"] and l["splits"]==old["splits"] and sha256(l["data"])==l["data_sha256"]==v15.DATA_SHA,"Input changed")
    return l


def prepare(a):
    old,orig=prior(a.prior,a.v172_prior,a.v18_prior)
    require(sha256(a.data)==v15.DATA_SHA and det.fingerprint_bert(a.bert_path)==old["bert_hashes"],"Data/BERT changed")
    ma=v15.args_for(a.data,a.bert_path,-1); *_,info=load_train_valid(ma)
    require(info==old["splits"],"Original Train/Valid differs from V172")
    for s in SEEDS:
        verify(Path(a.v172_prior),dict(old,prior=str(Path(a.prior).resolve())),"base"+str(s),archived=True)
        verify(Path(a.v18_prior),dict(orig,prior=str(Path(a.prior).resolve())),"orig"+str(s),archived=True)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=False); (out/"jobs").mkdir()
    atomic(out/"locked_manifest.json",dict(protocol=PROTOCOL,git_commit=v15.head(),jobs=JOBS,rules=RULES,epochs=EPOCHS,batch_size=v15.BATCH,selection=old["selection"],paper=PAPER,prior_pins=PINS,prior_pins_v18=PINS18,v18_prior=str(Path(a.v18_prior).resolve()),prior=str(Path(a.prior).resolve()),v172_prior=str(Path(a.v172_prior).resolve()),data=str(Path(a.data).resolve()),data_sha256=v15.DATA_SHA,bert_path=str(Path(a.bert_path).resolve()),bert_hashes=old["bert_hashes"],splits=info,limitations=LIMITS))
    get_lock(out); print("V181_PREPARE_COMPLETE", {k:v["n"] for k,v in info.items()},flush=True)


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
    seed_all(seed); mode=JOBS[j]["model"]; require(mode in ("audio","visual"),"Unknown direction"); model=DirectionControl(ma,mode=="audio",mode=="visual"); initial=det.full_state(model); model=model.to(ma.device_obj)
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
    out=Path(a.out); l=get_lock(out); results={}
    for j in ("audio18","visual18"):
        ma,env,data=setup(l,j,a.device); x,y,v,vy,*_=data
        model,opt,init=build(l,j,ma); sch=get_scheduler(opt,SimpleNamespace(n_epochs=EPOCHS))
        loss,rps=epoch_train(model,opt,x,y,ma,j,1,True); m,_,_=evaluate(model,v,vy,ma,j)
        results[j]=dict(initial=init,train_loss=loss,rps=rps,metrics=m)
        del model,opt,sch,data,x,y,v,vy; gc.collect(); torch.cuda.empty_cache()
    atomic(out/"smoke.json",dict(status="pass",manifest_sha256=sha256(out/"locked_manifest.json"),results=results)); print("V181_GPU_SMOKE_PASS",flush=True)

def train(a):
    out=Path(a.out); l=get_lock(out); j=a.job; d=out/"jobs"/j
    sm=read(out/"smoke.json"); require(sm["status"]=="pass" and sm["manifest_sha256"]==sha256(out/"locked_manifest.json") and set(sm["results"])=={"audio18","visual18"},"Smoke missing")
    ma,env,data=setup(l,j,a.device); x,y,v,vy,vi,vg,_=data
    model,opt,init=build(l,j,ma); sch=get_scheduler(opt,SimpleNamespace(n_epochs=EPOCHS)); d.mkdir(exist_ok=False)
    cfg=dict(protocol=PROTOCOL,job=j,**JOBS[j],manifest_sha256=sha256(out/"locked_manifest.json"),epochs=EPOCHS,batch_size=v15.BATCH,loss="mse",strict=True,group_params=init["group_params"])
    atomic(d/"config.json",cfg); atomic(d/"initial.json",init); atomic(d/"environment.json",env)
    best={}; preds=[]; probs=[]
    for e in range(1,EPOCHS+1):
        bl,ol=v15.check_lr(opt,"v34a"); loss,rps=epoch_train(model,opt,x,y,ma,j,e); m,p,q=evaluate(model,v,vy,ma,j); preds.append(p.copy())
        if q is not None: probs.append(q.copy())
        det.append(d/"history.jsonl",dict(epoch=e,bert_lr=bl,other_lr=ol,train_loss=loss,rps_diagnostic=rps,metrics=m,valid_sha256=det.array_hash(p),prob_sha256=None if q is None else det.array_hash(q),full_state=det.full_state(model),rng=det.rng_state(ma.device_obj)))
        for k,c in criteria(m).items():
            if k not in best or c<best[k]["criterion"] or (k=="has0" and c==best[k]["criterion"]):
                best[k]=dict(epoch=e,criterion=c,metrics=m); tr.atomic_checkpoint(d/(k+".pth"),model,e,m,cfg)
        sch.step(); atomic(d/"progress.json",dict(completed_epochs=e,best=best))
        print("V181_EPOCH",j,e,m["MAE_exact"],m["Has0_acc_2"],{k:b["epoch"] for k,b in best.items()},flush=True)
    arr=dict(pred=np.stack(preds),labels=vy.numpy(),ids=vi,groups=vg)
    if probs: arr["prob"]=np.stack(probs)
    np.savez_compressed(d/"valid_epochs.npz",**arr)
    for k,b in best.items(): b["checkpoint_sha256"]=sha256(d/(k+".pth"))
    files={n:sha256(d/n) for n in ("config.json","initial.json","environment.json","history.jsonl","valid_epochs.npz","progress.json")}
    atomic(d/"training_report.json",dict(status="complete",config=cfg,best=best,files=files)); print("V181_TRAIN_COMPLETE",j,flush=True)

def verify(out,l,j,archived=False):
    d=out/"jobs"/j; r=read(d/"training_report.json"); cfg=read(d/"config.json")
    require(r["status"]=="complete" and cfg==r["config"] and cfg["protocol"]==l["protocol"] and cfg["job"]==j and all(cfg[k]==v for k,v in l["jobs"][j].items()) and cfg["epochs"]==EPOCHS and cfg["batch_size"]==v15.BATCH and cfg["manifest_sha256"]==sha256(out/"locked_manifest.json") and cfg["strict"] is True and cfg["loss"]=="mse","Training binding mismatch")
    for n,h in r["files"].items(): require(sha256(d/n)==h,"Artifact changed "+j+"/"+n)
    init=read(d/"initial.json"); ref=l["jobs"][j]["ref"]; hist_init=read(Path(l["prior"])/"jobs"/ref/"initial.json")
    require(all(init[k]==hist_init[k] for k in ("full_state","rng","group_params")) and init["group_params"]==cfg["group_params"],"Initialization mismatch")
    env=read(d/"environment.json"); refenv=read(Path(l["prior"])/"jobs"/ref/"environment.json"); require(all(env[k]==refenv[k] for k in strict.ENV_KEYS),"Environment mismatch")
    h=det.lines(d/"history.jsonl"); z=dual.load_npz(d/"valid_epochs.npz")
    require([r["epoch"] for r in h]==list(range(1,EPOCHS+1)) and z["pred"].shape==(EPOCHS,229),"Incomplete training")
    refdir=Path(l["prior"])/"jobs"/ref
    require(sha256(refdir/"epoch_trace.jsonl")==read(refdir/"training_report.json")["files"]["epoch_trace.jsonl"],"Historical schedule fingerprint changed")
    oldh=det.lines(refdir/"epoch_trace.jsonl")
    require(len(oldh)==EPOCHS,"Historical schedule incomplete")
    require("prob" not in z,"Unexpected scalar probability")
    for idx,(row,old,p) in enumerate(zip(h,oldh,z["pred"])):
        require(all(row[k]==old[k] for k in ("epoch","bert_lr","other_lr")) and np.isfinite(row["train_loss"]),"Schedule/loss mismatch")
        bind(dict(z,pred=p),l["splits"]["valid"])
        require(det.array_hash(p)==row["valid_sha256"] and v15.both_metrics(p,z["labels"])==row["metrics"],"Valid prediction/metric mismatch")
        if "prob" in z: require(det.array_hash(z["prob"][idx])==row["prob_sha256"],"Probability changed")
    ch=choices(h); pr=read(d/"progress.json")
    require(pr["completed_epochs"]==EPOCHS and set(r["best"])==set(RULES),"Incomplete choices")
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
    atomic(out/"training_lock.json",dict(protocol=PROTOCOL,manifest_sha256=sha256(out/"locked_manifest.json"),reports={j:sha256(out/"jobs"/j/"training_report.json") for j in JOBS})); print("V181_TRAINING_LOCK_COMPLETE",flush=True)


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
    locked(out); rel=read(out/"release.json"); require(rel["explicit_test_authorization"] is True and rel["lock_sha256"]==sha256(out/"training_lock.json") and rel["replays"]==replay_hashes(out),"Test release mismatch")

def release(a):
    out=Path(a.out); get_lock(out); locked(out); require(a.release_test,"Explicit --release-test required"); require(not (out/"release.json").exists(),"Already released")
    atomic(out/"release.json",dict(explicit_test_authorization=True,lock_sha256=sha256(out/"training_lock.json"),replays=replay_hashes(out))); print("V181_TEST_RELEASE_COMPLETE",flush=True)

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
    atomic(d/filename,dict(job=j,lock_sha256=sha256(out/"training_lock.json"),release_sha256=sha256(out/"release.json") if is_test else None,test_info=info if is_test else None,rules=result)); print("V181_TEST_SCORE_COMPLETE" if is_test else "V181_REPLAY_PASS",j,flush=True)

def paper_compare(metrics):
    # Use exact MAE against the paper's rounded reported number. Other metrics
    # retain the original TEXT metric implementation's rounding.
    m=dict(metrics); m["MAE"]=m["MAE_exact"]
    gain=test.improvements(PAPER,m)
    return dict(gains=gain,strictly_better=[k for k,v in gain.items() if v>1e-12],tied=[k for k,v in gain.items() if abs(v)<=1e-12],worse=[k for k,v in gain.items() if v< -1e-12],all_eight_better=all(v>1e-12 for v in gain.values()))

def summarize(rows,arrays):
    stats={}; paired={}; ref=next(iter(arrays.values())); g=ref["groups"]
    pairs={"audio_vs_original":("orig","audio"),"visual_vs_original":("orig","visual"),"full_vs_original":("orig","base"),"full_vs_audio":("audio","base"),"full_vs_visual":("visual","base")}
    for rule in RULES:
        stats[rule]={}; paired[rule]={}
        for model in MODELS:
            rs=[r for r in rows if r["rule"]==rule and r["model"]==model]
            require(len(rs)==3,"Missing independent seeds")
            metrics={k:dict(mean=float(np.mean([r[k] for r in rs])),sd=float(np.std([r[k] for r in rs],ddof=1))) for k in v15.both_metrics(ref["pred"],ref["labels"])}
            stats[rule][model]=dict(metrics=metrics,paper=paper_compare({k:v["mean"] for k,v in metrics.items()}))
        for name,(a,b) in pairs.items():
            cc={}; ds=[]
            for s in SEEDS:
                x=arrays[a+str(s),rule]; z=arrays[b+str(s),rule]; dual.paired(x,z)
                cc[str(s)]=dual.contrast(x,z); ds.append(np.abs(x["pred"].astype(float)-x["labels"])-np.abs(z["pred"].astype(float)-z["labels"]))
            d=np.stack(ds).mean(0); paired[rule][name]=dict(by_seed=cc,mean_mae_gain=float(d.mean()),conditional_video_ci=v7.interval(d,g),positive_seeds=sum(c["mae_gain"]>0 for c in cc.values()),mean_metric_gains={k:float(np.mean([c["metric_gains"][k] for c in cc.values()])) for k in cc["18"]["metric_gains"]})
        ints=[]
        for s in SEEDS:
            errors={}
            for p in ("orig","audio","visual","base"):
                ar=arrays[p+str(s),rule]; errors[p]=np.abs(ar["pred"].astype(float)-ar["labels"])
            ints.append(errors["audio"]+errors["visual"]-errors["orig"]-errors["base"])
        d=np.stack(ints).mean(0); val=float(d.mean())
        require(abs(val-(paired[rule]["full_vs_original"]["mean_mae_gain"]-paired[rule]["audio_vs_original"]["mean_mae_gain"]-paired[rule]["visual_vs_original"]["mean_mae_gain"]))<1e-12,"Factorial identity mismatch")
        paired[rule]["interaction"]=dict(mean_mae_interaction=val,per_seed={str(s):float(a.mean()) for s,a in zip(SEEDS,ints)},conditional_video_ci=v7.interval(d,g),interpretation="positive = full gain exceeds sum of single-direction gains; not proof of temporal mechanism")
    return stats,paired


def merge(a):
    out=Path(a.out); l=get_lock(out); check_release(out); require(not (out/"report.json").exists(),"Already merged")
    oldroot=Path(l["v172_prior"]); origroot=Path(l["v18_prior"]); old,orig=prior(l["prior"],oldroot,origroot)
    for root,pins in ((oldroot,PINS),(origroot,PINS18)):
        for n,h in pins.items(): require(sha256(root/n)==h,"Historical final pin mismatch "+n)
        require(read(root/"report.json")["status"]=="complete","Historical result incomplete")
    old=dict(old,prior=l["prior"]); orig=dict(orig,prior=l["prior"])
    rows=[]; validrows=[]; arrays={}; validarrays={}; ref=None; test_info=None
    for s in SEEDS:
        for root,manifest,j,model,archived in ((origroot,orig,"orig"+str(s),"original",True),(out,l,"audio"+str(s),"audio",False),(out,l,"visual"+str(s),"visual",False),(oldroot,old,"base"+str(s),"v34a",True)):
            d=root/"jobs"/j; r,h,z=verify(root,manifest,j,archived=archived); q=read(d/"test_report.json")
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
                vz=dict(pred=z["pred"][chosen["epoch"]-1],labels=z["labels"],ids=z["ids"],groups=z["groups"])
                validarrays[j,k]=vz; validrows.append(dict(job=j,model=model,seed=s,rule=k,epoch=b["epoch"],**chosen["metrics"]))
    stats,paired=summarize(rows,arrays); vs,vp=summarize(validrows,validarrays)
    # Paper comparisons apply ONLY to Test. Valid summaries are development diagnostics.
    for r in RULES:
        for m in MODELS: vs[r][m].pop("paper")
    for name,rr in (("summary.csv",rows),("valid_summary.csv",validrows)):
        with (out/name).open("w",newline="") as f: w=csv.DictWriter(f,fieldnames=list(rr[0])); w.writeheader(); w.writerows(rr)
    combined={j+"_"+k:ar["pred"] for (j,k),ar in arrays.items()}
    np.savez_compressed(out/"test_predictions.npz",labels=ref["labels"],ids=ref["ids"],groups=ref["groups"],**combined)
    atomic(out/"report.json",dict(status="complete",protocol=PROTOCOL,primary_rule="mae",secondary_rule="has0",paper=PAPER,rows=rows,three_seed_stats=stats,paired=paired,valid_three_seed_stats=vs,valid_paired=vp,seed18=[r for r in rows if r["seed"]==18],test_predictions_sha256=sha256(out/"test_predictions.npz"),n_test=686,n_test_groups=len(set(test_info["groups"])),limitations=LIMITS))
    print("V181_PRIMARY",stats["mae"],paired["mae"],flush=True); print("V181_COMPLETE",flush=True)


def self_test():
    v18.self_test()
    require(set(JOBS)=={m+str(s) for m in ("audio","visual") for s in SEEDS},"Factorial jobs mismatch")
    h=[dict(epoch=1,metrics={"MAE_exact":.6,"Has0_acc_2":.85}),dict(epoch=2,metrics={"MAE_exact":.6,"Has0_acc_2":.86}),dict(epoch=3,metrics={"MAE_exact":.7,"Has0_acc_2":.86})]
    require(choices(h)=={"mae":1,"has0":3},"Selection tie rule failed")
    m=dict(PAPER,MAE_exact=PAPER["MAE"]); require(len(paper_compare(m)["tied"])==8,"Paper metric comparison failed")
    print("V181_SELF_TEST_PASS",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test"); q=sub.add_parser("prepare")
    for k in ("data","bert-path","prior","v172-prior","v18-prior","out"): q.add_argument("--"+k,required=True)
    q=sub.add_parser("smoke"); q.add_argument("--out",required=True); q.add_argument("--device",type=int,required=True)
    for mode in ("train","replay","score"):
        q=sub.add_parser(mode); q.add_argument("--out",required=True); q.add_argument("--job",choices=JOBS,required=True); q.add_argument("--device",type=int,required=True)
    for mode in ("lock-training","release","merge"):
        q=sub.add_parser(mode); q.add_argument("--out",required=True)
        if mode=="release": q.add_argument("--release-test",action="store_true")
    a=p.parse_args()
    if a.mode=="self-test": self_test()
    else: {"prepare":prepare,"smoke":smoke,"train":train,"lock-training":lock_training,"replay":lambda a:score(a),"release":release,"score":lambda a:score(a,True),"merge":merge}[a.mode](a)

if __name__=="__main__": main()

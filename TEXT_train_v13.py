"""V13 polarity/intensity auxiliary learning, two prespecified video holdouts.

Only original MOSI train split is accessed (pickle deserializes container).
Disjoint outer holdout video sets A/B; each has its own inner selection
videos and fit videos. Same initialization seed and training budget within
each pair. No original Valid/Test scoring, no checkpoint choice by outer
holdout. Auxiliary heads used only in training, scalar regression remains
the sole inference output. No claim of independent final evaluation:
original Train videos were used in previous research.
"""
import argparse
import csv
import gc
import hashlib
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

import TEXT_train_v3 as tr
import TEXT_test_v3 as audit
import TEXT_utility_audit_v7 as v7
from TEXT_valid_audit import seed_all,sha256,metric_dict
from core.metric import MetricsTop
from core.scheduler import get_scheduler

JOBS=("A_v34a","A_v13","B_v34a","B_v13")
FOLDS=("A","B")
SEED=18
SPLIT_SALT="TEXT-V13-video-split-v1"
EPOCHS=200
BATCH=64
LP=.2
LI=.2
PARAMS=113432226
DATA_SHA="168ca74ff1bab715bc7863757bcee18d7152b7f6e2fcd8a3ee9a551cfb325b18"
BERT_SHA="7160e1553ad2ca51d8c1cb066be533db31826e12d173824c1bb0cb1a4f187d20"
PROTOCOL="V13 fixed two video holdouts; fit/selection/outer; original Train only"
require=audit.require
read=audit.read_json
atomic=tr.atomic_json

def head():
    return subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()

def args_for(data,bert,device):
    return SimpleNamespace(dataset="mosi",seed=SEED,data=str(data),bert_path=str(bert),
        device_obj=torch.device("cpu" if device<0 else f"cuda:{device}"),
        batch_size=BATCH,epochs=EPOCHS,depth=3,num_experts=5,top_k=3,
        capacity_factor=1.,text_bert="text_residual_bert",save_acc_checkpoint=False)

def split_plan(groups):
    """Label-independent SHA ordering, no search for favorable split."""
    unique=sorted(set(map(str,groups)),key=lambda g:(hashlib.sha256(
        (SPLIT_SALT+"|"+g).encode()).hexdigest(),g))
    require(len(unique)==52,"Expected 52 original Train video groups")
    plans={}
    # 10 outer and 8 selection groups per fold. Outer sets disjoint.
    for f,outer,selection in (("A",unique[:10],unique[20:28]),
                               ("B",unique[10:20],unique[28:36])):
        fit=[g for g in unique if g not in set(outer)|set(selection)]
        plans[f]=dict(fit=fit,selection=selection,outer=outer)
        require(len(fit)==34 and len(selection)==8 and len(outer)==10,"Split size mismatch")
        require(len(set(fit+selection+outer))==52,"Group overlap")
    return plans

def partition(ids,groups,plan):
    parts={name:np.flatnonzero(np.isin(groups,gs)) for name,gs in plan.items()}
    require(np.array_equal(np.sort(np.concatenate(list(parts.values()))),np.arange(len(ids))),
            "Partition overlap or omission")
    return parts

def dataset(ma):
    data,y,ids,g=tr.load_split(ma,"train")
    require(len(y)==1284 and len(np.unique(g))==52,"Original Train shape mismatch")
    require(torch.all(y.abs()<=3.),"Unexpected label range")
    return data,y,ids,g

def subset(data,y,ids,g,ix):
    return {k:v[ix] for k,v in data.items()},y[ix],ids[ix],g[ix]

def prepare(args):
    require(sha256(args.data)==DATA_SHA and sha256(Path(args.bert_path)/"config.json")==BERT_SHA,
            "Data/BERT fingerprint mismatch")
    ma=args_for(args.data,args.bert_path,-1)
    _,y,ids,g=dataset(ma)
    plans=split_plan(g)
    # Do not use labels to select, stratify, or retry the holdouts.
    folds={}
    for f,plan in plans.items():
        ix=partition(ids,g,plan)
        folds[f]=dict(groups=plan,counts={n:len(a) for n,a in ix.items()},
                      ids={n:ids[a].tolist() for n,a in ix.items()})
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    (out/"jobs").mkdir()
    atomic(out/"locked_manifest.json",dict(protocol=PROTOCOL,git_commit=head(),
        data=str(Path(args.data).resolve()),bert_path=str(Path(args.bert_path).resolve()),
        data_sha256=DATA_SHA,bert_config_sha256=BERT_SHA,seed=SEED,epochs=EPOCHS,
        batch_size=BATCH,lambda_p=LP,lambda_i=LI,split_salt=SPLIT_SALT,
        jobs=JOBS,folds=folds,selection="minimum exact inner selection MAE; earliest tie",
        screen="Both outer folds: MAE gain >= .005, Non0 Acc2 and Corr drops <= .01",
        limitations=["Original training videos reused in past research; not an independent final holdout.",
            "Outer sets disjoint but fitting sets overlap and may contain the other fold outer videos.",
            "One initialization seed per fold; no inference about seed variability.",
            "Data reader deserializes whole trusted pickle; only original train split accessed.",
            "Auxiliary losses are a bundled intervention, not individual mechanism ablations.",
            "BERT config hash does not fingerprint all pretrained tensors."]))
    print("V13_PREPARE_COMPLETE", {f:x["counts"] for f,x in folds.items()},flush=True)

def get_lock(out):
    l=read(out/"locked_manifest.json")
    require(l["protocol"]==PROTOCOL and l["git_commit"]==head() and tuple(l["jobs"])==JOBS
        and l["seed"]==SEED and l["epochs"]==EPOCHS and l["batch_size"]==BATCH
        and l["lambda_p"]==LP and l["lambda_i"]==LI and l["split_salt"]==SPLIT_SALT,
        "Manifest mismatch")
    require(l["data_sha256"]==DATA_SHA==sha256(l["data"]) and
        l["bert_config_sha256"]==BERT_SHA==sha256(Path(l["bert_path"])/"config.json"),
        "Data/BERT changed")
    return l

def verify_plan(l,ids,g):
    plan=split_plan(g)
    for f in FOLDS:
        require(l["folds"][f]["groups"]==plan[f],"Group assignment changed")
        ix=partition(ids,g,plan[f])
        for n,a in ix.items():
            require(l["folds"][f]["ids"][n]==ids[a].tolist() and
                    l["folds"][f]["counts"][n]==len(a),"Sample assignment changed")
    return plan

class JointHead(nn.Module):
    """Retain original head modules and their exact operation order."""
    def __init__(self,original):
        super().__init__()
        self.gate=original.gate
        self.cls_head=original.cls_head
        self.polarity=nn.Linear(128,1)
        self.intensity=nn.Linear(128,1)
        self.aux=None
    def forward(self,t,a,v):
        gates=self.gate(torch.cat([t,a,v],dim=1))
        fused=gates[:,0:1]*t+gates[:,1:2]*a+gates[:,2:3]*v
        p=self.cls_head(fused)
        self.aux=(self.polarity(fused).reshape(-1),
                  3.*torch.sigmoid(self.intensity(fused).reshape(-1))) if self.training else None
        return p

def model_for(ma,variant):
    model=tr.TEXTV3(ma,"reverse")
    if variant=="v13":
        model.cls_head=JointHead(model.cls_head)
    else:
        require(variant=="v34a","Unknown model")
    require(sum(p.numel() for p in model.parameters() if p.requires_grad)==
            PARAMS+(258 if variant=="v13" else 0),"Parameter count mismatch")
    return model

def objectives(p,y,aux=None):
    reg=F.mse_loss(p,y)
    if aux is None:
        return reg,reg,p.new_zeros(()),p.new_zeros(())
    polarity,intensity=aux
    nz=y!=0
    # Neutral labels supply regression/intensity supervision, not polarity.
    pol=F.binary_cross_entropy_with_logits(polarity[nz],(y[nz]>0).float()) if nz.any() else polarity.sum()*0.
    mag=F.smooth_l1_loss(intensity,y.abs(),beta=1.)
    return reg+LP*pol+LI*mag,reg,pol,mag

def self_test():
    from model.module_layer import GatedFusion_mlp
    seed_all(SEED)
    orig=GatedFusion_mlp(128).eval()
    joint=JointHead(orig).eval()
    x=[torch.randn(5,128) for _ in range(3)]
    with torch.no_grad():
        require(torch.equal(orig(*x),joint(*x)) and joint.aux is None,"Regression parity failed")
    joint.train()
    x=[a.requires_grad_() for a in x]
    p=joint(*x).reshape(-1)
    loss,*_=objectives(p,torch.tensor([-3.,-1.,0.,1.,3.]),joint.aux)
    loss.backward()
    require(all(a.grad is not None and torch.isfinite(a.grad).all() for a in x)
        and all(m.weight.grad is not None and m.weight.grad.abs().sum()>0 for m in
                (joint.polarity,joint.intensity)),"Auxiliary gradient failed")
    p=joint(*x).reshape(-1)
    l,r,pol,mag=objectives(p,torch.zeros(5),joint.aux)
    require(torch.isfinite(l) and float(pol)==0.,"Neutral handling failed")
    g=np.array([f"video{i}" for i in range(52) for _ in range(2)])
    plans=split_plan(g)
    require(not set(plans["A"]["outer"])&set(plans["B"]["outer"]),"Outer overlap")
    for plan in plans.values(): partition(np.arange(len(g)),g,plan)
    print("V13_SELF_TEST_PASS",flush=True)

def train_epoch(model,opt,data,y,ma,variant,epoch):
    model.train()
    order=np.random.default_rng(ma.seed+100000+epoch).permutation(len(y))
    totals=np.zeros(4,dtype=np.float64)
    for start in range(0,len(order),ma.batch_size):
        ix=order[start:start+ma.batch_size]
        b,target=tr.make_batch(data,y,ix,ma.device_obj)
        opt.zero_grad(set_to_none=True)
        p=model(**b).reshape(-1)
        losses=objectives(p,target,model.cls_head.aux if variant=="v13" else None)
        require(all(torch.isfinite(x) for x in losses),"Nonfinite objective")
        losses[0].backward()
        opt.step()
        if variant=="v13": model.cls_head.aux=None
        totals+=np.asarray([float(x.detach()) for x in losses])*len(ix)
    return dict(zip(("train_loss","train_reg","train_polarity","train_intensity"),(totals/len(y)).tolist()))

def train(args):
    out=Path(args.out)
    l=get_lock(out)
    fold,variant=args.job.split("_")
    ma=args_for(l["data"],l["bert_path"],args.device)
    data,y,ids,g=dataset(ma)
    plan=verify_plan(l,ids,g)[fold]
    ix=partition(ids,g,plan)
    fit,fy,_,_=subset(data,y,ids,g,ix["fit"])
    sel,sy,si,sg=subset(data,y,ids,g,ix["selection"])
    del data,y,ids,g
    dest=out/"jobs"/args.job
    dest.mkdir(exist_ok=False)
    seed_all(SEED)
    model=model_for(ma,variant).to(ma.device_obj)
    # Additional head initialization must not shift training RNG.
    seed_all(SEED+300000)
    config=dict(protocol=PROTOCOL,job=args.job,fold=fold,variant=variant,seed=SEED,
        epochs=EPOCHS,batch_size=BATCH,depth=3,num_experts=5,top_k=3,capacity_factor=1.,
        lambda_p=LP if variant=="v13" else 0.,lambda_i=LI if variant=="v13" else 0.,
        data_sha256=DATA_SHA,bert_config_sha256=BERT_SHA,manifest_sha256=sha256(out/"locked_manifest.json"),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        n_fit=len(fy),n_selection=len(sy),selection=l["selection"])
    atomic(dest/"config.json",config)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
    scheduler=get_scheduler(opt,SimpleNamespace(n_epochs=EPOCHS))
    metric=MetricsTop().getMetics("mosi")
    best=None
    for epoch in range(1,EPOCHS+1):
        lr=opt.param_groups[0]["lr"]
        loss=train_epoch(model,opt,fit,fy,ma,variant,epoch)
        m,p,_=tr.evaluate(model,sel,sy,ma,metric)
        row=dict(epoch=epoch,lr=lr,**loss,**m)
        with (dest/"history.csv").open("a",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(row))
            if epoch==1:w.writeheader()
            w.writerow(row)
        if best is None or m["MAE_exact"]<best["MAE_exact"]:
            best=row
            tr.atomic_checkpoint(dest/"best_mae.pth",model,epoch,m,config)
            np.savez_compressed(dest/"selection_predictions.npz",pred=p,labels=sy.numpy(),ids=si,groups=sg)
        scheduler.step()
        atomic(dest/"progress.json",dict(completed_epochs=epoch,best=best))
        print(f"{args.job} ep={epoch}/{EPOCHS} selection_MAE={m['MAE_exact']:.6f} best={best['MAE_exact']:.6f}@{best['epoch']}",flush=True)
    atomic(dest/"training_report.json",dict(status="complete",config=config,best=best,
        checkpoint_sha256=sha256(dest/"best_mae.pth"),
        selection_sha256=sha256(dest/"selection_predictions.npz"),history_sha256=sha256(dest/"history.csv")))
    print("V13_TRAIN_COMPLETE",args.job,flush=True)
    del model,opt,scheduler
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()

def verify_training(out,l,job):
    d=out/"jobs"/job
    r=read(d/"training_report.json")
    cfg=read(d/"config.json")
    fold,v=job.split("_")
    require(r["status"]=="complete" and cfg==r["config"] and cfg["job"]==job
        and cfg["fold"]==fold and cfg["variant"]==v and cfg["seed"]==SEED
        and cfg["protocol"]==PROTOCOL and cfg["epochs"]==EPOCHS and cfg["batch_size"]==BATCH
        and cfg["manifest_sha256"]==sha256(out/"locked_manifest.json")
        and cfg["data_sha256"]==DATA_SHA and cfg["bert_config_sha256"]==BERT_SHA
        and cfg["trainable_parameters"]==PARAMS+(258 if v=="v13" else 0)
        and cfg["lambda_p"]==(LP if v=="v13" else 0.) and cfg["lambda_i"]==(LI if v=="v13" else 0.)
        and cfg["n_fit"]==l["folds"][fold]["counts"]["fit"]
        and cfg["n_selection"]==l["folds"][fold]["counts"]["selection"],"Training config mismatch")
    for f,k in (("best_mae.pth","checkpoint_sha256"),("selection_predictions.npz","selection_sha256"),
                ("history.csv","history_sha256")):
        require(sha256(d/f)==r[k],"Training file changed: "+job+"/"+f)
    with (d/"history.csv").open(newline="") as f: hist=list(csv.DictReader(f))
    require([int(a["epoch"]) for a in hist]==list(range(1,EPOCHS+1))
        and all(np.isfinite(float(a["MAE_exact"])) for a in hist),"History incomplete")
    best=min(hist,key=lambda a:(float(a["MAE_exact"]),int(a["epoch"])))
    require(int(best["epoch"])==r["best"]["epoch"],"Selection epoch mismatch")
    audit.metric_match(best,r["best"],1e-8)
    pr=read(d/"progress.json")
    require(pr["completed_epochs"]==EPOCHS and pr["best"]==r["best"],"Progress mismatch")
    with np.load(d/"selection_predictions.npz",allow_pickle=False) as z:
        require(z["ids"].tolist()==l["folds"][fold]["ids"]["selection"] and
                z["pred"].shape==z["labels"].shape==(cfg["n_selection"],)
                and np.isfinite(z["pred"]).all() and np.isfinite(z["labels"]).all(),"Selection arrays invalid")
        audit.metric_match(metric_dict(MetricsTop().getMetics("mosi"),z["pred"],z["labels"]),r["best"],1e-8)
    return r

def lock_training(args):
    out=Path(args.out)
    l=get_lock(out)
    require(not (out/"training_lock.json").exists(),"Already locked")
    hashes={}
    for j in JOBS:
        verify_training(out,l,j)
        hashes[j]=sha256(out/"jobs"/j/"training_report.json")
    atomic(out/"training_lock.json",dict(protocol=PROTOCOL,manifest_sha256=sha256(out/"locked_manifest.json"),
        training_report_hashes=hashes))
    print("V13_TRAINING_LOCK_COMPLETE",flush=True)

def checked_training(out,l):
    t=read(out/"training_lock.json")
    require(t["protocol"]==PROTOCOL and t["manifest_sha256"]==sha256(out/"locked_manifest.json")
        and set(t["training_report_hashes"])==set(JOBS),"Training lock mismatch")
    results={}
    for j in JOBS:
        require(sha256(out/"jobs"/j/"training_report.json")==t["training_report_hashes"][j],"Training report changed")
        results[j]=verify_training(out,l,j)
    return results

def restore_and_replay(out,l,job,device,r):
    d=out/"jobs"/job
    fold,v=job.split("_")
    ma=args_for(l["data"],l["bert_path"],device)
    data,y,ids,g=dataset(ma)
    plan=verify_plan(l,ids,g)[fold]
    ix=partition(ids,g,plan)
    sel,sy,si,sg=subset(data,y,ids,g,ix["selection"])
    seed_all(SEED)
    model=model_for(ma,v)
    ck=torch.load(d/"best_mae.pth",map_location="cpu")
    require(ck["config"]==r["config"] and ck["epoch"]==r["best"]["epoch"]
        and ck["epoch_semantics"]=="actual completed epoch","Checkpoint metadata mismatch")
    audit.metric_match(ck["metrics"],r["best"],1e-8)
    model.load_state_dict(ck["state_dict"],strict=True)
    del ck
    model=model.to(ma.device_obj).eval().requires_grad_(False)
    m,p,_=tr.evaluate(model,sel,sy,ma,MetricsTop().getMetics("mosi"))
    with np.load(d/"selection_predictions.npz",allow_pickle=False) as z:
        require(np.array_equal(si,z["ids"]) and np.array_equal(sg,z["groups"]) and
            np.array_equal(sy.numpy(),z["labels"]),"Selection sample changed")
        diff=np.abs(p-z["pred"])
    replay=dict(max_abs=float(diff.max()),mean_abs=float(diff.mean()),metrics=m)
    require(replay["max_abs"]<=.002 and replay["mean_abs"]<=.0002 and
        abs(m["MAE_exact"]-r["best"]["MAE_exact"])<=.0002,"Selection replay failed")
    return model,ma,(data,y,ids,g),ix,replay

def replay(args):
    out=Path(args.out); l=get_lock(out); r=checked_training(out,l)[args.job]
    d=out/"jobs"/args.job
    require(not (d/"replay.json").exists(),"Already replayed")
    _,_,_,_,rr=restore_and_replay(out,l,args.job,args.device,r)
    atomic(d/"replay.json",dict(job=args.job,protocol=PROTOCOL,
        training_lock_sha256=sha256(out/"training_lock.json"),checkpoint_sha256=r["checkpoint_sha256"],replay=rr))
    print("V13_SELECTION_REPLAY_PASS",args.job,rr["max_abs"],flush=True)

def verify_replays(out,results):
    hashes={}
    for j,r in results.items():
        p=out/"jobs"/j/"replay.json"
        a=read(p); rr=a["replay"]
        require(a["job"]==j and a["protocol"]==PROTOCOL and
            a["training_lock_sha256"]==sha256(out/"training_lock.json") and
            a["checkpoint_sha256"]==r["checkpoint_sha256"] and
            0<=rr["max_abs"]<=.002 and 0<=rr["mean_abs"]<=.0002 and
            abs(rr["metrics"]["MAE_exact"]-r["best"]["MAE_exact"])<=.0002,"Replay binding failed")
        hashes[j]=sha256(p)
    return hashes

def release(args):
    out=Path(args.out); l=get_lock(out); results=checked_training(out,l)
    require(not (out/"release.json").exists(),"Already released")
    atomic(out/"release.json",dict(protocol=PROTOCOL,training_lock_sha256=sha256(out/"training_lock.json"),
        replay_hashes=verify_replays(out,results)))
    print("V13_OUTER_RELEASE_COMPLETE",flush=True)

def checked_release(out,results):
    r=read(out/"release.json")
    require(r["protocol"]==PROTOCOL and r["training_lock_sha256"]==sha256(out/"training_lock.json")
        and r["replay_hashes"]==verify_replays(out,results),"Release changed")

def both_metrics(p,y):
    m=metric_dict(MetricsTop().getMetics("mosi"),p,y)
    nz=y!=0
    require(nz.any(),"No nonzero labels")
    m["Has0_F1_standard_weighted"]=float(f1_score(y>=0,p>=0,average="weighted",zero_division=0))
    m["Non0_F1_standard_weighted"]=float(f1_score(y[nz]>0,p[nz]>0,average="weighted",zero_division=0))
    return m

def score(args):
    out=Path(args.out); l=get_lock(out); results=checked_training(out,l)
    checked_release(out,results)
    d=out/"jobs"/args.job
    require(not (d/"outer_report.json").exists(),"Already scored")
    r=results[args.job]
    model,ma,full,ix,rr=restore_and_replay(out,l,args.job,args.device,r)
    data,y,ids,g=subset(*full,ix["outer"])
    _,p,_=tr.evaluate(model,data,y,ma,MetricsTop().getMetics("mosi"))
    m=both_metrics(p,y.numpy())
    np.savez_compressed(d/"outer_predictions.npz",pred=p,labels=y.numpy(),ids=ids,groups=g)
    atomic(d/"outer_report.json",dict(status="complete",protocol=PROTOCOL,job=args.job,
        epoch=r["best"]["epoch"],checkpoint_sha256=r["checkpoint_sha256"],
        release_sha256=sha256(out/"release.json"),predictions_sha256=sha256(d/"outer_predictions.npz"),
        replay=rr,metrics=m))
    print("V13_OUTER_SCORE_COMPLETE",args.job,m,flush=True)

def merge(args):
    out=Path(args.out); l=get_lock(out); results=checked_training(out,l); checked_release(out,results)
    require(not (out/"report.json").exists(),"Already merged")
    rows=[]; contrasts=[]; subgroup=[]; pool=[]; pool_g=[]; saved={}
    for fold in FOLDS:
        z={}; m={}
        for v in ("v34a","v13"):
            j=f"{fold}_{v}"; d=out/"jobs"/j; r=read(d/"outer_report.json")
            require(r["status"]=="complete" and r["protocol"]==PROTOCOL and r["job"]==j and
                r["epoch"]==results[j]["best"]["epoch"] and
                r["checkpoint_sha256"]==results[j]["checkpoint_sha256"] and
                r["release_sha256"]==sha256(out/"release.json") and
                r["predictions_sha256"]==sha256(d/"outer_predictions.npz"),"Outer binding failed")
            rr=r["replay"]
            require(0<=rr["max_abs"]<=.002 and 0<=rr["mean_abs"]<=.0002 and
                abs(rr["metrics"]["MAE_exact"]-results[j]["best"]["MAE_exact"])<=.0002,"Score replay failed")
            with np.load(d/"outer_predictions.npz",allow_pickle=False) as a:z[v]={n:a[n] for n in a.files}
            a=z[v]
            require(a["ids"].tolist()==l["folds"][fold]["ids"]["outer"] and
                set(a["groups"])==set(l["folds"][fold]["groups"]["outer"]) and
                a["pred"].shape==a["labels"].shape==a["ids"].shape==a["groups"].shape and
                np.isfinite(a["pred"]).all() and np.isfinite(a["labels"]).all(),"Outer sample mismatch")
            m[v]=both_metrics(a["pred"],a["labels"])
            require(m[v]==r["metrics"],"Outer metric mismatch")
            rows.append(dict(fold=fold,variant=v,epoch=r["epoch"],n=len(a["labels"]),
                selection_MAE=results[j]["best"]["MAE_exact"],**m[v]))
            saved[j]=r
        a,b=z["v34a"],z["v13"]
        require(all(np.array_equal(a[n],b[n]) for n in ("labels","ids","groups")),"Paired samples differ")
        y,g=a["labels"],a["groups"]
        e0=np.abs(a["pred"].astype(np.float64)-y); e1=np.abs(b["pred"].astype(np.float64)-y)
        delta=e0-e1
        gains=audit.improvements(m["v34a"],m["v13"])
        passed=bool(gains["MAE_exact"]>=.005 and gains["Non0_acc_2"]>=-.01 and gains["Corr"]>=-.01)
        contrasts.append(dict(fold=fold,n=len(y),n_groups=len(np.unique(g)),mae_gain=float(delta.mean()),
            ci=v7.interval(delta,g),metric_gains=gains,pass_regression=passed))
        pool.append(delta);pool_g.append(g)
        for n,mask in dict(negative=y<0,positive=y>0,neutral=y==0,weak=np.abs(y)<=.5,
                medium=(np.abs(y)>.5)&(np.abs(y)<2),strong=np.abs(y)>=2,
                strong_negative=y<=-2,strong_positive=y>=2).items():
            if mask.any():
                subgroup.append(dict(fold=fold,region=n,n=int(mask.sum()),baseline_mae=float(e0[mask].mean()),
                    candidate_mae=float(e1[mask].mean()),gain=float(delta[mask].mean()),
                    baseline_bias=float((a["pred"][mask]-y[mask]).mean()),
                    candidate_bias=float((b["pred"][mask]-y[mask]).mean()),
                    baseline_abs=float(np.abs(a["pred"][mask]).mean()),candidate_abs=float(np.abs(b["pred"][mask]).mean()),
                    label_abs=float(np.abs(y[mask]).mean())))
    require(not set(pool_g[0])&set(pool_g[1]),"Outer groups overlap")
    delta=np.concatenate(pool); groups=np.concatenate(pool_g)
    pooled=dict(n=len(delta),n_groups=len(np.unique(groups)),sample_weighted_gain=float(delta.mean()),
        equal_fold_gain=float(np.mean([x["mae_gain"] for x in contrasts])),
        conditional_video_ci=v7.interval(delta,groups))
    passed=all(x["pass_regression"] for x in contrasts)
    for n,table in (("summary.csv",rows),("subgroups.csv",subgroup)):
        with (out/n).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    atomic(out/"report.json",dict(status="complete",protocol=PROTOCOL,results=saved,
        contrasts=contrasts,pooled=pooled,pass_screen=passed,shortlist=["v13"] if passed else [],
        limitations=l["limitations"]+["Pooled CI conditional on overlapping training sets and fixed models; exploratory.",
            "Legacy and standard F1 both reported; no change to selection metric.",
            "No separate polarity-only or intensity-only trained control."]))
    print("V13_OUTER_CONTRASTS",contrasts,flush=True)
    print("V13_POOLED",pooled,flush=True)
    print("V13_SCREEN",passed,flush=True)
    print("V13_COMPLETE",out.resolve(),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test")
    q=sub.add_parser("prepare")
    q.add_argument("--data",required=True);q.add_argument("--bert-path",required=True);q.add_argument("--out",required=True)
    for mode in ("train","replay","score"):
        q=sub.add_parser(mode);q.add_argument("--out",required=True)
        q.add_argument("--job",choices=JOBS,required=True);q.add_argument("--device",type=int,required=True)
    for mode in ("lock-training","release","merge"):
        q=sub.add_parser(mode);q.add_argument("--out",required=True)
    args=p.parse_args()
    if args.mode=="self-test":self_test()
    else:{"prepare":prepare,"train":train,"lock-training":lock_training,"replay":replay,
          "release":release,"score":score,"merge":merge}[args.mode](args)

if __name__=="__main__":
    main()

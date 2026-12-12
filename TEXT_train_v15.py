"""V15: video-balanced MSE on fixed C/D and new E video holdouts.
Four new training jobs. Historical C/D V34a predictions reused, no old
checkpoints needed. E uses all 12 groups not previously A/B/C/D outer.
Same V34a model, optimizer, LR, epoch order, selection, and inference.
Only original Train accessed; no original Valid or Test scoring.
"""
import argparse
import csv
import gc
import hashlib
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

import TEXT_train_v3 as tr
import TEXT_train_v13 as old
import TEXT_train_v14 as prev
import TEXT_test_v3 as audit
import TEXT_utility_audit_v7 as v7
from TEXT_valid_audit import seed_all,sha256,metric_dict
from core.metric import MetricsTop
from core.scheduler import get_scheduler

JOBS=("C_v15","D_v15","E_v34a","E_v15")
LR={"v34a":1e-4,"v15":1e-4}
PRIOR_PINS={
    "locked_manifest.json":"87fa1512e59878bd3ff85f364fb71d9238481e94bba27b98ad757dece2a4e553",
    "report.json":"2fec7881638f2f53ba56c47c95242507bfe0f7d229bc2a0073851e6c4a9b1df6",
    "training_lock.json":"6c300d6bccbd84dd3d17c7b8535f409382369b81fbfa26e8417bbcde49e9bd9a",
    "release.json":"5622a2734ddc92ec480d43b5d5039c6eaab004786925fb10a7b26044252ca4d6",
    "outer_C.npz":"6bc6c8263d26957caf5e786700bac7c36f70930c50a8a4d7d1631426b752f8f4",
    "outer_D.npz":"700d7d79023d037a24e47dc524ddb3c689cc8eb7265da25ca0f7474fd6124c4f",
}
WEIGHT_RULE="Fit-only fixed N/(G*N_g); batch mean, no batch weight renormalization"
HEAD_LR=1e-4
WD=1e-4
FOLDS=("C","D","E")
SEED=18
SPLIT_SALT="TEXT-V15-video-split-v1"
EPOCHS=200
BATCH=64
PARAMS=113432226
DATA_SHA="168ca74ff1bab715bc7863757bcee18d7152b7f6e2fcd8a3ee9a551cfb325b18"
BERT_SHA="7160e1553ad2ca51d8c1cb066be533db31826e12d173824c1bb0cb1a4f187d20"
PROTOCOL="V15 fixed video-balanced MSE; archived C/D controls and new E outer; original Train only"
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
    plans=prev.split_plan(groups)
    ab=old.split_plan(groups)
    used=set(ab["A"]["outer"])|set(ab["B"]["outer"])|set(plans["C"]["outer"])|set(plans["D"]["outer"])
    unique=set(map(str,groups))
    require(len(unique)==52 and len(used)==40,"Prior outer count mismatch")
    outer=sorted(unique-used)
    inner=sorted(used,key=lambda g:(hashlib.sha256((SPLIT_SALT+"|"+g).encode()).hexdigest(),g))
    plans["E"]=dict(fit=inner[8:],selection=inner[:8],outer=outer)
    require(len(outer)==12 and len(plans["E"]["fit"])==32 and len(plans["E"]["selection"])==8,
            "E split size mismatch")
    return plans

def prior_archive(root,ids=None,g=None):
    root=Path(root)
    for name,digest in PRIOR_PINS.items():
        require(sha256(root/name)==digest,"V14 archive fingerprint mismatch: "+name)
    l=read(root/"locked_manifest.json")
    r=read(root/"report.json")
    t=read(root/"training_lock.json")
    rel=read(root/"release.json")
    require(l["protocol"]==prev.PROTOCOL and tuple(l["jobs"])==prev.JOBS
        and l["seed"]==SEED and l["epochs"]==EPOCHS and l["batch_size"]==BATCH
        and l["bert_lrs"]==prev.LR and l["head_lr"]==HEAD_LR and l["weight_decay"]==WD
        and l["data_sha256"]==DATA_SHA and l["bert_config_sha256"]==BERT_SHA
        and r["status"]=="complete" and r["protocol"]==prev.PROTOCOL
        and r["pass_screen"] is False and r["shortlist"]==[]
        and t["manifest_sha256"]==PRIOR_PINS["locked_manifest.json"]
        and rel["training_lock_sha256"]==PRIOR_PINS["training_lock.json"],"Prior V14 protocol mismatch")
    if g is not None:
        for f,plan in prev.split_plan(g).items():
            require(l["folds"][f]["groups"]==plan,"Historical group assignment mismatch")
            for n,ix in partition(ids,g,plan).items():
                require(l["folds"][f]["ids"][n]==ids[ix].tolist(),"Historical sample assignment mismatch")
        ab=old.split_plan(g)
        require(l["excluded_outer_groups"]==sorted(set(ab["A"]["outer"])|set(ab["B"]["outer"])),
                "A/B exclusion mismatch")
    for f in ("C","D"):
        j=f+"_v34a"
        d=root/"jobs"/j
        trr=read(d/"training_report.json")
        rr=read(d/"outer_report.json")
        cfg=trr["config"]
        require(sha256(d/"training_report.json")==t["training_report_hashes"][j]
            and sha256(d/"replay.json")==rel["replay_hashes"][j]
            and rr==r["results"][j] and rr["release_sha256"]==PRIOR_PINS["release.json"]
            and rr["epoch"]==trr["best"]["epoch"] and rr["checkpoint_sha256"]==trr["checkpoint_sha256"]
            and trr["status"]=="complete" and cfg["manifest_sha256"]==PRIOR_PINS["locked_manifest.json"]
            and cfg["variant"]=="v34a" and cfg["fold"]==f and cfg["seed"]==SEED
            and cfg["epochs"]==EPOCHS and cfg["batch_size"]==BATCH
            and cfg["data_sha256"]==DATA_SHA and cfg["bert_config_sha256"]==BERT_SHA
            and cfg["bert_lr"]==HEAD_LR and cfg["other_lr"]==HEAD_LR and cfg["weight_decay"]==WD
            and cfg["loss"]=="mse" and cfg["alignment"]=="reverse"
            and cfg["depth"]==3 and cfg["num_experts"]==5 and cfg["top_k"]==3
            and cfg["capacity_factor"]==1. and cfg["trainable_parameters"]==PARAMS
            and sha256(d/"selection_predictions.npz")==trr["selection_sha256"]
            and sha256(d/"history.csv")==trr["history_sha256"]
            and sha256(d/"outer_predictions.npz")==rr["predictions_sha256"]
            and sha256(d/"fit_predictions.npz")==rr["fit_predictions_sha256"],
            "Historical control binding failed: "+j)
        with np.load(root/f"outer_{f}.npz",allow_pickle=False) as z, np.load(d/"outer_predictions.npz",allow_pickle=False) as a:
            require(all(np.array_equal(z[n],a[n]) for n in ("labels","ids","groups"))
                and np.array_equal(z["v34a"],a["pred"])
                and a["ids"].tolist()==l["folds"][f]["ids"]["outer"]
                and both_metrics(a["pred"],a["labels"])==rr["metrics"],"Historical outer mismatch")
    return l,r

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
    prior=Path(args.prior).resolve()
    old_lock,_=prior_archive(prior,ids,g)
    plans=split_plan(g)
    # Do not use labels to select, stratify, or retry the holdouts.
    folds={}
    for f,plan in plans.items():
        ix=partition(ids,g,plan)
        folds[f]=dict(groups=plan,counts={n:len(a) for n,a in ix.items()},
                      ids={n:ids[a].tolist() for n,a in ix.items()})
    require(all(folds[f]==old_lock["folds"][f] for f in ("C","D")),"Historical folds differ")
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    (out/"jobs").mkdir()
    atomic(out/"locked_manifest.json",dict(protocol=PROTOCOL,git_commit=head(),
        data=str(Path(args.data).resolve()),bert_path=str(Path(args.bert_path).resolve()),
        data_sha256=DATA_SHA,bert_config_sha256=BERT_SHA,seed=SEED,epochs=EPOCHS,
        batch_size=BATCH,bert_lrs=LR,head_lr=HEAD_LR,weight_decay=WD,split_salt=SPLIT_SALT,
        prior=str(prior),prior_hashes=PRIOR_PINS,weight_rule=WEIGHT_RULE,
        excluded_outer_groups=sorted(set(old_lock["excluded_outer_groups"])|set(plans["C"]["outer"])|set(plans["D"]["outer"])),
        jobs=JOBS,folds=folds,selection="minimum exact inner selection MAE; earliest tie",
        screen="All C/D/E outer folds: MAE gain >= .005, Non0 Acc2 and Corr drops <= .01; E confirmation mandatory",
        limitations=["Original training videos reused in past research; not an independent final holdout.",
            "Outer sets disjoint but fitting sets overlap and may contain the other fold outer videos.",
            "One initialization seed per fold; no inference about seed variability.",
            "Data reader deserializes whole trusted pickle; only original train split accessed.",
            "C/D previously inspected; E new outer role, not unseen historically.",
            "Video-balanced ERM is conventional reweighting, not architectural novelty.",
            "Equal video target weights are not equal gradient norms; ordinary minibatch AdamW and last partial batch retained.",
            "Fit MAE at selected checkpoint is in-sample." ,
            "BERT config hash does not fingerprint all pretrained tensors."]))
    # Re-read persisted JSON before any expensive GPU work starts.
    verify_plan(get_lock(out),ids,g)
    for f,plan in plans.items():
        fit_groups=g[partition(ids,g,plan)["fit"]]
        _,stats=weights_for(fit_groups,"v15")
        print("V15_WEIGHT_PREFLIGHT",f,{k:v for k,v in stats.items() if k!="groups"},flush=True)
    print("V15_PREPARE_COMPLETE", {f:x["counts"] for f,x in folds.items()},flush=True)

def get_lock(out):
    l=read(out/"locked_manifest.json")
    require(l["protocol"]==PROTOCOL and l["git_commit"]==head() and tuple(l["jobs"])==JOBS
        and l["seed"]==SEED and l["epochs"]==EPOCHS and l["batch_size"]==BATCH
        and l["bert_lrs"]==LR and l["head_lr"]==HEAD_LR and l["weight_decay"]==WD
        and l["split_salt"]==SPLIT_SALT and l["prior_hashes"]==PRIOR_PINS and l["weight_rule"]==WEIGHT_RULE,
        "Manifest mismatch")
    require(l["data_sha256"]==DATA_SHA==sha256(l["data"]) and
        l["bert_config_sha256"]==BERT_SHA==sha256(Path(l["bert_path"])/"config.json"),
        "Data/BERT changed")
    prior,_=prior_archive(l["prior"])
    used=set(prior["excluded_outer_groups"])|set(prior["folds"]["C"]["groups"]["outer"])|set(prior["folds"]["D"]["groups"]["outer"])
    require(all(l["folds"][f]==prior["folds"][f] for f in ("C","D")),"Historical folds changed")
    require(l["excluded_outer_groups"]==sorted(used),"Historical exclusion changed")
    return l

def verify_plan(l,ids,g):
    prior_archive(l["prior"],ids,g)
    plan=split_plan(g)
    for f in FOLDS:
        require(l["folds"][f]["groups"]==plan[f],"Group assignment changed")
        ix=partition(ids,g,plan[f])
        for n,a in ix.items():
            require(l["folds"][f]["ids"][n]==ids[a].tolist() and
                    l["folds"][f]["counts"][n]==len(a),"Sample assignment changed")
    return plan

def model_for(ma,variant):
    require(variant in LR,"Unknown variant")
    return old.model_for(ma,"v34a")

def make_optimizer(model,variant):
    return prev.make_optimizer(model,"v34a")

def check_lr(opt,variant):
    return prev.check_lr(opt,"v34a")

def weights_for(groups,variant):
    require(variant in LR and len(groups)>0,"Invalid weight input")
    names,inv,counts=np.unique(groups,return_inverse=True,return_counts=True)
    n,G=len(groups),len(names)
    w=n/(G*counts[inv]) if variant=="v15" else np.ones(n,dtype=np.float64)
    require(np.isfinite(w).all() and (w>0).all() and abs(w.mean()-1.)<1e-12,"Invalid weight normalization")
    mass=np.bincount(inv,weights=w,minlength=G)
    require(np.allclose(mass,n/G if variant=="v15" else counts,rtol=1e-12,atol=1e-12),"Wrong video weight mass")
    stats=dict(n=n,n_groups=G,min_weight=float(w.min()),max_weight=float(w.max()),
        mean_weight=float(w.mean()),effective_sample_size=float(w.sum()**2/(w*w).sum()),
        groups={str(g):dict(n=int(k),weight=float(w[inv==i][0]),total_weight=float(mass[i]))
                for i,(g,k) in enumerate(zip(names,counts))})
    return w.astype(np.float32),stats

def weighted_mse(p,y,w):
    # Fixed global weights, never normalize by sum of weights in a batch.
    return ((p-y).square()*w).mean()

def train_epoch(model,opt,data,y,weights,ma,variant,epoch):
    if variant=="v34a":
        return tr.train_epoch(model,opt,data,y,ma,"mse",0.,epoch,None)
    model.train()
    order=np.random.default_rng(ma.seed+100000+epoch).permutation(len(y))
    total=0.
    for start in range(0,len(order),ma.batch_size):
        ix=order[start:start+ma.batch_size]
        b,target=tr.make_batch(data,y,ix,ma.device_obj)
        opt.zero_grad(set_to_none=True)
        p=model(**b).reshape(-1)
        w=torch.as_tensor(weights[ix],device=ma.device_obj,dtype=p.dtype)
        loss=weighted_mse(p,target,w)
        require(torch.isfinite(loss),"Nonfinite weighted loss")
        loss.backward()
        opt.step()
        total+=float(loss.detach())*len(ix)
    return total/len(y)

def self_test():
    prev.self_test()
    g=np.array(["a","b","b","b","c","c"])
    w,s=weights_for(g,"v15")
    require(np.allclose(w,[2.,2/3,2/3,2/3,1.,1.]),"Toy weight mismatch")
    p=torch.tensor([1.,2.,3.,4.,5.,6.],requires_grad=True)
    y=torch.zeros_like(p)
    loss=weighted_mse(p,y,torch.from_numpy(w))
    expected=torch.stack([p[torch.from_numpy(g==name)].square().mean() for name in np.unique(g)]).mean()
    require(torch.allclose(loss,expected),"Equal-video objective mismatch")
    loss.backward()
    require(torch.allclose(p.grad,2*p.detach()*torch.from_numpy(w)/len(g)),"Weight gradient mismatch")
    require(torch.equal(weighted_mse(p,y,torch.ones_like(p)),F.mse_loss(p,y)),"Unit weight MSE parity")
    groups=np.array([f"video{i}" for i in range(52) for _ in range(2)])
    plans=split_plan(groups)
    ab=old.split_plan(groups)
    used=set(ab["A"]["outer"])|set(ab["B"]["outer"])|set(plans["C"]["outer"])|set(plans["D"]["outer"])
    require(not set(plans["E"]["outer"])&used and len(plans["E"]["outer"])==12,"E exclusion failed")
    for plan in plans.values():partition(np.arange(len(groups)),groups,plan)
    print("V15_SELF_TEST_PASS",flush=True)

def train(args):
    out=Path(args.out)
    l=get_lock(out)
    fold,variant=args.job.split("_")
    ma=args_for(l["data"],l["bert_path"],args.device)
    data,y,ids,g=dataset(ma)
    plan=verify_plan(l,ids,g)[fold]
    ix=partition(ids,g,plan)
    fit,fy,fi,fg=subset(data,y,ids,g,ix["fit"])
    weights,weight_stats=weights_for(fg,variant)
    sel,sy,si,sg=subset(data,y,ids,g,ix["selection"])
    del data,y,ids,g
    dest=out/"jobs"/args.job
    dest.mkdir(exist_ok=False)
    np.savez_compressed(dest/"fit_weights.npz",ids=fi,groups=fg,weights=weights)
    atomic(dest/"weight_stats.json",weight_stats)
    seed_all(SEED)
    model=model_for(ma,variant).to(ma.device_obj)
    # Same model initialization and subsequent training RNG in each pair.
    seed_all(SEED+300000)
    opt,group_params=make_optimizer(model,variant)
    config=dict(protocol=PROTOCOL,job=args.job,fold=fold,variant=variant,seed=SEED,
        epochs=EPOCHS,batch_size=BATCH,depth=3,num_experts=5,top_k=3,capacity_factor=1.,
        bert_lr=LR[variant],other_lr=HEAD_LR,weight_decay=WD,group_params=group_params,
        loss="video_balanced_mse" if variant=="v15" else "mse",alignment="reverse",
        weight_rule=WEIGHT_RULE,weights_sha256=sha256(dest/"fit_weights.npz"),
        weight_stats_sha256=sha256(dest/"weight_stats.json"),
        data_sha256=DATA_SHA,bert_config_sha256=BERT_SHA,manifest_sha256=sha256(out/"locked_manifest.json"),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        n_fit=len(fy),n_selection=len(sy),selection=l["selection"])
    atomic(dest/"config.json",config)
    scheduler=get_scheduler(opt,SimpleNamespace(n_epochs=EPOCHS))
    metric=MetricsTop().getMetics("mosi")
    best=None
    for epoch in range(1,EPOCHS+1):
        bert_lr,other_lr=check_lr(opt,variant)
        loss=train_epoch(model,opt,fit,fy,weights,ma,variant,epoch)
        m,p,_=tr.evaluate(model,sel,sy,ma,metric)
        row=dict(epoch=epoch,bert_lr=bert_lr,other_lr=other_lr,train_loss=loss,**m)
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
    print("V15_TRAIN_COMPLETE",args.job,flush=True)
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
        and cfg["trainable_parameters"]==PARAMS
        and cfg["bert_lr"]==LR[v] and cfg["other_lr"]==HEAD_LR and cfg["weight_decay"]==WD
        and cfg["loss"]==("video_balanced_mse" if v=="v15" else "mse") and cfg["alignment"]=="reverse"
        and cfg["weight_rule"]==WEIGHT_RULE
        and cfg["depth"]==3 and cfg["num_experts"]==5 and cfg["top_k"]==3 and cfg["capacity_factor"]==1.
        and cfg["selection"]==l["selection"]
        and set(cfg["group_params"])=={"bert","other"} and sum(cfg["group_params"].values())==PARAMS
        and min(cfg["group_params"].values())>0
        and cfg["n_fit"]==l["folds"][fold]["counts"]["fit"]
        and cfg["n_selection"]==l["folds"][fold]["counts"]["selection"],"Training config mismatch")
    require(sha256(d/"fit_weights.npz")==cfg["weights_sha256"] and
        sha256(d/"weight_stats.json")==cfg["weight_stats_sha256"],"Weight artifact changed")
    with np.load(d/"fit_weights.npz",allow_pickle=False) as z:
        require(z["ids"].tolist()==l["folds"][fold]["ids"]["fit"] and
            np.array_equal(z["groups"],np.array([str(i).split("$_$")[0] for i in z["ids"]])) and
            set(z["groups"])==set(l["folds"][fold]["groups"]["fit"]),"Weight sample mismatch")
        w,stats=weights_for(z["groups"],v)
        require(np.array_equal(w,z["weights"]) and stats==read(d/"weight_stats.json"),"Weight recomputation failed")
    for f,k in (("best_mae.pth","checkpoint_sha256"),("selection_predictions.npz","selection_sha256"),
                ("history.csv","history_sha256")):
        require(sha256(d/f)==r[k],"Training file changed: "+job+"/"+f)
    with (d/"history.csv").open(newline="") as f: hist=list(csv.DictReader(f))
    require([int(a["epoch"]) for a in hist]==list(range(1,EPOCHS+1))
        and all(np.isfinite(float(a["MAE_exact"])) for a in hist),"History incomplete")
    for a in hist:
        require(np.isclose(float(a["bert_lr"]),float(a["other_lr"])*LR[v]/HEAD_LR,
            rtol=1e-8,atol=1e-12) and float(a["bert_lr"])>=0 and float(a["other_lr"])>=0,
            "History LR ratio mismatch")
    if fold in ("C","D"):
        d0=Path(l["prior"])/"jobs"/f"{fold}_v34a"
        with (d0/"history.csv").open(newline="") as f:
            base_hist=list(csv.DictReader(f))
        require(len(base_hist)==len(hist) and all(
            int(a["epoch"])==int(b["epoch"]) and
            all(np.isclose(float(a[k]),float(b[k]),rtol=1e-8,atol=1e-12)
                for k in ("bert_lr","other_lr"))
            for a,b in zip(hist,base_hist)),"Historical LR schedule mismatch")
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
    print("V15_TRAINING_LOCK_COMPLETE",flush=True)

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
    print("V15_SELECTION_REPLAY_PASS",args.job,rr["max_abs"],flush=True)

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
    print("V15_OUTER_RELEASE_COMPLETE",flush=True)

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
    fit,fy,fi,fg=subset(*full,ix["fit"])
    _,fp,_=tr.evaluate(model,fit,fy,ma,MetricsTop().getMetics("mosi"))
    fm=both_metrics(fp,fy.numpy())
    np.savez_compressed(d/"fit_predictions.npz",pred=fp,labels=fy.numpy(),ids=fi,groups=fg)
    atomic(d/"outer_report.json",dict(status="complete",protocol=PROTOCOL,job=args.job,
        epoch=r["best"]["epoch"],checkpoint_sha256=r["checkpoint_sha256"],
        release_sha256=sha256(out/"release.json"),predictions_sha256=sha256(d/"outer_predictions.npz"),
        replay=rr,metrics=m,fit_metrics=fm,fit_predictions_sha256=sha256(d/"fit_predictions.npz"),
        fit_outer_gap=m["MAE_exact"]-fm["MAE_exact"]))
    print("V15_OUTER_SCORE_COMPLETE",args.job,m,flush=True)

def merge(args):
    out=Path(args.out); l=get_lock(out); results=checked_training(out,l); checked_release(out,results)
    require(not (out/"report.json").exists(),"Already merged")
    rows=[]; contrasts=[]; subgroup=[]; pool=[]; pool_g=[]; saved={}
    group_rows=[]; weight_rows=[]
    prior=Path(l["prior"]); prior_archive(prior)
    fit_rows=[]; combined={}
    for fold in FOLDS:
        z={}; m={}
        for v in ("v34a","v15"):
            j=f"{fold}_{v}"; historical=j not in JOBS
            d=(prior if historical else out)/"jobs"/j; r=read(d/"outer_report.json")
            trr=read(d/"training_report.json") if historical else results[j]
            require(r["status"]=="complete" and r["protocol"]==(prev.PROTOCOL if historical else PROTOCOL) and r["job"]==j and
                r["epoch"]==trr["best"]["epoch"] and
                r["checkpoint_sha256"]==trr["checkpoint_sha256"] and
                r["release_sha256"]==(PRIOR_PINS["release.json"] if historical else sha256(out/"release.json")) and
                r["predictions_sha256"]==sha256(d/"outer_predictions.npz"),"Outer binding failed")
            rr=r["replay"]
            require(0<=rr["max_abs"]<=.002 and 0<=rr["mean_abs"]<=.0002 and
                abs(rr["metrics"]["MAE_exact"]-trr["best"]["MAE_exact"])<=.0002,"Score replay failed")
            with np.load(d/"outer_predictions.npz",allow_pickle=False) as a:z[v]={n:a[n] for n in a.files}
            a=z[v]
            require(a["ids"].tolist()==l["folds"][fold]["ids"]["outer"] and
                set(a["groups"])==set(l["folds"][fold]["groups"]["outer"]) and
                a["pred"].shape==a["labels"].shape==a["ids"].shape==a["groups"].shape and
                np.isfinite(a["pred"]).all() and np.isfinite(a["labels"]).all(),"Outer sample mismatch")
            m[v]=both_metrics(a["pred"],a["labels"])
            require(m[v]==r["metrics"],"Outer metric mismatch")
            rows.append(dict(fold=fold,variant=v,source="V14 archived" if historical else "V15 new",epoch=r["epoch"],n=len(a["labels"]),
                selection_MAE=trr["best"]["MAE_exact"],**m[v]))
            require(sha256(d/"fit_predictions.npz")==r["fit_predictions_sha256"],"Fit prediction fingerprint mismatch")
            with np.load(d/"fit_predictions.npz",allow_pickle=False) as fz:
                require(fz["ids"].tolist()==l["folds"][fold]["ids"]["fit"] and
                    set(fz["groups"])==set(l["folds"][fold]["groups"]["fit"]) and
                    fz["pred"].shape==fz["labels"].shape==fz["ids"].shape and
                    np.isfinite(fz["pred"]).all() and np.isfinite(fz["labels"]).all(),"Fit sample mismatch")
                fm=both_metrics(fz["pred"],fz["labels"])
            require(fm==r["fit_metrics"] and abs(r["fit_outer_gap"]-(m[v]["MAE_exact"]-fm["MAE_exact"]))<1e-10,
                "Fit metric mismatch")
            fit_rows.append(dict(fold=fold,variant=v,fit_MAE=fm["MAE_exact"],outer_MAE=m[v]["MAE_exact"],gap=r["fit_outer_gap"],fit_Corr=fm["Corr"]))
            saved[j]=dict(source="V14 archived" if historical else "V15 new",outer=r,training=trr)
            if historical:
                with np.load(d/"fit_predictions.npz",allow_pickle=False) as fz:
                    _,ws=weights_for(fz["groups"],"v34a")
            else:
                ws=read(d/"weight_stats.json")
            for name,stats in ws["groups"].items():
                weight_rows.append(dict(fold=fold,variant=v,group=name,**stats))
        a,b=z["v34a"],z["v15"]
        require(all(np.array_equal(a[n],b[n]) for n in ("labels","ids","groups")),"Paired samples differ")
        y,g=a["labels"],a["groups"]
        e0=np.abs(a["pred"].astype(np.float64)-y); e1=np.abs(b["pred"].astype(np.float64)-y)
        delta=e0-e1
        gains=audit.improvements(m["v34a"],m["v15"])
        passed=bool(gains["MAE_exact"]>=.005 and gains["Non0_acc_2"]>=-.01 and gains["Corr"]>=-.01)
        contrasts.append(dict(fold=fold,n=len(y),n_groups=len(np.unique(g)),mae_gain=float(delta.mean()),
            ci=v7.interval(delta,g),metric_gains=gains,pass_regression=passed))
        for q in np.unique(g):
            mask=g==q
            group_rows.append(dict(fold=fold,group=str(q),n=int(mask.sum()),
                baseline_mae=float(e0[mask].mean()),candidate_mae=float(e1[mask].mean()),
                gain=float(delta[mask].mean())))
        gr=[x for x in group_rows if x["fold"]==fold]
        contrasts[-1].update(video_macro_gain=float(np.mean([x["gain"] for x in gr])),
            positive_groups=sum(x["gain"]>0 for x in gr),
            worst_video_mae_baseline=max(x["baseline_mae"] for x in gr),
            worst_video_mae_candidate=max(x["candidate_mae"] for x in gr))
        pool.append(delta);pool_g.append(g)
        combined[fold]=dict(labels=y,ids=a["ids"],groups=g,v34a=a["pred"],v15=b["pred"])
        np.savez_compressed(out/f"outer_{fold}.npz",**combined[fold])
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
    require(all(not set(a)&set(b) for i,a in enumerate(pool_g) for b in pool_g[i+1:])
        and sum(len(np.unique(a)) for a in pool_g)==32,"Outer groups overlap or missing")
    delta=np.concatenate(pool); groups=np.concatenate(pool_g)
    pooled=dict(n=len(delta),n_groups=len(np.unique(groups)),sample_weighted_gain=float(delta.mean()),
        equal_fold_gain=float(np.mean([x["mae_gain"] for x in contrasts])),
        conditional_video_ci=v7.interval(delta,groups))
    pooled.update(video_macro_gain=float(np.mean([x["gain"] for x in group_rows])),
        positive_groups=sum(x["gain"]>0 for x in group_rows))
    confirmation=next(x for x in contrasts if x["fold"]=="E")["pass_regression"]
    passed=all(x["pass_regression"] for x in contrasts)
    pool_y=np.concatenate([combined[f]["labels"] for f in FOLDS])
    pooled_metrics={v:both_metrics(np.concatenate([combined[f][v] for f in FOLDS]),pool_y) for v in LR}
    for n,table in (("summary.csv",rows),("subgroups.csv",subgroup),("fit_gap.csv",fit_rows),("video_errors.csv",group_rows),("fit_weights.csv",weight_rows)):
        with (out/n).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    atomic(out/"report.json",dict(status="complete",protocol=PROTOCOL,results=saved,
        contrasts=contrasts,pooled=pooled,pooled_metrics=pooled_metrics,fit_gap=fit_rows,
        outer_hashes={f:sha256(out/f"outer_{f}.npz") for f in FOLDS},
        pass_screen=passed,e_confirmation=confirmation,shortlist=["v15"] if passed else [],prior_hashes=PRIOR_PINS,
        limitations=l["limitations"]+["Pooled CI conditional on overlapping training sets and fixed models; exploratory.",
            "Legacy and standard F1 both reported; no change to selection metric.",
            "C/D retrospective mechanism comparisons; E new outer-role confirmation, one seed only.",
            "No automatic original Valid/Test release."]))
    print("V15_OUTER_CONTRASTS",contrasts,flush=True)
    print("V15_POOLED",pooled,flush=True)
    print("V15_SCREEN",passed,flush=True)
    print("V15_COMPLETE",out.resolve(),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test")
    q=sub.add_parser("prepare")
    q.add_argument("--data",required=True);q.add_argument("--bert-path",required=True);q.add_argument("--out",required=True)
    q.add_argument("--prior",required=True)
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

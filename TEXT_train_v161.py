"""V16.1: two D-fold training trajectories, two fixed selection rules each.

Reuse V14/V15 model, optimizer, epoch order, loss and data. Single and
trailing-5-window checkpoints come from the same run; no weight averaging.
Retrospective mechanism diagnostic only; never score original Valid/Test.
"""
import argparse
import csv
import gc
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import TEXT_train_v15 as v15
import TEXT_train_v3 as tr
import TEXT_selection_audit_v16 as cpu
import TEXT_test_v3 as audit
import TEXT_utility_audit_v7 as v7
from TEXT_valid_audit import seed_all, sha256, metric_dict
from core.metric import MetricsTop
from core.scheduler import get_scheduler

JOBS=("D_v34a","D_v15")
RULES=("single","smooth5")
WINDOW=5
EPOCHS=v15.EPOCHS
SEED=v15.SEED
PROTOCOL="V161 fixed single vs trailing smooth5 selection; D retrospective mechanism diagnostic"
SELECTION="single: min exact MAE; smooth5: min trailing 5 epoch mean, save window end; earliest tie"
PINS={
    "D_v34a":{
        "locked_manifest.json":"87fa1512e59878bd3ff85f364fb71d9238481e94bba27b98ad757dece2a4e553",
        "report.json":"2fec7881638f2f53ba56c47c95242507bfe0f7d229bc2a0073851e6c4a9b1df6",
        "training_lock.json":"6c300d6bccbd84dd3d17c7b8535f409382369b81fbfa26e8417bbcde49e9bd9a",
        "release.json":"5622a2734ddc92ec480d43b5d5039c6eaab004786925fb10a7b26044252ca4d6",
        "jobs/D_v34a/training_report.json":"f46314c665613efd6d9ad1ee9f872b8dd20d15a426ef77cba017c41001dbed83",
        "jobs/D_v34a/outer_report.json":"dffa172a53b7dad550abf2c15a19ab2ec4c3cdb4325e8ac02c708de866f1d636",
    },
    "D_v15":{
        "locked_manifest.json":"bb92bf78566806b8e0053847eb541245d5bc6cdefef068139e87534d9a68b32a",
        "report.json":"dc0ddc8e588a0b4142d6e0575ecfc732c88c99e42f3f21edf66fc9fff2d17723",
        "training_lock.json":"996abd7e11d374b87f99e13198fef5b815975242f05a67ffa1c5e78743fd5e82",
        "release.json":"6474402cdafef27242723fc6c2feb2d9627f09e8735a3518fae5d85cedcfa01b",
        "jobs/D_v15/training_report.json":"e0f0922b4bc841513930da463ac0f383c8eb693bd65cb92cd416f857dc6382a5",
        "jobs/D_v15/outer_report.json":"4927e55730104aaaba15a76c79bbe3fa7f11e0cb34537c1225418082596035d3",
    },
}
require=audit.require
read=v15.read
atomic=v15.atomic
LIMITS=["D outer results previously inspected; retrospective diagnosis only.",
        "One seed, one fold; no original Valid/Test access or automatic release.",
        "Trailing mean selects a real endpoint checkpoint, not averaged weights or predictions.",
        "Historical reproduction mismatch does not invalidate within-run paired contrast, but prevents attributing historical failure to selection alone.",
        "BERT config hash does not fingerprint every pretrained tensor."]

def jobdir(out,j):
    return Path(out)/"jobs"/j

def cdir(out,j,rule):
    return jobdir(out,j)/rule

def load_npz(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}

def history(path):
    with Path(path).open(newline="") as f:
        h=list(csv.DictReader(f))
    require([int(r["epoch"]) for r in h]==list(range(1,EPOCHS+1)),"Incomplete history")
    x=np.array([float(r["MAE_exact"]) for r in h])
    require(np.isfinite(x).all(),"Nonfinite selection history")
    return h,x

def rolling(x):
    return np.convolve(np.asarray(x,dtype=np.float64),np.ones(WINDOW)/WINDOW,mode="valid") if len(x)>=WINDOW else np.array([])

def choices(x):
    require(len(x)>=WINDOW and np.isfinite(x).all(),"Invalid selection curve")
    z=rolling(x)
    a,b=int(np.argmin(x)),int(np.argmin(z))
    return dict(single=dict(epoch=a+1,criterion=float(x[a])),
                smooth5=dict(epoch=b+WINDOW,criterion=float(z[b])))

def historical(root,j):
    # Directory inputs only; do not open historical outer prediction arrays here.
    root=Path(root)
    for n,d in PINS[j].items():
        require(sha256(root/n)==d,"Historical pin mismatch: "+j+"/"+n)
    l=read(root/"locked_manifest.json")
    t=read(root/"training_lock.json")
    rel=read(root/"release.json")
    d=root/"jobs"/j
    r=read(d/"training_report.json")
    cfg=read(d/"config.json")
    require(t["manifest_sha256"]==PINS[j]["locked_manifest.json"] and
        rel["training_lock_sha256"]==PINS[j]["training_lock.json"] and
        t["training_report_hashes"][j]==PINS[j]["jobs/"+j+"/training_report.json"] and
        r["status"]=="complete" and cfg==r["config"] and cfg["manifest_sha256"]==PINS[j]["locked_manifest.json"],
        "Historical training binding mismatch")
    require(cfg["job"]==j and cfg["fold"]=="D" and cfg["variant"]==j.split("_")[1] and
        cfg["seed"]==SEED and cfg["epochs"]==EPOCHS and cfg["batch_size"]==v15.BATCH and
        cfg["data_sha256"]==v15.DATA_SHA and cfg["bert_config_sha256"]==v15.BERT_SHA and
        cfg["bert_lr"]==cfg["other_lr"]==1e-4 and cfg["weight_decay"]==v15.WD and
        cfg["alignment"]=="reverse" and cfg["depth"]==3 and cfg["num_experts"]==5 and
        cfg["top_k"]==3 and cfg["capacity_factor"]==1. and cfg["trainable_parameters"]==v15.PARAMS and
        cfg["loss"]==("mse" if j=="D_v34a" else "video_balanced_mse"),"Historical configuration mismatch")
    require(sha256(d/"history.csv")==r["history_sha256"] and
        sha256(d/"selection_predictions.npz")==r["selection_sha256"] and
        sha256(d/"replay.json")==rel["replay_hashes"][j],"Historical prediction/history binding mismatch")
    h,x=history(d/"history.csv")
    ch=choices(x)
    require(ch["single"]["epoch"]==r["best"]["epoch"] and
        abs(ch["single"]["criterion"]-r["best"]["MAE_exact"])<1e-10,"Historical best mismatch")
    return l,r,h,x,ch

def plan_for(ids,g):
    plan=v15.split_plan(g)["D"]
    ix=v15.partition(ids,g,plan)
    return dict(groups=plan,counts={k:len(a) for k,a in ix.items()},
                ids={k:ids[a].tolist() for k,a in ix.items()})

def data_plan(l,device):
    ma=v15.args_for(l["data"],l["bert_path"],device)
    data,y,ids,g=v15.dataset(ma)
    require(plan_for(ids,g)==l["fold"],"D split changed")
    return ma,(data,y,ids,g),v15.partition(ids,g,l["fold"]["groups"])

def prepare(args):
    require(sha256(args.data)==v15.DATA_SHA and
        sha256(Path(args.bert_path)/"config.json")==v15.BERT_SHA,"Data/BERT fingerprint mismatch")
    roots={"D_v34a":str(Path(args.v14).resolve()),"D_v15":str(Path(args.v15).resolve())}
    old={j:historical(roots[j],j) for j in JOBS}
    ma=v15.args_for(args.data,args.bert_path,-1)
    _,_,ids,g=v15.dataset(ma)
    fold=plan_for(ids,g)
    require(fold["counts"]==dict(fit=850,selection=173,outer=261) and
        all(a[0]["folds"]["D"]==fold for a in old.values()),"D historical folds differ")
    out=Path(args.out); out.mkdir(parents=True,exist_ok=False); (out/"jobs").mkdir()
    atomic(out/"locked_manifest.json",dict(protocol=PROTOCOL,git_commit=v15.head(),
        data=str(Path(args.data).resolve()),bert_path=str(Path(args.bert_path).resolve()),
        data_sha256=v15.DATA_SHA,bert_config_sha256=v15.BERT_SHA,seed=SEED,
        epochs=EPOCHS,batch_size=v15.BATCH,jobs=JOBS,rules=RULES,window=WINDOW,selection=SELECTION,
        fold=fold,prior=roots,prior_pins=PINS,history_choices={j:a[4] for j,a in old.items()},
        limitations=LIMITS))
    get_lock(out)
    print("V161_PREPARE_COMPLETE",fold["counts"],{j:a[4] for j,a in old.items()},flush=True)

def get_lock(out):
    l=read(Path(out)/"locked_manifest.json")
    require(l["protocol"]==PROTOCOL and l["git_commit"]==v15.head() and tuple(l["jobs"])==JOBS
        and tuple(l["rules"])==RULES and l["window"]==WINDOW and l["selection"]==SELECTION
        and l["epochs"]==EPOCHS and l["seed"]==SEED and l["batch_size"]==v15.BATCH
        and l["prior_pins"]==PINS,"Manifest mismatch")
    require(l["data_sha256"]==v15.DATA_SHA==sha256(l["data"]) and
        l["bert_config_sha256"]==v15.BERT_SHA==sha256(Path(l["bert_path"])/"config.json"),"Data/BERT changed")
    for j in JOBS:
        old=historical(l["prior"][j],j)
        require(l["fold"]==old[0]["folds"]["D"] and l["history_choices"][j]==old[4],"Historical D changed")
    return l

def self_test():
    v15.self_test()
    x=np.array([.9,.8,.2,.8,.8,.5,.5,.5,.5,.5])
    ch=choices(x)
    require(ch["single"]["epoch"]==3 and ch["smooth5"]["epoch"]==10,"Toy choice failed")
    require(choices(np.ones(10))["single"]["epoch"]==1 and
        choices(np.ones(10))["smooth5"]["epoch"]==5,"Earliest tie failed")
    require(len(rolling(np.ones(4)))==0,"Warmup window failed")
    # The online criterion and full-history recomputation must agree.
    for x in (x,np.ones(10),np.random.default_rng(18).random(200)):
        best={}
        for e in range(1,len(x)+1):
            vals={"single":float(x[e-1])}
            if e>=WINDOW: vals["smooth5"]=float(rolling(x[:e])[-1])
            for rule,val in vals.items():
                if rule not in best or val<best[rule]["criterion"]:
                    best[rule]=dict(epoch=e,criterion=val)
        require(best==choices(x),"Online selection parity failed")
    print("V161_SELF_TEST_PASS",flush=True)

def train(args):
    out=Path(args.out); l=get_lock(out); j=args.job; v=j.split("_")[1]
    ma,full,ix=data_plan(l,args.device)
    fit,fy,fi,fg=v15.subset(*full,ix["fit"])
    sel,sy,si,sg=v15.subset(*full,ix["selection"])
    del full
    w,stats=v15.weights_for(fg,v)
    d=jobdir(out,j); d.mkdir(exist_ok=False)
    for rule in RULES: cdir(out,j,rule).mkdir()
    np.savez_compressed(d/"fit_weights.npz",ids=fi,groups=fg,weights=w)
    atomic(d/"weight_stats.json",stats)
    seed_all(SEED)
    model=v15.model_for(ma,v).to(ma.device_obj)
    seed_all(SEED+300000)
    opt,group_params=v15.make_optimizer(model,v)
    cfg=dict(protocol=PROTOCOL,job=j,variant=v,fold="D",seed=SEED,epochs=EPOCHS,batch_size=v15.BATCH,
        depth=3,num_experts=5,top_k=3,capacity_factor=1.,bert_lr=1e-4,other_lr=1e-4,weight_decay=v15.WD,
        alignment="reverse",loss="mse" if v=="v34a" else "video_balanced_mse",group_params=group_params,
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        data_sha256=v15.DATA_SHA,bert_config_sha256=v15.BERT_SHA,
        manifest_sha256=sha256(out/"locked_manifest.json"),selection=SELECTION,
        weights_sha256=sha256(d/"fit_weights.npz"),weight_stats_sha256=sha256(d/"weight_stats.json"),
        weight_rule=v15.WEIGHT_RULE,n_fit=len(fy),n_selection=len(sy))
    atomic(d/"config.json",cfg)
    scheduler=get_scheduler(opt,SimpleNamespace(n_epochs=EPOCHS))
    metric=MetricsTop().getMetics("mosi")
    curve=[]; best={}
    for e in range(1,EPOCHS+1):
        bl,ol=v15.check_lr(opt,v)
        loss=v15.train_epoch(model,opt,fit,fy,w,ma,v,e)
        m,p,_=tr.evaluate(model,sel,sy,ma,metric)
        curve.append(float(m["MAE_exact"]))
        vals={"single":curve[-1]}
        if e>=WINDOW: vals["smooth5"]=float(rolling(curve)[-1])
        row=dict(epoch=e,bert_lr=bl,other_lr=ol,train_loss=loss,smooth5_mae=vals.get("smooth5",""),**m)
        with (d/"history.csv").open("a",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(row))
            if e==1: writer.writeheader()
            writer.writerow(row)
        for rule,value in vals.items():
            if rule not in best or value<best[rule]["criterion"]:
                dest=cdir(out,j,rule)
                best[rule]=dict(epoch=e,criterion=value,metrics=m)
                tr.atomic_checkpoint(dest/"best_mae.pth",model,e,m,cfg)
                np.savez_compressed(dest/"selection_predictions.npz",pred=p,labels=sy.numpy(),ids=si,groups=sg)
        scheduler.step()
        atomic(d/"progress.json",dict(completed_epochs=e,best=best))
        print(j,f"ep={e}/{EPOCHS}",f"MAE={curve[-1]:.6f}",
              {k:(b["epoch"],b["criterion"]) for k,b in best.items()},flush=True)
    require({k:{n:b[n] for n in ("epoch","criterion")} for k,b in best.items()}==choices(curve),"Online/offline selection mismatch")
    for rule in RULES:
        dest=cdir(out,j,rule)
        best[rule].update(checkpoint_sha256=sha256(dest/"best_mae.pth"),
                          selection_sha256=sha256(dest/"selection_predictions.npz"))
    atomic(d/"training_report.json",dict(status="complete",config=cfg,best=best,history_sha256=sha256(d/"history.csv")))
    print("V161_TRAIN_COMPLETE",j,flush=True)
    del model,opt,scheduler
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

def check_array(z,l,part):
    require(z["ids"].tolist()==l["fold"]["ids"][part] and
        np.array_equal(z["groups"],np.array([str(i).split("$_$")[0] for i in z["ids"]])) and
        set(z["groups"])==set(l["fold"]["groups"][part]) and
        z["pred"].shape==z["labels"].shape==z["ids"].shape==z["groups"].shape and
        np.isfinite(z["pred"]).all() and np.isfinite(z["labels"]).all(),"Array mismatch "+part)

def paired(a,b):
    require(all(np.array_equal(a[k],b[k]) for k in ("ids","groups","labels")),"Paired sample mismatch")

def verify_training(out,l,j):
    d=jobdir(out,j); r=read(d/"training_report.json"); cfg=read(d/"config.json"); v=j.split("_")[1]
    _,old,oldh,oldx,oldch=historical(l["prior"][j],j)
    require(r["status"]=="complete" and r["config"]==cfg and cfg["protocol"]==PROTOCOL and
        cfg["manifest_sha256"]==sha256(Path(out)/"locked_manifest.json") and cfg["selection"]==SELECTION,
        "Training report mismatch")
    for k in ("job","variant","fold","seed","epochs","batch_size","depth","num_experts","top_k",
              "capacity_factor","bert_lr","other_lr","weight_decay","alignment","loss","group_params",
              "trainable_parameters","data_sha256","bert_config_sha256","n_fit","n_selection"):
        require(cfg[k]==old["config"][k],"Historical configuration changed: "+k)
    require(cfg["weight_rule"]==v15.WEIGHT_RULE and sha256(d/"fit_weights.npz")==cfg["weights_sha256"]
        and sha256(d/"weight_stats.json")==cfg["weight_stats_sha256"],"Weight binding mismatch")
    w=load_npz(d/"fit_weights.npz")
    require(w["ids"].tolist()==l["fold"]["ids"]["fit"] and
        np.array_equal(w["groups"],np.array([str(i).split("$_$")[0] for i in w["ids"]])) and
        set(w["groups"])==set(l["fold"]["groups"]["fit"]),"Weight IDs mismatch")
    expected,stats=v15.weights_for(w["groups"],v)
    require(np.array_equal(w["weights"],expected) and stats==read(d/"weight_stats.json"),"Weight formula mismatch")
    if v=="v15":
        ref=load_npz(Path(l["prior"][j])/"jobs"/j/"fit_weights.npz")
        require(all(np.array_equal(w[k],ref[k]) for k in ("ids","groups","weights")),"Historical weight mismatch")
    require(sha256(d/"history.csv")==r["history_sha256"],"History changed")
    h,x=history(d/"history.csv"); ch=choices(x); sm=rolling(x)
    for i,(a,b) in enumerate(zip(h,oldh)):
        require(all(np.isclose(float(a[k]),float(b[k]),rtol=1e-8,atol=1e-12) for k in ("bert_lr","other_lr")),"LR schedule differs")
        require(a["smooth5_mae"]=="" if i<WINDOW-1 else abs(float(a["smooth5_mae"])-sm[i-WINDOW+1])<1e-12,"Rolling history mismatch")
    pr=read(d/"progress.json")
    require(pr["completed_epochs"]==EPOCHS and set(r["best"])==set(RULES),"Incomplete selection")
    arrays={}
    for rule in RULES:
        b=r["best"][rule]; dest=cdir(out,j,rule)
        require({k:b[k] for k in ("epoch","criterion")}==ch[rule] and
            pr["best"][rule]=={k:b[k] for k in ("epoch","criterion","metrics")},"Best criterion mismatch")
        require(sha256(dest/"best_mae.pth")==b["checkpoint_sha256"] and
            sha256(dest/"selection_predictions.npz")==b["selection_sha256"],"Checkpoint artifact changed")
        z=load_npz(dest/"selection_predictions.npz"); check_array(z,l,"selection")
        m=metric_dict(MetricsTop().getMetics("mosi"),z["pred"],z["labels"])
        audit.metric_match(m,b["metrics"],1e-8)
        audit.metric_match(h[b["epoch"]-1],b["metrics"],1e-8)
        arrays[rule]=z
    paired(arrays["single"],arrays["smooth5"])
    oldz=load_npz(Path(l["prior"][j])/"jobs"/j/"selection_predictions.npz")
    paired(arrays["single"],oldz)
    diff=np.abs(arrays["single"]["pred"]-oldz["pred"]); hd=np.abs(x-oldx)
    rep=dict(historical_choices=oldch,new_choices=ch,curve_max_abs=float(hd.max()),curve_mean_abs=float(hd.mean()),
        selection_pred_max_abs=float(diff.max()),selection_pred_mean_abs=float(diff.mean()),
        single_epoch_match=ch["single"]["epoch"]==oldch["single"]["epoch"],
        smooth_epoch_match=ch["smooth5"]["epoch"]==oldch["smooth5"]["epoch"])
    rep["strict_pass"]=bool(rep["single_epoch_match"] and rep["smooth_epoch_match"] and
        rep["curve_max_abs"]<=.0002 and rep["selection_pred_max_abs"]<=.002 and rep["selection_pred_mean_abs"]<=.0002)
    return r,rep

def lock_training(args):
    out=Path(args.out); l=get_lock(out)
    require(not (out/"training_lock.json").exists(),"Already locked")
    hashes={}; reproduction={}
    for j in JOBS:
        _,reproduction[j]=verify_training(out,l,j)
        hashes[j]=sha256(jobdir(out,j)/"training_report.json")
    atomic(out/"training_lock.json",dict(protocol=PROTOCOL,manifest_sha256=sha256(out/"locked_manifest.json"),
        training_report_hashes=hashes,historical_reproduction=reproduction))
    print("V161_HISTORICAL_REPRODUCTION",reproduction,flush=True)
    print("V161_TRAINING_LOCK_COMPLETE",flush=True)

def checked_training(out,l):
    t=read(Path(out)/"training_lock.json")
    require(t["protocol"]==PROTOCOL and t["manifest_sha256"]==sha256(Path(out)/"locked_manifest.json") and
        set(t["training_report_hashes"])==set(JOBS),"Training lock mismatch")
    results={}
    for j in JOBS:
        require(sha256(jobdir(out,j)/"training_report.json")==t["training_report_hashes"][j],"Training report changed")
        results[j],rep=verify_training(out,l,j)
        require(rep==t["historical_reproduction"][j],"Historical reproduction record changed")
    return results

def restore(out,l,j,rule,device,r):
    dest=cdir(out,j,rule); b=r["best"][rule]
    ma,full,ix=data_plan(l,device)
    seed_all(SEED)
    model=v15.model_for(ma,j.split("_")[1])
    ck=torch.load(dest/"best_mae.pth",map_location="cpu")
    require(ck["config"]==r["config"] and ck["epoch"]==b["epoch"] and
        ck["epoch_semantics"]=="actual completed epoch","Checkpoint metadata mismatch")
    audit.metric_match(ck["metrics"],b["metrics"],1e-8)
    model.load_state_dict(ck["state_dict"],strict=True); del ck
    model=model.to(ma.device_obj).eval().requires_grad_(False)
    sel,sy,si,sg=v15.subset(*full,ix["selection"])
    m,p,_=tr.evaluate(model,sel,sy,ma,MetricsTop().getMetics("mosi"))
    z=load_npz(dest/"selection_predictions.npz")
    paired(dict(ids=si,groups=sg,labels=sy.numpy()),z)
    diff=np.abs(p-z["pred"])
    rr=dict(max_abs=float(diff.max()),mean_abs=float(diff.mean()),metrics=m)
    require(rr["max_abs"]<=.002 and rr["mean_abs"]<=.0002 and
        abs(m["MAE_exact"]-b["metrics"]["MAE_exact"])<=.0002,"Selection replay failed")
    return model,ma,full,ix,rr

def replay(args):
    out=Path(args.out); l=get_lock(out); j=args.job; rule=args.rule
    r=checked_training(out,l)[j]; dest=cdir(out,j,rule)
    require(not (dest/"replay.json").exists(),"Already replayed")
    _,_,_,_,rr=restore(out,l,j,rule,args.device,r)
    atomic(dest/"replay.json",dict(protocol=PROTOCOL,job=j,rule=rule,
        training_lock_sha256=sha256(out/"training_lock.json"),
        checkpoint_sha256=r["best"][rule]["checkpoint_sha256"],replay=rr))
    print("V161_SELECTION_REPLAY_PASS",j,rule,rr["max_abs"],flush=True)

def replay_hashes(out,results):
    hashes={}
    for j in JOBS:
        for rule in RULES:
            path=cdir(out,j,rule)/"replay.json"; a=read(path); rr=a["replay"]; b=results[j]["best"][rule]
            require(a["protocol"]==PROTOCOL and a["job"]==j and a["rule"]==rule and
                a["training_lock_sha256"]==sha256(Path(out)/"training_lock.json") and
                a["checkpoint_sha256"]==b["checkpoint_sha256"] and
                0<=rr["max_abs"]<=.002 and 0<=rr["mean_abs"]<=.0002 and
                abs(rr["metrics"]["MAE_exact"]-b["metrics"]["MAE_exact"])<=.0002,"Replay binding failed")
            hashes[j+"/"+rule]=sha256(path)
    return hashes

def release(args):
    out=Path(args.out); l=get_lock(out); results=checked_training(out,l)
    require(not (out/"release.json").exists(),"Already released")
    atomic(out/"release.json",dict(protocol=PROTOCOL,training_lock_sha256=sha256(out/"training_lock.json"),
        replay_hashes=replay_hashes(out,results)))
    print("V161_OUTER_RELEASE_COMPLETE",flush=True)

def checked_release(out,results):
    r=read(Path(out)/"release.json")
    require(r["protocol"]==PROTOCOL and r["training_lock_sha256"]==sha256(Path(out)/"training_lock.json")
        and r["replay_hashes"]==replay_hashes(out,results),"Release mismatch")

def score(args):
    out=Path(args.out); l=get_lock(out); j=args.job; rule=args.rule
    results=checked_training(out,l); checked_release(out,results)
    dest=cdir(out,j,rule); b=results[j]["best"][rule]
    require(not (dest/"outer_report.json").exists(),"Already scored")
    model,ma,full,ix,rr=restore(out,l,j,rule,args.device,results[j])
    result={}
    for part in ("outer","fit"):
        data,y,ids,g=v15.subset(*full,ix[part])
        _,p,_=tr.evaluate(model,data,y,ma,MetricsTop().getMetics("mosi"))
        z=dict(pred=p,labels=y.numpy(),ids=ids,groups=g)
        check_array(z,l,part)
        path=dest/(part+"_predictions.npz"); np.savez_compressed(path,**z)
        result[part]=dict(metrics=v15.both_metrics(p,y.numpy()),sha256=sha256(path))
    atomic(dest/"outer_report.json",dict(status="complete",protocol=PROTOCOL,job=j,rule=rule,
        epoch=b["epoch"],checkpoint_sha256=b["checkpoint_sha256"],release_sha256=sha256(out/"release.json"),
        replay=rr,**result))
    print("V161_OUTER_SCORE_COMPLETE",j,rule,result["outer"]["metrics"],flush=True)

def contrast(a,b):
    paired(a,b)
    y,g=a["labels"],a["groups"]
    e0=np.abs(a["pred"].astype(float)-y); e1=np.abs(b["pred"].astype(float)-y); d=e0-e1
    m0=v15.both_metrics(a["pred"],y); m1=v15.both_metrics(b["pred"],y); gains=audit.improvements(m0,m1)
    masks=dict(negative=y<0,positive=y>0,neutral=y==0,weak=np.abs(y)<=.5,
               medium=(np.abs(y)>.5)&(np.abs(y)<2),strong=np.abs(y)>=2,strong_negative=y<=-2,strong_positive=y>=2)
    return dict(n=len(y),mae_gain=float(d.mean()),ci=v7.interval(d,g),metric_gains=gains,
        macro_gain=float(np.mean([d[g==q].mean() for q in np.unique(g)])),
        positive_groups=int(sum(d[g==q].mean()>0 for q in np.unique(g))),
        subgroup_gains={k:float(d[m].mean()) for k,m in masks.items() if m.any()},
        bias_change=float((b["pred"]-a["pred"]).mean()),
        meets_local_threshold=bool(gains["MAE_exact"]>=.005 and gains["Non0_acc_2"]>=-.01 and gains["Corr"]>=-.01))

def merge(args):
    out=Path(args.out); l=get_lock(out); results=checked_training(out,l); checked_release(out,results)
    require(not (out/"report.json").exists(),"Already merged")
    z={}; summary=[]; records={}; reference={}
    for j in JOBS:
        # CPU audit also verifies old predictions against original locked reports.
        a=cpu.Archive(l["prior"][j]); _,oldz=cpu.audit_job(a,j)
        reference[j]=oldz
        for rule in RULES:
            dest=cdir(out,j,rule); b=results[j]["best"][rule]; r=read(dest/"outer_report.json"); key=j+"/"+rule
            require(r["status"]=="complete" and r["protocol"]==PROTOCOL and r["job"]==j and r["rule"]==rule and
                r["epoch"]==b["epoch"] and r["checkpoint_sha256"]==b["checkpoint_sha256"] and
                r["release_sha256"]==sha256(out/"release.json"),"Outer report binding mismatch")
            rr=r["replay"]
            require(0<=rr["max_abs"]<=.002 and 0<=rr["mean_abs"]<=.0002 and
                abs(rr["metrics"]["MAE_exact"]-b["metrics"]["MAE_exact"])<=.0002,"Score replay failed")
            z[key]={}
            for part in ("outer","fit"):
                path=dest/(part+"_predictions.npz")
                require(sha256(path)==r[part]["sha256"],"Prediction fingerprint mismatch")
                ar=load_npz(path); check_array(ar,l,part); paired(ar,oldz[part])
                require(v15.both_metrics(ar["pred"],ar["labels"])==r[part]["metrics"],"Metric mismatch")
                z[key][part]=ar
            z[key]["selection"]=load_npz(dest/"selection_predictions.npz")
            summary.append(dict(job=j,rule=rule,epoch=b["epoch"],criterion=b["criterion"],
                selection_MAE=b["metrics"]["MAE_exact"],fit_MAE=r["fit"]["metrics"]["MAE_exact"],
                fit_outer_gap=r["outer"]["metrics"]["MAE_exact"]-r["fit"]["metrics"]["MAE_exact"],**r["outer"]["metrics"]))
            records[key]=r
    comparisons={}; rows=[]; video=[]
    pairs=[("base_selection","D_v34a/single","D_v34a/smooth5"),
           ("v15_selection","D_v15/single","D_v15/smooth5"),
           ("single_training","D_v34a/single","D_v15/single"),
           ("smooth_training","D_v34a/smooth5","D_v15/smooth5")]
    for name,a,b in pairs:
        comparisons[name]={part:contrast(z[a][part],z[b][part]) for part in ("fit","selection","outer")}
        for part,c in comparisons[name].items():
            rows.append(dict(comparison=name,part=part,mae_gain=c["mae_gain"],ci_low=c["ci"][0],ci_high=c["ci"][1],
                macro_gain=c["macro_gain"],positive_groups=c["positive_groups"],bias_change=c["bias_change"],
                meets_local_threshold=c["meets_local_threshold"]))
            x,y=z[a][part],z[b][part]; d=np.abs(x["pred"].astype(float)-x["labels"])-np.abs(y["pred"].astype(float)-y["labels"])
            for g in np.unique(x["groups"]):
                mask=x["groups"]==g
                video.append(dict(comparison=name,part=part,group=str(g),n=int(mask.sum()),gain=float(d[mask].mean())))
    oldrep={}
    for j in JOBS:
        a,b=reference[j]["outer"],z[j+"/single"]["outer"]; paired(a,b)
        diff=np.abs(a["pred"]-b["pred"])
        oldrep[j]=dict(old_MAE=v15.both_metrics(a["pred"],a["labels"])["MAE_exact"],
            new_MAE=v15.both_metrics(b["pred"],b["labels"])["MAE_exact"],
            pred_max_abs=float(diff.max()),pred_mean_abs=float(diff.mean()))
        oldrep[j]["outer_replay_like_pass"]=bool(diff.max()<=.002 and diff.mean()<=.0002 and
            abs(oldrep[j]["old_MAE"]-oldrep[j]["new_MAE"])<=.0002)
    y=z["D_v34a/single"]["outer"]["labels"]; g=z["D_v34a/single"]["outer"]["groups"]
    err={k:np.abs(a["outer"]["pred"].astype(float)-y) for k,a in z.items()}
    interaction=(err["D_v15/single"]-err["D_v15/smooth5"])-(err["D_v34a/single"]-err["D_v34a/smooth5"])
    interact=dict(gain=float(interaction.mean()),ci=v7.interval(interaction,g))
    for name,table in (("summary.csv",summary),("contrasts.csv",rows),("video_gains.csv",video)):
        with (out/name).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    np.savez_compressed(out/"outer_D.npz",ids=z["D_v34a/single"]["outer"]["ids"],groups=g,labels=y,
        **{k.replace("/","_"):a["outer"]["pred"] for k,a in z.items()})
    historical_pre=read(out/"training_lock.json")["historical_reproduction"]
    strict=all(historical_pre[j]["strict_pass"] and oldrep[j]["outer_replay_like_pass"] for j in JOBS)
    atomic(out/"report.json",dict(status="complete",protocol=PROTOCOL,results=records,comparisons=comparisons,
        interaction=interact,historical_reproduction=historical_pre,historical_outer_reproduction=oldrep,
        strict_historical_reproduction_pass=strict,outer_sha256=sha256(out/"outer_D.npz"),
        shortlist=[],original_test_release=False,limitations=LIMITS))
    print("V161_COMPARISONS",{k:v["outer"] for k,v in comparisons.items()},flush=True)
    print("V161_INTERACTION",interact,flush=True)
    print("V161_HISTORICAL_STRICT_PASS",strict,flush=True)
    print("V161_COMPLETE",out.resolve(),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test")
    q=sub.add_parser("prepare")
    for k in ("data","bert-path","v14","v15","out"):q.add_argument("--"+k,required=True)
    q=sub.add_parser("train"); q.add_argument("--out",required=True);q.add_argument("--job",choices=JOBS,required=True);q.add_argument("--device",type=int,required=True)
    for mode in ("replay","score"):
        q=sub.add_parser(mode);q.add_argument("--out",required=True);q.add_argument("--job",choices=JOBS,required=True)
        q.add_argument("--rule",choices=RULES,required=True);q.add_argument("--device",type=int,required=True)
    for mode in ("lock-training","release","merge"):
        q=sub.add_parser(mode);q.add_argument("--out",required=True)
    args=p.parse_args()
    if args.mode=="self-test":self_test()
    else:{"prepare":prepare,"train":train,"lock-training":lock_training,"replay":replay,
          "release":release,"score":score,"merge":merge}[args.mode](args)

if __name__=="__main__":main()

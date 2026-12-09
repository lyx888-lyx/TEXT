"""V9: text-conditioned explanation residual learning, paired group screening.

No original Test loading or scoring. Fresh local pretrained BERT for every
run. Two prespecified disjoint internal holdout video sets; within each
split, train/dev/holdout groups are disjoint. Fit and select on train/dev
only. Release all four selected checkpoints before internal holdout and
original Valid evaluation. Original Valid is secondary development evidence.
No reuse of full-train supervised checkpoints.
"""
import argparse
import csv
import hashlib
import math
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import TEXT_train_v3 as tr
import TEXT_test_v3 as audit
import TEXT_utility_audit_v7 as v7
from TEXT_valid_audit import seed_all, sha256, metric_dict
from core.metric import MetricsTop
from core.scheduler import get_scheduler

PROTOCOL="V9 paired internal video-group screening; internal dev selection; locked holdout"
JOBS=("A_base","A_terl","B_base","B_terl")
SPLIT_SEED=900018
SEED=18
EPOCHS=200
RESIDUAL=.25
ANCHOR_WEIGHT=.25
REFERENCE_WEIGHT=.1
MIN_GAIN=.005
require=audit.require
read=audit.read_json
atomic=tr.atomic_json


class TERL(tr.TEXTV3):
    """Learn a text-conditioned reference to evidence; use residual in features.

    Reference is fitted to detached evidence, from detached text. Its prediction
    is detached in the main regression path. This is conditional residualization
    by a learned predictor, not a proof of statistical independence.
    """
    def __init__(self,args):
        super().__init__(args,"reverse")
        self.anchor_norm=nn.LayerNorm(128)
        self.evidence_norm=nn.LayerNorm(128)
        self.clue_projection=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,128))
        self.reference=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,128),
                                     nn.GELU(),nn.Linear(128,128))

    def forward(self,text,audio,visual,audio_clue,visual_clue,return_aux=False):
        self.last_gate_stats=None
        t=self.proj_t(self.proj_t0(self.bertmodel(text)))
        a=self.proj_a_feat(self.proj_a0(audio))
        v=self.proj_v_feat(self.proj_v0(visual))
        ea=self.proj_a_clue(self.proj_a_clue0(self.bertmodel(audio_clue)))
        ev=self.proj_v_clue(self.proj_v_clue0(self.bertmodel(visual_clue)))
        ca=self.corss_fusion_audio(source_x=ea,target_x=a)
        cv=self.corss_fusion_visual(source_x=ev,target_x=v)
        av=self.cross_align_a_v(ca,cv)
        z=self.text_router_moe_trans(t,torch.cat((t,av),dim=1))
        slots=torch.stack((z[:,0,:],z[:,51,:],z[:,102,:]),dim=1)
        gates=self.cls_head.gate(slots.flatten(1))
        fused=(gates[:,:,None]*slots).sum(1)
        anchor=self.anchor_norm(t[:,0,:])
        evidence=self.evidence_norm(fused+self.clue_projection(torch.cat((ea[:,0,:],ev[:,0,:]),dim=1)))
        ref=self.reference(anchor.detach())
        delta=evidence-ref.detach()
        pred=self.cls_head.cls_head(anchor+RESIDUAL*delta)
        if return_aux:
            anchor_pred=self.cls_head.cls_head(anchor)
            return pred,anchor_pred,evidence,ref,delta
        return pred


def objective(pred,anchor,evidence,ref,y):
    main=F.mse_loss(pred.reshape(-1),y)
    aux=F.mse_loss(anchor.reshape(-1),y)
    reference=F.mse_loss(ref,evidence.detach())
    return main+ANCHOR_WEIGHT*aux+REFERENCE_WEIGHT*reference,(main,aux,reference)


def model_args(lock,device):
    return SimpleNamespace(dataset="mosi",data=lock["data"],bert_path=lock["bert_path"],
        seed=SEED,batch_size=64,epochs=EPOCHS,depth=3,num_experts=5,top_k=3,
        capacity_factor=1.,text_bert="text_residual_bert",
        device_obj=torch.device(f"cuda:{device}" if device>=0 else "cpu"))


def split_groups(groups):
    # No labels, predictions or class balance optimization used in assignment.
    u=np.unique(groups)
    require(len(u)==52,"Unexpected number of MOSI training video groups")
    order=np.random.default_rng(SPLIT_SEED).permutation(u)
    result={}
    for name,hold,dev in (("A",order[:10],order[20:28]),("B",order[10:20],order[28:36])):
        train=np.array([g for g in u if g not in set(hold)|set(dev)])
        require(len(train)==34 and len(hold)==10 and len(dev)==8,"Split size mismatch")
        result[name]=dict(train=sorted(train.tolist()),dev=sorted(dev.tolist()),holdout=sorted(hold.tolist()))
    require(not set(result["A"]["holdout"])&set(result["B"]["holdout"]),"Holdouts overlap")
    return result


def rows_for(groups,split):
    idx={k:np.flatnonzero(np.isin(groups,v)) for k,v in split.items()}
    require(sum(map(len,idx.values()))==len(groups)
            and len(np.unique(np.concatenate(list(idx.values()))))==len(groups),"Split overlap")
    require(all(len(x)>0 for x in idx.values()),"Empty partition")
    return idx


def subset(data,y,ix):
    return {k:v[ix] for k,v in data.items()},y[ix]


def prepare(args):
    out=Path(args.out)
    require(not out.exists(),"Output already exists")
    lock=dict(protocol=PROTOCOL,jobs=JOBS,git_commit=subprocess.check_output(
        ["git","rev-parse","HEAD"],text=True).strip(),
        data=str(Path(args.data).resolve()),data_sha256=sha256(args.data),
        bert_path=str(Path(args.bert_path).resolve()),
        bert_config_sha256=sha256(Path(args.bert_path)/"config.json"),
        seed=SEED,split_seed=SPLIT_SEED,epochs=EPOCHS,batch_size=64,
        residual=RESIDUAL,anchor_weight=ANCHOR_WEIGHT,reference_weight=REFERENCE_WEIGHT,
        decision_rule="Both internal holdout MAE gains >= .005; pooled sample-weighted gain "
                      "bootstrap lower 95% bound > 0; neither holdout Non0 Acc2 nor Corr drops > .01. "
                      "Original Valid is secondary only. Failure stops this implementation.",
        provenance="Original prepared reason.pkl. README names VideoLLaMA3 fine-tuned on EMER-fine. "
                   "Exact prompts, generator split provenance, and label access not verified. "
                   "No claim of leakage-free explanations.",
        limitations=["Internal holdouts are disjoint for new models, but prior research used full original Train.",
                     "Training partitions overlap across A/B; not independent datasets or seeds.",
                     "Model uses shared BERT and a learned text reference; residual is not guaranteed nonredundant.",
                     "Candidate changes head, adds parameters and auxiliary losses; no attribution to individual component.",
                     "Original Valid previously inspected; secondary development check only.",
                     "Video bootstrap is conditional on the trained checkpoints, not seed uncertainty.",
                     "Original dataset reader deserializes container; no Test split access or scoring.",
                     "No full-train supervised checkpoint initialization."])
    ma=model_args(lock,-1)
    t,y,ids,g=tr.load_split(ma,"train")
    require(len(y)==1284,"Unexpected Train size")
    lock["splits"]=split_groups(g)
    lock["counts"]={s:{k:len(v) for k,v in rows_for(g,part).items()} for s,part in lock["splits"].items()}
    out.mkdir(parents=True,exist_ok=False)
    (out/"runs").mkdir()
    np.savez_compressed(out/"train_index.npz",ids=ids,groups=g)
    lock["index_sha256"]=sha256(out/"train_index.npz")
    atomic(out/"locked_manifest.json",lock)
    print("V9_PREPARE_COMPLETE",lock["counts"],flush=True)


def get_lock(out):
    l=read(out/"locked_manifest.json")
    require(l["protocol"]==PROTOCOL and tuple(l["jobs"])==JOBS
            and l["seed"]==SEED and l["epochs"]==EPOCHS and l["split_seed"]==SPLIT_SEED
            and l["batch_size"]==64 and l["residual"]==RESIDUAL
            and l["anchor_weight"]==ANCHOR_WEIGHT and l["reference_weight"]==REFERENCE_WEIGHT,"Manifest mismatch")
    require(subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()==l["git_commit"],"Git changed")
    require(sha256(l["data"])==l["data_sha256"] and
            sha256(Path(l["bert_path"])/"config.json")==l["bert_config_sha256"],"Data/BERT changed")
    require(sha256(out/"train_index.npz")==l["index_sha256"],"Index changed")
    return l


def load_index(out,lock,ma):
    data,y,ids,g=tr.load_split(ma,"train")
    with np.load(out/"train_index.npz",allow_pickle=False) as z:
        require(np.array_equal(ids,z["ids"]) and np.array_equal(g,z["groups"]),"Train index mismatch")
    require(split_groups(g)==lock["splits"],"Split assignment mismatch")
    return data,y,ids,g


def make_model(ma,job):
    seed_all(SEED)
    return TERL(ma) if job.endswith("terl") else tr.TEXTV3(ma,"reverse")


def common_init(model):
    # Hash all original backbone tensors, including buffers, before training.
    h=hashlib.sha256()
    for name,t in sorted(model.state_dict().items()):
        if name.split(".")[0] in ("anchor_norm","evidence_norm","clue_projection","reference"): continue
        h.update(name.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def train_epoch(model,opt,data,y,ma,epoch,terl):
    model.train()
    order=np.random.default_rng(SEED+100000+epoch).permutation(len(y))
    total=np.zeros(4,dtype=np.float64)
    for start in range(0,len(y),ma.batch_size):
        ix=order[start:start+ma.batch_size]
        b,target=tr.make_batch(data,y,ix,ma.device_obj)
        opt.zero_grad(set_to_none=True)
        if terl:
            pred,anchor,e,ref,_=model(**b,return_aux=True)
            loss,parts=objective(pred,anchor,e,ref,target)
        else:
            loss=F.mse_loss(model(**b).reshape(-1),target)
            parts=(loss,loss.detach()*0,loss.detach()*0)
        require(torch.isfinite(loss).item(),"Nonfinite training loss")
        loss.backward()
        opt.step()
        total+=np.array([float(x.detach()) for x in (loss,*parts)])*len(ix)
    return total/len(y)


def train(args):
    out=Path(args.out)
    lock=get_lock(out)
    ma=model_args(lock,args.device)
    dest=out/"runs"/args.job
    dest.mkdir(exist_ok=False)
    data,y,ids,g=load_index(out,lock,ma)
    ix=rows_for(g,lock["splits"][args.job[0]])
    train,ty=subset(data,y,ix["train"])
    dev,dy=subset(data,y,ix["dev"])
    del data,y
    model=make_model(ma,args.job)
    init=common_init(model)
    config=dict(job=args.job,protocol=PROTOCOL,manifest_sha256=sha256(out/"locked_manifest.json"),
        common_init_sha256=init,seed=SEED,epochs=EPOCHS,batch_size=64,
        n_train=len(ty),n_dev=len(dy),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    atomic(dest/"config.json",config)
    model.to(ma.device_obj)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
    sched=get_scheduler(opt,SimpleNamespace(n_epochs=EPOCHS))
    metric=MetricsTop().getMetics("mosi")
    seed_all(SEED+300000)
    best=None
    for epoch in range(1,EPOCHS+1):
        lr=opt.param_groups[0]["lr"]
        loss=train_epoch(model,opt,train,ty,ma,epoch,args.job.endswith("terl"))
        m,p,_=tr.evaluate(model,dev,dy,ma,metric)
        row=dict(epoch=epoch,lr=lr,train_loss=float(loss[0]),reg_mse=float(loss[1]),
                 anchor_mse=float(loss[2]),reference_mse=float(loss[3]),**m)
        with (dest/"history.csv").open("a",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(row))
            if epoch==1: w.writeheader()
            w.writerow(row)
        if best is None or m["MAE_exact"]<best["MAE_exact"]:
            best=dict(row)
            tr.atomic_checkpoint(dest/"best_mae.pth",model,epoch,m,config)
            np.savez_compressed(dest/"best_dev.npz",pred=p,labels=dy.numpy(),
                               ids=ids[ix["dev"]],groups=g[ix["dev"]])
        sched.step()
        atomic(dest/"progress.json",dict(completed_epochs=epoch,best=best))
        print(args.job,f"epoch={epoch}/{EPOCHS} dev_MAE={m['MAE_exact']:.6f} "
              f"best={best['MAE_exact']:.6f}@{best['epoch']}",flush=True)
    atomic(dest/"train_report.json",dict(status="complete",config=config,best=best,last=row))
    print("V9_TRAIN_COMPLETE",args.job,flush=True)


def release(args):
    out=Path(args.out)
    lock=get_lock(out)
    require(not (out/"release.json").exists(),"Already released")
    items={}
    common=None
    for job in JOBS:
        d=out/"runs"/job
        r=read(d/"train_report.json")
        cfg=read(d/"config.json")
        p=read(d/"progress.json")
        require(r["status"]=="complete" and r["config"]==cfg and cfg["job"]==job
                and cfg["manifest_sha256"]==sha256(out/"locked_manifest.json")
                and p["completed_epochs"]==EPOCHS and r["last"]["epoch"]==EPOCHS
                and cfg["n_train"]==lock["counts"][job[0]]["train"]
                and cfg["n_dev"]==lock["counts"][job[0]]["dev"],"Incomplete/unmatched run")
        if common is None: common=cfg["common_init_sha256"]
        require(common==cfg["common_init_sha256"],"Backbone initialization differs")
        with (d/"history.csv").open(newline="") as f: hist=list(csv.DictReader(f))
        require([int(x["epoch"]) for x in hist]==list(range(1,EPOCHS+1))
                and all(math.isfinite(float(x["MAE_exact"])) for x in hist),"Invalid history")
        best=min(hist,key=lambda x:(float(x["MAE_exact"]),int(x["epoch"])))
        require(int(best["epoch"])==r["best"]["epoch"]==p["best"]["epoch"],"Checkpoint selection mismatch")
        audit.metric_match(best,r["best"],1e-8)
        audit.metric_match(p["best"],r["best"],1e-8)
        with np.load(d/"best_dev.npz",allow_pickle=False) as z:
            require(len(z["labels"])==cfg["n_dev"] and set(z["groups"])==set(lock["splits"][job[0]]["dev"]),"Dev binding mismatch")
            audit.metric_match(metric_dict(MetricsTop().getMetics("mosi"),z["pred"],z["labels"]),r["best"],1e-8)
        items[job]=dict(config=cfg,epoch=r["best"]["epoch"],metrics=r["best"],
                        checkpoint_sha256=sha256(d/"best_mae.pth"),dev_sha256=sha256(d/"best_dev.npz"))
    atomic(out/"release.json",dict(protocol=PROTOCOL,manifest_sha256=sha256(out/"locked_manifest.json"),
                                    items=items))
    print("V9_RELEASE_COMPLETE",flush=True)


def collect(model,data,y,ma,terl):
    parts={}
    model.eval()
    with tr.validation_routing(model),torch.no_grad():
        for start in range(0,len(y),ma.batch_size):
            ix=np.arange(start,min(start+ma.batch_size,len(y)))
            b,_=tr.make_batch(data,y,ix,ma.device_obj)
            if terl:
                p,a,e,r,d=model(**b,return_aux=True)
                vals=dict(pred=p.reshape(-1),anchor=a.reshape(-1),
                          evidence_rms=e.square().mean(1).sqrt(),
                          ref_error=(e-r).square().mean(1).sqrt(),
                          residual_rms=d.square().mean(1).sqrt())
            else: vals=dict(pred=model(**b).reshape(-1))
            for k,v in vals.items(): parts.setdefault(k,[]).append(v.cpu().numpy())
    a={k:np.concatenate(v) for k,v in parts.items()}
    require(all(v.shape==(len(y),) and np.isfinite(v).all() for v in a.values()),"Invalid prediction")
    return a


def score(args):
    out=Path(args.out)
    lock=get_lock(out)
    rel=read(out/"release.json")
    require(rel["protocol"]==PROTOCOL and rel["manifest_sha256"]==sha256(out/"locked_manifest.json")
            and set(rel["items"])==set(JOBS),"Release mismatch")
    i=rel["items"][args.job]
    d=out/"runs"/args.job
    require(sha256(d/"best_mae.pth")==i["checkpoint_sha256"]
            and sha256(d/"best_dev.npz")==i["dev_sha256"],"Checkpoint/dev changed")
    require(not (d/"score_report.json").exists(),"Already scored")
    ma=model_args(lock,args.device)
    data,y,ids,g=load_index(out,lock,ma)
    ix=rows_for(g,lock["splits"][args.job[0]])
    model=make_model(ma,args.job)
    ck=torch.load(d/"best_mae.pth",map_location="cpu")
    require(ck["config"]==i["config"] and ck["epoch"]==i["epoch"]
            and ck["epoch_semantics"]=="actual completed epoch","Checkpoint metadata mismatch")
    audit.metric_match(ck["metrics"],i["metrics"],1e-8)
    model.load_state_dict(ck["state_dict"],strict=True)
    del ck
    model.to(ma.device_obj).eval().requires_grad_(False)
    metric=MetricsTop().getMetics("mosi")
    dev,dy=subset(data,y,ix["dev"])
    vm,vp,_=tr.evaluate(model,dev,dy,ma,metric)
    with np.load(d/"best_dev.npz",allow_pickle=False) as z:
        require(np.array_equal(ids[ix["dev"]],z["ids"]) and np.array_equal(dy.numpy(),z["labels"])
                and np.array_equal(g[ix["dev"]],z["groups"]),"Dev samples mismatch")
        diff=np.abs(vp-z["pred"].reshape(-1))
    replay=dict(max_abs=float(diff.max()),mean_abs=float(diff.mean()))
    require(replay["max_abs"]<=.002 and replay["mean_abs"]<=.0002
            and abs(vm["MAE_exact"]-i["metrics"]["MAE_exact"])<=.0002,"Dev replay failed")
    print("V9_DEV_REPLAY_PASS",args.job,flush=True)
    hold,hy=subset(data,y,ix["holdout"])
    valid,vy,vi,vg=tr.load_split(ma,"valid")
    require(len(vy)==229 and not set(vg)&set(g) and not set(vi)&set(ids),"Original Valid overlap")
    outputs={}
    for name,t,yy,ii,gg in (("holdout",hold,hy,ids[ix["holdout"]],g[ix["holdout"]]),
                             ("original_valid",valid,vy,vi,vg)):
        clean=collect(model,t,yy,ma,args.job.endswith("terl"))
        donor=v7.donors(gg,"valid")[0]
        swap=dict(t)
        for k in ("audio_clue","visual_clue"): swap[k]=t[k][donor]
        changed=collect(model,swap,yy,ma,args.job.endswith("terl"))
        path=d/(name+".npz")
        np.savez_compressed(path,labels=yy.numpy(),ids=ii,groups=gg,donor=donor,
                           **clean,**{"swap_"+k:v for k,v in changed.items()})
        outputs[name]=dict(sha256=sha256(path),metrics=metric_dict(metric,clean["pred"],yy.numpy()))
    atomic(d/"score_report.json",dict(status="complete",job=args.job,protocol=PROTOCOL,
        release_sha256=sha256(out/"release.json"),checkpoint_sha256=i["checkpoint_sha256"],
        replay=replay,outputs=outputs))
    print("V9_SCORE_COMPLETE",args.job,outputs,flush=True)


def merge(args):
    out=Path(args.out)
    lock=get_lock(out)
    rel=read(out/"release.json")
    require(rel["protocol"]==PROTOCOL and rel["manifest_sha256"]==sha256(out/"locked_manifest.json")
            and set(rel["items"])==set(JOBS),"Release mismatch")
    require(not (out/"report.json").exists(),"Already merged")
    data={}
    metrics={}
    diagnostics={}
    rows=[]
    metric=MetricsTop().getMetics("mosi")
    with np.load(out/"train_index.npz",allow_pickle=False) as z: train_ids,train_groups=z["ids"],z["groups"]
    for job in JOBS:
        d=out/"runs"/job
        r=read(d/"score_report.json")
        require(r["status"]=="complete" and r["job"]==job and r["protocol"]==PROTOCOL
                and r["release_sha256"]==sha256(out/"release.json")
                and r["checkpoint_sha256"]==rel["items"][job]["checkpoint_sha256"]
                and r["replay"]["max_abs"]<=.002 and r["replay"]["mean_abs"]<=.0002,"Score binding mismatch")
        for part in ("holdout","original_valid"):
            path=d/(part+".npz")
            require(sha256(path)==r["outputs"][part]["sha256"],"Score file changed")
            with np.load(path,allow_pickle=False) as z: a={k:z[k] for k in z.files}
            y,ids,g=a["labels"],a["ids"],a["groups"]
            require(len(np.unique(ids))==len(y) and np.isfinite(y).all()
                    and np.array_equal(a["donor"],v7.donors(g,"valid")[0]),"Invalid samples")
            if part=="holdout":
                ix=np.isin(train_groups,lock["splits"][job[0]]["holdout"])
                require(np.array_equal(ids,train_ids[ix]) and np.array_equal(g,train_groups[ix]),"Holdout index mismatch")
            else:
                require(len(y)==229 and not set(g)&set(train_groups),"Original Valid mismatch")
            for k in ("pred","swap_pred"):
                require(a[k].shape==y.shape and np.isfinite(a[k]).all(),"Invalid prediction")
            m=metric_dict(metric,a["pred"],y)
            audit.metric_match(m,r["outputs"][part]["metrics"],1e-8)
            data[job,part]=a
            metrics[job,part]=m
            di=dict(clue_swap_mae_harm=float((np.abs(a["swap_pred"]-y)-np.abs(a["pred"]-y)).mean()),
                    clue_swap_prediction_shift=float(np.abs(a["swap_pred"]-a["pred"]).mean()))
            if job.endswith("terl"):
                for k in ("anchor","swap_anchor","evidence_rms","ref_error","residual_rms"):
                    require(a[k].shape==y.shape and np.isfinite(a[k]).all(),"Invalid residual diagnostics")
                require(np.allclose(a["anchor"],a["swap_anchor"],atol=2e-5,rtol=1e-5),"Text-only anchor changed")
                di.update(anchor_mae=float(np.abs(a["anchor"]-y).mean()),
                    residual_gain_vs_anchor=float((np.abs(a["anchor"]-y)-np.abs(a["pred"]-y)).mean()),
                    reference_rmse_mean=float(a["ref_error"].mean()),
                    residual_rms_mean=float(a["residual_rms"].mean()))
            diagnostics[job+"/"+part]=di
            rows.append(dict(job=job,part=part,epoch=rel["items"][job]["epoch"],n=len(y),**m))
    pairs=[]
    pooled=[]
    groups=[]
    for split in ("A","B"):
        for part in ("holdout","original_valid"):
            a,b=data[split+"_base",part],data[split+"_terl",part]
            require(all(np.array_equal(a[k],b[k]) for k in ("labels","ids","groups","donor")),"Pair sample mismatch")
            y=a["labels"]
            delta=np.abs(a["pred"].astype(np.float64)-y)-np.abs(b["pred"].astype(np.float64)-y)
            base,cand=metrics[split+"_base",part],metrics[split+"_terl",part]
            gain=audit.improvements(base,cand)
            row=dict(split=split,part=part,n=len(y),mae_gain=float(delta.mean()),
                     ci=v7.interval(delta,a["groups"]),metric_gains=gain)
            pairs.append(row)
            if part=="holdout":
                pooled.append(delta)
                groups.append(a["groups"])
    require(not set(groups[0])&set(groups[1]),"Pooled holdout groups overlap")
    d=np.concatenate(pooled)
    ci=v7.interval(d,np.concatenate(groups))
    hold=[p for p in pairs if p["part"]=="holdout"]
    passed=all(p["mae_gain"]>=MIN_GAIN and p["metric_gains"]["Non0_acc_2"]>=-.01
               and p["metric_gains"]["Corr"]>=-.01 for p in hold) and ci[0]>0
    gate="TERL_GROUP_SCREEN_PASS" if passed else "TERL_GROUP_SCREEN_NOT_PASSED"
    with (out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    atomic(out/"report.json",dict(status="complete",gate=gate,protocol=PROTOCOL,
        pairs=pairs,pooled_holdout=dict(n=len(d),mae_gain=float(d.mean()),ci=ci),
        diagnostics=diagnostics,decision_rule=lock["decision_rule"],
        provenance=lock["provenance"],limitations=lock["limitations"]))
    print("V9_GATE",gate,"pooled",float(d.mean()),ci,flush=True)
    print("V9_COMPLETE",out.resolve(),flush=True)


def self_test():
    g=np.repeat(np.array([f"g{i:02d}" for i in range(52)]),2)
    s=split_groups(g)
    for part in s.values(): rows_for(g,part)
    require(not set(s["A"]["holdout"])&set(s["B"]["holdout"]),"Split self-test failed")
    a=torch.randn(4,128,requires_grad=True)
    e=torch.randn(4,128,requires_grad=True)
    ref=nn.Linear(128,128)
    r=ref(a.detach())
    h=nn.Linear(128,1)
    p=h(a+RESIDUAL*(e-r.detach()))
    y=torch.randn(4)
    loss,parts=objective(p,h(a),e,r,y)
    main_grads=torch.autograd.grad(parts[0],tuple(ref.parameters()),allow_unused=True,retain_graph=True)
    require(all(x is None for x in main_grads),"Main loss leaked into reference")
    ref_grads=torch.autograd.grad(parts[2],(a,e),allow_unused=True,retain_graph=True)
    require(all(x is None for x in ref_grads),"Reference loss leaked into representations")
    loss.backward()
    require(all(x.grad is not None and torch.isfinite(x.grad).all() for x in (a,e,ref.weight,h.weight)),
            "Gradient test failed")
    print("V9_SELF_TEST_PASS",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test")
    q=sub.add_parser("prepare")
    q.add_argument("--data",required=True)
    q.add_argument("--bert-path",required=True)
    q.add_argument("--out",required=True)
    for mode in ("train","score"):
        q=sub.add_parser(mode)
        q.add_argument("--out",required=True)
        q.add_argument("--job",choices=JOBS,required=True)
        q.add_argument("--device",type=int,required=True)
    for mode in ("release","merge"):
        q=sub.add_parser(mode)
        q.add_argument("--out",required=True)
    args=p.parse_args()
    if args.mode=="self-test": self_test()
    else: {"prepare":prepare,"train":train,"release":release,"score":score,"merge":merge}[args.mode](args)


if __name__=="__main__":
    main()

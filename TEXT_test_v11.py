"""V11 fixed-checkpoint exploratory MOSI Test.

Exactly the two candidates selected by the completed V11 Valid screen:
v112 epoch65 and v114 epoch72. Uploaded-screen checkpoint hashes pinned.
Separate prepare, replay, release, score, merge phases. BOTH clean Valid
replays must pass before either new Test score. No retraining or retuning.
Historical V4 seed18 v30/v32/v34a comparisons use saved predictions.
"""
import argparse
import csv
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import TEXT_train_v3 as tr
import TEXT_train_v11 as v11
import TEXT_test_v3 as t3
import TEXT_utility_audit_v7 as v7
from TEXT_valid_audit import seed_all, sha256, metric_dict
from core.metric import MetricsTop

JOBS=("v112","v114")
BASES=("v30","v32","v34a")
PIN={
 "v112":(65,"620d1b482611d767bb90a7aa09c003b70ba0a4d78c1454cdce46721c849ec2a6"),
 "v114":(72,"d92bd8957f73bb730027063d30506594fcaf411a4ab2c2e4e98358122321b267"),
}
PROTOCOL="V11 exploratory Test; seed18; pinned Valid-shortlisted checkpoints; joint replay release"
INFERENCE="eval; deterministic no-drop; original training batch size; fixed order"
require=t3.require
read=t3.read_json
atomic=tr.atomic_json


def prior_metadata(root,cfg):
    lock=read(root/"locked_manifest.json")
    report=read(root/"test_report.json")
    require(report["status"]=="complete" and report["n_test"]==686
            and tuple(report["seeds"])==(18,1111) and lock["inference"]==INFERENCE,
            "Historical V4 protocol mismatch")
    for v in BASES:
        key=v+"_seed18"
        i=lock["items"][key]
        r=report["results"][key]
        require(i["variant"]==v and all(i["config"][k]==cfg[k] for k in t3.MATCH)
                and r["epoch"]==i["selected_epoch"],"Historical baseline binding mismatch")
        t3.metric_match(r["valid"],i["valid_metrics"],1e-8)
    return lock,report


def prepare(args):
    root=Path(args.runs)
    screen=Path(args.screen).resolve()
    sr=read(screen/"report.json")
    require(sr["status"]=="complete" and sr["protocol"]=="MOSI Valid-only V11 screen"
            and tuple(sr["shortlist"])==JOBS,"Unexpected V11 screen shortlist")
    dh=sha256(args.data)
    bh=sha256(Path(args.bert_path)/"config.json")
    items={}
    ref=None
    cfg0=None
    metric=MetricsTop().getMetics("mosi")
    with np.load(screen/"valid_predictions.npz",allow_pickle=False) as z:
        sample=tuple(z[k] for k in ("labels","ids","groups"))
        for v in JOBS:
            r,p,s=v11.load_result(root,v)
            require(r==sr["results"][v],"Training result differs from V11 screen")
            require((r["epoch"],r["checkpoint_sha256"])==PIN[v],"Uploaded checkpoint pin mismatch")
            require(all(np.array_equal(a,b) for a,b in zip(s,sample)) and np.array_equal(p,z[v]),
                    "Screen prediction mismatch")
            cfg=r["config"]
            require(cfg["data_sha256"]==dh and cfg["bert_config_sha256"]==bh
                    and cfg["trainable_parameters"]==113432226,"Data/model fingerprint mismatch")
            if cfg0 is None: cfg0=cfg
            require(all(cfg[k]==cfg0[k] for k in t3.MATCH),"Unmatched configs")
            base=np.asarray(z["v34a"])
            delta=np.abs(base.astype(np.float64)-s[0])-np.abs(p.astype(np.float64)-s[0])
            gains=t3.improvements(sr["results"]["v34a"]["metrics"],r["metrics"])
            require(float(delta.mean())>=.005 and gains["Non0_acc_2"]>=-.01 and gains["Corr"]>=-.01,
                    "Valid selection rule failed")
            d=(root/f"v11_mosi_{v}_seed18").resolve()
            items[v]=dict(variant=v,config=cfg,checkpoint=str(d/"best_mae.pth"),
                checkpoint_sha256=r["checkpoint_sha256"],valid_npz=str(d/"best_mae_valid.npz"),
                valid_npz_sha256=r["valid_npz_sha256"],selected_epoch=r["epoch"],valid_metrics=r["metrics"])
    prior=Path(args.prior_v4).resolve()
    prior_metadata(prior,cfg0)
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    (out/"jobs").mkdir()
    for v in JOBS: (out/"jobs"/v).mkdir()
    atomic(out/"locked_manifest.json",dict(protocol=PROTOCOL,inference=INFERENCE,jobs=JOBS,items=items,
        git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        data=str(Path(args.data).resolve()),data_sha256=dh,
        bert_path=str(Path(args.bert_path).resolve()),bert_config_sha256=bh,
        screen=str(screen),screen_hashes={n:sha256(screen/n) for n in ("report.json","valid_predictions.npz")},
        prior=str(prior),prior_hashes={n:sha256(prior/n) for n in
            ("locked_manifest.json","test_report.json","test_predictions.npz")},
        limitations=["Previously inspected MOSI Test; exploratory, not an independent final holdout.",
            "One training seed; video bootstrap conditional on fixed models.",
            "No Test-based checkpoint/threshold/mixture tuning.",
            "Subgroups and intervals are exploratory; no multiplicity correction.",
            "Paper comparison descriptive; protocols may differ."]))
    print("V11_TEST_PREPARE_COMPLETE",out.resolve(),flush=True)


def get_lock(out):
    l=read(out/"locked_manifest.json")
    require(l["protocol"]==PROTOCOL and l["inference"]==INFERENCE
            and tuple(l["jobs"])==JOBS and set(l["items"])==set(JOBS),"Manifest mismatch")
    require(subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()==l["git_commit"],"Git changed")
    require(sha256(l["data"])==l["data_sha256"] and sha256(Path(l["bert_path"])/"config.json")==
            l["bert_config_sha256"],"Data/BERT config changed")
    for root,hashes in ((l["screen"],l["screen_hashes"]),(l["prior"],l["prior_hashes"])):
        for n,h in hashes.items(): require(sha256(Path(root)/n)==h,"Screen/prior artifact changed")
    for v,i in l["items"].items():
        require((i["selected_epoch"],i["checkpoint_sha256"])==PIN[v]
                and sha256(i["checkpoint"])==i["checkpoint_sha256"]
                and sha256(i["valid_npz"])==i["valid_npz_sha256"],"Pinned checkpoint/Valid changed")
    return l


def restore(lock,job,device):
    item=lock["items"][job]
    cfg=item["config"]
    a=SimpleNamespace(data=lock["data"],bert_path=lock["bert_path"],
                      device_obj=torch.device(f"cuda:{device}" if device>=0 else "cpu"))
    ma=t3.model_args(cfg,a)
    seed_all(ma.seed)
    ck=torch.load(item["checkpoint"],map_location="cpu")
    require(ck["config"]==cfg and ck["epoch"]==item["selected_epoch"]
            and ck["epoch_semantics"]=="actual completed epoch","Checkpoint metadata mismatch")
    t3.metric_match(ck["metrics"],item["valid_metrics"],1e-8)
    model=v11.TEXTV11(ma,cfg["alignment"])
    model.load_state_dict(ck["state_dict"],strict=True)
    del ck
    require(sum(p.numel() for p in model.parameters() if p.requires_grad)==cfg["trainable_parameters"],
            "Parameter count mismatch")
    return model.to(ma.device_obj).eval().requires_grad_(False),ma


def valid_replay(model,ma,item):
    data,y,ids,g=tr.load_split(ma,"valid")
    require(len(y)==229,"Valid count mismatch")
    m,p,_=tr.evaluate(model,data,y,ma,MetricsTop().getMetics("mosi"))
    with np.load(item["valid_npz"],allow_pickle=False) as z:
        require(np.array_equal(ids,z["ids"]) and np.array_equal(g,z["groups"])
                and np.array_equal(y.numpy(),z["labels"]),"Valid sample mismatch")
        diff=np.abs(p-z["pred"].reshape(-1))
    r=dict(max_abs=float(diff.max()),mean_abs=float(diff.mean()),metrics=m)
    require(r["max_abs"]<=.002 and r["mean_abs"]<=.0002
            and abs(m["MAE_exact"]-item["valid_metrics"]["MAE_exact"])<=.0002,"Valid replay failed")
    return r,ids,g


def replay(args):
    out=Path(args.out)
    lock=get_lock(out)
    dest=out/"jobs"/args.job
    require(not (dest/"replay.json").exists(),"Already replayed")
    model,ma=restore(lock,args.job,args.device)
    r,_,_=valid_replay(model,ma,lock["items"][args.job])
    atomic(dest/"replay.json",dict(status="complete",job=args.job,protocol=PROTOCOL,
        manifest_sha256=sha256(out/"locked_manifest.json"),checkpoint_sha256=PIN[args.job][1],replay=r))
    print("V11_VALID_REPLAY_PASS",args.job,r,flush=True)


def replay_record(out,lock,job):
    r=read(out/"jobs"/job/"replay.json")
    require(r["status"]=="complete" and r["job"]==job and r["protocol"]==PROTOCOL
            and r["manifest_sha256"]==sha256(out/"locked_manifest.json")
            and r["checkpoint_sha256"]==PIN[job][1],"Replay record binding mismatch")
    x=r["replay"]
    require(0<=x["max_abs"]<=.002 and 0<=x["mean_abs"]<=.0002
            and abs(x["metrics"]["MAE_exact"]-lock["items"][job]["valid_metrics"]["MAE_exact"])<=.0002,
            "Replay record failed")
    return r


def release(args):
    out=Path(args.out)
    lock=get_lock(out)
    require(not (out/"release.json").exists(),"Already released")
    for job in JOBS: replay_record(out,lock,job)
    atomic(out/"release.json",dict(protocol=PROTOCOL,manifest_sha256=sha256(out/"locked_manifest.json"),
        replay_hashes={j:sha256(out/"jobs"/j/"replay.json") for j in JOBS}))
    print("V11_JOINT_TEST_RELEASE_COMPLETE",flush=True)


def check_release(out,lock):
    r=read(out/"release.json")
    require(r["protocol"]==PROTOCOL and r["manifest_sha256"]==sha256(out/"locked_manifest.json")
            and set(r["replay_hashes"])==set(JOBS),"Release mismatch")
    for j in JOBS:
        replay_record(out,lock,j)
        require(sha256(out/"jobs"/j/"replay.json")==r["replay_hashes"][j],"Replay changed")
    return r


def score(args):
    out=Path(args.out)
    lock=get_lock(out)
    check_release(out,lock)
    dest=out/"jobs"/args.job
    require(not (dest/"report.json").exists(),"Already scored")
    item=lock["items"][args.job]
    model,ma=restore(lock,args.job,args.device)
    # Recheck on the scoring device, before loading Test.
    r,vi,vg=valid_replay(model,ma,item)
    train,ty,ti,tg=tr.load_split(ma,"train")
    require(len(ty)==1284 and not set(tg)&set(vg) and not set(ti)&set(vi),"Train/Valid overlap")
    del train,ty
    test,y,ids,g=t3.load_test(ma)
    require(len(y)==686 and not set(g)&(set(tg)|set(vg))
            and not set(ids)&(set(ti)|set(vi)),"Test split overlap")
    metric=MetricsTop().getMetics("mosi")
    m,p,_=tr.evaluate(model,test,y,ma,metric)
    np.savez_compressed(dest/"predictions.npz",pred=p,labels=y.numpy(),ids=ids,groups=g)
    atomic(dest/"report.json",dict(status="complete",protocol=PROTOCOL,job=args.job,
        release_sha256=sha256(out/"release.json"),manifest_sha256=sha256(out/"locked_manifest.json"),
        checkpoint_sha256=item["checkpoint_sha256"],epoch=item["selected_epoch"],
        valid=item["valid_metrics"],test=m,replay=r,predictions_sha256=sha256(dest/"predictions.npz")))
    print("V11_TEST_JOB_COMPLETE",args.job,m,flush=True)


def diagnostics(p,y):
    result=dict(pred_mean=float(p.mean()),label_mean=float(y.mean()),
        signed_bias=float((p-y).mean()),pred_abs_mean=float(np.abs(p).mean()),
        label_abs_mean=float(np.abs(y).mean()),subgroups={})
    for k,mask in dict(negative=y<0,positive=y>0,neutral=y==0,
                       weak=np.abs(y)<=.5,medium=(np.abs(y)>.5)&(np.abs(y)<2),strong=np.abs(y)>=2).items():
        if mask.any():
            result["subgroups"][k]=dict(n=int(mask.sum()),mae=float(np.abs(p[mask]-y[mask]).mean()),
                signed_bias=float((p[mask]-y[mask]).mean()),pred_abs_mean=float(np.abs(p[mask]).mean()),
                label_abs_mean=float(np.abs(y[mask]).mean()))
    return result


def merge(args):
    out=Path(args.out)
    lock=get_lock(out)
    check_release(out,lock)
    require(not (out/"test_report.json").exists(),"Already merged")
    prior=Path(lock["prior"])
    _,pr=prior_metadata(prior,lock["items"][JOBS[0]]["config"])
    metric=MetricsTop().getMetics("mosi")
    results={}
    preds={}
    with np.load(prior/"test_predictions.npz",allow_pickle=False) as z:
        y,ids,g=(z[k] for k in ("labels","ids","groups"))
        require(y.shape==(686,) and len(np.unique(ids))==686 and len(g)==686 and np.isfinite(y).all(),"Prior sample invalid")
        for v in BASES:
            key=v+"_seed18"
            p=z[key].reshape(-1)
            require(p.shape==y.shape and np.isfinite(p).all(),"Prior prediction invalid")
            r=pr["results"][key]
            t3.metric_match(metric_dict(metric,p,y),r["test"],1e-8)
            preds[v]=p
            results[v]=dict(epoch=r["epoch"],valid=r["valid"],test=r["test"],source="V4 reused")
    for v in JOBS:
        i=lock["items"][v]
        dest=out/"jobs"/v
        r=read(dest/"report.json")
        require(r["status"]=="complete" and r["protocol"]==PROTOCOL and r["job"]==v
                and r["manifest_sha256"]==sha256(out/"locked_manifest.json")
                and r["release_sha256"]==sha256(out/"release.json")
                and r["checkpoint_sha256"]==i["checkpoint_sha256"] and r["epoch"]==i["selected_epoch"],
                "Score binding mismatch")
        require(r["replay"]["max_abs"]<=.002 and r["replay"]["mean_abs"]<=.0002
                and abs(r["replay"]["metrics"]["MAE_exact"]-i["valid_metrics"]["MAE_exact"])<=.0002,
                "Score replay mismatch")
        t3.metric_match(r["valid"],i["valid_metrics"],1e-8)
        require(sha256(dest/"predictions.npz")==r["predictions_sha256"],"Prediction changed")
        with np.load(dest/"predictions.npz",allow_pickle=False) as z:
            require(all(np.array_equal(a,z[k]) for a,k in zip((y,ids,g),("labels","ids","groups"))),
                    "Test samples differ")
            p=z["pred"]
        require(p.shape==y.shape and np.isfinite(p).all(),"Prediction invalid")
        t3.metric_match(metric_dict(metric,p,y),r["test"],1e-8)
        preds[v]=p
        results[v]=dict(epoch=r["epoch"],valid=r["valid"],test=r["test"],source="V11 new",replay=r["replay"])
    errors={v:np.abs(p.astype(np.float64)-y) for v,p in preds.items()}
    contrasts=[]
    for v in JOBS:
        for b in BASES:
            d=errors[b]-errors[v]
            contrasts.append(dict(variant=v,baseline=b,mae_gain=float(d.mean()),ci=v7.interval(d,g),
                positive_groups=int(sum(d[g==k].mean()>0 for k in np.unique(g))),
                improved_over_point01=int((d>.01).sum()),worse_over_point01=int((d<-.01).sum()),
                metric_gains=t3.improvements(results[b]["test"],results[v]["test"])))
    rows=[]
    for v in (*BASES,*JOBS):
        r=results[v]
        r["diagnostics"]=diagnostics(preds[v],y)
        rows.append(dict(variant=v,epoch=r["epoch"],source=r["source"],valid_MAE_exact=r["valid"]["MAE_exact"],
                         **{k:r["test"][k] for k in t3.METRICS},
                         **{"MAE_gain_vs_"+b:float((errors[b]-errors[v]).mean()) for b in BASES}))
    with (out/"test_summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(out/"test_predictions.npz",labels=y,ids=ids,groups=g,**preds)
    atomic(out/"test_report.json",dict(status="complete",protocol=PROTOCOL,n_test=len(y),
        n_test_groups=len(np.unique(g)),results=results,contrasts=contrasts,paper=t3.PAPER,
        limitations=lock["limitations"]))
    for r in rows: print(r["variant"],r["MAE_exact"],r["MAE_gain_vs_v34a"],flush=True)
    print("V11_TEST_COMPLETE",out.resolve(),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    q=sub.add_parser("prepare")
    q.add_argument("--runs",default="audit_outputs")
    q.add_argument("--screen",required=True)
    q.add_argument("--prior-v4",required=True)
    q.add_argument("--data",required=True)
    q.add_argument("--bert-path",required=True)
    q.add_argument("--out",required=True)
    for mode in ("replay","score"):
        q=sub.add_parser(mode)
        q.add_argument("--out",required=True)
        q.add_argument("--job",choices=JOBS,required=True)
        q.add_argument("--device",type=int,required=True)
    q=sub.add_parser("release")
    q.add_argument("--out",required=True)
    q.add_argument("--release-test",action="store_true",required=True)
    q=sub.add_parser("merge")
    q.add_argument("--out",required=True)
    args=p.parse_args()
    {"prepare":prepare,"replay":replay,"release":release,"score":score,"merge":merge}[args.mode](args)


if __name__=="__main__":
    main()

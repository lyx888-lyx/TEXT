"""MOSI three-seed loss comparison: v30 / v32 / v54.

Lock nine completed runs, reuse five already scored Test predictions, and
evaluate only four new checkpoints. No retraining, no checkpoint search,
no explanation stress tests, no MOSEI. Trusted local checkpoints only.
"""
import argparse
import csv
import math
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import TEXT_test_v3 as t3
import TEXT_train_v3 as tr3
import TEXT_train_v5 as tr5
from TEXT_valid_audit import seed_all, sha256, metric_dict
from core.metric import MetricsTop

SEEDS=(18,1111,1112)
CELLS=("v30","v32","v54")
ALL=tuple(f"{v}_seed{s}" for s in SEEDS for v in CELLS)
JOBS=("v54_seed1111","v30_seed1112","v32_seed1112","v54_seed1112")
REUSE=tuple(k for k in ALL if k not in JOBS)
PROTOCOL="MOSI three-seed exploratory loss comparison; fixed best Valid MAE"
INFERENCE="eval; deterministic no-drop; original training batch size; fixed order"
require=t3.require
read=t3.read_json
atomic=tr3.atomic_json

def preflight(args,key,dh,bh):
    v,s=key.split("_seed")
    seed=int(s)
    run=Path(args.runs)/f"{'v5' if v=='v54' else 'v3'}_mosi_{v}_seed{seed}"
    cfg=read(run/"config.json")
    report=read(run/"report.json")
    progress=read(run/"progress.json")
    require(report["status"]=="complete" and report["config"]==cfg,f"Incomplete/config mismatch: {run}")
    require(cfg["variant"]==v and cfg["dataset"]=="mosi" and cfg["seed"]==seed
            and cfg["epochs"]==200 and cfg["batch_size"]==64 and cfg["depth"]==3
            and cfg["num_experts"]==5 and cfg["top_k"]==3 and cfg["capacity_factor"]==1.,
            f"Configuration mismatch: {run}")
    expected=tr5.VARIANTS[v] if v=="v54" else tr3.VARIANTS[v]
    require((cfg["alignment"],cfg["loss"],cfg["clue_drop_probability"])==expected,
            f"Variant mismatch: {run}")
    require(cfg["protocol"]=="train only; validation only; no test scoring"
            and cfg["valid_routing"]=="deterministic no-drop, fixed sample order"
            and cfg["primary_selection"]=="minimum unrounded Valid MAE; earliest tie",
            f"Protocol mismatch: {run}")
    require(cfg["data_sha256"]==dh and cfg["bert_config_sha256"]==bh,"Fingerprint mismatch")
    with (run/"history.csv").open(newline="") as f:
        hist=list(csv.DictReader(f))
    require([int(r["epoch"]) for r in hist]==list(range(1,201))
            and progress["completed_epochs"]==200 and report["last_epoch"]["epoch"]==200,
            f"Incomplete training: {run}")
    require(all(math.isfinite(float(r["MAE_exact"])) for r in hist),"Nonfinite history")
    best=min(hist,key=lambda r:(float(r["MAE_exact"]),int(r["epoch"])))
    epoch=int(best["epoch"])
    require(epoch==report["best_mae"]["epoch"]==progress["best_mae"]["epoch"],"Best epoch mismatch")
    t3.metric_match(best,report["best_mae"],1e-8)
    t3.metric_match(progress["best_mae"],report["best_mae"],1e-8)
    ck=run/"best_mae.pth"
    vp=run/"best_mae_valid.npz"
    require(ck.is_file(),f"Required checkpoint missing: {ck}")
    with np.load(vp,allow_pickle=False) as z:
        pred=z["pred"].reshape(-1)
        labels=z["labels"].reshape(-1)
        require(len(pred)==len(labels)==len(z["ids"])==len(z["groups"])==229
                and len(np.unique(z["ids"]))==229 and np.isfinite(pred).all()
                and np.isfinite(labels).all(),"Invalid Valid samples")
        t3.metric_match(metric_dict(MetricsTop().getMetics("mosi"),pred,labels),
                        report["best_mae"],1e-8)
    return dict(variant=v,config=cfg,run=str(run.resolve()),checkpoint=str(ck.resolve()),
                checkpoint_sha256=sha256(ck),valid_npz=str(vp.resolve()),valid_npz_sha256=sha256(vp),
                selected_epoch=epoch,valid_metrics=report["best_mae"])


def binding(old,new):
    for k in ("variant","config","checkpoint_sha256","valid_npz_sha256","selected_epoch"):
        require(old[k]==new[k],f"Prior checkpoint binding mismatch: {new['variant']} {k}")
    t3.metric_match(old["valid_metrics"],new["valid_metrics"],1e-8)


def prior_results(paths,items):
    """Read only the required five old results, not retired checkpoints."""
    metric=MetricsTop().getMetics("mosi")
    arrays={}
    results={}
    ref=None
    for tag in ("v4","v5"):
        root=Path(paths[tag])
        lock=read(root/"locked_manifest.json")
        report=read(root/"test_report.json")
        require(report["status"]=="complete" and report["n_test"]==686,"Incomplete prior result")
        if tag=="v4":
            require(lock["inference"]==INFERENCE and tuple(report["seeds"])==(18,1111),"V4 protocol mismatch")
            keys=tuple(k for k in REUSE if not k.startswith("v54"))
        else:
            require(lock["protocol"]=="MOSI V5 exploratory Test; seed18; fixed best Valid MAE; deterministic no-drop",
                    "V5 protocol mismatch")
            keys=("v54_seed18",)
        with np.load(root/"test_predictions.npz",allow_pickle=False) as z:
            sample=tuple(z[k] for k in ("labels","ids","groups"))
            y,ids,g=sample
            require(y.shape==(686,) and len(ids)==len(g)==686 and len(np.unique(ids))==686
                    and np.isfinite(y).all(),"Invalid prior Test samples")
            if ref is None: ref=sample
            require(all(np.array_equal(a,b) for a,b in zip(ref,sample)),"Prior Test samples differ")
            for key in keys:
                name=key if tag=="v4" else "v54"
                binding(lock["items"][name],items[key])
                r=report["results"][name]
                require(r["epoch"]==items[key]["selected_epoch"],"Prior epoch mismatch")
                t3.metric_match(r["valid"],items[key]["valid_metrics"],1e-8)
                if tag=="v4":
                    p=z[key].reshape(-1)
                    m=r["test"]
                else:
                    p=z["v54_clean"].reshape(-1)
                    m=r["metrics"]["clean"]
                require(p.shape==y.shape and np.isfinite(p).all(),"Invalid prior prediction")
                t3.metric_match(metric_dict(metric,p,y),m,1e-8)
                arrays[key]=p
                results[key]=dict(epoch=r["epoch"],valid=r["valid"],test=m,source=tag+" reused")
    require(set(arrays)==set(REUSE),"Missing reused results")
    return ref,arrays,results


def prepare(args):
    dh=sha256(args.data)
    bh=sha256(Path(args.bert_path)/"config.json")
    items={key:preflight(args,key,dh,bh) for key in ALL}
    base=items[ALL[0]]["config"]
    keys=tuple(k for k in t3.MATCH if k!="seed")+("trainable_parameters",)
    ref=None
    for item in items.values():
        require(all(item["config"][k]==base[k] for k in keys),"Unmatched training configuration")
        with np.load(item["valid_npz"],allow_pickle=False) as z:
            sample=tuple(z[k] for k in ("labels","ids","groups"))
            if ref is None: ref=sample
            require(all(np.array_equal(a,b) for a,b in zip(ref,sample)),"Unmatched Valid samples")
    paths=dict(v4=str(Path(args.prior_v4).resolve()),v5=str(Path(args.prior_v5).resolve()))
    hashes={tag:{n:sha256(Path(path)/n) for n in
                 ("locked_manifest.json","test_report.json","test_predictions.npz")}
            for tag,path in paths.items()}
    prior_results(paths,items)
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    (out/"jobs").mkdir()
    atomic(out/"locked_manifest.json",dict(protocol=PROTOCOL,inference=INFERENCE,jobs=JOBS,reuse=REUSE,
        items=items,prior=paths,prior_hashes=hashes,
        git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        data=str(Path(args.data).resolve()),data_sha256=dh,bert_path=str(Path(args.bert_path).resolve()),
        bert_config_sha256=bh,limitations=[
        "MOSI Test previously inspected; exploratory comparison, not pristine final holdout.",
        "Three seeds on same Test samples; no independent dataset generalization claim.",
        "Video-group bootstrap conditional on these trained seeds; no multiple-comparison adjustment.",
        "Paper comparison descriptive, because evaluation protocols may differ."]))
    print("V54_PREPARE_COMPLETE",out.resolve(),flush=True)


def get_lock(out):
    lock=read(out/"locked_manifest.json")
    require(lock["protocol"]==PROTOCOL and lock["inference"]==INFERENCE
            and tuple(lock["jobs"])==JOBS and tuple(lock["reuse"])==REUSE
            and set(lock["items"])==set(ALL),"Manifest mismatch")
    require(subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()==lock["git_commit"],"Git changed")
    require(sha256(lock["data"])==lock["data_sha256"],"Dataset changed")
    require(sha256(Path(lock["bert_path"])/"config.json")==lock["bert_config_sha256"],"BERT config changed")
    return lock


def worker(args):
    out=Path(args.out)
    lock=get_lock(out)
    item=lock["items"][args.job]
    cfg=item["config"]
    dest=out/"jobs"/args.job
    dest.mkdir(exist_ok=False)
    a=SimpleNamespace(data=lock["data"],bert_path=lock["bert_path"],
                      device_obj=torch.device(f"cuda:{args.device}" if args.device>=0 else "cpu"))
    ma=t3.model_args(cfg,a)
    seed_all(ma.seed)
    require(sha256(item["checkpoint"])==item["checkpoint_sha256"],"Checkpoint changed")
    ck=torch.load(item["checkpoint"],map_location="cpu")
    require(ck["config"]==cfg and ck["epoch"]==item["selected_epoch"]
            and ck["epoch_semantics"]=="actual completed epoch","Checkpoint metadata mismatch")
    t3.metric_match(ck["metrics"],item["valid_metrics"],1e-8)
    model=tr5.TEXTV5(ma,cfg["alignment"]) if item["variant"]=="v54" else tr3.TEXTV3(ma,cfg["alignment"])
    model.load_state_dict(ck["state_dict"],strict=True)
    del ck
    require(sum(p.numel() for p in model.parameters() if p.requires_grad)==cfg["trainable_parameters"],"Parameter mismatch")
    model.to(a.device_obj).eval().requires_grad_(False)
    metric=MetricsTop().getMetics("mosi")
    valid,vy,vids,vg=tr3.load_split(ma,"valid")
    require(len(vy)==229 and sha256(item["valid_npz"])==item["valid_npz_sha256"],"Valid binding mismatch")
    vm,vp,_=tr3.evaluate(model,valid,vy,ma,metric)
    with np.load(item["valid_npz"],allow_pickle=False) as z:
        require(np.array_equal(vids,z["ids"]) and np.array_equal(vy.numpy(),z["labels"])
                and np.array_equal(vg,z["groups"]),"Valid samples mismatch")
        diff=np.abs(vp-z["pred"].reshape(-1))
    replay=dict(max_abs=float(diff.max()),mean_abs=float(diff.mean()),metrics=vm)
    require(replay["max_abs"]<=.002 and replay["mean_abs"]<=.0002
            and abs(vm["MAE_exact"]-item["valid_metrics"]["MAE_exact"])<=.0002,"Valid replay failed")
    atomic(dest/"validation_replay.json",replay)
    print("VALID_REPLAY_PASS",args.job,replay["max_abs"],flush=True)
    del valid
    train,ty,tids,tg=tr3.load_split(ma,"train")
    require(len(ty)==1284,"Train size mismatch")
    del train,ty
    test,y,ids,groups=t3.load_test(ma)
    require(not set(groups)&(set(tg)|set(vg)) and not set(ids)&(set(tids)|set(vids)),"Split overlap")
    m,p,_=tr3.evaluate(model,test,y,ma,metric)
    np.savez_compressed(dest/"predictions.npz",pred=p,labels=y.numpy(),ids=ids,groups=groups)
    atomic(dest/"report.json",dict(status="complete",job=args.job,protocol=PROTOCOL,
        manifest_sha256=sha256(out/"locked_manifest.json"),checkpoint_sha256=item["checkpoint_sha256"],
        epoch=item["selected_epoch"],valid=item["valid_metrics"],test=m,replay=replay,
        predictions_sha256=sha256(dest/"predictions.npz"),torch_version=str(torch.__version__),
        device=str(a.device_obj)))
    print(f"V54_JOB_COMPLETE {args.job} MAE={m['MAE_exact']:.6f} Corr={m['Corr']:.4f}",flush=True)


def merge(args):
    out=Path(args.out)
    lock=get_lock(out)
    require(not (out/"test_report.json").exists(),"Already merged")
    for tag,path in lock["prior"].items():
        for n,h in lock["prior_hashes"][tag].items():
            require(sha256(Path(path)/n)==h,f"Prior changed: {tag}/{n}")
    (labels,ids,groups),arrays,results=prior_results(lock["prior"],lock["items"])
    metric=MetricsTop().getMetics("mosi")
    for key in JOBS:
        item=lock["items"][key]
        dest=out/"jobs"/key
        r=read(dest/"report.json")
        require(r["status"]=="complete" and r["job"]==key and r["protocol"]==PROTOCOL
                and r["manifest_sha256"]==sha256(out/"locked_manifest.json")
                and r["checkpoint_sha256"]==item["checkpoint_sha256"]
                and r["epoch"]==item["selected_epoch"],"Worker binding mismatch")
        require(r["replay"]["max_abs"]<=.002 and r["replay"]["mean_abs"]<=.0002,"Replay mismatch")
        t3.metric_match(r["valid"],item["valid_metrics"],1e-8)
        require(sha256(dest/"predictions.npz")==r["predictions_sha256"],"Prediction changed")
        with np.load(dest/"predictions.npz",allow_pickle=False) as z:
            require(all(np.array_equal(a,z[k]) for a,k in zip((labels,ids,groups),("labels","ids","groups"))),
                    "Test samples mismatch")
            p=z["pred"].reshape(-1)
        require(p.shape==labels.shape and np.isfinite(p).all(),"Invalid new prediction")
        t3.metric_match(metric_dict(metric,p,labels),r["test"],1e-8)
        arrays[key]=p
        results[key]=dict(epoch=r["epoch"],valid=r["valid"],test=r["test"],source="new")
    def err(key): return np.abs(arrays[key].astype(np.float64)-labels)
    rows=[]
    for s in SEEDS:
        for v in CELLS:
            key=f"{v}_seed{s}"
            r=results[key]
            row=dict(seed=s,variant=v,epoch=r["epoch"],source=r["source"],
                     valid_MAE_exact=r["valid"]["MAE_exact"],**{k:r["test"][k] for k in t3.METRICS})
            for base in ("v30","v32"):
                delta=err(f"{base}_seed{s}")-err(key)
                row["MAE_gain_vs_"+base]=float(delta.mean())
                r["gain_vs_"+base]=t3.improvements(results[f"{base}_seed{s}"]["test"],r["test"])
                r["MAE_gain_ci_vs_"+base]=t3.group_bootstrap(delta,groups,s)
            rows.append(row)
    means=[]
    paired=[]
    for v in CELLS:
        row=dict(variant=v,n_seeds=len(SEEDS))
        for k in t3.METRICS:
            val=np.array([results[f"{v}_seed{s}"]["test"][k] for s in SEEDS])
            row[k+"_mean"]=float(val.mean())
            row[k+"_std"]=float(val.std(ddof=1))
        means.append(row)
        for base in ("v30","v32"):
            if base==v: continue
            deltas=np.stack([err(f"{base}_seed{s}")-err(f"{v}_seed{s}") for s in SEEDS])
            gains=deltas.mean(axis=1)
            p=dict(variant=v,baseline=base,mean_MAE_gain=float(gains.mean()),
                   std_MAE_gain=float(gains.std(ddof=1)),positive_gain_seeds=int((gains>0).sum()),
                   group_bootstrap_ci=t3.group_bootstrap(deltas.mean(axis=0),groups,18))
            p["seed_gains"]={str(s):float(g) for s,g in zip(SEEDS,gains)}
            p["mean_metric_gains"]={k:float(np.mean([
                t3.improvements(results[f"{base}_seed{s}"]["test"],results[f"{v}_seed{s}"]["test"])[k]
                for s in SEEDS])) for k in t3.METRICS}
            paired.append(p)
    def write(name,rows):
        with (out/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    write("test_by_seed.csv",rows)
    write("test_mean_std.csv",means)
    write("paired_mae_gains.csv",[
        dict(variant=p["variant"],baseline=p["baseline"],mean_MAE_gain=p["mean_MAE_gain"],
             std_MAE_gain=p["std_MAE_gain"],positive_gain_seeds=p["positive_gain_seeds"],
             ci_low=p["group_bootstrap_ci"][0],ci_high=p["group_bootstrap_ci"][1],
             **{f"gain_seed{s}":p["seed_gains"][str(s)] for s in SEEDS}) for p in paired])
    np.savez_compressed(out/"test_predictions.npz",labels=labels,ids=ids,groups=groups,**arrays)
    atomic(out/"test_report.json",dict(status="complete",protocol=PROTOCOL,seeds=SEEDS,
        n_test=len(labels),n_test_groups=len(np.unique(groups)),results=results,means=means,
        paired=paired,paper=t3.PAPER,limitations=lock["limitations"]))
    print("variant   MAE mean +/- std     Corr mean    Non0 Acc2 mean")
    for r in means:
        print(f"{r['variant']:8s} {r['MAE_exact_mean']:.6f} +/- {r['MAE_exact_std']:.6f}   "
              f"{r['Corr_mean']:.4f}        {r['Non0_acc_2_mean']:.4f}")
    print("V54_MULTISEED_TEST_COMPLETE",out.resolve(),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    q=sub.add_parser("prepare")
    q.add_argument("--runs",default="audit_outputs")
    q.add_argument("--prior-v4",required=True)
    q.add_argument("--prior-v5",required=True)
    q.add_argument("--data",required=True)
    q.add_argument("--bert-path",required=True)
    q.add_argument("--out",required=True)
    q.add_argument("--release-test",action="store_true",required=True)
    q=sub.add_parser("worker")
    q.add_argument("--out",required=True)
    q.add_argument("--job",choices=JOBS,required=True)
    q.add_argument("--device",type=int,required=True)
    q=sub.add_parser("merge")
    q.add_argument("--out",required=True)
    args=p.parse_args()
    {"prepare":prepare,"worker":worker,"merge":merge}[args.mode](args)


if __name__=="__main__":
    main()

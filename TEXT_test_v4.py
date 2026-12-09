"""Parallel fixed-checkpoint MOSI exploratory evaluation, two-seed factorial.

prepare: lock all eight selected checkpoints, verify the three reused V3
         results against their original manifests and current checkpoint hashes.
worker:  replay one selected checkpoint on Valid, then score it on Test.
merge:   verify five worker outputs, align samples, recompute all metrics and
         aggregate paired gains. No training, no selection on Test.
Only use trusted local checkpoints and datasets.
"""
import argparse
import csv
import json
import math
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import TEXT_test_v3 as v3
from TEXT_train_v3 import evaluate, load_split, atomic_json
from TEXT_valid_audit import metric_dict, sha256
from core.metric import MetricsTop

CELLS = ("v30", "v32", "v34a", "v37")
SEEDS = (18, 1111)
REUSE = ("v30_seed18", "v32_seed18", "v34a_seed18")
JOBS = ("v37_seed18", "v30_seed1111", "v32_seed1111",
        "v34a_seed1111", "v37_seed1111")
REQUIRED = tuple(f"{v}_seed{s}" for s in SEEDS for v in CELLS)
PROTOCOL = "MOSI exploratory two-seed factorial; minimum Valid MAE checkpoint; deterministic no-drop"
INFERENCE = "eval; deterministic no-drop; original training batch size; fixed order"


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def read(path):
    return v3.read_json(Path(path))


def check_config(a, b):
    keys = tuple(k for k in v3.MATCH if k != "seed") + ("trainable_parameters",)
    require(all(a[k] == b[k] for k in keys), "Factorial configuration mismatch")


def check_binding(old, new):
    for k in ("variant", "checkpoint_sha256", "valid_npz_sha256", "selected_epoch", "config"):
        require(old[k] == new[k], f"Prior V3 binding mismatch {new['variant']}: {k}")
    v3.metric_match(old["valid_metrics"], new["valid_metrics"], 1e-8)


def prepare(args):
    items = {}
    original = v3.CANDIDATES
    try:
        v3.CANDIDATES = CELLS
        for seed in SEEDS:
            cfg = SimpleNamespace(runs=args.runs, data=args.data,
                                  bert_path=args.bert_path, seed=seed)
            manifest, _ = v3.preflight(cfg)
            for item in manifest:
                key = f"{item['variant']}_seed{seed}"
                if items:
                    check_config(next(iter(items.values()))["config"], item["config"])
                items[key] = item
    finally:
        v3.CANDIDATES = original
    require(set(items) == set(REQUIRED), "Incomplete factorial manifest")
    old = Path(args.prior).resolve()
    old_lock = read(old/"locked_manifest.json")
    old_report = read(old/"test_report.json")
    old_replay = read(old/"validation_replay.json")
    require(old_lock["test_authorized"] and old_report["status"] == "complete"
            and old_lock["inference"] == INFERENCE and old_report["n_test"] == 686,
            "Prior release protocol mismatch")
    old_items = {m["variant"]:m for m in old_lock["candidates"]}
    for key in REUSE:
        item = items[key]
        name = item["variant"]
        check_binding(old_items[name], item)
        r = old_report["results"][name]
        require(r["epoch"] == item["selected_epoch"], "Prior selected epoch mismatch")
        v3.metric_match(r["valid"], item["valid_metrics"], 1e-8)
        require(old_replay[name]["max_abs"] <= .002 and old_replay[name]["mean_abs"] <= .0002,
                "Prior validation replay mismatch")
    with np.load(old/"test_predictions.npz", allow_pickle=False) as z:
        labels = z["labels"].reshape(-1)
        ids, groups = z["ids"], z["groups"]
        require(len(labels)==len(ids)==len(groups)==686 and len(np.unique(ids))==686,
                "Prior sample binding invalid")
        require(np.isfinite(labels).all(), "Prior labels nonfinite")
        metric = MetricsTop().getMetics("mosi")
        for key in REUSE:
            name=items[key]["variant"]
            pred=z[name].reshape(-1)
            require(pred.shape==labels.shape and np.isfinite(pred).all(), "Invalid reused predictions")
            v3.metric_match(metric_dict(metric,pred,labels),old_report["results"][name]["test"],1e-8)
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    (out/"jobs").mkdir()
    prior_hashes={n:sha256(old/n) for n in ("locked_manifest.json","test_report.json",
                                          "validation_replay.json","test_predictions.npz")}
    lock=dict(protocol=PROTOCOL,inference=INFERENCE,items=items,jobs=JOBS,reuse=REUSE,
              git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
              data=str(Path(args.data).resolve()),data_sha256=sha256(args.data),
              bert_path=str(Path(args.bert_path).resolve()),
              bert_config_sha256=sha256(Path(args.bert_path)/"config.json"),
              prior=str(old),prior_hashes=prior_hashes,
              limitations=["MOSI Test was previously inspected; not a pristine final holdout.",
                           "Two training seeds; same test videos, not independent test datasets.",
                           "Bootstrap intervals are descriptive, not adjusted for research selection.",
                           "Prior checkpoint binding checked; three previous test predictions reused."])
    atomic_json(out/"locked_manifest.json",lock)
    print("V4_PREPARE_COMPLETE",out.resolve(),flush=True)


def lock_read(out):
    lock=read(out/"locked_manifest.json")
    require(lock["protocol"]==PROTOCOL and lock["inference"]==INFERENCE
            and tuple(lock["jobs"])==JOBS and tuple(lock["reuse"])==REUSE
            and set(lock["items"])==set(REQUIRED),"Unexpected release manifest")
    require(subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()==lock["git_commit"],
            "Git commit changed after preparation")
    require(sha256(lock["data"])==lock["data_sha256"],"Dataset changed after preparation")
    require(sha256(Path(lock["bert_path"])/"config.json")==lock["bert_config_sha256"],
            "BERT config changed")
    return lock


def worker(args):
    out=Path(args.out)
    lock=lock_read(out)
    item=lock["items"][args.job]
    dest=out/"jobs"/args.job
    require(not dest.exists(),f"Job directory already exists: {dest}")
    dest.mkdir()
    a=SimpleNamespace(data=lock["data"],bert_path=lock["bert_path"],
                      device_obj=torch.device(f"cuda:{args.device}" if args.device>=0 else "cpu"))
    model,ma=v3.restore(item,a)
    metric=MetricsTop().getMetics("mosi")
    valid,vy,vids,vg=load_split(ma,"valid")
    require(len(vy)==229,"Unexpected validation size")
    require(sha256(item["valid_npz"])==item["valid_npz_sha256"],"Valid NPZ changed")
    with np.load(item["valid_npz"],allow_pickle=False) as z:
        require(np.array_equal(vids,z["ids"]) and np.array_equal(vy.numpy(),z["labels"])
                and np.array_equal(vg,z["groups"]),"Validation sample mismatch")
        saved=z["pred"].reshape(-1)
    vm,vp,_=evaluate(model,valid,vy,ma,metric)
    require(saved.shape==vp.shape and np.isfinite(saved).all(),"Invalid saved Valid predictions")
    diff=np.abs(vp-saved)
    max_diff,mean_diff=float(diff.max()),float(diff.mean())
    require(max_diff<=.002 and mean_diff<=.0002
            and abs(vm["MAE_exact"]-item["valid_metrics"]["MAE_exact"])<=.0002,
            f"Validation replay failed: {max_diff}, {mean_diff}")
    replay=dict(max_abs=max_diff,mean_abs=mean_diff,metrics=vm)
    atomic_json(dest/"validation_replay.json",replay)
    print("VALID_REPLAY_PASS",args.job,max_diff,flush=True)
    del valid
    train,ty,tids,tg=load_split(ma,"train")
    require(len(ty)==1284,"Unexpected training size")
    del train,ty
    test,y,ids,groups=v3.load_test(ma)
    require(not set(groups)&(set(tg)|set(vg)) and not set(ids)&(set(tids)|set(vids)),
            "Train/valid/test overlap")
    metrics,pred,_=evaluate(model,test,y,ma,metric)
    np.savez_compressed(dest/"predictions.npz",pred=pred,labels=y.numpy(),ids=ids,groups=groups)
    atomic_json(dest/"report.json",dict(status="complete",job=args.job,protocol=PROTOCOL,
                manifest_sha256=sha256(out/"locked_manifest.json"),
                checkpoint_sha256=item["checkpoint_sha256"],epoch=item["selected_epoch"],
                valid=item["valid_metrics"],test=metrics,device=str(a.device_obj),
                torch_version=str(torch.__version__),replay=replay,
                predictions_sha256=sha256(dest/"predictions.npz")))
    print(f"V4_JOB_COMPLETE {args.job} MAE={metrics['MAE_exact']:.6f} "
          f"Corr={metrics['Corr']:.4f} Non0Acc2={metrics['Non0_acc_2']:.4f}",flush=True)


def merge(args):
    out=Path(args.out)
    lock=lock_read(out)
    require(not (out/"test_report.json").exists(),"Already merged")
    old=Path(lock["prior"])
    for name,digest in lock["prior_hashes"].items():
        require(sha256(old/name)==digest,f"Prior result changed: {name}")
    prior_report=read(old/"test_report.json")
    arrays={}
    results={}
    metric=MetricsTop().getMetics("mosi")
    with np.load(old/"test_predictions.npz",allow_pickle=False) as z:
        labels=z["labels"].reshape(-1)
        ids,groups=z["ids"],z["groups"]
        for key in REUSE:
            name=lock["items"][key]["variant"]
            arrays[key]=z[name].reshape(-1)
            r=prior_report["results"][name]
            results[key]=dict(epoch=r["epoch"],valid=r["valid"],test=r["test"],source="V3 reused")
    digest=sha256(out/"locked_manifest.json")
    for key in JOBS:
        item=lock["items"][key]
        path=out/"jobs"/key
        r=read(path/"report.json")
        require(r["status"]=="complete" and r["job"]==key and r["protocol"]==PROTOCOL
                and r["manifest_sha256"]==digest and r["checkpoint_sha256"]==item["checkpoint_sha256"]
                and r["epoch"]==item["selected_epoch"],f"Worker binding failed: {key}")
        require(r["replay"]["max_abs"]<=.002 and r["replay"]["mean_abs"]<=.0002,
                f"Replay failed: {key}")
        v3.metric_match(r["valid"],item["valid_metrics"],1e-8)
        require(sha256(path/"predictions.npz")==r["predictions_sha256"],"Worker predictions changed")
        with np.load(path/"predictions.npz",allow_pickle=False) as z:
            require(np.array_equal(ids,z["ids"]) and np.array_equal(groups,z["groups"])
                    and np.array_equal(labels,z["labels"]),f"Test sample mismatch: {key}")
            arrays[key]=z["pred"].reshape(-1)
        results[key]=dict(epoch=r["epoch"],valid=r["valid"],test=r["test"],source="V4 newly scored")
    rows=[]
    effects=[]
    for s in SEEDS:
        base=results[f"v30_seed{s}"]["test"]
        base_error=np.abs(arrays[f"v30_seed{s}"]-labels)
        for v in CELLS:
            key=f"{v}_seed{s}"
            pred=arrays[key]
            require(pred.shape==labels.shape and np.isfinite(pred).all(),f"Invalid predictions: {key}")
            r=results[key]
            v3.metric_match(metric_dict(metric,pred,labels),r["test"],1e-8)
            r["improvement_vs_v30"]=v3.improvements(base,r["test"])
            r["improvement_vs_paper"]=v3.improvements(v3.PAPER,r["test"])
            delta=base_error-np.abs(pred-labels)
            r["mae_gain_group_bootstrap_95ci"]=v3.group_bootstrap(delta,groups,s)
            r["subgroups"]={}
            for name,mask in dict(negative=labels<0,neutral=labels==0,positive=labels>0,
                                  weak=np.abs(labels)<=.5,medium=(np.abs(labels)>.5)&(np.abs(labels)<2),
                                  strong=np.abs(labels)>=2).items():
                if mask.any():
                    r["subgroups"][name]=dict(n=int(mask.sum()),mae=float(np.abs(pred[mask]-labels[mask]).mean()),
                                               gain_vs_v30=float(delta[mask].mean()))
            rows.append(dict(seed=s,variant=v,epoch=r["epoch"],valid_MAE_exact=r["valid"]["MAE_exact"],
                             **{k:r["test"][k] for k in v3.METRICS},
                             MAE_gain_vs_v30=r["improvement_vs_v30"]["MAE_exact"]))
        a,b,c,d=[results[f"{v}_seed{s}"]["test"]["MAE_exact"] for v in CELLS]
        effects.append(dict(seed=s,hybrid_gain_original=a-b,reverse_gain_mse=a-c,
                            hybrid_gain_reverse=c-d,reverse_gain_hybrid=b-d,
                            combined_gain=a-d,interaction_gain=b+c-a-d))
    means=[]
    for v in CELLS:
        row=dict(variant=v)
        for k in v3.METRICS:
            values=np.array([results[f"{v}_seed{s}"]["test"][k] for s in SEEDS])
            row[k+"_mean"]=float(values.mean())
            row[k+"_std"]=float(values.std(ddof=1))
        gain=np.array([results[f"{v}_seed{s}"]["improvement_vs_v30"]["MAE_exact"] for s in SEEDS])
        row["MAE_gain_mean"]=float(gain.mean())
        row["positive_gain_seeds"]=int((gain>0).sum())
        means.append(row)
    def write_csv(name,data):
        with (out/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    write_csv("test_by_seed.csv",rows)
    write_csv("test_mean_std.csv",means)
    write_csv("test_factorial_effects.csv",effects)
    np.savez_compressed(out/"test_predictions.npz",labels=labels,ids=ids,groups=groups,**arrays)
    atomic_json(out/"test_report.json",dict(status="complete",protocol=PROTOCOL,seeds=SEEDS,
                n_test=len(labels),n_test_groups=len(np.unique(groups)),results=results,
                means=means,effects=effects,paper=v3.PAPER,limitations=lock["limitations"]))
    print("variant   MAE mean +/- std      Corr mean   Non0 Acc2 mean")
    for r in means:
        print(f"{r['variant']:8s} {r['MAE_exact_mean']:.6f} +/- {r['MAE_exact_std']:.6f}  "
              f"{r['Corr_mean']:.4f}      {r['Non0_acc_2_mean']:.4f}")
    print("V4_TEST_COMPLETE",out.resolve(),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    q=sub.add_parser("prepare")
    q.add_argument("--runs",default="audit_outputs")
    q.add_argument("--prior",required=True)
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

"""MOSI V5 fixed checkpoint clean and explanation-stress test.

Prepare locks five checkpoints before any new Test scoring. Workers replay
Valid, then score clean/blank/five fixed cross-video explanation swaps.
Merge checks sample identity, donor identity, and recomputes metrics.
Exploratory Test only; no training or Test-based checkpoint selection.
"""
import argparse
import csv
import json
import math
import pickle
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

JOBS=("v51","v52","v53","v54","v34a")
CONDITIONS=("clean","blank_0",*(f"swap_{i}" for i in range(5)))
PROTOCOL="MOSI V5 exploratory Test; seed18; fixed best Valid MAE; deterministic no-drop"
INFERENCE="eval; deterministic no-drop; original training batch size; fixed order"
SEED=18
require=t3.require
read=t3.read_json


def preflight(args,name):
    run=Path(args.runs)/f"{'v3' if name=='v34a' else 'v5'}_mosi_{name}_seed18"
    cfg=read(run/"config.json")
    report=read(run/"report.json")
    progress=read(run/"progress.json")
    require(report["status"]=="complete" and report["config"]==cfg,f"Incomplete/config mismatch {run}")
    require(cfg["variant"]==name and cfg["dataset"]=="mosi" and cfg["seed"]==18
            and cfg["epochs"]==200 and cfg["batch_size"]==64 and cfg["depth"]==3
            and cfg["num_experts"]==5 and cfg["top_k"]==3 and cfg["capacity_factor"]==1.0,
            f"Unexpected run configuration {run}")
    require(cfg["protocol"]=="train only; validation only; no test scoring"
            and cfg["valid_routing"]=="deterministic no-drop, fixed sample order"
            and cfg["primary_selection"]=="minimum unrounded Valid MAE; earliest tie",
            "Selection/inference protocol mismatch")
    expected=tr3.VARIANTS[name] if name=="v34a" else tr5.VARIANTS[name]
    require((cfg["alignment"],cfg["loss"],cfg["clue_drop_probability"])==expected,"Variant mismatch")
    with (run/"history.csv").open(newline="") as f:
        hist=list(csv.DictReader(f))
    require([int(r["epoch"]) for r in hist]==list(range(1,201))
            and progress["completed_epochs"]==200 and report["last_epoch"]["epoch"]==200,
            f"Incomplete training {run}")
    require(all(math.isfinite(float(r["MAE_exact"])) for r in hist),"Nonfinite history")
    best=min(hist,key=lambda r:(float(r["MAE_exact"]),int(r["epoch"])))
    epoch=int(best["epoch"])
    require(epoch==report["best_mae"]["epoch"]==progress["best_mae"]["epoch"],"Best epoch mismatch")
    t3.metric_match(best,report["best_mae"],1e-8)
    t3.metric_match(progress["best_mae"],report["best_mae"],1e-8)
    ck=run/"best_mae.pth"
    valid=run/"best_mae_valid.npz"
    stress=(Path(args.baseline_stress) if name=="v34a" else run)
    sr=read(stress/"valid_stress.json")
    with np.load(valid,allow_pickle=False) as a, np.load(stress/"valid_stress.npz",allow_pickle=False) as b:
        require(all(np.array_equal(a[k],b[k]) for k in ("ids","labels","groups")),"Valid stress sample mismatch")
        require(np.max(np.abs(a["pred"].reshape(-1)-b["clean"].reshape(-1)))<=.002,"Valid stress replay mismatch")
        require(abs(sr["metrics"]["clean"]["MAE_exact"]-report["best_mae"]["MAE_exact"])<=.0002,"Valid stress MAE mismatch")
    return dict(variant=name,config=cfg,run=str(run.resolve()),checkpoint=str(ck.resolve()),
                checkpoint_sha256=sha256(ck),valid_npz=str(valid.resolve()),valid_npz_sha256=sha256(valid),
                selected_epoch=epoch,valid_metrics=report["best_mae"],
                valid_stress=str(stress.resolve()),valid_stress_sha256=sha256(stress/"valid_stress.npz"),
                valid_stress_report_sha256=sha256(stress/"valid_stress.json"))


def prepare(args):
    items={n:preflight(args,n) for n in JOBS}
    base=items["v34a"]["config"]
    dh=sha256(args.data)
    bh=sha256(Path(args.bert_path)/"config.json")
    for item in items.values():
        cfg=item["config"]
        require(all(cfg[k]==base[k] for k in (*t3.MATCH,"trainable_parameters")),"Unmatched configuration")
        require(cfg["data_sha256"]==dh and cfg["bert_config_sha256"]==bh,"Data/BERT fingerprint mismatch")
    prior=Path(args.prior).resolve()
    pl=read(prior/"locked_manifest.json")
    pr=read(prior/"test_report.json")
    require(pl["test_authorized"] and pl["inference"]==INFERENCE
            and pr["status"]=="complete" and pr["n_test"]==686,"Prior test protocol mismatch")
    old={i["variant"]:i for i in pl["candidates"]}
    for n in ("v30","v32","v34a"):
        require(old[n]["config"]["seed"]==18 and old[n]["config"]["data_sha256"]==dh,"Prior data/seed mismatch")
        require(all(old[n]["config"][k]==base[k] for k in t3.MATCH),"Prior configuration mismatch")
    for k in ("checkpoint_sha256","valid_npz_sha256","config","selected_epoch"):
        require(old["v34a"][k]==items["v34a"][k],f"V34a prior binding mismatch {k}")
    metric=MetricsTop().getMetics("mosi")
    with np.load(prior/"test_predictions.npz",allow_pickle=False) as z:
        y=z["labels"].reshape(-1)
        require(len(y)==len(z["ids"])==len(z["groups"])==686 and len(np.unique(z["ids"]))==686,"Invalid prior samples")
        for n in ("v30","v32","v34a"):
            p=z[n].reshape(-1)
            require(p.shape==y.shape and np.isfinite(p).all() and np.isfinite(y).all(),"Invalid prior prediction")
            t3.metric_match(metric_dict(metric,p,y),pr["results"][n]["test"],1e-8)
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    (out/"jobs").mkdir()
    lock=dict(protocol=PROTOCOL,jobs=JOBS,conditions=CONDITIONS,items=items,
              git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
              data=str(Path(args.data).resolve()),data_sha256=dh,
              bert_path=str(Path(args.bert_path).resolve()),bert_config_sha256=bh,
              prior=str(prior),prior_hashes={n:sha256(prior/n) for n in
                   ("locked_manifest.json","test_report.json","test_predictions.npz")},
              limitations=["MOSI Test already inspected; exploratory only.",
                           "One training seed; bootstrap covers video sampling, not seed variability.",
                           "Cross-video mismatch is a proxy, not verified explanation error.",
                           "Reduced sensitivity may reflect ignoring explanations.",
                           "Paper metrics are descriptive comparisons under a different protocol."])
    tr3.atomic_json(out/"locked_manifest.json",lock)
    print("V5_PREPARE_COMPLETE",out.resolve(),flush=True)


def get_lock(out):
    lock=read(out/"locked_manifest.json")
    require(lock["protocol"]==PROTOCOL and tuple(lock["jobs"])==JOBS
            and tuple(lock["conditions"])==CONDITIONS,"Unexpected manifest")
    require(subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()==lock["git_commit"],"Git commit changed")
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
    ma.variant=args.job
    seed_all(SEED)
    require(sha256(item["checkpoint"])==item["checkpoint_sha256"],"Checkpoint changed")
    ck=torch.load(item["checkpoint"],map_location="cpu")
    require(ck["config"]==cfg and ck["epoch"]==item["selected_epoch"]
            and ck["epoch_semantics"]=="actual completed epoch","Checkpoint metadata mismatch")
    t3.metric_match(ck["metrics"],item["valid_metrics"],1e-8)
    model=tr5.ORIGINAL_MODEL(ma,"reverse") if args.job=="v34a" else tr5.TEXTV5(ma,cfg["alignment"])
    model.load_state_dict(ck["state_dict"],strict=True)
    del ck
    require(sum(p.numel() for p in model.parameters() if p.requires_grad)==cfg["trainable_parameters"],"Parameter mismatch")
    model.to(a.device_obj).eval().requires_grad_(False)
    # Reuse exactly the V5 batch constructor and V3 deterministic evaluation.
    tr3.make_batch=tr5.make_batch
    metric=MetricsTop().getMetics("mosi")
    valid,vy,vids,vg=tr5.load_split(ma,"valid")
    require(len(vy)==229 and sha256(item["valid_npz"])==item["valid_npz_sha256"],"Valid binding mismatch")
    vm,vp,_=tr3.evaluate(model,valid,vy,ma,metric)
    with np.load(item["valid_npz"],allow_pickle=False) as z:
        require(np.array_equal(vids,z["ids"]) and np.array_equal(vy.numpy(),z["labels"])
                and np.array_equal(vg,z["groups"]),"Valid samples mismatch")
        diff=np.abs(vp-z["pred"].reshape(-1))
    replay=dict(max_abs=float(diff.max()),mean_abs=float(diff.mean()),metrics=vm)
    require(replay["max_abs"]<=.002 and replay["mean_abs"]<=.0002
            and abs(vm["MAE_exact"]-item["valid_metrics"]["MAE_exact"])<=.0002,"Valid replay failed")
    if args.job=="v52":
        audit=read(Path(item["run"])/"frame_mask_audit.json")
        for key in ("valid_audio","valid_visual"):
            require(audit[key]==tr5.MASK_AUDIT[key],f"Valid frame mask audit mismatch: {key}")
    tr3.atomic_json(dest/"validation_replay.json",replay)
    print("VALID_REPLAY_PASS",args.job,replay["max_abs"],flush=True)
    del valid
    train,ty,tids,tg=tr5.ORIGINAL_LOAD(ma,"train")
    require(len(ty)==1284,"Train size mismatch")
    del train,ty
    test,y,ids,groups=t3.load_test(ma)
    require(not set(groups)&(set(tg)|set(vg)) and not set(ids)&(set(tids)|set(vids)),"Split overlap")
    mask_audit={}
    if args.job=="v52":
        with open(ma.data,"rb") as f:
            raw=pickle.load(f)["test"]
        for n,k,lk in (("audio","audio","audio_lengths"),("visual","vision","vision_lengths")):
            mask,stats=tr5.conservative_mask(raw[k],raw.get(lk),test[n].numpy())
            test[n+"_mask"]=mask
            mask_audit[n]=stats
        del raw
    arrays=dict(labels=y.numpy(),ids=ids,groups=groups)
    metrics={}
    blank=tr3.blank_token(model)
    rng=np.random.default_rng(SEED+500000)
    for condition in CONDITIONS:
        changed=dict(test)
        if condition=="blank_0":
            for k in ("audio_clue","visual_clue"):
                changed[k]=blank.expand(len(y),-1,-1).clone()
        elif condition.startswith("swap"):
            rep=int(condition.split("_")[1])
            donor=tr5.choose_donors(groups,rng)
            require(donor is not None and np.all(groups!=groups[donor]),"Invalid cross-video donors")
            arrays[f"donor_{rep}"]=donor
            for k in ("audio_clue","visual_clue"):
                changed[k]=test[k][donor]
        m,p,_=tr3.evaluate(model,changed,y,ma,metric)
        arrays[condition]=p
        metrics[condition]=m
        print(f"TEST {args.job} {condition} MAE={m['MAE_exact']:.6f} Non0Acc2={m['Non0_acc_2']:.4f}",flush=True)
    np.savez_compressed(dest/"predictions.npz",**arrays)
    tr3.atomic_json(dest/"report.json",dict(status="complete",protocol=PROTOCOL,variant=args.job,
                  epoch=item["selected_epoch"],manifest_sha256=sha256(out/"locked_manifest.json"),
                  checkpoint_sha256=item["checkpoint_sha256"],predictions_sha256=sha256(dest/"predictions.npz"),
                  valid=item["valid_metrics"],replay=replay,metrics=metrics,frame_mask_audit=mask_audit,
                  device=str(a.device_obj),torch_version=str(torch.__version__)))
    print("V5_JOB_COMPLETE",args.job,flush=True)


def merge(args):
    out=Path(args.out)
    lock=get_lock(out)
    require(not (out/"test_report.json").exists(),"Already merged")
    prior=Path(lock["prior"])
    for n,h in lock["prior_hashes"].items():
        require(sha256(prior/n)==h,f"Prior changed: {n}")
    pr=read(prior/"test_report.json")
    with np.load(prior/"test_predictions.npz",allow_pickle=False) as z:
        labels=z["labels"].reshape(-1)
        ids,groups=z["ids"],z["groups"]
        clean_refs={n:z[n].reshape(-1) for n in ("v30","v32","v34a")}
    metric=MetricsTop().getMetics("mosi")
    manifest_hash=sha256(out/"locked_manifest.json")
    preds={}
    results={}
    donors=None
    for n in JOBS:
        dest=out/"jobs"/n
        r=read(dest/"report.json")
        item=lock["items"][n]
        require(r["status"]=="complete" and r["protocol"]==PROTOCOL and r["variant"]==n
                and r["manifest_sha256"]==manifest_hash and r["checkpoint_sha256"]==item["checkpoint_sha256"]
                and r["epoch"]==item["selected_epoch"],f"Worker binding failure {n}")
        require(r["replay"]["max_abs"]<=.002 and r["replay"]["mean_abs"]<=.0002,"Replay failure")
        t3.metric_match(r["valid"],item["valid_metrics"],1e-8)
        require(sha256(dest/"predictions.npz")==r["predictions_sha256"],"Prediction hash mismatch")
        with np.load(dest/"predictions.npz",allow_pickle=False) as z:
            require(np.array_equal(ids,z["ids"]) and np.array_equal(labels,z["labels"])
                    and np.array_equal(groups,z["groups"]),f"Test sample mismatch {n}")
            ds=[z[f"donor_{i}"] for i in range(5)]
            rng=np.random.default_rng(SEED+500000)
            for d in ds:
                require(np.array_equal(d,tr5.choose_donors(groups,rng)),"Donor protocol mismatch")
            if donors is None: donors=ds
            require(all(np.array_equal(d,e) for d,e in zip(ds,donors)),"Unmatched corruption indices")
            preds[n]={c:z[c].reshape(-1) for c in CONDITIONS}
        for c,p in preds[n].items():
            require(p.shape==labels.shape and np.isfinite(p).all(),"Invalid predictions")
            t3.metric_match(metric_dict(metric,p,labels),r["metrics"][c],1e-8)
        results[n]=r
    d=np.abs(preds["v34a"]["clean"]-clean_refs["v34a"])
    require(float(d.max())<=.002 and float(d.mean())<=.0002,"Prior V34a Test clean replay mismatch")
    def errors(p):
        return np.abs(p.astype(np.float64)-labels)
    def swap_error(n):
        return np.mean([errors(preds[n][f"swap_{i}"]) for i in range(5)],axis=0)
    base=preds["v34a"]["clean"]
    base_delta=swap_error("v34a")-errors(base)
    rows=[]
    stress=[]
    for n in ("v30","v32"):
        r=pr["results"][n]
        rows.append(dict(variant=n,epoch=r["epoch"],valid_MAE_exact=r["valid"]["MAE_exact"],
                         **{k:r["test"][k] for k in t3.METRICS},
                         MAE_gain_vs_v34a=float(errors(base).mean()-errors(clean_refs[n]).mean()),
                         MAE_gain_vs_v30=float(errors(clean_refs["v30"]).mean()-errors(clean_refs[n]).mean()),
                         MAE_gain_vs_v32=float(errors(clean_refs["v32"]).mean()-errors(clean_refs[n]).mean()),
                         MAE_gain_vs_paper=t3.PAPER["MAE"]-r["test"]["MAE_exact"]))
    for n in JOBS:
        r=results[n]
        p=preds[n]["clean"]
        m=r["metrics"]["clean"]
        e=errors(p)
        blank=preds[n]["blank_0"]
        swaps=np.stack([preds[n][f"swap_{i}"] for i in range(5)])
        se=swap_error(n)
        delta=se-e
        r["improvements_vs_v34a"]=t3.improvements(results["v34a"]["metrics"]["clean"],m)
        r["improvements_vs_v30"]=t3.improvements(pr["results"]["v30"]["test"],m)
        r["improvements_vs_v32"]=t3.improvements(pr["results"]["v32"]["test"],m)
        r["improvements_vs_paper"]=t3.improvements(t3.PAPER,m)
        r["clean_gain_ci"]=t3.group_bootstrap(errors(base)-e,groups,SEED)
        r["swap_penalty_reduction_ci"]=t3.group_bootstrap(base_delta-delta,groups,SEED)
        r["subgroups"]={}
        for key,mask in dict(negative=labels<0,neutral=labels==0,positive=labels>0,
                             weak=np.abs(labels)<=.5,medium=(np.abs(labels)>.5)&(np.abs(labels)<2),
                             strong=np.abs(labels)>=2).items():
            if mask.any():
                r["subgroups"][key]=dict(n=int(mask.sum()),mae=float(e[mask].mean()),
                    gain_vs_v34a=float((errors(base)-e)[mask].mean()))
        rows.append(dict(variant=n,epoch=r["epoch"],valid_MAE_exact=r["valid"]["MAE_exact"],
                         **{k:m[k] for k in t3.METRICS},
                         MAE_gain_vs_v34a=float((errors(base)-e).mean()),
                         MAE_gain_vs_v30=float((errors(clean_refs["v30"])-e).mean()),
                         MAE_gain_vs_v32=float((errors(clean_refs["v32"])-e).mean()),
                         MAE_gain_vs_paper=t3.PAPER["MAE"]-m["MAE_exact"]))
        s=dict(variant=n,clean_mae=float(e.mean()),blank_mae=float(errors(blank).mean()),
               swap_mae=float(se.mean()),blank_penalty=float((errors(blank)-e).mean()),
               swap_penalty=float(delta.mean()),swap_penalty_reduction_vs_v34a=float((base_delta-delta).mean()),
               blank_prediction_shift=float(np.abs(blank-p).mean()),
               swap_prediction_shift=float(np.abs(swaps-p[None,:]).mean()),
               swap_polarity_flip_rate=float(((swaps>=0)!=(p[None,:]>=0)).mean()))
        r["stress_summary"]=s
        stress.append(s)
    def write(name,rows):
        with (out/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    write("test_summary.csv",rows)
    write("test_stress_summary.csv",stress)
    arrays=dict(labels=labels,ids=ids,groups=groups,**{f"prior_{n}":p for n,p in clean_refs.items()})
    arrays.update({f"{n}_{c}":p for n,cs in preds.items() for c,p in cs.items()})
    arrays.update({f"donor_{i}":d for i,d in enumerate(donors)})
    np.savez_compressed(out/"test_predictions.npz",**arrays)
    tr3.atomic_json(out/"test_report.json",dict(status="complete",protocol=PROTOCOL,n_test=len(labels),
                   n_test_groups=len(np.unique(groups)),results=results,prior_clean=pr["results"],
                   prior_v34a_replay=dict(max_abs=float(np.abs(base-clean_refs["v34a"]).max()),
                                          mean_abs=float(np.abs(base-clean_refs["v34a"]).mean())),
                   paper=t3.PAPER,limitations=lock["limitations"]))
    print("variant   clean MAE    blank MAE    swap MAE     swap penalty")
    for r in stress:
        print(f"{r['variant']:8s} {r['clean_mae']:.6f}     {r['blank_mae']:.6f}     {r['swap_mae']:.6f}     {r['swap_penalty']:.6f}")
    print("V5_TEST_COMPLETE",out.resolve(),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    q=sub.add_parser("prepare")
    q.add_argument("--runs",default="audit_outputs")
    q.add_argument("--baseline-stress",required=True)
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

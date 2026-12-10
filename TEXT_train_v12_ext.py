"""V12 extension: prespecified replication, no new architecture.

v122 seed1111: exact original V12.2 model.
v123 seed1111 and seed1112: exact original V12.3 model.
v34a seed1112: exact V3.4a model, fair paired baseline for third seed.
All use original 200-epoch V3 Train/Valid trainer, minimum exact Valid MAE.
No Test scoring or automatic Test release.
"""
import argparse
import csv
import math
from pathlib import Path
import numpy as np
import torch

import TEXT_train_v3 as tr
import TEXT_train_v12 as prior
import TEXT_train_v117 as h
import TEXT_test_v3 as audit
import TEXT_utility_audit_v7 as v7
from TEXT_valid_audit import sha256, metric_dict
from core.metric import MetricsTop

JOBS=(("v122",1111),("v123",1111),("v123",1112),("v34a",1112))
SEEDS=(18,1111,1112)
COMMON=(18,1111)
PARAMS=prior.PARAMS
EPOCHS=prior.EPOCHS
RECIPE="V12 fixed four-job replication; unchanged V12 and V3.4a models"
PROTOCOL="MOSI V12 extension three-seed replication; Valid-only"
PRIOR_PINS={
    "report.json":"231127108da16db6846e05f8bbf84350498d28797098d705a07413acffb69570",
    "valid_predictions.npz":"4c3753647c6ce0f87d7aa6275bfa2f30a9d079babe0156b2e01bcda7f498f336",
}
require=audit.require
read=audit.read_json
atomic=tr.atomic_json
key=h.key


def replication_gate(rows):
    """Primary three-seed rule fixed before any new training."""
    require(len(rows)==3 and tuple(r["seed"] for r in rows)==SEEDS,
            "Three-seed rule requires all prespecified seeds")
    positive=all(r["mae_gain"]>0 for r in rows)
    reg=sum(r["screen"]["regression"] for r in rows)
    cls=sum(r["screen"]["classification"] for r in rows)
    either=sum(r["screen"]["regression"] or r["screen"]["classification"] for r in rows)
    return dict(all_mae_positive=bool(positive),n_regression=int(reg),
        n_classification=int(cls),n_either=int(either),
        pass_primary=bool(positive and either>=2),
        all_regression=bool(reg==3),all_classification=bool(cls==3),
        pass_strict_same_channel=bool(positive and (reg==3 or cls==3)))


def self_test():
    prior.self_test()
    def row(s,g,r,c):
        return dict(seed=s,mae_gain=g,screen=dict(regression=r,classification=c))
    a=[row(18,.006,True,False),row(1111,.002,False,True),row(1112,.001,False,False)]
    x=replication_gate(a)
    require(x["pass_primary"] and not x["pass_strict_same_channel"],"Mixed-channel primary rule")
    a[2]=row(1112,-.001,False,True)
    require(not replication_gate(a)["pass_primary"],"Negative seed guard")
    a=[row(s,.006,True,False) for s in SEEDS]
    require(replication_gate(a)["pass_strict_same_channel"],"Strict channel rule")
    a=[row(18,.002,False,True),row(1111,.002,False,True),row(1112,-.001,False,True)]
    require(replication_gate(a)["all_classification"] and not replication_gate(a)["pass_strict_same_channel"],
            "Strict rule must also require positive MAE gains")
    a=[row(s,.001,False,False) for s in SEEDS]
    require(not replication_gate(a)["pass_primary"],"Minimum channel count guard")
    print("V12_EXT_SELF_TEST_PASS",flush=True)


def train(args):
    require((args.variant,args.seed) in JOBS,"Job outside fixed plan")
    args.dataset="mosi"
    args.epochs=EPOCHS
    args.batch_size=64
    args.depth=3
    args.num_experts=5
    args.top_k=3
    args.capacity_factor=1.
    args.text_bert="text_residual_bert"
    args.save_acc_checkpoint=False
    args.cross_alignment="reverse"
    args.route_pooling="original full token mean"
    args.v12_ext_protocol=RECIPE
    args.device_obj=torch.device("cpu" if args.device<0 else f"cuda:{args.device}")
    if args.variant=="v34a":
        args.router_mode="text_only"
        args.route_lambda=0.
        args.out=str(Path(args.runs)/f"v3_mosi_v34a_seed{args.seed}")
        tr.TEXTV3=prior.BASE
    else:
        args.router_mode=prior.VARIANTS[args.variant][0]
        args.route_lambda=prior.LAMBDAS[args.variant]
        args.distance_temperature=prior.TEMPERATURE
        args.v12_protocol=prior.RECIPE
        args.out=str(Path(args.runs)/f"v12_mosi_{args.variant}_seed{args.seed}")
        tr.VARIANTS.update(prior.VARIANTS)
        tr.TEXTV3=prior.TEXTV12
    tr.run(args)
    print("V12_EXT_TRAIN_COMPLETE",args.out,flush=True)


def load_baseline(root,v,s):
    d=root/f"v3_mosi_{v}_seed{s}"
    cfg=read(d/"config.json")
    r=read(d/"report.json")
    prog=read(d/"progress.json")
    require(r["status"]=="complete" and r["config"]==cfg
            and cfg["variant"]==v and cfg["dataset"]=="mosi" and cfg["seed"]==s
            and cfg["epochs"]==EPOCHS and cfg["batch_size"]==64
            and cfg["depth"]==3 and cfg["num_experts"]==5 and cfg["top_k"]==3
            and cfg["capacity_factor"]==1. and cfg["trainable_parameters"]==PARAMS
            and cfg["v12_ext_protocol"]==RECIPE
            and cfg["primary_selection"]=="minimum unrounded Valid MAE; earliest tie"
            and r["n_train"]==1284 and r["n_valid"]==229,"Run configuration mismatch")
    require(v=="v34a" and s==1112 and
            (cfg["alignment"],cfg["loss"],cfg["clue_drop_probability"])==tr.VARIANTS["v34a"]
            and cfg["router_mode"]=="text_only" and cfg["route_lambda"]==0.,
            "Baseline architecture mismatch")
    with (d/"history.csv").open(newline="") as f: hist=list(csv.DictReader(f))
    require([int(x["epoch"]) for x in hist]==list(range(1,EPOCHS+1))
            and prog["completed_epochs"]==EPOCHS and r["last_epoch"]["epoch"]==EPOCHS
            and all(math.isfinite(float(x["MAE_exact"])) for x in hist),"History incomplete")
    best=min(hist,key=lambda x:(float(x["MAE_exact"]),int(x["epoch"])))
    require(int(best["epoch"])==r["best_mae"]["epoch"]==prog["best_mae"]["epoch"],"Epoch mismatch")
    audit.metric_match(best,r["best_mae"],1e-8)
    audit.metric_match(prog["best_mae"],r["best_mae"],1e-8)
    path=d/"best_mae_valid.npz"
    with np.load(path,allow_pickle=False) as z:
        p=z["pred"].reshape(-1)
        y,ids,g=(z[k] for k in ("labels","ids","groups"))
    require(p.shape==y.shape==(229,) and len(np.unique(ids))==229 and len(g)==229
            and np.isfinite(p).all() and np.isfinite(y).all(),"Invalid Valid samples")
    m=metric_dict(MetricsTop().getMetics("mosi"),p,y)
    audit.metric_match(m,r["best_mae"],1e-8)
    return dict(variant=v,seed=s,config=cfg,epoch=int(best["epoch"]),metrics=m,
        valid_npz_sha256=sha256(path),checkpoint_sha256=sha256(d/"best_mae.pth"),
        top10_mae=float(np.mean(sorted(float(x["MAE_exact"]) for x in hist)[:10])),
        last20_mae=float(np.mean([float(x["MAE_exact"]) for x in hist[-20:]]))),p,(y,ids,g)





def load_prior(root,data,bert_path):
    archive=root/"v12_mosi_valid_screen"
    for n,digest in PRIOR_PINS.items():
        require(sha256(archive/n)==digest,"Prior V12 artifact changed: "+n)
    pr=read(archive/"report.json")
    require(pr["status"]=="complete" and pr["protocol"]==prior.PROTOCOL
            and pr["jobs"]==[dict(variant=v,seed=s) for v,s in prior.JOBS]
            and pr["stable_vs_v34a_shortlist"]==[],"Prior screen mismatch")
    require({r["variant"] for r in pr["single_seed_shortlist"]}=={"v122","v123"},
            "Prior candidate mismatch")
    dh=sha256(data)
    bh=sha256(Path(bert_path)/"config.json")
    metric=MetricsTop().getMetics("mosi")
    results={}
    preds={}
    expected_keys={key(v,s) for v in (*prior.BASES,"v121") for s in COMMON}
    expected_keys.update((key("v122",18),key("v123",18)))
    require(set(pr["results"])==expected_keys,"Prior result set mismatch")
    cfg0=pr["results"]["v34a_seed18"]["config"]
    with np.load(archive/"valid_predictions.npz",allow_pickle=False) as z:
        y,ids,g=(z[n] for n in ("labels","ids","groups"))
        require(y.shape==(229,) and ids.shape==g.shape==y.shape
                and len(np.unique(ids))==229 and len(np.unique(g))==10
                and np.isfinite(y).all(),"Prior sample invalid")
        require(set(z.files)==expected_keys|{"labels","ids","groups"},"Prior prediction keys mismatch")
        for k,r in pr["results"].items():
            v,s=r["variant"],r["seed"]
            cfg=r["config"]
            p=z[k].reshape(-1)
            require(k==key(v,s) and cfg["variant"]==v and cfg["seed"]==s
                    and cfg["dataset"]=="mosi" and cfg["epochs"]==EPOCHS
                    and cfg["trainable_parameters"]==PARAMS
                    and cfg["data_sha256"]==dh and cfg["bert_config_sha256"]==bh
                    and p.shape==y.shape and np.isfinite(p).all(),"Prior data/config mismatch")
            require(all(cfg[n]==cfg0[n] for n in audit.MATCH if n!="seed"),
                    "Prior training budget mismatch")
            if v in prior.VARIANTS:
                expected=prior.VARIANTS[v]
                require(cfg["router_mode"]==expected[0] and cfg["route_lambda"]==prior.LAMBDAS[v]
                        and cfg["distance_temperature"]==prior.TEMPERATURE
                        and cfg["cross_alignment"]=="reverse","Prior route mismatch")
            elif v in prior.prior_train.VARIANTS:
                expected=prior.prior_train.VARIANTS[v]
            else:
                expected=tr.VARIANTS[v]
            require((cfg["alignment"],cfg["loss"],cfg["clue_drop_probability"])==expected,
                    "Prior variant mismatch")
            audit.metric_match(metric_dict(metric,p,y),r["metrics"],1e-8)
            results[k]=r
            preds[k]=p
    return results,preds,(y,ids,g),cfg0,dh,bh


def preflight(args):
    r,p,s,cfg,dh,bh=load_prior(Path(args.runs),args.data,args.bert_path)
    root=Path(args.runs)
    for v,s0 in JOBS:
        path=root/f"{'v3' if v=='v34a' else 'v12'}_mosi_{v}_seed{s0}"
        require(not path.exists(),"New run directory already exists: "+str(path))
    print("V12_EXT_PREFLIGHT_PASS",len(r),"archived models; 229 Valid samples; four new runs",flush=True)


def merge(args):
    root=Path(args.runs)
    out=Path(args.out)
    require(not out.exists(),"Output already exists")
    results,preds,(y,ids,g),cfg0,dh,bh=load_prior(root,args.data,args.bert_path)
    for v,s in JOBS:
        k=key(v,s)
        r,p,sample=(load_baseline(root,v,s) if v=="v34a" else prior.load_new(root,v,s))
        cfg=r["config"]
        require(cfg["v12_ext_protocol"]==RECIPE and cfg["cross_alignment"]=="reverse"
                and cfg["data_sha256"]==dh and cfg["bert_config_sha256"]==bh
                and all(cfg[n]==cfg0[n] for n in audit.MATCH if n!="seed"),
                "New training budget mismatch: "+k)
        require(all(np.array_equal(a,b) for a,b in zip((y,ids,g),sample)),"New samples differ")
        require(k not in results,"Attempted prior replacement")
        results[k]=r
        preds[k]=p
    require(len(results)==20,"Unexpected result count")
    err={k:np.abs(p.astype(np.float64)-y) for k,p in preds.items()}
    masks=dict(negative=y<0,positive=y>0,neutral=y==0,weak=np.abs(y)<=.5,
               medium=(np.abs(y)>.5)&(np.abs(y)<2),strong=np.abs(y)>=2,
               strong_negative=y<=-2,strong_positive=y>=2)
    contrasts=[]
    def compare(v,s,b):
        a,c=key(b,s),key(v,s)
        d=err[a]-err[c]
        gains=audit.improvements(results[a]["metrics"],results[c]["metrics"])
        row=dict(variant=v,seed=s,baseline=b,mae_gain=float(d.mean()),
            ci=v7.interval(d,g),metric_gains=gains,screen=h.screen_rule(gains),
            positive_groups=int(sum(d[g==x].mean()>0 for x in np.unique(g))),
            subgroup_gains={n:float(d[m].mean()) for n,m in masks.items() if m.any()})
        contrasts.append(row)
        return row
    # Full matched two-seed comparisons, plus third seed only where
    # both members of a contrast actually have a trained model.
    for s in COMMON:
        for v in ("v121","v122","v123"):
            for b in prior.BASES:
                compare(v,s,b)
        for v,b in (("v122","v121"),("v123","v121"),("v123","v122")):
            compare(v,s,b)
    compare("v123",1112,"v34a")
    lookup={(r["variant"],r["seed"],r["baseline"]):r for r in contrasts}
    def aggregate(v,b,seeds):
        rows=[lookup[v,s,b] for s in seeds]
        ds=np.stack([err[key(b,s)]-err[key(v,s)] for s in seeds])
        avg=ds.mean(0)
        bm={n:float(np.mean([results[key(b,s)]["metrics"][n] for s in seeds])) for n in audit.METRICS}
        vm={n:float(np.mean([results[key(v,s)]["metrics"][n] for s in seeds])) for n in audit.METRICS}
        return dict(variant=v,baseline=b,seeds=list(seeds),n_seeds=len(seeds),
            seed_gains={str(s):float(d.mean()) for s,d in zip(seeds,ds)},
            mean_gain=float(avg.mean()),conditional_video_ci=v7.interval(avg,g),
            all_mae_positive=bool((ds.mean(1)>0).all()),
            all_regression=bool(all(r["screen"]["regression"] for r in rows)),
            all_classification=bool(all(r["screen"]["classification"] for r in rows)),
            mean_metric_gains=audit.improvements(bm,vm),
            subgroup_gains={n:float(avg[m].mean()) for n,m in masks.items() if m.any()},
            positive_groups=int(sum(avg[g==x].mean()>0 for x in np.unique(g))),
            seed_screens={str(r["seed"]):r["screen"] for r in rows})
    two_seed=[aggregate(v,b,COMMON) for v in ("v121","v122","v123") for b in prior.BASES]
    two_seed.extend(aggregate(v,b,COMMON) for v,b in (("v122","v121"),("v123","v121"),("v123","v122")))
    three_seed=aggregate("v123","v34a",SEEDS)
    gate=replication_gate([lookup["v123",s,"v34a"] for s in SEEDS])
    two_shortlist=[dict(variant=r["variant"],baseline=r["baseline"],
                        regression=r["all_regression"],classification=r["all_classification"])
        for r in two_seed if r["baseline"]=="v34a" and (r["all_regression"] or r["all_classification"])]
    rows=[]
    subgroup=[]
    for k,r in results.items():
        v,s=r["variant"],r["seed"]
        p=preds[k]
        rows.append(dict(variant=v,seed=s,epoch=r["epoch"],params=r["config"]["trainable_parameters"],
            **r["metrics"],top10_mae=r["top10_mae"],last20_mae=r["last20_mae"],
            gain_vs_v34a=float((err[key("v34a",s)]-err[k]).mean())))
        for n,m in masks.items():
            if m.any():
                subgroup.append(dict(variant=v,seed=s,region=n,n=int(m.sum()),
                    mae=float(err[k][m].mean()),signed_bias=float((p[m]-y[m]).mean()),
                    pred_abs_mean=float(np.abs(p[m]).mean()),label_abs_mean=float(np.abs(y[m]).mean())))
    def mean_table(variants,seeds):
        table=[]
        for v in variants:
            ms=[results[key(v,s)]["metrics"] for s in seeds]
            table.append(dict(variant=v,n_seeds=len(seeds),seeds=";".join(map(str,seeds)),
                **{n+"_mean":float(np.mean([m[n] for m in ms])) for n in audit.METRICS},
                **{n+"_sd":float(np.std([m[n] for m in ms],ddof=1)) for n in audit.METRICS}))
        return table
    two_means=mean_table((*prior.BASES,"v121","v122","v123"),COMMON)
    three_means=mean_table(("v34a","v123"),SEEDS)
    out.mkdir(parents=True,exist_ok=False)
    for n,table in (("summary.csv",rows),("subgroups.csv",subgroup),
                    ("two_seed_summary.csv",two_means),("three_seed_summary.csv",three_means)):
        with (out/n).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    np.savez_compressed(out/"valid_predictions.npz",labels=y,ids=ids,groups=g,**preds)
    atomic(out/"report.json",dict(status="complete",protocol=PROTOCOL,
        jobs=[dict(variant=v,seed=s) for v,s in JOBS],results=results,contrasts=contrasts,
        two_seed_replication=two_seed,three_seed_replication=three_seed,three_seed_gate=gate,
        two_seed_shortlist=two_shortlist,three_seed_shortlist=["v123"] if gate["pass_primary"] else [],
        matched_discrepancy_comparison=next(r for r in two_seed if r["variant"]=="v123" and r["baseline"]=="v122"),
        prior_hashes=PRIOR_PINS,n_valid=len(y),n_valid_groups=len(np.unique(g)),
        rules=dict(regression="MAE_exact gain >= .005; Non0 Acc2 and Corr gain >= -.01",
            classification="MAE_exact gain >= -.003; Non0 Acc2 gain >= 0; mean Acc5/Acc7 gain >= .01",
            primary="V123 vs V34a: MAE gain > 0 at all three seeds and at least two seeds pass either original channel",
            strict="All three MAE gains positive and all three pass regression or all three pass classification; report channel counts separately",
            mechanism="V123 vs V122 on seeds 18 and 1111; matched .25 AV coefficient",
            release="No automatic Test release; report all outcomes, not just passing seeds"),
        limitations=["Same previously inspected Valid for selection and screening.",
            "No new Test scoring; no independent holdout claim.",
            "Three seeds share the same ten video groups; video CI conditional on trained models.",
            "Two-seed and three-seed means use different matched seed sets; do not compare directly.",
            "V122 has no seed1112; dynamic-vs-fixed evidence limited to two seeds.",
            "No proof of expert specialization or calibrated reliability.",
            "Original noise, capacity, padding and training behavior unchanged."]))
    print("V12_EXT_MATCHED_DISCREPANCY",next(r for r in two_seed if r["variant"]=="v123" and r["baseline"]=="v122"),flush=True)
    print("V12_EXT_THREE_SEED_GATE",gate,flush=True)
    print("V12_EXT_THREE_SEED_SHORTLIST",["v123"] if gate["pass_primary"] else [],flush=True)
    print("V12_EXT_VALID_COMPLETE",out.resolve(),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test")
    q=sub.add_parser("train")
    q.add_argument("--variant",choices=("v122","v123","v34a"),required=True)
    q.add_argument("--seed",choices=SEEDS,type=int,required=True)
    q.add_argument("--device",type=int,default=0)
    for mode in ("preflight","merge"):
        q2=sub.add_parser(mode)
        q2.add_argument("--runs",default="audit_outputs")
        q2.add_argument("--data",required=True)
        q2.add_argument("--bert-path",required=True)
        if mode=="merge": q2.add_argument("--out",required=True)
    q.add_argument("--runs",default="audit_outputs")
    q.add_argument("--data",required=True)
    q.add_argument("--bert-path",required=True)
    args=p.parse_args()
    if args.mode=="self-test": self_test()
    else: {"train":train,"preflight":preflight,"merge":merge}[args.mode](args)


if __name__=="__main__":
    main()

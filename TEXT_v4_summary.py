"""V4 matched 2x2 factorial VALID-only screening summary.

Uses fixed best-MAE selections from completed 200-epoch runs.
Does not load test data, test reports, or model weights.
Positive MAE gain means improvement. With two seeds, results are preliminary.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np

VARIANTS = {"v30": ("original", "mse"), "v32": ("original", "mse_mae"),
            "v34a": ("reverse", "mse"), "v37": ("reverse", "mse_mae")}
KEYS = ("MAE_exact", "Corr", "Has0_acc_2", "Has0_F1_score", "Non0_acc_2",
        "Non0_F1_score", "Mult_acc_3", "Mult_acc_5", "Mult_acc_7")
MATCH = ("dataset","epochs","batch_size","depth","num_experts","top_k",
         "capacity_factor","text_bert","data_sha256","bert_config_sha256",
         "scheduler_horizon","train_routing","valid_routing","primary_selection",
         "trainable_parameters")


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def load(root, dataset, variant, seed):
    path = root / f"v3_{dataset}_{variant}_seed{seed}"
    cfg = json.loads((path/"config.json").read_text())
    rep = json.loads((path/"report.json").read_text())
    progress = json.loads((path/"progress.json").read_text())
    require(rep["status"]=="complete" and rep["config"]==cfg, f"Incomplete or config mismatch: {path}")
    require(cfg["dataset"]==dataset and cfg["variant"]==variant and cfg["seed"]==seed
            and cfg["epochs"]==200, f"Run identity mismatch: {path}")
    require((cfg["alignment"],cfg["loss"])==VARIANTS[variant]
            and cfg["clue_drop_probability"]==0.0, f"Wrong factorial cell: {path}")
    require(cfg["protocol"]=="train only; validation only; no test scoring"
            and cfg["primary_selection"]=="minimum unrounded Valid MAE; earliest tie",
            f"Wrong protocol: {path}")
    with (path/"history.csv").open(newline="") as f:
        hist=list(csv.DictReader(f))
    require([int(r["epoch"]) for r in hist]==list(range(1,201)), f"Incomplete history: {path}")
    require(progress["completed_epochs"]==200, f"Incomplete progress: {path}")
    require(all(math.isfinite(float(r["MAE_exact"])) for r in hist), f"Nonfinite history: {path}")
    best=min(hist,key=lambda r:(float(r["MAE_exact"]),int(r["epoch"])))
    require(int(best["epoch"])==rep["best_mae"]["epoch"]==progress["best_mae"]["epoch"],
            f"Best epoch mismatch: {path}")
    m={k:float(best[k]) for k in KEYS}
    require(all(math.isfinite(v) and abs(v-float(rep["best_mae"][k]))<1e-8
                for k,v in m.items()),f"Metric mismatch: {path}")
    with np.load(path/"best_mae_valid.npz",allow_pickle=False) as z:
        pred,y=z["pred"].reshape(-1),z["labels"].reshape(-1)
        ids,groups=z["ids"],z["groups"]
    require(pred.shape==y.shape and len(ids)==len(y)==len(groups)
            and len(np.unique(ids))==len(ids) and np.isfinite(pred).all()
            and np.isfinite(y).all(),f"Invalid predictions: {path}")
    require(abs(np.abs(pred.astype(np.float64)-y.astype(np.float64)).mean()-m["MAE_exact"])<1e-6,
            f"Prediction MAE mismatch: {path}")
    return dict(config=cfg,metrics=m,epoch=int(best["epoch"]),pred=pred,y=y,ids=ids,groups=groups)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",default="audit_outputs")
    p.add_argument("--dataset",choices=["mosi","mosei"],default="mosi")
    p.add_argument("--seeds",nargs="+",type=int,default=[18,1111])
    p.add_argument("--out",required=True)
    args=p.parse_args()
    require(len(args.seeds)==len(set(args.seeds)),"Duplicate seeds")
    runs={}
    signature=None
    sample=None
    rows=[]
    effects=[]
    for seed in args.seeds:
        cells={}
        for v in VARIANTS:
            r=load(Path(args.runs),args.dataset,v,seed)
            sig={k:r["config"][k] for k in MATCH}
            if signature is None: signature=sig
            require(sig==signature,f"Unmatched run: {v} seed {seed}")
            if sample is None: sample=r
            require(all(np.array_equal(r[k],sample[k]) for k in ("ids","groups","y")),
                    "Unmatched validation samples")
            cells[v]=r
            rows.append(dict(seed=seed,variant=v,epoch=r["epoch"],**r["metrics"]))
        runs[seed]=cells
        a,b,c,d=[cells[v]["metrics"]["MAE_exact"] for v in VARIANTS]
        effects.append(dict(seed=seed,hybrid_gain_original=a-b,reverse_gain_mse=a-c,
                            hybrid_gain_reverse=c-d,reverse_gain_hybrid=b-d,
                            combined_gain=a-d,interaction_gain=b+c-a-d))
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    def write_csv(name,records):
        with (out/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
    write_csv("valid_by_seed.csv",rows)
    write_csv("factorial_effects.csv",effects)
    summary={}
    for v in VARIANTS:
        summary[v]={}
        for k in KEYS:
            a=np.array([runs[s][v]["metrics"][k] for s in args.seeds])
            summary[v][k]=dict(mean=float(a.mean()),std_sample=float(a.std(ddof=1)) if len(a)>1 else None)
    agg={k:float(np.mean([r[k] for r in effects])) for k in effects[0] if k!="seed"}
    report=dict(protocol="VALID-only fixed best-MAE checkpoints, matched 2x2 factorial",
                seeds=args.seeds,config_signature=signature,summary=summary,
                effects=effects,mean_effects=agg,
                limitations=["MOSI test previously inspected; not an untouched final holdout.",
                             "Validation is repeatedly used for development.",
                             "Two seeds are preliminary, not sufficient for statistical conclusions.",
                             "Positive interaction_gain means super-additive MAE improvement; not proof of mechanism.",
                             "This summary does not certify weights; test evaluation needs separate replay."])
    (out/"valid_summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("variant    mean_MAE    mean_Corr    mean_Non0_Acc2")
    for v,m in summary.items():
        print(f"{v:8s} {m['MAE_exact']['mean']:.6f}      {m['Corr']['mean']:.4f}          {m['Non0_acc_2']['mean']:.4f}")
    print(json.dumps(agg,indent=2))
    print("V4_VALID_SUMMARY_COMPLETE",out.resolve())


if __name__=="__main__":
    main()

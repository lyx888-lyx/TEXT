"""V6 MOSI exploratory Test, four fixed best-Valid checkpoints.

Prepare locks all four candidates and prior comparison predictions.
Worker replays all saved Valid head outputs before scoring Test.
Merge recomputes metrics, paired gains, factorial and head diagnostics.
No training, checkpoint search, branch selection, or MOSEI.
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
import TEXT_train_v6 as tr6
from TEXT_valid_audit import seed_all, sha256, metric_dict
from core.metric import MetricsTop

JOBS=("v61","v62","v63","v64")
BASES=("v30","v32","v34a","v54")
DIRECT_BASE={"v61":"v34a","v62":"v34a","v63":"v34a","v64":"v30"}
PROTOCOL="MOSI V6 exploratory Test; seed18; fixed minimum Valid MAE; deterministic no-drop"
INFERENCE="eval; deterministic no-drop; original training batch size; fixed order"
require=t3.require
read=t3.read_json
atomic=tr3.atomic_json


def preflight(args,v,dh,bh):
    run=Path(args.runs)/f"v6_mosi_{v}_seed18"
    cfg=read(run/"config.json")
    report=read(run/"report.json")
    progress=read(run/"progress.json")
    require(report["status"]=="complete" and report["config"]==cfg,
            f"Incomplete/config mismatch: {run}")
    require(cfg["variant"]==v and cfg["dataset"]=="mosi" and cfg["seed"]==18
            and cfg["epochs"]==200 and cfg["batch_size"]==64 and cfg["depth"]==3
            and cfg["num_experts"]==5 and cfg["top_k"]==3 and cfg["capacity_factor"]==1.,
            f"Configuration mismatch: {run}")
    require((cfg["alignment"],cfg["loss"],cfg["clue_drop_probability"])==tr6.VARIANTS[v],
            "V6 variant mismatch")
    require(cfg["lambda_p"]==tr6.LAMBDA_P
            and cfg["lambda_m"]==(0. if v=="v61" else tr6.LAMBDA_M)
            and cfg["residual_weight"]==(tr6.RESIDUAL if v=="v63" else 0.),
            "Head coefficient mismatch")
    require(cfg["protocol"]=="train only; validation only; no test scoring"
            and cfg["valid_routing"]=="deterministic no-drop, fixed sample order"
            and cfg["primary_selection"]=="minimum unrounded Valid MAE; earliest tie",
            "Protocol mismatch")
    require(cfg["data_sha256"]==dh and cfg["bert_config_sha256"]==bh,"Fingerprint mismatch")
    with (run/"history.csv").open(newline="") as f:
        hist=list(csv.DictReader(f))
    require([int(r["epoch"]) for r in hist]==list(range(1,201))
            and progress["completed_epochs"]==200 and report["last_epoch"]["epoch"]==200,
            "Incomplete training history")
    require(all(math.isfinite(float(r["MAE_exact"])) for r in hist),"Nonfinite history")
    best=min(hist,key=lambda r:(float(r["MAE_exact"]),int(r["epoch"])))
    epoch=int(best["epoch"])
    require(epoch==report["best_mae"]["epoch"]==progress["best_mae"]["epoch"],"Best epoch mismatch")
    t3.metric_match(best,report["best_mae"],1e-8)
    t3.metric_match(progress["best_mae"],report["best_mae"],1e-8)
    ck=run/"best_mae.pth"
    vp=run/"best_mae_valid.npz"
    hp=run/"head_valid.npz"
    hr=read(run/"head_valid.json")
    require(hr["replay_max_abs"]<=.002 and hr["replay_mean_abs"]<=.0002,"Training diagnostic failed")
    require(ck.is_file(),f"Missing required checkpoint: {ck}")
    with np.load(vp,allow_pickle=False) as a,np.load(hp,allow_pickle=False) as b:
        require(all(np.array_equal(a[k],b[k]) for k in ("labels","ids","groups")),"Valid diagnostic sample mismatch")
        require(len(a["labels"])==229 and len(np.unique(a["ids"]))==229,"Unexpected Valid samples")
        require(np.max(np.abs(a["pred"].reshape(-1)-b["pred"].reshape(-1)))<=.002,"Valid head mismatch")
        t3.metric_match(metric_dict(MetricsTop().getMetics("mosi"),a["pred"].reshape(-1),
                                    a["labels"].reshape(-1)),report["best_mae"],1e-8)
    with (run/"head_train_history.csv").open(newline="") as f:
        hh=list(csv.DictReader(f))
    require([int(r["epoch"]) for r in hh]==list(range(1,201)),"Incomplete head training history")
    require(all(math.isfinite(float(r[k])) for r in hh for k in
                ("total","reg_mse","polarity_bce","magnitude_mse")),"Nonfinite head training loss")
    return dict(variant=v,config=cfg,run=str(run.resolve()),checkpoint=str(ck.resolve()),
                checkpoint_sha256=sha256(ck),valid_npz=str(vp.resolve()),valid_npz_sha256=sha256(vp),
                head_npz=str(hp.resolve()),head_npz_sha256=sha256(hp),selected_epoch=epoch,
                valid_metrics=report["best_mae"])


def prior_results(paths,cfg):
    """Use archived baseline predictions only; no retired weights required."""
    metric=MetricsTop().getMetics("mosi")
    ref=None
    arrays={}
    results={}
    for tag,names in (("v4",BASES[:3]),("v5",("v54",))):
        root=Path(paths[tag])
        lock=read(root/"locked_manifest.json")
        report=read(root/"test_report.json")
        require(report["status"]=="complete" and report["n_test"]==686,"Incomplete prior Test")
        if tag=="v4":
            require(lock["inference"]==INFERENCE and tuple(report["seeds"])==(18,1111),"V4 inference mismatch")
        else:
            require(lock["protocol"]=="MOSI V5 exploratory Test; seed18; fixed best Valid MAE; deterministic no-drop",
                    "V5 inference mismatch")
        with np.load(root/"test_predictions.npz",allow_pickle=False) as z:
            sample=tuple(z[k] for k in ("labels","ids","groups"))
            y,ids,groups=sample
            require(y.shape==(686,) and len(ids)==len(groups)==686 and len(np.unique(ids))==686
                    and np.isfinite(y).all(),"Invalid prior samples")
            if ref is None: ref=sample
            require(all(np.array_equal(a,b) for a,b in zip(ref,sample)),"Prior sample mismatch")
            for v in names:
                name=f"{v}_seed18" if tag=="v4" else v
                item=lock["items"][name]
                require(all(item["config"][k]==cfg[k] for k in t3.MATCH),"Prior config mismatch")
                require(item["variant"]==v,"Prior variant mismatch")
                r=report["results"][name]
                require(r["epoch"]==item["selected_epoch"],"Prior epoch mismatch")
                t3.metric_match(r["valid"],item["valid_metrics"],1e-8)
                pred=z[name if tag=="v4" else "v54_clean"].reshape(-1)
                m=r["test"] if tag=="v4" else r["metrics"]["clean"]
                require(pred.shape==y.shape and np.isfinite(pred).all(),"Invalid prior prediction")
                t3.metric_match(metric_dict(metric,pred,y),m,1e-8)
                arrays[v]=pred
                results[v]=dict(epoch=r["epoch"],valid=r["valid"],test=m,source=tag+" reused")
    return ref,arrays,results


def prepare(args):
    dh=sha256(args.data)
    bh=sha256(Path(args.bert_path)/"config.json")
    items={v:preflight(args,v,dh,bh) for v in JOBS}
    cfg=items[JOBS[0]]["config"]
    ref=None
    for item in items.values():
        require(all(item["config"][k]==cfg[k] for k in t3.MATCH),"Unmatched training setup")
        with np.load(item["valid_npz"],allow_pickle=False) as z:
            sample=tuple(z[k] for k in ("labels","ids","groups"))
            if ref is None: ref=sample
            require(all(np.array_equal(a,b) for a,b in zip(ref,sample)),"Valid sample mismatch")
    paths=dict(v4=str(Path(args.prior_v4).resolve()),v5=str(Path(args.prior_v5).resolve()))
    hashes={tag:{n:sha256(Path(path)/n) for n in
            ("locked_manifest.json","test_report.json","test_predictions.npz")} for tag,path in paths.items()}
    prior_results(paths,cfg)
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    (out/"jobs").mkdir()
    atomic(out/"locked_manifest.json",dict(protocol=PROTOCOL,inference=INFERENCE,
        jobs=JOBS,items=items,prior=paths,prior_hashes=hashes,
        git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        data=str(Path(args.data).resolve()),data_sha256=dh,
        bert_path=str(Path(args.bert_path).resolve()),bert_config_sha256=bh,
        limitations=["Previously inspected MOSI Test; exploratory, not pristine holdout.",
        "One training seed; group bootstrap describes video sampling, not training variability.",
        "Head outputs are diagnostics only; no Test-based switch, calibration or weight tuning.",
        "Paper comparison descriptive; evaluation protocol may differ."]))
    print("V6_PREPARE_COMPLETE",out.resolve(),flush=True)


def get_lock(out):
    lock=read(out/"locked_manifest.json")
    require(lock["protocol"]==PROTOCOL and lock["inference"]==INFERENCE
            and tuple(lock["jobs"])==JOBS and set(lock["items"])==set(JOBS),"Manifest mismatch")
    require(subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()==lock["git_commit"],"Git changed")
    require(sha256(lock["data"])==lock["data_sha256"],"Data changed")
    require(sha256(Path(lock["bert_path"])/"config.json")==lock["bert_config_sha256"],"BERT config changed")
    return lock


def head_pass(model,data,y,ma):
    parts={k:[] for k in ("pred","logit","magnitude","direct")}
    model.eval()
    with tr3.validation_routing(model),torch.no_grad():
        for start in range(0,len(y),ma.batch_size):
            ix=np.arange(start,min(start+ma.batch_size,len(y)))
            b,_=tr3.make_batch(data,y,ix,ma.device_obj)
            for key,val in zip(parts,model(**b,return_aux=True)):
                if val is not None: parts[key].append(val.cpu().numpy().reshape(-1))
    a={k:np.concatenate(v) for k,v in parts.items() if v}
    a["positive_probability"]=torch.sigmoid(torch.from_numpy(a["logit"])).numpy()
    if "magnitude" in a:
        a["reconstruction"]=(2*a["positive_probability"]-1)*a["magnitude"]
    validate_heads(a,model.mode,len(y))
    return a


def validate_heads(a,mode,n):
    keys={"pred","logit","positive_probability"}
    if mode!="polarity_aux": keys|={"magnitude","reconstruction"}
    if mode!="signed_magnitude": keys.add("direct")
    require(set(a)==keys and all(v.shape==(n,) and np.isfinite(v).all() for v in a.values()),
            "Head keys, shape or finiteness mismatch")
    prob=torch.sigmoid(torch.from_numpy(a["logit"])).numpy()
    require(np.allclose(prob,a["positive_probability"],atol=1e-6,rtol=0),"Probability mismatch")
    if "magnitude" in a:
        require(np.all((a["magnitude"]>=0)&(a["magnitude"]<=3)),"Magnitude out of bounds")
        require(np.allclose(a["reconstruction"],(2*prob-1)*a["magnitude"],atol=1e-6,rtol=0),
                "Reconstruction mismatch")
    expected=(a["direct"] if mode=="polarity_aux" else a["reconstruction"]
              if mode=="signed_magnitude" else a["direct"]+tr6.RESIDUAL*(a["reconstruction"]-a["direct"]))
    require(np.allclose(a["pred"],expected,atol=2e-6,rtol=0),"Scalar prediction formula mismatch")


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
    seed_all(ma.seed)
    require(sha256(item["checkpoint"])==item["checkpoint_sha256"],"Checkpoint changed")
    ck=torch.load(item["checkpoint"],map_location="cpu")
    require(ck["config"]==cfg and ck["epoch"]==item["selected_epoch"]
            and ck["epoch_semantics"]=="actual completed epoch","Checkpoint metadata mismatch")
    t3.metric_match(ck["metrics"],item["valid_metrics"],1e-8)
    model=tr6.TEXTV6(ma,cfg["alignment"])
    model.load_state_dict(ck["state_dict"],strict=True)
    del ck
    require(sum(p.numel() for p in model.parameters() if p.requires_grad)==cfg["trainable_parameters"],
            "Parameter mismatch")
    model.to(a.device_obj).eval().requires_grad_(False)
    valid,vy,vids,vg=tr3.load_split(ma,"valid")
    require(len(vy)==229 and sha256(item["valid_npz"])==item["valid_npz_sha256"]
            and sha256(item["head_npz"])==item["head_npz_sha256"],"Valid binding mismatch")
    va=head_pass(model,valid,vy,ma)
    replay={}
    for path,keys in ((item["valid_npz"],("pred",)),(item["head_npz"],tuple(va))):
        with np.load(path,allow_pickle=False) as z:
            require(np.array_equal(vids,z["ids"]) and np.array_equal(vy.numpy(),z["labels"])
                    and np.array_equal(vg,z["groups"]),"Valid sample mismatch")
            for k in keys:
                saved=z[k].reshape(-1)
                require(saved.shape==va[k].shape and np.isfinite(saved).all(),"Invalid saved head output")
                diff=np.abs(va[k]-saved)
                result=dict(max_abs=float(diff.max()),mean_abs=float(diff.mean()))
                require(result["max_abs"]<=.002 and result["mean_abs"]<=.0002,f"Valid replay failed: {k}")
                replay[("scalar_" if path==item["valid_npz"] else "")+k]=result
    metric=MetricsTop().getMetics("mosi")
    vm=metric_dict(metric,va["pred"],vy.numpy())
    require(abs(vm["MAE_exact"]-item["valid_metrics"]["MAE_exact"])<=.0002,"Valid MAE mismatch")
    atomic(dest/"validation_replay.json",replay)
    print("VALID_REPLAY_PASS",args.job,flush=True)
    del valid,va
    train,ty,tids,tg=tr3.load_split(ma,"train")
    require(len(ty)==1284,"Train size mismatch")
    del train,ty
    test,y,ids,groups=t3.load_test(ma)
    require(not set(groups)&(set(tg)|set(vg)) and not set(ids)&(set(tids)|set(vids)),"Split overlap")
    pa=head_pass(model,test,y,ma)
    m=metric_dict(metric,pa["pred"],y.numpy())
    np.savez_compressed(dest/"predictions.npz",**pa,labels=y.numpy(),ids=ids,groups=groups)
    atomic(dest/"report.json",dict(status="complete",job=args.job,protocol=PROTOCOL,
        manifest_sha256=sha256(out/"locked_manifest.json"),checkpoint_sha256=item["checkpoint_sha256"],
        epoch=item["selected_epoch"],valid=item["valid_metrics"],test=m,replay=replay,
        predictions_sha256=sha256(dest/"predictions.npz"),device=str(a.device_obj)))
    print(f"V6_JOB_COMPLETE {args.job} MAE={m['MAE_exact']:.6f} Corr={m['Corr']:.4f}",flush=True)


def diagnostics(a,y,groups,metric):
    p=a["pred"]
    prob=a["positive_probability"]
    nz=y!=0
    def err(x): return np.abs(x.astype(np.float64)-y)
    d=dict(pred_mean=float(p.mean()),label_mean=float(y.mean()),
           pred_abs_mean=float(np.abs(p).mean()),label_abs_mean=float(np.abs(y).mean()),
           pred_std=float(p.std()),label_std=float(y.std()),
           polarity_head_nonzero_acc=float(((a["logit"][nz]>=0)==(y[nz]>0)).mean()),
           polarity_head_nonzero_brier=float(np.mean((prob[nz]-(y[nz]>0))**2)),
           scalar_polarity_nonzero_acc=float(((p[nz]>=0)==(y[nz]>0)).mean()),
           polarity_scalar_disagreement=float(((p>=0)!=(a["logit"]>=0)).mean()),
           subgroup={})
    if "magnitude" in a:
        mag=a["magnitude"]
        d.update(magnitude_mae=float(np.abs(mag-np.abs(y)).mean()),
                 magnitude_mean=float(mag.mean()),
                 sign_confidence_abs_mean=float(np.abs(2*prob-1).mean()),
                 low_confidence_n=int((np.abs(2*prob-1)<.8).sum()),
                 reconstruction_metrics=metric_dict(metric,a["reconstruction"],y))
    if "direct" in a:
        d["direct_metrics"]=metric_dict(metric,a["direct"],y)
    if "direct" in a and "reconstruction" in a:
        de,re=err(a["direct"]),err(a["reconstruction"])
        delta=de-err(p)
        d["branch_comparison"]=dict(mean_abs_prediction_difference=float(np.abs(a["direct"]-a["reconstruction"]).mean()),
            fusion_gain_vs_direct=float(delta.mean()),gain_ci=t3.group_bootstrap(delta,groups,18),
            improved_over_point01=int((delta>.01).sum()),worse_over_point01=int((delta<-.01).sum()),
            oracle_mae_diagnostic_only=float(np.minimum(de,re).mean()))
    for name,mask in dict(negative=y<0,neutral=y==0,positive=y>0,weak=np.abs(y)<=.5,
                          medium=(np.abs(y)>.5)&(np.abs(y)<2),strong=np.abs(y)>=2).items():
        if not mask.any(): continue
        r=dict(n=int(mask.sum()),mae=float(err(p)[mask].mean()),signed_bias=float((p[mask]-y[mask]).mean()),
               pred_abs_mean=float(np.abs(p[mask]).mean()),label_abs_mean=float(np.abs(y[mask]).mean()))
        if "magnitude" in a:
            r["magnitude_mean"]=float(a["magnitude"][mask].mean())
            r["magnitude_mae"]=float(np.abs(a["magnitude"][mask]-np.abs(y[mask])).mean())
            r["reconstruction_abs_mean"]=float(np.abs(a["reconstruction"][mask]).mean())
        d["subgroup"][name]=r
    return d


def merge(args):
    out=Path(args.out)
    lock=get_lock(out)
    require(not (out/"test_report.json").exists(),"Already merged")
    for tag,path in lock["prior"].items():
        for n,h in lock["prior_hashes"][tag].items():
            require(sha256(Path(path)/n)==h,"Prior results changed")
    (labels,ids,groups),preds,results=prior_results(lock["prior"],lock["items"][JOBS[0]]["config"])
    metric=MetricsTop().getMetics("mosi")
    heads={}
    for v in JOBS:
        item=lock["items"][v]
        dest=out/"jobs"/v
        r=read(dest/"report.json")
        require(r["status"]=="complete" and r["job"]==v and r["protocol"]==PROTOCOL
                and r["manifest_sha256"]==sha256(out/"locked_manifest.json")
                and r["checkpoint_sha256"]==item["checkpoint_sha256"]
                and r["epoch"]==item["selected_epoch"],"Worker binding mismatch")
        require(all(x["max_abs"]<=.002 and x["mean_abs"]<=.0002 for x in r["replay"].values()),"Replay failed")
        t3.metric_match(r["valid"],item["valid_metrics"],1e-8)
        require(sha256(dest/"predictions.npz")==r["predictions_sha256"],"Predictions changed")
        with np.load(dest/"predictions.npz",allow_pickle=False) as z:
            require(all(np.array_equal(a,z[k]) for a,k in zip((labels,ids,groups),("labels","ids","groups"))),
                    "Test sample mismatch")
            a={k:z[k] for k in z.files if k not in ("labels","ids","groups")}
        validate_heads(a,tr6.VARIANTS[v][1],len(labels))
        t3.metric_match(metric_dict(metric,a["pred"],labels),r["test"],1e-8)
        preds[v]=a["pred"]
        heads[v]=a
        results[v]=dict(epoch=r["epoch"],valid=r["valid"],test=r["test"],source="V6 new",
                        replay=r["replay"],head_diagnostics=diagnostics(a,labels,groups,metric))
    def err(v): return np.abs(preds[v].astype(np.float64)-labels)
    rows=[]
    for v in (*BASES,*JOBS):
        r=results[v]
        row=dict(variant=v,epoch=r["epoch"],source=r["source"],valid_MAE_exact=r["valid"]["MAE_exact"],
                 **{k:r["test"][k] for k in t3.METRICS})
        for base in ("v30","v32","v34a","v54"):
            delta=err(base)-err(v)
            row["MAE_gain_vs_"+base]=float(delta.mean())
            if v in JOBS:
                r["gain_vs_"+base]=t3.improvements(results[base]["test"],r["test"])
                r["mae_ci_vs_"+base]=t3.group_bootstrap(delta,groups,18)
        rows.append(row)
    a,b,c,d=[results[v]["test"]["MAE_exact"] for v in ("v30","v34a","v64","v62")]
    interaction=err("v34a")-err("v62")-err("v30")+err("v64")
    factorial=dict(original_head_gain=a-c,reverse_head_gain=b-d,
                   reverse_alignment_direct_gain=a-b,reverse_alignment_decoupled_gain=c-d,
                   interaction_gain=b+c-a-d,interaction_ci=t3.group_bootstrap(interaction,groups,18))
    with (out/"test_summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(out/"test_predictions.npz",labels=labels,ids=ids,groups=groups,
        **preds,**{f"{v}_{k}":p for v,a in heads.items() for k,p in a.items()})
    atomic(out/"head_test_report.json",{v:results[v]["head_diagnostics"] for v in JOBS})
    atomic(out/"test_report.json",dict(status="complete",protocol=PROTOCOL,n_test=len(labels),
        n_test_groups=len(np.unique(groups)),results=results,factorial=factorial,paper=t3.PAPER,
        limitations=lock["limitations"]))
    for row in rows:
        print(f"{row['variant']:5s} MAE={row['MAE_exact']:.6f} Corr={row['Corr']:.4f} Non0Acc2={row['Non0_acc_2']:.4f}")
    print("V6_TEST_COMPLETE",out.resolve(),flush=True)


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

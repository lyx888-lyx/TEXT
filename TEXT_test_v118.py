"""V11.8 fixed two-seed MOSI exploratory Test.
Only the predeclared dual-seed Valid regression shortlist v118 is scored.
Both pinned checkpoints must replay Valid before either Test job can run.
No training, calibration, checkpoint search, or other candidate Test scoring.
Historical V4 and V11 comparisons are archived predictions, not retraining.
"""
import argparse
import csv
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import TEXT_train_v3 as tr
import TEXT_train_v118 as v118
import TEXT_train_v117 as h
import TEXT_test_v3 as t3
import TEXT_utility_audit_v7 as v7
from TEXT_valid_audit import seed_all, sha256, metric_dict
from core.metric import MetricsTop

SEEDS=(18,1111)
JOBS=tuple(f"v118_seed{s}" for s in SEEDS)
BASES=("v30","v32","v34a","v112","v114")
PIN={
 "v118_seed18":(60,"340698ce01512d6e308c9836ccf42ad3841e6d0225c6f375945d6f3059ce4d1f"),
 "v118_seed1111":(86,"b7bf4631b3fc9a08536fc2b50541917ed267fa7535532d3eb0886fa6c364ddea"),
}
SCREEN_PINS={
 "report.json":"492a08591bbcc462a496d8428a10cd5cfc7dabed124acd6399e50eb40ce8cba7",
 "valid_predictions.npz":"6bcc44149ddb06f64821d9248288e7f0b4df948694cbd756489c76b2937d3799",
}
V4_PINS={
 "locked_manifest.json":"81142e7851089d09dd907df4290b61b4dd20a70836fb9ee794cb349b82d6b422",
 "test_report.json":"66d4a6f9a92d06942988dccfdf5a15f679bf5ce6c596d4e39c5862e9963eb554",
 "test_predictions.npz":"e2b111ee3381ebc4caa03a896126c78676fbe2075f0a118e3eb3df9217e45f3b",
}
V11_PINS={
 "locked_manifest.json":"4c03644076b62fffaa7992c54c01ebc8f7b8da7bbab1ef50f0d2be78e7f415d4",
 "test_report.json":"171eeb9263058b9a4ea87617a3383aaf89f79d1df24b7abe97d61fdd11d2241b",
 "two_seed_predictions.npz":"8c44638a030cdf111219b71b8b64224515aa0afaf8cf1936a77d2d51bdbcc3fe",
 "two_seed_report.json":"0dd442640e4f73fc130af0d3df4c132f5627660c21d614d920de2e741c00754e",
}
V11_18_PINS={
 "locked_manifest.json":"3ce568af9feb4e4566ce87d228b4c0ecb50a6d64505f95b8b529401882fc57b1",
 "test_report.json":"6fae562151823c60380d6ff1dffb69b27fddb0c795312135b13b444721b21912",
 "test_predictions.npz":"2c2bab8fb057e91b7b1544f42120e6aa2fb7e1f388b8d1940ed34fd1b4ab6b1b",
}
PROTOCOL="V118 exploratory MOSI Test; fixed dual-seed Valid regression shortlist; joint replay release"
INFERENCE="eval; deterministic no-drop; original training batch size; fixed order"
require=t3.require
read=t3.read_json
atomic=tr.atomic_json

def key(v,s): return f"{v}_seed{s}"

def verify_hashes(root,pins):
    for name,digest in pins.items():
        require(sha256(Path(root)/name)==digest,"Archive fingerprint mismatch: "+str(Path(root)/name))

def prior_metadata(paths,items,screen):
    """Only metadata validation before joint release; no new Test inference."""
    v4=Path(paths["v4"])
    v11=Path(paths["v11"])
    v18=Path(paths["v11_18"])
    l4,r4=read(v4/"locked_manifest.json"),read(v4/"test_report.json")
    l11,r11=read(v11/"locked_manifest.json"),read(v11/"test_report.json")
    l18,r18=read(v18/"locked_manifest.json"),read(v18/"test_report.json")
    for l,r in ((l4,r4),(l11,r11),(l18,r18)):
        require(l["inference"]==INFERENCE and r["status"]=="complete" and r["n_test"]==686,
                "Historical protocol mismatch")
    require(tuple(r4["seeds"])==SEEDS and tuple(l11["jobs"])==("v112","v114")
            and tuple(l18["jobs"])==("v112","v114"),"Historical jobs mismatch")
    summary=read(v11/"two_seed_report.json")
    require(tuple(summary["seeds"])==SEEDS and summary["predictions_sha256"]==V11_PINS["two_seed_predictions.npz"],
            "Historical aggregate binding mismatch")
    results={}
    for s in SEEDS:
        for v in BASES:
            k=key(v,s)
            cfg=items[key("v118",s)]["config"]
            if v in ("v30","v32","v34a"):
                i=l4["items"][k]
                r=r4["results"][k]
            else:
                l,report=(l18,r18) if s==18 else (l11,r11)
                i=l["items"][v]
                r=report["results"][v]
            vr=screen["results"][k]
            require(i["variant"]==v and all(i["config"][n]==cfg[n] for n in t3.MATCH)
                    and i["config"]==vr["config"] and r["epoch"]==i["selected_epoch"]==vr["epoch"],
                    "Historical training binding mismatch: "+k)
            t3.metric_match(r["valid"],i["valid_metrics"],1e-8)
            t3.metric_match(r["valid"],vr["metrics"],1e-8)
            results[k]=dict(variant=v,seed=s,epoch=r["epoch"],valid=r["valid"],test=r["test"],
                            source="V4 reused" if v in ("v30","v32","v34a") else "V11 reused")
    return results,summary

def prepare(args):
    root=Path(args.runs)
    screen=Path(args.screen).resolve()
    verify_hashes(screen,SCREEN_PINS)
    sr=read(screen/"report.json")
    require(sr["status"]=="complete" and sr["protocol"]==v118.PROTOCOL
            and sr["jobs"]==[dict(variant=v,seed=s) for v,s in v118.JOBS]
            and sr["stable_vs_v34a_shortlist"]==[dict(variant="v118",baseline="v34a",regression=True,classification=False)],
            "Unexpected V118 shortlist")
    dh=sha256(args.data)
    bh=sha256(Path(args.bert_path)/"config.json")
    items={}
    with np.load(screen/"valid_predictions.npz",allow_pickle=False) as z:
        ref=tuple(z[n] for n in ("labels","ids","groups"))
        for s in SEEDS:
            k=key("v118",s)
            r,p,sample=v118.load_new(root,"v118",s)
            cfg=r["config"]
            require(r==sr["results"][k] and (r["epoch"],r["checkpoint_sha256"])==PIN[k],
                    "Pinned training result mismatch: "+k)
            require(all(np.array_equal(a,b) for a,b in zip(ref,sample)) and np.array_equal(p,z[k]),
                    "Screen prediction mismatch")
            require(cfg["data_sha256"]==dh and cfg["bert_config_sha256"]==bh
                    and cfg["protocol"]=="train only; validation only; no test scoring"
                    and cfg["trainable_parameters"]==113432226,"Data/model mismatch")
            base=sr["results"][key("v34a",s)]
            bm=metric_dict(MetricsTop().getMetics("mosi"),z[key("v34a",s)],ref[0])
            t3.metric_match(bm,base["metrics"],1e-8)
            require(all(cfg[n]==base["config"][n] for n in t3.MATCH),"Direct baseline config mismatch")
            gains=t3.improvements(bm,r["metrics"])
            require(h.screen_rule(gains)["regression"],"Prespecified regression screen failed")
            d=(root/f"v11_mosi_v118_seed{s}").resolve()
            items[k]=dict(variant="v118",seed=s,config=cfg,checkpoint=str(d/"best_mae.pth"),
                checkpoint_sha256=r["checkpoint_sha256"],valid_npz=str(d/"best_mae_valid.npz"),
                valid_npz_sha256=r["valid_npz_sha256"],selected_epoch=r["epoch"],valid_metrics=r["metrics"])
    require(all(items[JOBS[0]]["config"][n]==items[JOBS[1]]["config"][n] for n in t3.MATCH if n!="seed"),
            "Cross-seed configuration mismatch")
    paths=dict(v4=str(Path(args.prior_v4).resolve()),v11=str(Path(args.prior_v11).resolve()),
               v11_18=str(Path(args.prior_v11_seed18).resolve()))
    pins=dict(v4=V4_PINS,v11=V11_PINS,v11_18=V11_18_PINS)
    for tag,path in paths.items(): verify_hashes(path,pins[tag])
    prior_metadata(paths,items,sr)
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    (out/"jobs").mkdir()
    for k in JOBS: (out/"jobs"/k).mkdir()
    atomic(out/"locked_manifest.json",dict(protocol=PROTOCOL,inference=INFERENCE,jobs=JOBS,
        items=items,git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        data=str(Path(args.data).resolve()),data_sha256=dh,bert_path=str(Path(args.bert_path).resolve()),
        bert_config_sha256=bh,screen=str(screen),screen_hashes=SCREEN_PINS,prior=paths,prior_hashes=pins,
        limitations=["Previously inspected MOSI Test; exploratory, not independent final holdout.",
                     "Two seeds, same Test videos; group bootstrap conditional on trained models.",
                     "Only V118 released; no V117b/c Test; no Test-based tuning.",
                     "Historical predictions reused; no baseline forward replay in this run.",
                     "BERT config hash does not fingerprint every pretrained tensor.",
                     "Paper comparison descriptive; protocol may differ.",
                     "Subgroups and intervals exploratory and unadjusted."]))
    print("V118_TEST_PREPARE_COMPLETE",out.resolve(),flush=True)

def get_lock(out):
    l=read(out/"locked_manifest.json")
    require(l["protocol"]==PROTOCOL and l["inference"]==INFERENCE
            and tuple(l["jobs"])==JOBS and set(l["items"])==set(JOBS),"Manifest mismatch")
    require(subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()==l["git_commit"],"Git changed")
    require(sha256(l["data"])==l["data_sha256"] and sha256(Path(l["bert_path"])/"config.json")==
            l["bert_config_sha256"],"Data/BERT config changed")
    require(l["screen_hashes"]==SCREEN_PINS and l["prior_hashes"]==dict(v4=V4_PINS,v11=V11_PINS,v11_18=V11_18_PINS)
            and set(l["prior"])=={"v4","v11","v11_18"},"Archive pins changed")
    verify_hashes(l["screen"],SCREEN_PINS)
    for tag,path in l["prior"].items(): verify_hashes(path,l["prior_hashes"][tag])
    sr=read(Path(l["screen"])/"report.json")
    for k,i in l["items"].items():
        r=sr["results"][k]
        require(i["variant"]=="v118" and i["seed"]==r["seed"] and i["config"]==r["config"]
                and i["valid_metrics"]==r["metrics"] and i["valid_npz_sha256"]==r["valid_npz_sha256"]
                and (i["selected_epoch"],i["checkpoint_sha256"])==PIN[k]
                and sha256(i["checkpoint"])==i["checkpoint_sha256"]
                and sha256(i["valid_npz"])==i["valid_npz_sha256"],"Checkpoint/Valid binding changed")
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
    model=v118.TEXTV118(ma,cfg["alignment"])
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
        saved=z["pred"].reshape(-1)
        require(p.shape==saved.shape==(229,) and np.isfinite(p).all(),"Invalid replay predictions")
        diff=np.abs(p-saved)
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
    print("V118_VALID_REPLAY_PASS",args.job,r,flush=True)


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
    print("V118_JOINT_TEST_RELEASE_COMPLETE",flush=True)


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
    require(p.shape==(686,) and np.isfinite(p).all(),"Invalid Test predictions")
    np.savez_compressed(dest/"predictions.npz",pred=p,labels=y.numpy(),ids=ids,groups=g)
    atomic(dest/"report.json",dict(status="complete",protocol=PROTOCOL,job=args.job,
        release_sha256=sha256(out/"release.json"),manifest_sha256=sha256(out/"locked_manifest.json"),
        checkpoint_sha256=item["checkpoint_sha256"],epoch=item["selected_epoch"],
        valid=item["valid_metrics"],test=m,replay=r,predictions_sha256=sha256(dest/"predictions.npz")))
    print("V118_TEST_JOB_COMPLETE",args.job,m,flush=True)



def diagnostics(p,y):
    d=dict(pred_mean=float(p.mean()),label_mean=float(y.mean()),signed_bias=float((p-y).mean()),
           pred_abs_mean=float(np.abs(p).mean()),label_abs_mean=float(np.abs(y).mean()),subgroups={})
    for n,m in dict(negative=y<0,positive=y>0,neutral=y==0,weak=np.abs(y)<=.5,
                    medium=(np.abs(y)>.5)&(np.abs(y)<2),strong=np.abs(y)>=2,
                    strong_negative=y<=-2,strong_positive=y>=2).items():
        if m.any():
            d["subgroups"][n]=dict(n=int(m.sum()),mae=float(np.abs(p[m].astype(np.float64)-y[m]).mean()),
                signed_bias=float((p[m]-y[m]).mean()),pred_abs_mean=float(np.abs(p[m]).mean()),
                label_abs_mean=float(np.abs(y[m]).mean()))
    return d

def merge(args):
    out=Path(args.out)
    l=get_lock(out)
    check_release(out,l)
    require(not (out/"test_report.json").exists(),"Already merged")
    results,summary=prior_metadata(l["prior"],l["items"],read(Path(l["screen"])/"report.json"))
    metric=MetricsTop().getMetics("mosi")
    preds={}
    with np.load(Path(l["prior"]["v4"])/"test_predictions.npz",allow_pickle=False) as z4, \
         np.load(Path(l["prior"]["v11"])/"two_seed_predictions.npz",allow_pickle=False) as z11, \
         np.load(Path(l["prior"]["v11_18"])/"test_predictions.npz",allow_pickle=False) as z18:
        y,ids,g=(z4[n] for n in ("labels","ids","groups"))
        require(y.shape==(686,) and len(np.unique(ids))==686 and len(np.unique(g))==31
                and np.isfinite(y).all(),"Historical sample invalid")
        for z in (z11,z18):
            require(all(np.array_equal(a,z[n]) for a,n in zip((y,ids,g),("labels","ids","groups"))),
                    "Historical sample mismatch")
        for k,r in results.items():
            v,s=r["variant"],r["seed"]
            p=z11[k].reshape(-1)
            require(p.shape==y.shape and np.isfinite(p).all(),"Invalid prior predictions")
            if v in ("v30","v32","v34a"):
                require(np.array_equal(p,z4[k].reshape(-1)),"V4 prediction differs")
            if s==18:
                require(np.array_equal(p,z18[v].reshape(-1)),"Seed18 prediction differs")
            t3.metric_match(metric_dict(metric,p,y),r["test"],1e-8)
            preds[k]=p
        for v in BASES:
            m={n:float(np.mean([results[key(v,s)]["test"][n] for s in SEEDS])) for n in t3.METRICS}
            t3.metric_match(m,summary["means"][v],1e-8)
    for k in JOBS:
        i=l["items"][k]
        dest=out/"jobs"/k
        r=read(dest/"report.json")
        require(r["status"]=="complete" and r["protocol"]==PROTOCOL and r["job"]==k
                and r["manifest_sha256"]==sha256(out/"locked_manifest.json")
                and r["release_sha256"]==sha256(out/"release.json")
                and r["checkpoint_sha256"]==i["checkpoint_sha256"] and r["epoch"]==i["selected_epoch"],
                "Worker binding mismatch")
        rr=r["replay"]
        require(0<=rr["max_abs"]<=.002 and 0<=rr["mean_abs"]<=.0002
                and abs(rr["metrics"]["MAE_exact"]-i["valid_metrics"]["MAE_exact"])<=.0002,
                "Scoring replay failed")
        t3.metric_match(r["valid"],i["valid_metrics"],1e-8)
        require(sha256(dest/"predictions.npz")==r["predictions_sha256"],"Prediction changed")
        with np.load(dest/"predictions.npz",allow_pickle=False) as z:
            require(all(np.array_equal(a,z[n]) for a,n in zip((y,ids,g),("labels","ids","groups"))),
                    "Test sample mismatch")
            p=z["pred"]
        require(p.shape==y.shape and np.isfinite(p).all(),"Invalid prediction")
        t3.metric_match(metric_dict(metric,p,y),r["test"],1e-8)
        preds[k]=p
        results[k]=dict(variant="v118",seed=i["seed"],epoch=r["epoch"],valid=r["valid"],test=r["test"],
                        replay=rr,source="V118 new")
    errors={k:np.abs(p.astype(np.float64)-y) for k,p in preds.items()}
    contrasts=[]
    subgroup=[]
    rows=[]
    for s in SEEDS:
        for v in (*BASES,"v118"):
            k=key(v,s)
            r=results[k]
            r["diagnostics"]=diagnostics(preds[k],y)
            rows.append(dict(variant=v,seed=s,epoch=r["epoch"],source=r["source"],
                valid_MAE_exact=r["valid"]["MAE_exact"],**{n:r["test"][n] for n in t3.METRICS},
                gain_vs_v34a=float((errors[key("v34a",s)]-errors[k]).mean())))
            for n,d in r["diagnostics"]["subgroups"].items():
                subgroup.append(dict(variant=v,seed=s,region=n,**d))
        for b in BASES:
            k=key("v118",s)
            a=key(b,s)
            d=errors[a]-errors[k]
            contrasts.append(dict(variant="v118",seed=s,baseline=b,mae_gain=float(d.mean()),
                ci=v7.interval(d,g),positive_groups=int(sum(d[g==x].mean()>0 for x in np.unique(g))),
                improved_over_point01=int((d>.01).sum()),worse_over_point01=int((d<-.01).sum()),
                metric_gains=t3.improvements(results[a]["test"],results[k]["test"])))
    means={}
    meanrows=[]
    for v in (*BASES,"v118"):
        ms=[results[key(v,s)]["test"] for s in SEEDS]
        means[v]={n:float(np.mean([m[n] for m in ms])) for n in t3.METRICS}
        row=dict(variant=v,n_seeds=2)
        for n in t3.METRICS:
            row[n+"_seed18"],row[n+"_seed1111"]=ms[0][n],ms[1][n]
            row[n+"_mean"]=means[v][n]
            row[n+"_sd"]=float(np.std([m[n] for m in ms],ddof=1))
        meanrows.append(row)
    replication=[]
    for b in BASES:
        ds=np.stack([errors[key(b,s)]-errors[key("v118",s)] for s in SEEDS])
        d=ds.mean(0)
        replication.append(dict(variant="v118",baseline=b,
            seed_gains={str(s):float(x.mean()) for s,x in zip(SEEDS,ds)},
            mean_gain=float(d.mean()),conditional_video_ci=v7.interval(d,g),
            both_seeds_positive=bool((ds.mean(1)>0).all()),
            mean_metric_gains=t3.improvements(means[b],means["v118"])))
    for name,table in (("test_summary.csv",rows),("two_seed_summary.csv",meanrows),("subgroups.csv",subgroup)):
        with (out/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    np.savez_compressed(out/"test_predictions.npz",labels=y,ids=ids,groups=g,**preds)
    report=dict(status="complete",protocol=PROTOCOL,seeds=SEEDS,n_test=len(y),n_test_groups=len(np.unique(g)),
        results=results,contrasts=contrasts,means=means,replication=replication,
        predictions_sha256=sha256(out/"test_predictions.npz"),paper=t3.PAPER,
        limitations=l["limitations"])
    atomic(out/"test_report.json",report)
    print("V118_TWO_SEED_SUMMARY",means,flush=True)
    print("V118_PAIRED_REPLICATION",replication,flush=True)
    print("V118_TEST_COMPLETE",out.resolve(),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    q=sub.add_parser("prepare")
    q.add_argument("--runs",default="audit_outputs")
    q.add_argument("--screen",required=True)
    q.add_argument("--prior-v4",required=True)
    q.add_argument("--prior-v11",required=True)
    q.add_argument("--prior-v11-seed18",required=True)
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

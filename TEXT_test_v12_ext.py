"""Fixed three-seed exploratory MOSI Test for V12.3 and its paired V3.4a.

Only V123 at seeds 18/1111/1112 and V34a at 1112 are new inference
jobs. All four must replay saved Valid predictions before joint release.
No training, threshold tuning, checkpoint search, or Test-based selection.
Reuse the pinned V118 historical Test archive for the common two seeds.
"""
import argparse
import csv
import subprocess
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import TEXT_train_v3 as tr
import TEXT_train_v12 as v12
import TEXT_train_v12_ext as ext
import TEXT_train_v117 as h
import TEXT_test_v3 as t3
import TEXT_utility_audit_v7 as v7
from TEXT_valid_audit import seed_all, sha256, metric_dict
from core.metric import MetricsTop

SEEDS=(18,1111,1112)
COMMON=(18,1111)
JOBS=("v123_seed18","v123_seed1111","v123_seed1112","v34a_seed1112")
BASES=("v30","v32","v34a","v112","v114","v118")
PIN={
 "v123_seed18":(66,"ebfbe269aa29783e47aa158a8190b917faee80cfe80213f74f7fb314570f9313"),
 "v123_seed1111":(126,"38eb714d5116c80a30100cb42895269dac7aa83052f6cac656c6bf1ec6cf933c"),
 "v123_seed1112":(50,"e5a89790beafeafc6bc1f5be9a21784de81a7d599eb4dca24981626f3cbf84ba"),
 "v34a_seed1112":(27,"75616a7827ebb7d42d98dcf00e56b07edc5795058c12a9e57e72a96c0965fff2"),
}
SCREEN_PINS={
 "report.json":"fb8ac82ca06abb20ce15f99cdcd866624dbe1332db097494b798a810ef0dd8bd",
 "valid_predictions.npz":"1350d7cd499598de429f53dd37c06b11fc12dd85b5e838c8eda83f210d95f72b",
}
HISTORY_PINS={
 "locked_manifest.json":"1165d676ed72eee984417ecf7edd085f6c786e1ae2faa15c3592a833c2bc59ae",
 "test_report.json":"f628bae108fc6a17962effbbbe1e3bda02540da2c528512f482b2cc8d05438b8",
 "test_predictions.npz":"9d879da69332eae33e7ec135b3888024bdc111d1d42ebf1310c2e6fcfb2cb0fc",
}
PROTOCOL="V12 extension exploratory MOSI Test; fixed three-seed V123 with matched V34a; joint four-job release"
INFERENCE="eval; deterministic no-drop; original training batch size; fixed order"
require=t3.require
read=t3.read_json
atomic=tr.atomic_json
key=h.key

def verify_hashes(root,pins):
    for name,digest in pins.items():
        require(sha256(Path(root)/name)==digest,"Archive fingerprint mismatch: "+str(Path(root)/name))

def prior_metadata(root,screen,dh,bh):
    lock=read(Path(root)/"locked_manifest.json")
    report=read(Path(root)/"test_report.json")
    expected={key(v,s) for v in BASES for s in COMMON}
    require(lock["inference"]==INFERENCE and lock["data_sha256"]==dh and lock["bert_config_sha256"]==bh
            and report["status"]=="complete" and report["n_test"]==686 and report["n_test_groups"]==31
            and tuple(report["seeds"])==COMMON and set(report["results"])==expected
            and report["predictions_sha256"]==HISTORY_PINS["test_predictions.npz"],
            "Historical V118 archive mismatch")
    results={}
    for k in sorted(expected):
        r=report["results"][k]
        vr=screen["results"][k]
        cfg=vr["config"]
        require(k==key(r["variant"],r["seed"]) and r["variant"]==vr["variant"]
                and r["seed"]==vr["seed"] and r["epoch"]==vr["epoch"]
                and cfg["data_sha256"]==dh and cfg["bert_config_sha256"]==bh
                and all(cfg[n]==screen["results"][key("v34a",r["seed"])]["config"][n] for n in t3.MATCH),
                "Historical binding mismatch: "+k)
        t3.metric_match(r["valid"],vr["metrics"],1e-8)
        results[k]=dict(variant=r["variant"],seed=r["seed"],epoch=r["epoch"],
                        valid=r["valid"],test=r["test"],source="V118 archived Test")
    return results,report

def prepare(args):
    root=Path(args.runs)
    screen=Path(args.screen).resolve()
    verify_hashes(screen,SCREEN_PINS)
    sr=read(screen/"report.json")
    require(sr["status"]=="complete" and sr["protocol"]==ext.PROTOCOL
            and sr["jobs"]==[dict(variant=v,seed=s) for v,s in ext.JOBS]
            and sr["three_seed_shortlist"]==["v123"]
            and sr["three_seed_gate"]["pass_primary"] and sr["three_seed_gate"]["pass_strict_same_channel"],
            "Unexpected V12 extension shortlist")
    dh=sha256(args.data)
    bh=sha256(Path(args.bert_path)/"config.json")
    metric=MetricsTop().getMetics("mosi")
    items={}
    rows=[]
    with np.load(screen/"valid_predictions.npz",allow_pickle=False) as z:
        ref=tuple(z[n] for n in ("labels","ids","groups"))
        require(ref[0].shape==(229,) and len(np.unique(ref[1]))==229 and len(np.unique(ref[2]))==10,
                "Valid sample mismatch")
        for k in JOBS:
            vr=sr["results"][k]
            v,s=vr["variant"],vr["seed"]
            r,p,sample=ext.load_baseline(root,v,s) if v=="v34a" else v12.load_new(root,v,s)
            cfg=r["config"]
            require(k==key(v,s) and r==vr and (r["epoch"],r["checkpoint_sha256"])==PIN[k],
                    "Pinned training result mismatch: "+k)
            require(all(np.array_equal(a,b) for a,b in zip(ref,sample)) and np.array_equal(p,z[k]),
                    "Screen prediction mismatch")
            require(cfg["data_sha256"]==dh and cfg["bert_config_sha256"]==bh
                    and cfg["protocol"]=="train only; validation only; no test scoring"
                    and cfg["trainable_parameters"]==v12.PARAMS,"Data/model mismatch")
            if s!=18:
                require(cfg["v12_ext_protocol"]==ext.RECIPE,"Extension config mismatch")
            prefix="v3" if v=="v34a" else "v12"
            d=(root/f"{prefix}_mosi_{v}_seed{s}").resolve()
            items[k]=dict(variant=v,seed=s,config=cfg,checkpoint=str(d/"best_mae.pth"),
                checkpoint_sha256=r["checkpoint_sha256"],valid_npz=str(d/"best_mae_valid.npz"),
                valid_npz_sha256=r["valid_npz_sha256"],selected_epoch=r["epoch"],valid_metrics=r["metrics"])
        for s in SEEDS:
            k,b=key("v123",s),key("v34a",s)
            bm=metric_dict(metric,z[b],ref[0])
            vm=metric_dict(metric,z[k],ref[0])
            t3.metric_match(bm,sr["results"][b]["metrics"],1e-8)
            t3.metric_match(vm,sr["results"][k]["metrics"],1e-8)
            require(all(sr["results"][b]["config"][n]==items[k]["config"][n] for n in t3.MATCH),
                    "Unmatched direct baseline")
            gains=t3.improvements(bm,vm)
            rows.append(dict(seed=s,mae_gain=gains["MAE_exact"],screen=h.screen_rule(gains)))
    gate=ext.replication_gate(rows)
    require(gate==sr["three_seed_gate"] and gate["pass_primary"] and gate["pass_strict_same_channel"],
            "Recomputed three-seed screen failed")
    require(all(i["config"][n]==items[JOBS[0]]["config"][n] for i in items.values()
                for n in t3.MATCH if n!="seed"),"Cross-seed budget mismatch")
    history=Path(args.prior_v118).resolve()
    verify_hashes(history,HISTORY_PINS)
    prior_metadata(history,sr,dh,bh)
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    for k in JOBS: (out/"jobs"/k).mkdir(parents=True)
    atomic(out/"locked_manifest.json",dict(protocol=PROTOCOL,inference=INFERENCE,jobs=JOBS,
        items=items,git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        data=str(Path(args.data).resolve()),data_sha256=dh,bert_path=str(Path(args.bert_path).resolve()),
        bert_config_sha256=bh,screen=str(screen),screen_hashes=SCREEN_PINS,prior=str(history),
        prior_hashes=HISTORY_PINS,valid_gate=gate,
        limitations=["Previously inspected MOSI Test; exploratory, not independent final holdout.",
                     "Three training seeds share the same Test videos; group bootstrap conditional on trained models.",
                     "Only V123 and new V34a baseline released; no V121/V122 Test.",
                     "No Test-based threshold, weight or checkpoint tuning.",
                     "Historical two-seed predictions reused without new forward replay.",
                     "BERT config fingerprint is not a hash of every pretrained tensor.",
                     "Paper comparison descriptive; protocol may differ.",
                     "Subgroups and intervals exploratory and unadjusted."]))
    print("V12_EXT_TEST_PREPARE_COMPLETE",out.resolve(),flush=True)

def get_lock(out):
    l=read(out/"locked_manifest.json")
    require(l["protocol"]==PROTOCOL and l["inference"]==INFERENCE
            and tuple(l["jobs"])==JOBS and set(l["items"])==set(JOBS),"Manifest mismatch")
    require(subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()==l["git_commit"],"Git changed")
    require(sha256(l["data"])==l["data_sha256"] and sha256(Path(l["bert_path"])/"config.json")==
            l["bert_config_sha256"],"Data/BERT config changed")
    require(l["screen_hashes"]==SCREEN_PINS and l["prior_hashes"]==HISTORY_PINS,"Archive pins changed")
    verify_hashes(l["screen"],SCREEN_PINS)
    verify_hashes(l["prior"],HISTORY_PINS)
    sr=read(Path(l["screen"])/"report.json")
    require(l["valid_gate"]==sr["three_seed_gate"],"Gate changed")
    for k,i in l["items"].items():
        r=sr["results"][k]
        require(i["variant"]==r["variant"] and i["seed"]==r["seed"] and i["config"]==r["config"]
                and i["valid_metrics"]==r["metrics"] and i["valid_npz_sha256"]==r["valid_npz_sha256"]
                and i["config"]["data_sha256"]==l["data_sha256"]
                and i["config"]["bert_config_sha256"]==l["bert_config_sha256"]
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
    model=(v12.TEXTV12(ma,cfg["alignment"]) if item["variant"]=="v123"
           else v12.BASE(ma,cfg["alignment"]))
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
    print("V12_EXT_VALID_REPLAY_PASS",args.job,r,flush=True)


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
    print("V12_EXT_JOINT_TEST_RELEASE_COMPLETE",flush=True)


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
    print("V12_EXT_TEST_JOB_COMPLETE",args.job,m,flush=True)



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
    results,summary=prior_metadata(l["prior"],read(Path(l["screen"])/"report.json"),
                                   l["data_sha256"],l["bert_config_sha256"])
    metric=MetricsTop().getMetics("mosi")
    preds={}
    with np.load(Path(l["prior"])/"test_predictions.npz",allow_pickle=False) as z:
        y,ids,g=(z[n] for n in ("labels","ids","groups"))
        require(y.shape==ids.shape==g.shape==(686,) and len(np.unique(ids))==686
                and len(np.unique(g))==31 and np.isfinite(y).all(),"Historical sample invalid")
        require(set(z.files)==set(results)|{"labels","ids","groups"},"Historical prediction keys mismatch")
        for k,r in results.items():
            p=z[k].reshape(-1)
            require(p.shape==y.shape and np.isfinite(p).all(),"Invalid prior predictions")
            t3.metric_match(metric_dict(metric,p,y),r["test"],1e-8)
            preds[k]=p
        for v in BASES:
            m={n:float(np.mean([results[key(v,s)]["test"][n] for s in COMMON])) for n in t3.METRICS}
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
        results[k]=dict(variant=i["variant"],seed=i["seed"],epoch=r["epoch"],valid=r["valid"],test=r["test"],
                        replay=rr,source="V12 extension new")
    require(len(results)==16 and len(preds)==16,"Unexpected model count")
    errors={k:np.abs(p.astype(np.float64)-y) for k,p in preds.items()}
    contrasts=[]
    subgroup=[]
    rows=[]
    for k,r in results.items():
        v,s=r["variant"],r["seed"]
        r["diagnostics"]=diagnostics(preds[k],y)
        rows.append(dict(variant=v,seed=s,epoch=r["epoch"],source=r["source"],
            valid_MAE_exact=r["valid"]["MAE_exact"],**{n:r["test"][n] for n in t3.METRICS},
            gain_vs_v34a=float((errors[key("v34a",s)]-errors[k]).mean())))
        for n,d in r["diagnostics"]["subgroups"].items():
            subgroup.append(dict(variant=v,seed=s,region=n,**d))
    for s in SEEDS:
        for b in (BASES if s in COMMON else ("v34a",)):
            k,a=key("v123",s),key(b,s)
            d=errors[a]-errors[k]
            contrasts.append(dict(variant="v123",seed=s,baseline=b,mae_gain=float(d.mean()),
                ci=v7.interval(d,g),positive_groups=int(sum(d[g==x].mean()>0 for x in np.unique(g))),
                improved_over_point01=int((d>.01).sum()),worse_over_point01=int((d<-.01).sum()),
                metric_gains=t3.improvements(results[a]["test"],results[k]["test"])))
    def means_for(v,seeds):
        ms=[results[key(v,s)]["test"] for s in seeds]
        return {n:float(np.mean([m[n] for m in ms])) for n in t3.METRICS}
    def mean_table(variants,seeds):
        table=[]
        for v in variants:
            ms=[results[key(v,s)]["test"] for s in seeds]
            row=dict(variant=v,n_seeds=len(seeds),seeds=";".join(map(str,seeds)))
            for n in t3.METRICS:
                for s,m in zip(seeds,ms): row[n+f"_seed{s}"]=m[n]
                row[n+"_mean"]=float(np.mean([m[n] for m in ms]))
                row[n+"_sd"]=float(np.std([m[n] for m in ms],ddof=1))
            table.append(row)
        return table
    def aggregate(b,seeds):
        ds=np.stack([errors[key(b,s)]-errors[key("v123",s)] for s in seeds])
        d=ds.mean(0)
        masks=dict(negative=y<0,positive=y>0,neutral=y==0,weak=np.abs(y)<=.5,
                   medium=(np.abs(y)>.5)&(np.abs(y)<2),strong=np.abs(y)>=2,
                   strong_negative=y<=-2,strong_positive=y>=2)
        return dict(variant="v123",baseline=b,seeds=list(seeds),n_seeds=len(seeds),
            seed_gains={str(s):float(x.mean()) for s,x in zip(seeds,ds)},
            mean_gain=float(d.mean()),conditional_video_ci=v7.interval(d,g),
            all_mae_positive=bool((ds.mean(1)>0).all()),
            positive_groups=int(sum(d[g==x].mean()>0 for x in np.unique(g))),
            mean_metric_gains=t3.improvements(means_for(b,seeds),means_for("v123",seeds)),
            subgroup_gains={n:float(d[m].mean()) for n,m in masks.items() if m.any()},
            subgroup_contributions={n:float(d[m].sum()/len(d)) for n,m in masks.items() if m.any()})
    two=[aggregate(b,COMMON) for b in BASES]
    three=aggregate("v34a",SEEDS)
    two_means={v:means_for(v,COMMON) for v in (*BASES,"v123")}
    three_means={v:means_for(v,SEEDS) for v in ("v34a","v123")}
    for name,table in (("test_summary.csv",rows),("two_seed_summary.csv",mean_table((*BASES,"v123"),COMMON)),
                       ("three_seed_summary.csv",mean_table(("v34a","v123"),SEEDS)),("subgroups.csv",subgroup)):
        with (out/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    np.savez_compressed(out/"test_predictions.npz",labels=y,ids=ids,groups=g,**preds)
    report=dict(status="complete",protocol=PROTOCOL,seeds=SEEDS,common_seeds=COMMON,
        n_test=len(y),n_test_groups=len(np.unique(g)),results=results,contrasts=contrasts,
        two_seed_means=two_means,three_seed_means=three_means,two_seed_replication=two,
        three_seed_replication=three,predictions_sha256=sha256(out/"test_predictions.npz"),
        paper=t3.PAPER,limitations=l["limitations"])
    atomic(out/"test_report.json",report)
    print("V12_EXT_THREE_SEED_TEST_SUMMARY",three_means,flush=True)
    print("V12_EXT_THREE_SEED_TEST_REPLICATION",three,flush=True)
    print("V12_EXT_TEST_COMPLETE",out.resolve(),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    q=sub.add_parser("prepare")
    q.add_argument("--runs",default="audit_outputs")
    q.add_argument("--screen",required=True)
    q.add_argument("--prior-v118",required=True)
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

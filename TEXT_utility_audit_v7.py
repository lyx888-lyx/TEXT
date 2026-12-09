"""V7.0: frozen modality-task utility audit, MOSI Train/Valid only.

Four existing V3 checkpoints (v30/v34a, seeds 18/1111). No optimizer,
new training, Test loader calls, or selection policy. Two perturbations:
blank/zero and three fixed label-independent cross-video donor draws.
Audio/visual bundles include raw feature + generated explanation; separate
raw/clue interventions are secondary diagnostics. Train is optional and
in-sample, never used for the primary decision.
"""
import argparse
import csv
import itertools
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import TEXT_test_v3 as audit
import TEXT_train_v3 as tr
from TEXT_valid_audit import sha256, metric_dict
from core.metric import MetricsTop

JOBS=tuple(f"{v}_seed{s}" for s in (18,1111) for v in ("v30","v34a"))
PRIMARY=("text","audio_bundle","visual_bundle")
SECONDARY=("audio_raw","visual_raw","audio_clue","visual_clue")
TARGETS={
    "text":("text",),
    "audio_bundle":("audio","audio_clue"),
    "visual_bundle":("visual","visual_clue"),
    "audio_raw":("audio",),
    "visual_raw":("visual",),
    "audio_clue":("audio_clue",),
    "visual_clue":("visual_clue",),
}
REPS=3
DONOR_SEED=710018
BOOT_SEED=720018
PROTOCOL="V7.0 frozen modality-task intervention; Train/Valid only; deterministic no-drop"
require=audit.require
read=audit.read_json
atomic=tr.atomic_json


def conditions(split):
    targets=PRIMARY+SECONDARY if split=="valid" else PRIMARY
    return ("clean",)+tuple(c for m in targets for c in
                            (m+"_blank",*(f"{m}_swap{i}" for i in range(REPS))))


def donors(groups,split):
    rng=np.random.default_rng(DONOR_SEED+(0 if split=="valid" else 1))
    pools={g:np.flatnonzero(groups!=g) for g in np.unique(groups)}
    require(all(len(p)>0 for p in pools.values()),"No cross-video donor")
    ds=np.array([[rng.choice(pools[g]) for g in groups] for _ in range(REPS)],dtype=np.int64)
    require(np.all(groups[ds]!=groups[None,:]),"Cross-video donor violation")
    return ds


def prepare(args):
    items={}
    old=audit.CANDIDATES
    try:
        audit.CANDIDATES=("v30","v34a")
        for s in (18,1111):
            a=SimpleNamespace(runs=args.runs,data=args.data,bert_path=args.bert_path,seed=s)
            manifest,_=audit.preflight(a)
            for i in manifest:
                items[f"{i['variant']}_seed{s}"]=i
    finally:
        audit.CANDIDATES=old
    require(set(items)==set(JOBS),"Incomplete checkpoint set")
    cfg=items[JOBS[0]]["config"]
    keys=tuple(k for k in audit.MATCH if k!="seed")+("trainable_parameters",)
    ref=None
    for i in items.values():
        require(all(i["config"][k]==cfg[k] for k in keys),"Unmatched training configuration")
        require(i["config"]["batch_size"]==64,"Unexpected batch size")
        with np.load(i["valid_npz"],allow_pickle=False) as z:
            sample=tuple(z[k] for k in ("labels","ids","groups"))
            require(len(sample[0])==229 and len(np.unique(sample[1]))==229,"Unexpected Valid sample count")
            require(np.isfinite(sample[0]).all() and np.isfinite(z["pred"]).all(),"Invalid Valid prediction")
            m=metric_dict(MetricsTop().getMetics("mosi"),z["pred"].reshape(-1),sample[0].reshape(-1))
            audit.metric_match(m,i["valid_metrics"],1e-8)
            if ref is None: ref=sample
            require(all(np.array_equal(a,b) for a,b in zip(ref,sample)),"Valid samples mismatch")
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    (out/"jobs").mkdir()
    atomic(out/"locked_manifest.json",dict(protocol=PROTOCOL,jobs=JOBS,items=items,
        git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        data=str(Path(args.data).resolve()),data_sha256=sha256(args.data),
        bert_path=str(Path(args.bert_path).resolve()),
        bert_config_sha256=sha256(Path(args.bert_path)/"config.json"),
        splits=["valid","train"] if args.train_diagnostics else ["valid"],
        primary=PRIMARY,secondary=SECONDARY,reps=REPS,donor_seed=DONOR_SEED,
        decision_rule="Same modality pair has opposite task rankings across both perturbations, "
                      "all four models agree on both directions, stronger modality harm positive "
                      "in pooled result, and all four pooled contrasts exclude zero in "
                      "Bonferroni-adjusted video bootstrap intervals across 12 contrasts.",
        limitations=["Blank and mismatched inputs may be out of distribution; not causal effects.",
                     "Audio/visual bundle includes generated explanation; not pure raw modality effect.",
                     "Text perturbation can affect routing and other modalities' context.",
                     "Magnitude task uses absolute scalar prediction vs absolute label; no separate head.",
                     "Primary polarity and magnitude share nonzero sample subset; magnitude also reported on all.",
                     "Valid already used for development and checkpoint selection; Train is in-sample.",
                     "Same video groups across models; four models not independent datasets.",
                     "Passing gate motivates research, not guaranteed performance; failing is inconclusive."]))
    print("V7_PREPARE_COMPLETE",out.resolve(),flush=True)


def get_lock(out):
    lock=read(out/"locked_manifest.json")
    require(lock["protocol"]==PROTOCOL and tuple(lock["jobs"])==JOBS
            and set(lock["items"])==set(JOBS) and tuple(lock["primary"])==PRIMARY
            and tuple(lock["secondary"])==SECONDARY and lock["reps"]==REPS
            and lock["donor_seed"]==DONOR_SEED and lock["splits"] in (["valid"],["valid","train"]),
            "Manifest mismatch")
    require(subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()==lock["git_commit"],"Git changed")
    require(sha256(lock["data"])==lock["data_sha256"],"Dataset changed")
    require(sha256(Path(lock["bert_path"])/"config.json")==lock["bert_config_sha256"],"BERT config changed")
    return lock


def task_losses(p,y):
    # Same nonzero subset for cross-task ranking; all-sample intensity is secondary.
    nz=y!=0
    require(nz.any(),"No non-neutral labels")
    sign=((p[nz]>=0)!=(y[nz]>0)).astype(np.float64)
    mag=np.abs(np.abs(p.astype(np.float64))-np.abs(y))
    return sign,mag[nz],mag


def stats(p,y,clean):
    s,m,ma=task_losses(p,y)
    cs,cm,cma=task_losses(clean,y)
    return dict(nonzero_acc=float(1-s.mean()),nonzero_magnitude_mae=float(m.mean()),
                all_magnitude_mae=float(ma.mean()),mae=float(np.abs(p-y).mean()),
                polarity_harm=float((s-cs).mean()),magnitude_harm=float((m-cm).mean()),
                all_magnitude_harm=float((ma-cma).mean()),
                mean_abs_prediction_shift=float(np.abs(p-clean).mean()),
                polarity_flip_rate=float(((p>=0)!=(clean>=0)).mean()),
                pred_mean=float(p.mean()))


def perturb(data,blank,condition,ds):
    if condition=="clean": return data
    target,kind=condition.rsplit("_",1)
    changed=dict(data)
    for k in TARGETS[target]:
        if kind=="blank":
            changed[k]=(blank.expand(len(data[k]),-1,-1).clone()
                        if k in ("text","audio_clue","visual_clue") else torch.zeros_like(data[k]))
        else:
            require(kind.startswith("swap"),"Unknown perturbation")
            changed[k]=data[k][ds[int(kind[4:])]]
    return changed


def worker(args):
    out=Path(args.out)
    lock=get_lock(out)
    item=lock["items"][args.job]
    dest=out/"jobs"/args.job
    dest.mkdir(exist_ok=False)
    a=SimpleNamespace(data=lock["data"],bert_path=lock["bert_path"],
                      device_obj=torch.device(f"cuda:{args.device}" if args.device>=0 else "cpu"))
    model,ma=audit.restore(item,a)
    metric=MetricsTop().getMetics("mosi")
    valid,vy,vids,vg=tr.load_split(ma,"valid")
    require(len(vy)==229 and sha256(item["valid_npz"])==item["valid_npz_sha256"],"Valid binding mismatch")
    vm,vp,_=tr.evaluate(model,valid,vy,ma,metric)
    with np.load(item["valid_npz"],allow_pickle=False) as z:
        require(np.array_equal(vids,z["ids"]) and np.array_equal(vy.numpy(),z["labels"])
                and np.array_equal(vg,z["groups"]),"Valid sample mismatch")
        diff=np.abs(vp-z["pred"].reshape(-1))
    replay=dict(max_abs=float(diff.max()),mean_abs=float(diff.mean()),metrics=vm)
    require(replay["max_abs"]<=.002 and replay["mean_abs"]<=.0002
            and abs(vm["MAE_exact"]-item["valid_metrics"]["MAE_exact"])<=.0002,"Valid replay failed")
    print("VALID_REPLAY_PASS",args.job,flush=True)
    train,ty,tids,tg=tr.load_split(ma,"train")
    require(len(ty)==1284 and not set(tg)&set(vg) and not set(tids)&set(vids),"Train/Valid split mismatch")
    blank=tr.blank_token(model)
    files={}
    for split in lock["splits"]:
        t,y,ids,g=(valid,vy,vids,vg) if split=="valid" else (train,ty,tids,tg)
        ds=donors(g,split)
        arrays=dict(labels=y.numpy(),ids=ids,groups=g,donors=ds)
        for c in conditions(split):
            if c=="clean" and split=="valid": p=vp
            else:
                changed=perturb(t,blank,c,ds)
                # V3 deterministic routing, fixed order. For diagnostics only,
                # use predictions even if an intervention yields zero variance.
                ps=[]
                with tr.validation_routing(model),torch.no_grad():
                    for start in range(0,len(y),ma.batch_size):
                        ix=np.arange(start,min(start+ma.batch_size,len(y)))
                        b,_=tr.make_batch(changed,y,ix,ma.device_obj)
                        ps.append(model(**b).reshape(-1).cpu().numpy())
                p=np.concatenate(ps)
            require(p.shape==(len(y),) and np.isfinite(p).all(),"Invalid prediction")
            arrays[c]=p
            print(args.job,split,c,stats(p,y.numpy(),arrays["clean"]),flush=True)
        path=dest/(split+".npz")
        np.savez_compressed(path,**arrays)
        files[split]=sha256(path)
    atomic(dest/"report.json",dict(status="complete",job=args.job,protocol=PROTOCOL,
        manifest_sha256=sha256(out/"locked_manifest.json"),checkpoint_sha256=item["checkpoint_sha256"],
        selected_epoch=item["selected_epoch"],replay=replay,files=files))
    print("V7_JOB_COMPLETE",args.job,flush=True)


def harms(a,y,target,method):
    clean=task_losses(a["clean"],y)
    names=[target+"_blank"] if method=="blank" else [f"{target}_swap{i}" for i in range(REPS)]
    changed=[task_losses(a[k],y) for k in names]
    return tuple(np.mean([x[i]-clean[i] for x in changed],axis=0) for i in range(3))


def interval(delta,groups,alpha=.05):
    # Resample shared video groups, preserving paired samples/model averages.
    unique=np.unique(groups)
    sums=np.array([delta[groups==g].sum() for g in unique])
    counts=np.array([(groups==g).sum() for g in unique])
    rng=np.random.default_rng(BOOT_SEED)
    ix=rng.integers(0,len(unique),(20000,len(unique)))
    draws=sums[ix].sum(1)/counts[ix].sum(1)
    return np.quantile(draws,[alpha/2,1-alpha/2]).tolist()


def merge(args):
    out=Path(args.out)
    lock=get_lock(out)
    require(not (out/"audit_report.json").exists(),"Already merged")
    rows=[]
    summary=[]
    contrasts=[]
    gate_candidates=[]
    for split in lock["splits"]:
        ref=None
        all_a={}
        for job in JOBS:
            dest=out/"jobs"/job
            r=read(dest/"report.json")
            i=lock["items"][job]
            require(r["status"]=="complete" and r["job"]==job and r["protocol"]==PROTOCOL
                    and r["manifest_sha256"]==sha256(out/"locked_manifest.json")
                    and r["checkpoint_sha256"]==i["checkpoint_sha256"]
                    and r["selected_epoch"]==i["selected_epoch"],"Worker binding mismatch")
            require(r["replay"]["max_abs"]<=.002 and r["replay"]["mean_abs"]<=.0002,"Replay mismatch")
            path=dest/(split+".npz")
            require(sha256(path)==r["files"][split],"Prediction file changed")
            with np.load(path,allow_pickle=False) as z:
                a={k:z[k] for k in z.files}
            sample=tuple(a[k] for k in ("labels","ids","groups","donors"))
            y,ids,g,ds=sample
            n=229 if split=="valid" else 1284
            require(y.shape==(n,) and len(np.unique(ids))==n and len(g)==n
                    and np.isfinite(y).all() and np.array_equal(ds,donors(g,split)),"Invalid sample/donor binding")
            if ref is None: ref=sample
            require(all(np.array_equal(x,z) for x,z in zip(ref,sample)),"Unmatched samples/donors")
            require(set(a)==set(conditions(split))|{"labels","ids","groups","donors"},"Condition mismatch")
            for c in conditions(split):
                require(a[c].shape==(n,) and np.isfinite(a[c]).all(),"Invalid prediction")
                rows.append(dict(split=split,job=job,condition=c,**stats(a[c],y,a["clean"])))
            if split=="valid":
                with np.load(i["valid_npz"],allow_pickle=False) as z:
                    require(all(np.array_equal(a[k],z[k]) for k in ("labels","ids","groups")),"Saved Valid binding mismatch")
                    diff=np.abs(a["clean"]-z["pred"].reshape(-1))
                    require(diff.max()<=.002 and diff.mean()<=.0002,"Clean Valid replay mismatch")
            all_a[job]=a
        y,ids,g,ds=ref
        nz=y!=0
        gg=g[nz]
        h={}
        targets=PRIMARY+SECONDARY if split=="valid" else PRIMARY
        for job,a in all_a.items():
            for target in targets:
                for method in ("blank","swap"):
                    h[job,target,method]=harms(a,y,target,method)
        for target in targets:
            for method in ("blank","swap"):
                for idx,task in enumerate(("polarity","magnitude_nonzero","magnitude_all")):
                    vals=np.stack([h[j,target,method][idx] for j in JOBS])
                    pooled=vals.mean(axis=0)
                    ci=interval(pooled,gg if idx<2 else g)
                    summary.append(dict(split=split,target=target,method=method,task=task,
                         pooled_harm=float(pooled.mean()),ci_low=ci[0],ci_high=ci[1],
                         **{j:float(v.mean()) for j,v in zip(JOBS,vals)}))
        for left,right in itertools.combinations(PRIMARY,2):
            pair=[]
            for method in ("blank","swap"):
                for idx,task in enumerate(("polarity","magnitude_nonzero")):
                    vals=np.stack([h[j,left,method][idx]-h[j,right,method][idx] for j in JOBS])
                    pooled=vals.mean(axis=0)
                    ci=interval(pooled,gg)
                    adj=interval(pooled,gg,alpha=.05/12)
                    direction=1 if pooled.mean()>0 else -1 if pooled.mean()<0 else 0
                    stronger=left if direction>0 else right
                    stronger_harm=float(np.mean([h[j,stronger,method][idx].mean() for j in JOBS]))
                    row=dict(split=split,left=left,right=right,method=method,task=task,
                             contrast=float(pooled.mean()),ci_low=ci[0],ci_high=ci[1],
                             adjusted_ci_low=adj[0],adjusted_ci_high=adj[1],
                             direction=direction,stronger_modality_harm=stronger_harm,
                             all_four_agree=bool(direction!=0 and np.all(vals.mean(axis=1)*direction>0)),
                             **{j:float(v.mean()) for j,v in zip(JOBS,vals)})
                    pair.append(row)
                    contrasts.append(row)
            if split=="valid":
                p1,m1,p2,m2=pair
                consistent=(p1["direction"]==p2["direction"] and m1["direction"]==m2["direction"]
                            and p1["direction"]*m1["direction"]==-1)
                supported=all(r["all_four_agree"] and r["stronger_modality_harm"]>0 and
                    (r["adjusted_ci_low"]>0 or r["adjusted_ci_high"]<0) for r in pair)
                if consistent and supported:
                    gate_candidates.append(dict(left=left,right=right,
                        polarity_stronger=left if p1["direction"]>0 else right,
                        magnitude_stronger=left if m1["direction"]>0 else right))
    def write(name,rs):
        with (out/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
    write("condition_metrics.csv",rows)
    write("task_utility_summary.csv",summary)
    write("task_pair_contrasts.csv",contrasts)
    gate="TASK_DIFFERENTIATION_SUPPORTED" if gate_candidates else "TASK_DIFFERENTIATION_NOT_ESTABLISHED"
    atomic(out/"audit_report.json",dict(status="complete",protocol=PROTOCOL,gate=gate,
        supported_pairs=gate_candidates,decision_rule=lock["decision_rule"],
        n_models=len(JOBS),splits=lock["splits"],summary=summary,contrasts=contrasts,
        limitations=lock["limitations"]))
    print("V7_GATE",gate,flush=True)
    print("V7_AUDIT_COMPLETE",out.resolve(),flush=True)


def self_test():
    y=np.array([-2.,0.,1.])
    p=np.array([-1.,.2,-1.])
    s,m,ma=task_losses(p,y)
    require(np.array_equal(s,[0.,1.]) and np.array_equal(m,[1.,0.]),"Task loss definition failed")
    require(np.allclose(ma,[1.,.2,0.]),"All magnitude definition failed")
    g=np.array(["a","a","b","c"])
    ds=donors(g,"valid")
    require(ds.shape==(REPS,4) and np.all(g[ds]!=g[None,:]),"Donor test failed")
    data={"text":torch.ones(4,3,50),"audio":torch.ones(4,50,5),
          "audio_clue":torch.ones(4,3,50),"visual":torch.ones(4,50,20),
          "visual_clue":torch.ones(4,3,50)}
    blank=torch.zeros(3,50)
    a=perturb(data,blank,"audio_bundle_blank",ds)
    require(not a["audio"].any() and not a["audio_clue"].any()
            and a["text"] is data["text"] and a["visual"] is data["visual"],"Bundle isolation failed")
    a=perturb(data,blank,"visual_raw_swap0",ds)
    require(torch.equal(a["visual"],data["visual"][ds[0]]) and a["visual_clue"] is data["visual_clue"],"Raw isolation failed")
    require(len(conditions("valid"))==29 and len(conditions("train"))==13,"Condition count mismatch")
    require(interval(np.ones(4),g)==[1.,1.],"Bootstrap failed")
    print("V7_SELF_TEST_PASS",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test")
    q=sub.add_parser("prepare")
    q.add_argument("--runs",default="audit_outputs")
    q.add_argument("--data",required=True)
    q.add_argument("--bert-path",required=True)
    q.add_argument("--out",required=True)
    q.add_argument("--train-diagnostics",action="store_true")
    q=sub.add_parser("worker")
    q.add_argument("--out",required=True)
    q.add_argument("--job",choices=JOBS,required=True)
    q.add_argument("--device",type=int,required=True)
    q=sub.add_parser("merge")
    q.add_argument("--out",required=True)
    args=p.parse_args()
    if args.mode=="self-test": self_test()
    else: {"prepare":prepare,"worker":worker,"merge":merge}[args.mode](args)


if __name__=="__main__":
    main()

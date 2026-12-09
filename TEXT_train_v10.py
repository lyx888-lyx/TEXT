"""V10: matched text-only vs text+explanation controls on V9 group splits.

Both variants use the same BERT, three text-stream projections, text-routed
MoE, and regression head. T receives fixed empty explanation tokens; TE
receives sample explanations. Raw audio/vision are ignored in BOTH. All
parameters are trained from the same fresh initialization. Reuse V9 full
multimodal baseline predictions, never its weights. Train/dev selection,
release, holdout and original Valid scoring reuse V9's audited machinery.
No original Test access or scoring.
"""
import argparse
import csv
import subprocess
from pathlib import Path

import numpy as np
import torch

import TEXT_train_v9 as v9
import TEXT_train_v3 as tr
import TEXT_test_v3 as audit
import TEXT_utility_audit_v7 as v7
from TEXT_valid_audit import seed_all, sha256, metric_dict
from core.metric import MetricsTop

PROTOCOL="V10 matched T vs TE; V9 group splits; dev selection; locked holdout"
PRIOR_PROTOCOL=v9.PROTOCOL
PRIOR_JOBS=tuple(v9.JOBS)
JOBS=("A_t","A_te","B_t","B_te")
BASES=("A_base","B_base")
MIN_GAIN=.005
SEED=v9.SEED
EPOCHS=v9.EPOCHS
require=audit.require
read=audit.read_json
atomic=tr.atomic_json


class MatchedText(tr.TEXTV3):
    def __init__(self,args,use_explanations):
        super().__init__(args,"reverse")
        self.use_explanations=bool(use_explanations)
        # Remove unused raw/align modules in both arms, not just one.
        for name in ("proj_a0","proj_v0","proj_a_feat","proj_v_feat",
                     "corss_fusion_audio","corss_fusion_visual","cross_align_a_v"):
            delattr(self,name)
        self.register_buffer("blank_clue",tr.blank_token(self),persistent=False)

    def forward(self,text,audio,visual,audio_clue,visual_clue):
        self.last_gate_stats=None
        if not self.use_explanations:
            audio_clue=self.blank_clue.unsqueeze(0).expand(text.shape[0],-1,-1)
            visual_clue=audio_clue
        t=self.proj_t(self.proj_t0(self.bertmodel(text)))
        ea=self.proj_a_clue(self.proj_a_clue0(self.bertmodel(audio_clue)))
        ev=self.proj_v_clue(self.proj_v_clue0(self.bertmodel(visual_clue)))
        z=self.text_router_moe_trans(t,torch.cat((t,ea,ev),dim=1))
        return self.cls_head(z[:,0,:],z[:,51,:],z[:,102,:])


def make_model(ma,job):
    require(job in JOBS,"Unknown V10 job")
    seed_all(SEED)
    return MatchedText(ma,job.endswith("_te"))


def prior_files():
    names=["locked_manifest.json","release.json","train_index.npz","report.json"]
    for job in BASES:
        names.extend(f"runs/{job}/{n}" for n in
                     ("config.json","train_report.json","score_report.json",
                      "best_dev.npz","holdout.npz","original_valid.npz"))
    return names


def prior_metadata(prior):
    p=read(prior/"locked_manifest.json")
    rel=read(prior/"release.json")
    r=read(prior/"report.json")
    require(p["protocol"]==PRIOR_PROTOCOL and tuple(p["jobs"])==PRIOR_JOBS
            and rel["protocol"]==PRIOR_PROTOCOL and r["protocol"]==PRIOR_PROTOCOL
            and r["status"]=="complete" and set(rel["items"])==set(PRIOR_JOBS)
            and rel["manifest_sha256"]==sha256(prior/"locked_manifest.json")
            and p["index_sha256"]==sha256(prior/"train_index.npz"),"V9 binding mismatch")
    require(p["seed"]==SEED and p["epochs"]==EPOCHS and p["batch_size"]==64
            and p["split_seed"]==v9.SPLIT_SEED,"V9 budget mismatch")
    for job in BASES:
        dest=prior/"runs"/job
        cfg=read(dest/"config.json")
        train=read(dest/"train_report.json")
        score=read(dest/"score_report.json")
        i=rel["items"][job]
        require(cfg==i["config"]==train["config"] and train["status"]=="complete"
                and cfg["job"]==job and cfg["manifest_sha256"]==rel["manifest_sha256"]
                and cfg["n_train"]==p["counts"][job[0]]["train"]
                and cfg["n_dev"]==p["counts"][job[0]]["dev"]
                and train["best"]["epoch"]==i["epoch"] and train["last"]["epoch"]==EPOCHS,
                "V9 baseline training binding mismatch")
        audit.metric_match(train["best"],i["metrics"],1e-8)
        require(score["status"]=="complete" and score["job"]==job and score["protocol"]==PRIOR_PROTOCOL
                and score["release_sha256"]==sha256(prior/"release.json")
                and score["checkpoint_sha256"]==i["checkpoint_sha256"]
                and score["replay"]["max_abs"]<=.002 and score["replay"]["mean_abs"]<=.0002,
                "V9 baseline score binding mismatch")
        require(sha256(dest/"best_dev.npz")==i["dev_sha256"],"V9 baseline dev changed")
        for part in ("holdout","original_valid"):
            require(sha256(dest/(part+".npz"))==score["outputs"][part]["sha256"],"V9 prediction changed")
    return p,rel


def prepare(args):
    out=Path(args.out)
    require(not out.exists(),"Output already exists")
    prior=Path(args.prior_v9).resolve()
    p,_=prior_metadata(prior)
    dh=sha256(args.data)
    bh=sha256(Path(args.bert_path)/"config.json")
    require(dh==p["data_sha256"] and bh==p["bert_config_sha256"],"V9 data/BERT mismatch")
    lock=dict(protocol=PROTOCOL,jobs=JOBS,
        git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        data=str(Path(args.data).resolve()),data_sha256=dh,
        bert_path=str(Path(args.bert_path).resolve()),bert_config_sha256=bh,
        seed=SEED,epochs=EPOCHS,batch_size=64,split_seed=v9.SPLIT_SEED,
        splits=p["splits"],counts=p["counts"],prior=str(prior),
        prior_hashes={n:sha256(prior/n) for n in prior_files()},
        decision_rule="TE vs T: each internal holdout MAE gain >= .005; "
                      "pooled sample-weighted gain video-bootstrap lower 95% bound > 0; "
                      "neither holdout Non0 Acc2 nor Corr declines > .01.",
        provenance=p["provenance"],
        limitations=["T is a matched three-stream network with constant empty explanation inputs, not all possible text-only models.",
                     "TE vs T isolates sample-specific explanations under the chosen architecture; not causal raw modality effects.",
                     "Full V9 baseline has different AV alignment and parameter count; full-vs-TE is descriptive, not single-factor.",
                     "Explanation generation prompts, training split and label access unverified.",
                     "Reused A/B holdouts and original Valid are already inspected development data.",
                     "Training partitions overlap; one initialization seed; bootstrap conditional on trained models.",
                     "No original Test scoring; pickle container deserialized but only train/valid accessed."])
    ma=v9.model_args(lock,-1)
    data,y,ids,g=tr.load_split(ma,"train")
    require(len(y)==1284 and v9.split_groups(g)==lock["splits"],"Split mismatch")
    require({s:{k:len(v) for k,v in v9.rows_for(g,part).items()}
             for s,part in lock["splits"].items()}==lock["counts"],"Split counts mismatch")
    with np.load(prior/"train_index.npz",allow_pickle=False) as z:
        require(np.array_equal(ids,z["ids"]) and np.array_equal(g,z["groups"]),"V9 train index mismatch")
    require(all(data[k].shape==(1284,3,50) for k in ("text","audio_clue","visual_clue")),"Token shape mismatch")
    out.mkdir(parents=True,exist_ok=False)
    (out/"runs").mkdir()
    np.savez_compressed(out/"train_index.npz",ids=ids,groups=g)
    lock["index_sha256"]=sha256(out/"train_index.npz")
    atomic(out/"locked_manifest.json",lock)
    print("V10_PREPARE_COMPLETE",lock["counts"],flush=True)


def get_lock(out):
    l=read(out/"locked_manifest.json")
    require(l["protocol"]==PROTOCOL and tuple(l["jobs"])==JOBS and l["seed"]==SEED
            and l["epochs"]==EPOCHS and l["batch_size"]==64 and l["split_seed"]==v9.SPLIT_SEED,
            "Manifest mismatch")
    require(subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()==l["git_commit"],"Git changed")
    require(sha256(l["data"])==l["data_sha256"] and sha256(Path(l["bert_path"])/"config.json")==l["bert_config_sha256"],
            "Data/BERT config changed")
    require(sha256(out/"train_index.npz")==l["index_sha256"],"Train index changed")
    return l


def install():
    # Reuse the exact V9 training and release protocol without editing V9.
    # Both job names end in neither 'terl' nor 'base'; the V9 branch condition
    # job.endswith('terl') is false for both, so both use only scalar MSE.
    v9.PROTOCOL=PROTOCOL
    v9.JOBS=JOBS
    v9.get_lock=get_lock
    v9.make_model=make_model


def verify_release(out,lock):
    rel=read(out/"release.json")
    require(rel["protocol"]==PROTOCOL and rel["manifest_sha256"]==sha256(out/"locked_manifest.json")
            and set(rel["items"])==set(JOBS),"Release mismatch")
    configs=[i["config"] for i in rel["items"].values()]
    require(len({c["trainable_parameters"] for c in configs})==1
            and len({c["common_init_sha256"] for c in configs})==1,"Unmatched model parameters/init")
    for j,i in rel["items"].items():
        require(i["config"]["job"]==j and i["config"]["protocol"]==PROTOCOL
                and i["config"]["n_train"]==lock["counts"][j[0]]["train"]
                and i["config"]["n_dev"]==lock["counts"][j[0]]["dev"],"Release config mismatch")
    return rel


def load_score(root,job,part,rel,protocol,lock,ti,tg):
    d=root/"runs"/job
    r=read(d/"score_report.json")
    i=rel["items"][job]
    require(r["status"]=="complete" and r["job"]==job and r["protocol"]==protocol
            and r["release_sha256"]==sha256(root/"release.json")
            and r["checkpoint_sha256"]==i["checkpoint_sha256"]
            and r["replay"]["max_abs"]<=.002 and r["replay"]["mean_abs"]<=.0002,"Score binding mismatch")
    path=d/(part+".npz")
    require(sha256(path)==r["outputs"][part]["sha256"],"Predictions changed")
    with np.load(path,allow_pickle=False) as z: a={k:z[k] for k in z.files}
    y,ids,g=a["labels"],a["ids"],a["groups"]
    require(y.ndim==1 and len(np.unique(ids))==len(y)==len(g) and np.isfinite(y).all()
            and np.array_equal(a["donor"],v7.donors(g,"valid")[0]),"Invalid sample/donor")
    if part=="holdout":
        ix=np.isin(tg,lock["splits"][job[0]]["holdout"])
        require(np.array_equal(ids,ti[ix]) and np.array_equal(g,tg[ix]),"Holdout binding mismatch")
    else:
        require(len(y)==229 and not set(g)&set(tg) and not set(ids)&set(ti),"Original Valid overlap")
    for k in ("pred","swap_pred"):
        require(a[k].shape==y.shape and np.isfinite(a[k]).all(),"Invalid prediction")
    m=metric_dict(MetricsTop().getMetics("mosi"),a["pred"],y)
    audit.metric_match(m,r["outputs"][part]["metrics"],1e-8)
    if job.endswith("_t"):
        require(np.allclose(a["pred"],a["swap_pred"],rtol=1e-6,atol=2e-6),"Text-only invariant failed")
    return a,m


def merge(args):
    out=Path(args.out)
    lock=get_lock(out)
    require(not (out/"report.json").exists(),"Already merged")
    rel=verify_release(out,lock)
    prior=Path(lock["prior"])
    for n,h in lock["prior_hashes"].items():
        require(sha256(prior/n)==h,f"V9 artifact changed: {n}")
    p,pr=prior_metadata(prior)
    require(p["splits"]==lock["splits"] and p["counts"]==lock["counts"],"Prior split mismatch")
    with np.load(out/"train_index.npz",allow_pickle=False) as z: ti,tg=z["ids"],z["groups"]
    rows=[]
    pairs=[]
    diagnostics={}
    pooled={k:[] for k in ("te_vs_t","full_vs_te","full_vs_t")}
    gg=[]
    original_ref=None
    for split in ("A","B"):
        for part in ("holdout","original_valid"):
            arrays={}
            mm={}
            for name,root,j,release,proto in (
                    ("T",out,split+"_t",rel,PROTOCOL),
                    ("TE",out,split+"_te",rel,PROTOCOL),
                    ("Full",prior,split+"_base",pr,PRIOR_PROTOCOL)):
                a,m=load_score(root,j,part,release,proto,lock,ti,tg)
                arrays[name]=a
                mm[name]=m
                rows.append(dict(split=split,part=part,model=name,source="V9 reused" if name=="Full" else "V10 new",
                    epoch=release["items"][j]["epoch"],n=len(a["labels"]),
                    trainable_parameters=release["items"][j]["config"]["trainable_parameters"],**m))
                diagnostics[f"{split}/{part}/{name}"]=dict(
                    clue_swap_prediction_shift=float(np.abs(a["swap_pred"]-a["pred"]).mean()),
                    clue_swap_mae_harm=float((np.abs(a["swap_pred"]-a["labels"])-np.abs(a["pred"]-a["labels"])).mean()))
            a=arrays["T"]
            y,g=a["labels"],a["groups"]
            for b in arrays.values():
                require(all(np.array_equal(a[k],b[k]) for k in ("labels","ids","groups","donor")),"Comparison sample mismatch")
            if part=="original_valid":
                sample=tuple(a[k] for k in ("labels","ids","groups"))
                if original_ref is None: original_ref=sample
                require(all(np.array_equal(x,z) for x,z in zip(original_ref,sample)),"Original Valid differs across splits")
            else:
                gg.append(g)
            for key,base,cand in (("te_vs_t","T","TE"),("full_vs_te","TE","Full"),("full_vs_t","T","Full")):
                delta=np.abs(arrays[base]["pred"].astype(np.float64)-y)-np.abs(arrays[cand]["pred"].astype(np.float64)-y)
                pairs.append(dict(split=split,part=part,comparison=key,n=len(y),mae_gain=float(delta.mean()),
                    ci=v7.interval(delta,g),metric_gains=audit.improvements(mm[base],mm[cand]),
                    matched_input_ablation=key=="te_vs_t"))
                if part=="holdout": pooled[key].append(delta)
    require(len(gg)==2 and not set(gg[0])&set(gg[1]),"Holdout groups overlap")
    groups=np.concatenate(gg)
    summary={}
    for key,ds in pooled.items():
        d=np.concatenate(ds)
        summary[key]=dict(n=len(d),n_groups=len(np.unique(groups)),mae_gain=float(d.mean()),ci=v7.interval(d,groups))
    primary=[r for r in pairs if r["part"]=="holdout" and r["comparison"]=="te_vs_t"]
    passed=(len(primary)==2 and all(r["mae_gain"]>=MIN_GAIN
             and r["metric_gains"]["Non0_acc_2"]>=-.01 and r["metric_gains"]["Corr"]>=-.01 for r in primary)
             and summary["te_vs_t"]["ci"][0]>0)
    gate="EXPLANATION_INCREMENT_SUPPORTED" if passed else "EXPLANATION_INCREMENT_NOT_ESTABLISHED"
    with (out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    flat=[dict(split=r["split"],part=r["part"],comparison=r["comparison"],n=r["n"],
        mae_gain=r["mae_gain"],ci_low=r["ci"][0],ci_high=r["ci"][1],
        **{"gain_"+k:v for k,v in r["metric_gains"].items()}) for r in pairs]
    with (out/"paired_gains.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)
    atomic(out/"report.json",dict(status="complete",protocol=PROTOCOL,gate=gate,
        decision_rule=lock["decision_rule"],pairs=pairs,pooled_holdout=summary,diagnostics=diagnostics,
        provenance=lock["provenance"],limitations=lock["limitations"],
        matched_parameters=next(iter(rel["items"].values()))["config"]["trainable_parameters"]))
    print("V10_GATE",gate,summary,flush=True)
    print("V10_COMPLETE",out.resolve(),flush=True)


def self_test():
    # Test the split protocol and job semantics without loading pretrained BERT.
    g=np.repeat(np.array([f"g{i:02d}" for i in range(52)]),2)
    s=v9.split_groups(g)
    for part in s.values(): v9.rows_for(g,part)
    require(not set(s["A"]["holdout"])&set(s["B"]["holdout"]),"Holdout overlap")
    require(all(not j.endswith("terl") for j in JOBS),"V9 MSE adapter failed")
    require([j.endswith("_te") for j in JOBS]==[False,True,False,True],"Job semantics failed")
    require(v7.interval(np.ones(4),np.array(["a","a","b","c"]))==[1.,1.],"Bootstrap test failed")
    print("V10_SELF_TEST_PASS",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test")
    q=sub.add_parser("prepare")
    q.add_argument("--prior-v9",required=True)
    q.add_argument("--data",required=True)
    q.add_argument("--bert-path",required=True)
    q.add_argument("--out",required=True)
    for mode in ("train","score"):
        q=sub.add_parser(mode)
        q.add_argument("--out",required=True)
        q.add_argument("--job",choices=JOBS,required=True)
        q.add_argument("--device",type=int,required=True)
    for mode in ("release","merge"):
        q=sub.add_parser(mode)
        q.add_argument("--out",required=True)
    args=p.parse_args()
    if args.mode=="self-test": self_test()
    elif args.mode=="prepare": prepare(args)
    elif args.mode=="merge": merge(args)
    else:
        install()
        if args.mode=="score":
            verify_release(Path(args.out),get_lock(Path(args.out)))
        {"train":v9.train,"release":v9.release,"score":v9.score}[args.mode](args)
        if args.mode=="release":
            verify_release(Path(args.out),get_lock(Path(args.out)))
        print("V10_"+args.mode.upper()+"_COMPLETE",getattr(args,"job",""),flush=True)


if __name__=="__main__":
    main()

"""V11 extension: retain the exact V11.2/4 models at seed1111 and
screen two modality-asymmetric EMEA variants at seed18.

v115: original audio alignment + visual EMEA (direct base v112).
v116: audio EMEA + reverse visual alignment (direct base v34a).
Both use the unchanged V11.4 bridge with mix=.5. No new parameters.
No Test loading/scoring, no checkpoint tuning on Test.
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch

import TEXT_train_v3 as tr
import TEXT_train_v11 as old
import TEXT_test_v3 as audit
import TEXT_utility_audit_v7 as v7
from TEXT_valid_audit import sha256, metric_dict, seed_all
from core.metric import MetricsTop
from model.module_layer import CrossTransformer

JOBS=(("v112",1111),("v114",1111),("v115",18),("v116",18))
NEW={
    "v115":("visual_cycle_audio_original","mse",0.),
    "v116":("audio_cycle_visual_reverse","mse",0.),
}
VARIANTS={**old.VARIANTS,**NEW}
MODES={
    "visual_reverse":("original","reverse"),
    "evidence_values":("cycle","cycle"),
    "visual_cycle_audio_original":("original","cycle"),
    "audio_cycle_visual_reverse":("cycle","reverse"),
}
MIX=old.VALUE_MIX
EPOCHS=200
MIN_GAIN=.005
require=audit.require
read=audit.read_json
atomic=tr.atomic_json


def align(block,raw,clue,mode):
    if mode=="original":
        return block(source_x=raw,target_x=clue)
    if mode=="reverse":
        return block(source_x=clue,target_x=raw)
    if mode=="cycle":
        return old.cross_update(block,raw,clue,value_mix=MIX)
    raise ValueError(mode)


class TEXTV11Ext(old.BASE):
    def __init__(self,args,alignment):
        super().__init__(args,"reverse")
        require(alignment in {x[0] for x in NEW.values()},"Unknown extension alignment")
        self.alignment=alignment

    def forward(self,text,audio,visual,audio_clue,visual_clue):
        self.last_gate_stats=None
        t=self.proj_t(self.proj_t0(self.bertmodel(text)))
        a=self.proj_a_feat(self.proj_a0(audio))
        v=self.proj_v_feat(self.proj_v0(visual))
        ea=self.proj_a_clue(self.proj_a_clue0(self.bertmodel(audio_clue)))
        ev=self.proj_v_clue(self.proj_v_clue0(self.bertmodel(visual_clue)))
        am,vm=MODES[self.alignment]
        ca=align(self.corss_fusion_audio,a,ea,am)
        cv=align(self.corss_fusion_visual,v,ev,vm)
        av=self.cross_align_a_v(ca,cv)
        z=self.text_router_moe_trans(t,torch.cat((t,av),dim=1))
        return self.cls_head(z[:,0,:],z[:,51,:],z[:,102,:])


def model_for(args,alignment):
    if alignment in {x[0] for x in NEW.values()}:
        return TEXTV11Ext(args,alignment)
    # Replication uses the original V11 class without changing its forward.
    return old.TEXTV11(args,alignment)


def self_test():
    old.self_test()
    seed_all(18)
    block=CrossTransformer(source_num_frames=51,tgt_num_frames=51,token_len=None,
        dim=128,depth=1,heads=8,mlp_dim=128,dropout=0.,emb_dropout=0.).eval()
    a=torch.randn(2,51,128,requires_grad=True)
    e=torch.randn(2,51,128,requires_grad=True)
    x=align(block,a,e,"original")
    y=align(block,a,e,"reverse")
    z=align(block,a,e,"cycle")
    require(torch.equal(x,block(source_x=a,target_x=e)),"Original parity failed")
    require(torch.equal(y,block(source_x=e,target_x=a)),"Reverse parity failed")
    require(torch.equal(z,old.cross_update(block,a,e,value_mix=.5)),"EMEA parity failed")
    require(all(o.shape==a.shape and torch.isfinite(o).all() for o in (x,y,z)),"Invalid alignment")
    require(not torch.allclose(y,z),"Cycle branch inactive")
    (x.square().mean()+y.square().mean()+z.square().mean()).backward()
    require(all(p.grad is not None and torch.isfinite(p.grad).all()
                for p in (a,e,*block.parameters())),"Gradient failure")
    require(MODES[NEW["v115"][0]]==("original","cycle") and
            MODES[NEW["v116"][0]]==("cycle","reverse"),"Wrong modality assignment")
    print("V11_EXT_SELF_TEST_PASS",flush=True)


def train(args):
    require((args.variant,args.seed) in JOBS,"Job not in prespecified plan")
    args.dataset="mosi"
    args.epochs=EPOCHS
    args.batch_size=64
    args.depth=3
    args.num_experts=5
    args.top_k=3
    args.capacity_factor=1.
    args.text_bert="text_residual_bert"
    args.save_acc_checkpoint=False
    args.query_scale=0.
    args.value_mix=MIX if args.variant=="v114" else 0.
    am,vm=MODES[VARIANTS[args.variant][0]]
    args.audio_alignment=am
    args.visual_alignment=vm
    args.audio_value_mix=MIX if am=="cycle" else 0.
    args.visual_value_mix=MIX if vm=="cycle" else 0.
    args.v11_protocol="parameter-matched asymmetric attention; fixed coefficients"
    args.v11_extension_protocol="fixed four-job plan; same original V3 trainer"
    args.device_obj=torch.device("cpu" if args.device<0 else f"cuda:{args.device}")
    expected=Path(args.runs)/f"v11_mosi_{args.variant}_seed{args.seed}"
    args.out=str(expected)
    tr.VARIANTS.update(VARIANTS)
    tr.TEXTV3=model_for
    tr.run(args)
    print("V11_EXT_TRAIN_COMPLETE",args.out,flush=True)


def load_result(root,v,seed):
    prefix="v11" if v in VARIANTS else "v3"
    d=root/f"{prefix}_mosi_{v}_seed{seed}"
    cfg=read(d/"config.json")
    r=read(d/"report.json")
    prog=read(d/"progress.json")
    require(r["status"]=="complete" and r["config"]==cfg
            and cfg["variant"]==v and cfg["dataset"]=="mosi" and cfg["seed"]==seed
            and cfg["epochs"]==EPOCHS and cfg["batch_size"]==64 and cfg["depth"]==3
            and cfg["num_experts"]==5 and cfg["top_k"]==3 and cfg["capacity_factor"]==1.
            and cfg["protocol"]=="train only; validation only; no test scoring"
            and cfg["primary_selection"]=="minimum unrounded Valid MAE; earliest tie"
            and cfg["train_routing"]=="original noisy capacity-limited"
            and cfg["valid_routing"]=="deterministic no-drop, fixed sample order"
            and cfg["scheduler_horizon"]==EPOCHS
            and r["n_train"]==1284 and r["n_valid"]==229,"Incomplete/unmatched run: "+str(d))
    expected=VARIANTS[v] if v in VARIANTS else tr.VARIANTS[v]
    require((cfg["alignment"],cfg["loss"],cfg["clue_drop_probability"])==expected,"Variant mismatch")
    if v in VARIANTS:
        require(cfg["query_scale"]==0. and cfg["value_mix"]==(MIX if v=="v114" else 0.),
                "Legacy coefficients mismatch")
    if (v,seed) in JOBS:
        am,vm=MODES[cfg["alignment"]]
        require(cfg["audio_alignment"]==am and cfg["visual_alignment"]==vm
                and cfg["audio_value_mix"]==(MIX if am=="cycle" else 0.)
                and cfg["visual_value_mix"]==(MIX if vm=="cycle" else 0.)
                and cfg["v11_extension_protocol"]=="fixed four-job plan; same original V3 trainer",
                "Modality coefficient mismatch")
    with (d/"history.csv").open(newline="") as f:
        hist=list(csv.DictReader(f))
    require([int(x["epoch"]) for x in hist]==list(range(1,EPOCHS+1))
            and prog["completed_epochs"]==EPOCHS and r["last_epoch"]["epoch"]==EPOCHS
            and all(math.isfinite(float(x["MAE_exact"])) for x in hist),"History incomplete")
    best=min(hist,key=lambda x:(float(x["MAE_exact"]),int(x["epoch"])))
    require(int(best["epoch"])==r["best_mae"]["epoch"]==prog["best_mae"]["epoch"],"Best epoch mismatch")
    audit.metric_match(best,r["best_mae"],1e-8)
    audit.metric_match(prog["best_mae"],r["best_mae"],1e-8)
    path=d/"best_mae_valid.npz"
    with np.load(path,allow_pickle=False) as z:
        p=z["pred"].reshape(-1)
        y,ids,g=(z[k] for k in ("labels","ids","groups"))
    require(p.shape==y.shape==(229,) and len(np.unique(ids))==229 and len(g)==229
            and np.isfinite(p).all() and np.isfinite(y).all(),"Invalid Valid data")
    m=metric_dict(MetricsTop().getMetics("mosi"),p,y)
    audit.metric_match(m,r["best_mae"],1e-8)
    result=dict(variant=v,seed=seed,config=cfg,epoch=int(best["epoch"]),metrics=m,
        valid_npz_sha256=sha256(path),
        top10_mae=float(np.mean(sorted(float(x["MAE_exact"]) for x in hist)[:10])),
        last20_mae=float(np.mean([float(x["MAE_exact"]) for x in hist[-20:]])))
    if (v,seed) in JOBS:
        ck=d/"best_mae.pth"
        require(ck.is_file(),"New checkpoint missing")
        result["checkpoint_sha256"]=sha256(ck)
    return result,p,(y,ids,g)


def key(v,seed):
    return f"{v}_seed{seed}"


def merge(args):
    root=Path(args.runs)
    out=Path(args.out)
    require(not out.exists(),"Output already exists")
    screen=root/"v11_mosi_valid_screen"
    sr=read(screen/"report.json")
    require(sr["status"]=="complete" and tuple(sr["shortlist"])==("v112","v114"),
            "Prior V11 screen mismatch")
    dh=sha256(args.data)
    bh=sha256(Path(args.bert_path)/"config.json")
    results={}
    preds={}
    ref=None
    cfg0=None
    for seed,names in ((18,("v30","v32","v34a","v112","v114","v115","v116")),
                       (1111,("v30","v32","v34a","v112","v114"))):
        for v in names:
            k=key(v,seed)
            r,p,s=load_result(root,v,seed)
            cfg=r["config"]
            if ref is None: ref=s
            if cfg0 is None: cfg0=cfg
            require(all(np.array_equal(a,b) for a,b in zip(ref,s)),"Valid sample mismatch")
            require(all(cfg[name]==cfg0[name] for name in (*audit.MATCH,"trainable_parameters")
                        if name!="seed"),"Unmatched training budget")
            require(cfg["data_sha256"]==dh and cfg["bert_config_sha256"]==bh
                    and cfg["trainable_parameters"]==113432226,"Data/model mismatch")
            if seed==18 and v in ("v30","v34a","v112","v114"):
                oldr=sr["results"][v]
                require(r["epoch"]==oldr["epoch"] and r["config"]==oldr["config"]
                        and r["valid_npz_sha256"]==oldr["valid_npz_sha256"],"Archived V11 run changed")
                audit.metric_match(r["metrics"],oldr["metrics"],1e-8)
            results[k]=r
            preds[k]=p
    y,ids,g=ref
    with np.load(screen/"valid_predictions.npz",allow_pickle=False) as z:
        require(all(np.array_equal(a,z[k]) for a,k in zip(ref,("labels","ids","groups"))),
                "Archived screen samples differ")
        for v in ("v30","v34a","v112","v114"):
            require(np.array_equal(preds[key(v,18)],z[v]),"Archived screen prediction changed")
    err={k:np.abs(p.astype(np.float64)-y) for k,p in preds.items()}
    contrasts=[]
    for seed,vs in ((18,("v112","v114","v115","v116")),(1111,("v112","v114"))):
        for v in vs:
            for b in (("v30","v32","v34a","v112") if v=="v115" else ("v30","v32","v34a")):
                a,c=key(b,seed),key(v,seed)
                d=err[a]-err[c]
                gains=audit.improvements(results[a]["metrics"],results[c]["metrics"])
                contrasts.append(dict(variant=v,seed=seed,baseline=b,mae_gain=float(d.mean()),
                    ci=v7.interval(d,g),positive_groups=int(sum(d[g==x].mean()>0 for x in np.unique(g))),
                    metric_gains=gains))
    replication={}
    for v in ("v112","v114"):
        ds=np.stack([err[key("v34a",s)]-err[key(v,s)] for s in (18,1111)])
        d=ds.mean(0)
        replication[v]=dict(seed_gains={str(s):float(x.mean()) for s,x in zip((18,1111),ds)},
            mean_gain=float(d.mean()),conditional_video_ci=v7.interval(d,g),
            both_seeds_positive=bool((ds.mean(1)>0).all()))
    # Descriptive direct comparisons: v115 isolates visual cycle on v112,
    # v116 isolates audio cycle on v34a. They are NOT a complete factorial.
    direct={"v115":"v112","v116":"v34a"}
    shortlist=[]
    for row in contrasts:
        v=row["variant"]
        if row["seed"]==18 and direct.get(v)==row["baseline"]:
            if (row["mae_gain"]>=MIN_GAIN and row["metric_gains"]["Non0_acc_2"]>=-.01
                    and row["metric_gains"]["Corr"]>=-.01):
                shortlist.append(v)
    rows=[]
    subgroup=[]
    for k,r in results.items():
        p=preds[k]
        rows.append(dict(variant=r["variant"],seed=r["seed"],epoch=r["epoch"],
            params=r["config"]["trainable_parameters"],**r["metrics"],
            top10_mae=r["top10_mae"],last20_mae=r["last20_mae"],
            gain_vs_v34a=float((err[key("v34a",r["seed"])]-err[k]).mean())))
        for name,mask in dict(negative=y<0,neutral=y==0,positive=y>0,
                              weak=np.abs(y)<=.5,medium=(np.abs(y)>.5)&(np.abs(y)<2),
                              strong=np.abs(y)>=2).items():
            if mask.any():
                subgroup.append(dict(variant=r["variant"],seed=r["seed"],region=name,
                    n=int(mask.sum()),mae=float(err[k][mask].mean()),
                    signed_bias=float((p[mask]-y[mask]).mean()),
                    pred_abs_mean=float(np.abs(p[mask]).mean())))
    out.mkdir(parents=True,exist_ok=False)
    for name,data in (("summary.csv",rows),("subgroups.csv",subgroup)):
        with (out/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    np.savez_compressed(out/"valid_predictions.npz",labels=y,ids=ids,groups=g,**preds)
    atomic(out/"report.json",dict(status="complete",protocol="MOSI V11 extension Valid-only",
        jobs=[dict(variant=v,seed=s) for v,s in JOBS],results=results,contrasts=contrasts,
        replication=replication,shortlist=shortlist,direct_bases=direct,
        shortlist_rule="New variant MAE gain >= .005 vs direct base, Non0 Acc2 and Corr each decline <= .01",
        n_valid=len(y),n_valid_groups=len(np.unique(g)),
        prior_screen_sha256=sha256(screen/"report.json"),
        prior_predictions_sha256=sha256(screen/"valid_predictions.npz"),
        limitations=["Previously inspected original Valid, no new Test evaluation.",
            "New structures at seed18 only; same video groups across seeds.",
            "Two seed replication is preliminary; video CI does not include seed uncertainty.",
            "Direct comparisons are not a full factorial; v115 and v116 use different direct bases.",
            "Bootstrap intervals exploratory and unadjusted.",
            "V114 evidence bridge is soft learned association, not verified physical alignment."]))
    for r in rows:
        print(r["variant"],r["seed"],r["MAE_exact"],r["gain_vs_v34a"],flush=True)
    print("V11_EXT_REPLICATION",replication,flush=True)
    print("V11_EXT_SHORTLIST",shortlist,flush=True)
    print("V11_EXT_VALID_COMPLETE",out.resolve(),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test")
    q=sub.add_parser("train")
    q.add_argument("--variant",choices=("v112","v114","v115","v116"),required=True)
    q.add_argument("--seed",type=int,choices=(18,1111),required=True)
    q.add_argument("--device",type=int,default=0)
    q.add_argument("--data",required=True)
    q.add_argument("--bert-path",required=True)
    q.add_argument("--runs",default="audit_outputs")
    q=sub.add_parser("merge")
    q.add_argument("--runs",default="audit_outputs")
    q.add_argument("--data",required=True)
    q.add_argument("--bert-path",required=True)
    q.add_argument("--out",required=True)
    args=p.parse_args()
    if args.mode=="self-test": self_test()
    else: {"train":train,"merge":merge}[args.mode](args)


if __name__=="__main__":
    main()

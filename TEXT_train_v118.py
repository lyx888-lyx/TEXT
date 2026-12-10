"""V11.8 fixed four-job MOSI development screen.

v117b seed1111: unchanged six semantic / two cycle heads, original audio.
v117c seed18: original audio and uniform visual cycle mixture .25.
v118 both seeds: reverse audio and six semantic / two visual cycle heads.
All use original V3 trainer, MSE, lowest Valid MAE and no Test scoring.
"""
import argparse
import csv
import math
from pathlib import Path
import numpy as np
import torch

import TEXT_train_v3 as tr
import TEXT_train_v11 as old
import TEXT_train_v117 as h
import TEXT_test_v3 as audit
import TEXT_utility_audit_v7 as v7
from TEXT_valid_audit import seed_all, sha256, metric_dict
from core.metric import MetricsTop
from model.module_layer import CrossTransformer

JOBS=(("v117b",1111),("v117c",18),("v118",18),("v118",1111))
NEW={"v117c":("visual_uniform_quarter","mse",0.),
     "v118":("reverse_audio_visual_heads_6_2","mse",0.)}
VARIANTS={**h.VARIANTS,**NEW}
PROTOCOL="MOSI V11.8 reverse audio and heterogeneous visual heads; Valid-only"
RECIPE="fixed V11.8 four-job plan; original V3 trainer"
PRIOR_PINS={"report.json":"1291d50bf226006f77e07cebf73b33c3ab06108b51f24c4cf995987fe6e4d988",
            "valid_predictions.npz":"d4e0d00f82f4d8b091aa96a0026cf0c81ca992761d021c60635883aa1e956c54"}
EPOCHS=200
PARAMS=113432226
require=audit.require
read=audit.read_json
atomic=tr.atomic_json
key=h.key


def design(v):
    require(v in ("v117b","v117c","v118"),"Unknown design")
    return ("reverse" if v=="v118" else "original",
            [.25]*8 if v=="v117c" else h.head_roles(2))


def align_audio(block,raw,clue,mode):
    if mode=="original": return block(source_x=raw,target_x=clue)
    if mode=="reverse": return block(source_x=clue,target_x=raw)
    raise ValueError(mode)


class TEXTV118(old.BASE):
    def __init__(self,args,alignment):
        super().__init__(args,"reverse")
        require(alignment in {x[0] for x in NEW.values()},"Unknown V118 alignment")
        self.alignment=alignment
        v=next(v for v,x in NEW.items() if x[0]==alignment)
        self.audio_mode,self.head_mix=design(v)
        require(all(a.fn.heads==8 for a,_ in self.corss_fusion_visual.CrossTransformerEncoder.layers),
                "Expected eight visual heads")

    def forward(self,text,audio,visual,audio_clue,visual_clue):
        self.last_gate_stats=None
        t=self.proj_t(self.proj_t0(self.bertmodel(text)))
        a=self.proj_a_feat(self.proj_a0(audio))
        v=self.proj_v_feat(self.proj_v0(visual))
        ea=self.proj_a_clue(self.proj_a_clue0(self.bertmodel(audio_clue)))
        ev=self.proj_v_clue(self.proj_v_clue0(self.bertmodel(visual_clue)))
        ca=align_audio(self.corss_fusion_audio,a,ea,self.audio_mode)
        cv=h.role_cross(self.corss_fusion_visual,v,ev,self.head_mix)
        av=self.cross_align_a_v(ca,cv)
        z=self.text_router_moe_trans(t,torch.cat((t,av),dim=1))
        return self.cls_head(z[:,0,:],z[:,51,:],z[:,102,:])


def model_for(args,alignment):
    if alignment==h.NEW["v117b"][0]:
        # Exactly the original V117b class and its unchanged forward.
        return h.TEXTV117(args,alignment)
    return TEXTV118(args,alignment)


def self_test():
    h.self_test()
    seed_all(18)
    b=CrossTransformer(source_num_frames=7,tgt_num_frames=5,token_len=None,
        dim=128,depth=1,heads=8,mlp_dim=128,dropout=0.,emb_dropout=0.).eval()
    a=torch.randn(2,5,128,requires_grad=True)
    e=torch.randn(2,7,128,requires_grad=True)
    z=h.role_cross(b,a,e,[.25]*8)
    require(torch.allclose(z,old.cross_update(b,a,e,value_mix=.25),atol=2e-6,rtol=1e-5),
            "Uniform quarter parity failed")
    require(torch.equal(align_audio(b,a,e,"reverse"),b(source_x=e,target_x=a)),
            "Reverse audio parity failed")
    a2=torch.randn(2,5,128,requires_grad=True)
    require(torch.equal(align_audio(b,a,a2,"original"),b(source_x=a,target_x=a2)),
            "Original audio parity failed")
    q=h.role_cross(b,a,e,h.head_roles(2))
    require(q.shape==z.shape==a.shape and torch.isfinite(q).all() and torch.isfinite(z).all(),
            "Invalid visual output")
    require(not torch.allclose(z,q),"Uniform and heterogeneous paths identical")
    (q.square().mean()+z.square().mean()).backward()
    require(all(p.grad is not None and torch.isfinite(p.grad).all() for p in (a,e,*b.parameters())),
            "Gradient failed")
    require(design("v117b")[1]==design("v118")[1] and
            design("v117b")[0]=="original" and design("v118")[0]=="reverse" and
            sum(design("v117c")[1])==sum(design("v118")[1])==2.,"Design mismatch")
    print("V118_SELF_TEST_PASS",flush=True)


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
    args.query_scale=0.
    args.value_mix=0.
    args.audio_alignment,args.visual_head_mix=design(args.variant)
    args.audio_value_mix=0.
    args.visual_alignment="uniform_cycle" if args.variant=="v117c" else "heterogeneous_cycle"
    args.visual_value_mix=sum(args.visual_head_mix)/8
    args.v11_protocol="parameter-matched asymmetric attention; fixed coefficients"
    args.v118_protocol=RECIPE
    if args.variant=="v117b": args.v117_protocol=h.RECIPE
    args.device_obj=torch.device("cpu" if args.device<0 else f"cuda:{args.device}")
    args.out=str(Path(args.runs)/f"v11_mosi_{args.variant}_seed{args.seed}")
    tr.VARIANTS.update(VARIANTS)
    tr.TEXTV3=model_for
    tr.run(args)
    print("V118_TRAIN_COMPLETE",args.out,flush=True)


def load_new(root,v,s):
    d=root/f"v11_mosi_{v}_seed{s}"
    cfg=read(d/"config.json")
    r=read(d/"report.json")
    prog=read(d/"progress.json")
    require(r["status"]=="complete" and r["config"]==cfg
            and cfg["variant"]==v and cfg["dataset"]=="mosi" and cfg["seed"]==s
            and cfg["epochs"]==EPOCHS and cfg["batch_size"]==64
            and cfg["depth"]==3 and cfg["num_experts"]==5 and cfg["top_k"]==3
            and cfg["capacity_factor"]==1. and cfg["trainable_parameters"]==PARAMS
            and cfg["v118_protocol"]==RECIPE
            and cfg["primary_selection"]=="minimum unrounded Valid MAE; earliest tie"
            and r["n_train"]==1284 and r["n_valid"]==229,"Run configuration mismatch")
    require((cfg["alignment"],cfg["loss"],cfg["clue_drop_probability"])==VARIANTS[v]
            and cfg["audio_alignment"]==design(v)[0] and cfg["audio_value_mix"]==0.
            and cfg["query_scale"]==0. and cfg["value_mix"]==0.,"Architecture mismatch")
    roles=design(v)[1]
    require(cfg["visual_head_mix"]==roles and cfg["visual_value_mix"]==sum(roles)/8
            and cfg["visual_alignment"]==("uniform_cycle" if v=="v117c" else "heterogeneous_cycle"),
            "Head role mismatch")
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



def merge(args):
    root=Path(args.runs)
    out=Path(args.out)
    require(not out.exists(),"Output already exists")
    prior=root/"v117_mosi_valid_screen"
    for n,digest in PRIOR_PINS.items():
        require(sha256(prior/n)==digest,"Prior uploaded V117 artifact changed: "+n)
    pr=read(prior/"report.json")
    require(pr["status"]=="complete" and pr["protocol"]==h.PROTOCOL
            and pr["jobs"]==[dict(variant=v,seed=s) for v,s in h.JOBS],
            "Prior V117 screen mismatch")
    dh=sha256(args.data)
    bh=sha256(Path(args.bert_path)/"config.json")
    metric=MetricsTop().getMetics("mosi")
    results={}
    preds={}
    cfg0=None
    with np.load(prior/"valid_predictions.npz",allow_pickle=False) as z:
        y,ids,g=(z[k] for k in ("labels","ids","groups"))
        require(y.shape==(229,) and len(np.unique(ids))==229 and len(g)==229
                and np.isfinite(y).all(),"Prior sample invalid")
        for k,r in pr["results"].items():
            v,s=r["variant"],r["seed"]
            cfg=r["config"]
            p=z[k].reshape(-1)
            require(k==key(v,s) and cfg["variant"]==v and cfg["seed"]==s
                    and cfg["dataset"]=="mosi" and cfg["epochs"]==200
                    and cfg["batch_size"]==64 and cfg["trainable_parameters"]==PARAMS
                    and cfg["data_sha256"]==dh and cfg["bert_config_sha256"]==bh
                    and p.shape==y.shape and np.isfinite(p).all(),"Prior config/prediction mismatch")
            if cfg0 is None: cfg0=cfg
            require(all(cfg[n]==cfg0[n] for n in audit.MATCH if n!="seed"),"Prior protocol mismatch")
            expected=VARIANTS[v] if v in VARIANTS else tr.VARIANTS[v]
            require((cfg["alignment"],cfg["loss"],cfg["clue_drop_probability"])==expected,"Prior architecture mismatch")
            audit.metric_match(metric_dict(metric,p,y),r["metrics"],1e-8)
            d=root/f"{'v11' if v in VARIANTS else 'v3'}_mosi_{v}_seed{s}"
            vp=d/"best_mae_valid.npz"
            require(sha256(vp)==r["valid_npz_sha256"],"Prior individual prediction hash mismatch")
            with np.load(vp,allow_pickle=False) as u:
                require(np.array_equal(p,u["pred"].reshape(-1)) and
                        all(np.array_equal(a,u[n]) for a,n in zip((y,ids,g),("labels","ids","groups"))),
                        "Prior individual prediction mismatch")
            results[k]=r
            preds[k]=p
    for v,s in JOBS:
        k=key(v,s)
        r,p,sample=load_new(root,v,s)
        cfg=r["config"]
        require(all(np.array_equal(a,b) for a,b in zip((y,ids,g),sample)),"New samples differ")
        require(cfg["data_sha256"]==dh and cfg["bert_config_sha256"]==bh
                and all(cfg[n]==cfg0[n] for n in audit.MATCH if n!="seed"),"New protocol mismatch")
        results[k]=r
        preds[k]=p
    err={k:np.abs(p.astype(np.float64)-y) for k,p in preds.items()}
    pairs=[]
    def compare(v,s,b):
        a,c=key(b,s),key(v,s)
        delta=err[a]-err[c]
        gains=audit.improvements(results[a]["metrics"],results[c]["metrics"])
        masks=dict(negative=y<0,positive=y>0,neutral=y==0,weak=np.abs(y)<=.5,
                   medium=(np.abs(y)>.5)&(np.abs(y)<2),strong=np.abs(y)>=2)
        row=dict(variant=v,seed=s,baseline=b,mae_gain=float(delta.mean()),
                 ci=v7.interval(delta,g),metric_gains=gains,screen=h.screen_rule(gains),
                 positive_groups=int(sum(delta[g==x].mean()>0 for x in np.unique(g))),
                 subgroup_gains={n:float(delta[m].mean()) for n,m in masks.items() if m.any()})
        pairs.append(row)
        return row
    for s in (18,1111):
        for v in ("v117b","v118"):
            for b in ("v30","v32","v34a","v112","v115"):
                compare(v,s,b)
        compare("v118",s,"v117b")
    for b in ("v30","v32","v34a","v112","v115","v117b"):
        compare("v117c",18,b)
    # Same audio, same mean mix; the only change is per-head allocation.
    matched=compare("v117b",18,"v117c")
    lookup={(r["variant"],r["seed"],r["baseline"]):r for r in pairs}
    replication=[]
    for v in ("v117b","v118"):
        for b in ("v30","v32","v34a","v112","v115")+(("v117b",) if v=="v118" else ()):
            ds=np.stack([err[key(b,s)]-err[key(v,s)] for s in (18,1111)])
            r1,r2=[lookup[v,s,b] for s in (18,1111)]
            replication.append(dict(variant=v,baseline=b,
                seed_gains={str(s):float(d.mean()) for s,d in zip((18,1111),ds)},
                mean_gain=float(ds.mean()),conditional_video_ci=v7.interval(ds.mean(0),g),
                both_seeds_positive=bool((ds.mean(1)>0).all()),
                both_regression=bool(r1["screen"]["regression"] and r2["screen"]["regression"]),
                both_classification=bool(r1["screen"]["classification"] and r2["screen"]["classification"])))
    shortlist=[dict(variant=r["variant"],baseline=r["baseline"],regression=r["both_regression"],
                    classification=r["both_classification"])
               for r in replication if r["baseline"]=="v34a" and (r["both_regression"] or r["both_classification"])]
    rows=[]
    subgroup=[]
    for k,r in results.items():
        v,s=r["variant"],r["seed"]
        p=preds[k]
        rows.append(dict(variant=v,seed=s,epoch=r["epoch"],params=r["config"]["trainable_parameters"],
            **r["metrics"],top10_mae=r["top10_mae"],last20_mae=r["last20_mae"],
            gain_vs_v34a=float((err[key("v34a",s)]-err[k]).mean())))
        for name,mask in dict(negative=y<0,neutral=y==0,positive=y>0,weak=np.abs(y)<=.5,
            medium=(np.abs(y)>.5)&(np.abs(y)<2),strong=np.abs(y)>=2,
            strong_negative=y<=-2,strong_positive=y>=2).items():
            if mask.any():
                subgroup.append(dict(variant=v,seed=s,region=name,n=int(mask.sum()),
                    mae=float(err[k][mask].mean()),signed_bias=float((p[mask]-y[mask]).mean()),
                    pred_abs_mean=float(np.abs(p[mask]).mean()),label_abs_mean=float(np.abs(y[mask]).mean())))
    means=[]
    for v in ("v30","v32","v34a","v112","v114","v115","v117a","v117b","v118"):
        ms=[results[key(v,s)]["metrics"] for s in (18,1111)]
        means.append(dict(variant=v,n_seeds=2,
            **{k+"_mean":float(np.mean([m[k] for m in ms])) for k in audit.METRICS},
            **{k+"_sd":float(np.std([m[k] for m in ms],ddof=1)) for k in audit.METRICS}))
    out.mkdir(parents=True,exist_ok=False)
    for name,table in (("summary.csv",rows),("subgroups.csv",subgroup),("two_seed_summary.csv",means)):
        with (out/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    np.savez_compressed(out/"valid_predictions.npz",labels=y,ids=ids,groups=g,**preds)
    atomic(out/"report.json",dict(status="complete",protocol=PROTOCOL,
        jobs=[dict(variant=v,seed=s) for v,s in JOBS],results=results,contrasts=pairs,
        replication=replication,matched_quarter_comparison=matched,
        stable_vs_v34a_shortlist=shortlist,
        prior_hashes=PRIOR_PINS,
        rules=dict(regression="MAE_exact gain >= .005; Non0 Acc2 and Corr gain >= -.01",
                   classification="MAE_exact gain >= -.003; Non0 Acc2 gain >= 0; mean Acc5/Acc7 gain >= .01",
                   replication="Both seeds pass same channel versus v34a; v117c single-seed mechanism control.",
                   primary_mechanism="v117b vs v117c at seed18; identical mean mix and audio direction",
                   primary_performance="v118 vs v34a, both seeds; no automatic Test release"),
        n_valid=len(y),n_valid_groups=len(np.unique(g)),
        limitations=["Original Valid previously inspected and reused for selection.",
                     "No new Test scoring; not independent generalization evidence.",
                     "v117c seed18 only; no double-seed claim about equal-quarter control.",
                     "Two seeds share video groups; video CI conditional on trained models.",
                     "Matched coefficient is not matched learned information strength.",
                     "Head roles constrain value sources, not proven semantic specialization.",
                     "Subgroups exploratory; original padding and masking retained."]))
    print("V118_MATCHED_QUARTER",matched,flush=True)
    print("V118_STABLE_SHORTLIST",shortlist,flush=True)
    print("V118_VALID_COMPLETE",out.resolve(),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test")
    q=sub.add_parser("train")
    q.add_argument("--variant",choices=("v117b","v117c","v118"),required=True)
    q.add_argument("--seed",choices=(18,1111),type=int,required=True)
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

"""V12: evidence-aware sample-level expert routing, MOSI Train/Valid only.

All candidates retain V3.4a reverse alignment, AV temporal module, sparse
experts, original noisy top-k training, deterministic no-drop evaluation,
and regression objective. Only the input to each existing router changes.
v121 equal modal means; v122 text anchored .25 residual; v123 same .25
budget with cosine-distance-weighted modality residuals. No new parameters.
Discrepancy is not evidence reliability or sentiment disagreement.
"""
import argparse
import csv
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

import TEXT_train_v3 as tr
import TEXT_train_v118 as prior_train
import TEXT_train_v117 as h
import TEXT_test_v3 as audit
import TEXT_utility_audit_v7 as v7
from TEXT_valid_audit import seed_all, sha256, metric_dict, deterministic_router
from core.metric import MetricsTop
from model.module_layer import NoisyTopkRouter, LanguageRouterMoeTransformer

BASE=tr.TEXTV3
JOBS=(("v121",18),("v121",1111),("v122",18),("v123",18))
VARIANTS={
    "v121":("equal_modal_route","mse",0.),
    "v122":("text_anchor_route","mse",0.),
    "v123":("discrepancy_route","mse",0.),
}
LAMBDAS={"v121":2./3.,"v122":.25,"v123":.25}
TEMPERATURE=1.
PARAMS=113432226
EPOCHS=200
PROTOCOL="MOSI V12 evidence-aware router input; fixed four jobs; Valid-only"
RECIPE="V3.4a reverse alignment; original V3 trainer; router input only"
PRIOR_PINS={
    "report.json":"492a08591bbcc462a496d8428a10cd5cfc7dabed124acd6399e50eb40ce8cba7",
    "valid_predictions.npz":"6bcc44149ddb06f64821d9248288e7f0b4df948694cbd756489c76b2937d3799",
}
BASES=("v30","v32","v34a","v112","v114","v118")
SEEDS=(18,1111)
require=audit.require
read=audit.read_json
atomic=tr.atomic_json
key=h.key


def route_input(text,av,mode):
    """Use the same full-token mean pooling as the original router.
    AV_Temporal_Attn outputs audio then visual, each 51 tokens.
    Return [B,1,128] for new modes; the unmodified router's mean is then
    the constructed vector. Expert token inputs themselves are unchanged.
    """
    require(text.ndim==av.ndim==3 and text.shape[0]==av.shape[0]
            and text.shape[2]==av.shape[2]==128 and text.shape[1]==51
            and av.shape[1]==102,"Unexpected route input shape")
    if mode=="text_only":
        return text
    t=text.mean(1)
    a,v=(x.mean(1) for x in av.split(51,dim=1))
    if mode=="equal_modal_route":
        r=(t+a+v)/3.
    elif mode=="text_anchor_route":
        r=t+.25*((a+v)/2.-t)
    elif mode=="discrepancy_route":
        # Use a symmetric, bounded discrepancy weight. The total AV
        # coefficient stays .25, matching v122. This is an experimental
        # feature-distance heuristic, NOT calibrated utility or reliability.
        d=torch.stack((1.-F.cosine_similarity(t,a,dim=-1,eps=1e-8),
                       1.-F.cosine_similarity(t,v,dim=-1,eps=1e-8)),dim=-1)
        w=(d/TEMPERATURE).softmax(dim=-1)
        r=t+.25*(w[:,0:1]*(a-t)+w[:,1:2]*(v-t))
    else:
        raise ValueError(mode)
    return r.unsqueeze(1)


class TEXTV12(BASE):
    def __init__(self,args,alignment):
        super().__init__(args,"reverse")
        require(alignment in {x[0] for x in VARIANTS.values()},"Unknown V12 mode")
        self.alignment=alignment

    def forward(self,text,audio,visual,audio_clue,visual_clue):
        self.last_gate_stats=None
        t=self.proj_t(self.proj_t0(self.bertmodel(text)))
        a=self.proj_a_feat(self.proj_a0(audio))
        v=self.proj_v_feat(self.proj_v0(visual))
        ea=self.proj_a_clue(self.proj_a_clue0(self.bertmodel(audio_clue)))
        ev=self.proj_v_clue(self.proj_v_clue0(self.bertmodel(visual_clue)))
        ca=self.corss_fusion_audio(source_x=ea,target_x=a)
        cv=self.corss_fusion_visual(source_x=ev,target_x=v)
        av=self.cross_align_a_v(ca,cv)
        # The only architectural change from V3.4a:
        r=route_input(t,av,self.alignment)
        z=self.text_router_moe_trans(r,torch.cat((t,av),dim=1))
        return self.cls_head(z[:,0,:],z[:,51,:],z[:,102,:])


def self_test():
    seed_all(18)
    t=torch.randn(3,51,128,requires_grad=True)
    a=torch.randn(3,51,128,requires_grad=True)
    v=torch.randn(3,51,128,requires_grad=True)
    av=torch.cat((a,v),dim=1)
    router=NoisyTopkRouter(128,5,3)
    # Verify pooled text is equivalent in both existing router policies.
    tmean=t.mean(1,keepdim=True)
    seed_all(24)
    w0,i0=router(t)
    seed_all(24)
    w1,i1=router(tmean)
    require(torch.equal(i0,i1) and torch.allclose(w0,w1,atol=1e-7),"Noisy text pooling parity")
    w0,i0=deterministic_router(router,t)
    w1,i1=deterministic_router(router,tmean)
    require(torch.equal(i0,i1) and torch.allclose(w0,w1,atol=1e-7),"Deterministic text pooling parity")
    modes=[x[0] for x in VARIANTS.values()]
    total=0.
    for mode in modes:
        z=route_input(t,av,mode)
        require(z.shape==(3,1,128) and torch.isfinite(z).all(),"Invalid route output")
        require(not torch.allclose(z,tmean),"Inactive auxiliary route")
        require(torch.allclose(z,route_input(t,torch.cat((v,a),1),mode),atol=2e-6,rtol=1e-5),
                "Audio/visual symmetry failed")
        same=route_input(t,torch.cat((t,t),1),mode)
        require(torch.allclose(same,tmean,atol=2e-6,rtol=1e-5),"Identical modality parity")
        changed=route_input(t,torch.cat((a+1.,v),1),mode)
        require(not torch.allclose(z,changed),"Audio route inactive")
        changed=route_input(t,torch.cat((a,v+1.),1),mode)
        require(not torch.allclose(z,changed),"Visual route inactive")
        total=total+z.square().mean()
    require(not torch.allclose(route_input(t,av,modes[1]),route_input(t,av,modes[2])),
            "Discrepancy route inactive")
    total.backward()
    require(all(x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum()>0 for x in (t,a,v)),
            "Route gradient failed")
    # Identical full-token input, original sparse expert implementation.
    # Check compatibility with tr.validation_routing, not a new router.
    moe=LanguageRouterMoeTransformer(num_frames=153,token_len=None,dim=128,depth=1,
        heads=8,mlp_dim=128,num_experts=5,top_k=3,capacity_factor=1.,dropout=0.,emb_dropout=0.).eval()
    seq=torch.cat((t.detach(),av.detach()),1)
    with torch.no_grad(),tr.validation_routing(moe):
        z0=moe(t.detach(),seq)
        z1=moe(tmean.detach(),seq)
        require(torch.allclose(z0,z1,atol=2e-6,rtol=1e-5),"MoE text parity failed")
        for mode in modes:
            z=moe(route_input(t.detach(),av.detach(),mode),seq)
            require(z.shape==seq.shape and torch.isfinite(z).all(),"MoE integration failure")
    print("V12_SELF_TEST_PASS",flush=True)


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
    args.router_mode=VARIANTS[args.variant][0]
    args.route_lambda=LAMBDAS[args.variant]
    args.distance_temperature=TEMPERATURE
    args.route_pooling="original full token mean"
    args.v12_protocol=RECIPE
    args.device_obj=torch.device("cpu" if args.device<0 else f"cuda:{args.device}")
    args.out=str(Path(args.runs)/f"v12_mosi_{args.variant}_seed{args.seed}")
    tr.VARIANTS.update(VARIANTS)
    tr.TEXTV3=TEXTV12
    tr.run(args)
    print("V12_TRAIN_COMPLETE",args.out,flush=True)


def load_new(root,v,s):
    d=root/f"v12_mosi_{v}_seed{s}"
    cfg=read(d/"config.json")
    r=read(d/"report.json")
    prog=read(d/"progress.json")
    require(r["status"]=="complete" and r["config"]==cfg
            and cfg["variant"]==v and cfg["dataset"]=="mosi" and cfg["seed"]==s
            and cfg["epochs"]==EPOCHS and cfg["batch_size"]==64
            and cfg["depth"]==3 and cfg["num_experts"]==5 and cfg["top_k"]==3
            and cfg["capacity_factor"]==1. and cfg["trainable_parameters"]==PARAMS
            and cfg["v12_protocol"]==RECIPE
            and cfg["primary_selection"]=="minimum unrounded Valid MAE; earliest tie"
            and r["n_train"]==1284 and r["n_valid"]==229,"Run configuration mismatch")
    require((cfg["alignment"],cfg["loss"],cfg["clue_drop_probability"])==VARIANTS[v]
            and cfg["cross_alignment"]=="reverse" and cfg["router_mode"]==VARIANTS[v][0]
            and cfg["route_lambda"]==LAMBDAS[v]
            and cfg["distance_temperature"]==TEMPERATURE and cfg["route_pooling"]=="original full token mean",
            "Routing design mismatch")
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
    prior=root/"v118_mosi_valid_screen"
    for n,digest in PRIOR_PINS.items():
        require(sha256(prior/n)==digest,"Prior V118 artifact changed: "+n)
    pr=read(prior/"report.json")
    require(pr["status"]=="complete" and pr["protocol"]==prior_train.PROTOCOL
            and pr["jobs"]==[dict(variant=v,seed=s) for v,s in prior_train.JOBS],
            "Prior V118 screen mismatch")
    dh=sha256(args.data)
    bh=sha256(Path(args.bert_path)/"config.json")
    metric=MetricsTop().getMetics("mosi")
    results={}
    preds={}
    cfg0=None
    with np.load(prior/"valid_predictions.npz",allow_pickle=False) as z:
        y,ids,g=(z[n] for n in ("labels","ids","groups"))
        require(y.shape==(229,) and len(np.unique(ids))==229 and len(np.unique(g))==10
                and np.isfinite(y).all(),"Prior sample invalid")
        for s in SEEDS:
            for v in BASES:
                k=key(v,s)
                r=pr["results"][k]
                cfg=r["config"]
                p=z[k].reshape(-1)
                require(r["variant"]==v and r["seed"]==s and cfg["variant"]==v and cfg["seed"]==s
                        and cfg["dataset"]=="mosi" and cfg["epochs"]==200
                        and cfg["batch_size"]==64 and cfg["trainable_parameters"]==PARAMS
                        and cfg["data_sha256"]==dh and cfg["bert_config_sha256"]==bh
                        and p.shape==y.shape and np.isfinite(p).all(),"Prior config/prediction mismatch")
                if cfg0 is None: cfg0=cfg
                require(all(cfg[n]==cfg0[n] for n in audit.MATCH if n!="seed"),"Prior protocol mismatch")
                expected=prior_train.VARIANTS[v] if v in prior_train.VARIANTS else tr.VARIANTS[v]
                require((cfg["alignment"],cfg["loss"],cfg["clue_drop_probability"])==expected,
                        "Prior architecture mismatch")
                audit.metric_match(metric_dict(metric,p,y),r["metrics"],1e-8)
                # Existing archived predictions are sufficient; no old weights.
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
    contrasts=[]
    for v,s in JOBS:
        bases=BASES+(("v121",) if v in ("v122","v123") else ())+(("v122",) if v=="v123" else ())
        for b in bases:
            a,c=key(b,s),key(v,s)
            d=err[a]-err[c]
            gains=audit.improvements(results[a]["metrics"],results[c]["metrics"])
            contrasts.append(dict(variant=v,seed=s,baseline=b,mae_gain=float(d.mean()),
                ci=v7.interval(d,g),metric_gains=gains,screen=h.screen_rule(gains),
                positive_groups=int(sum(d[g==x].mean()>0 for x in np.unique(g)))))
    lookup={(r["variant"],r["seed"],r["baseline"]):r for r in contrasts}
    replication=[]
    for b in BASES:
        ds=np.stack([err[key(b,s)]-err[key("v121",s)] for s in SEEDS])
        x,y2=[lookup["v121",s,b] for s in SEEDS]
        replication.append(dict(variant="v121",baseline=b,
            seed_gains={str(s):float(d.mean()) for s,d in zip(SEEDS,ds)},
            mean_gain=float(ds.mean()),conditional_video_ci=v7.interval(ds.mean(0),g),
            both_seeds_positive=bool((ds.mean(1)>0).all()),
            both_regression=bool(x["screen"]["regression"] and y2["screen"]["regression"]),
            both_classification=bool(x["screen"]["classification"] and y2["screen"]["classification"])))
    stable=[dict(variant=r["variant"],baseline=r["baseline"],regression=r["both_regression"],
                 classification=r["both_classification"])
        for r in replication if r["baseline"]=="v34a" and (r["both_regression"] or r["both_classification"])]
    single=[r for r in contrasts if r["variant"] in ("v122","v123") and r["baseline"]=="v34a"
            and (r["screen"]["regression"] or r["screen"]["classification"])]
    rows=[]
    subgroup=[]
    for k,r in results.items():
        v,s=r["variant"],r["seed"]
        p=preds[k]
        rows.append(dict(variant=v,seed=s,epoch=r["epoch"],params=r["config"]["trainable_parameters"],
            **r["metrics"],top10_mae=r["top10_mae"],last20_mae=r["last20_mae"],
            gain_vs_v34a=float((err[key("v34a",s)]-err[k]).mean())))
        for n,m in dict(negative=y<0,neutral=y==0,positive=y>0,weak=np.abs(y)<=.5,
            medium=(np.abs(y)>.5)&(np.abs(y)<2),strong=np.abs(y)>=2,
            strong_negative=y<=-2,strong_positive=y>=2).items():
            if m.any():
                subgroup.append(dict(variant=v,seed=s,region=n,n=int(m.sum()),
                    mae=float(err[k][m].mean()),signed_bias=float((p[m]-y[m]).mean()),
                    pred_abs_mean=float(np.abs(p[m]).mean()),label_abs_mean=float(np.abs(y[m]).mean())))
    means=[]
    for v in (*BASES,"v121"):
        ms=[results[key(v,s)]["metrics"] for s in SEEDS]
        means.append(dict(variant=v,n_seeds=2,
            **{n+"_mean":float(np.mean([m[n] for m in ms])) for n in audit.METRICS},
            **{n+"_sd":float(np.std([m[n] for m in ms],ddof=1)) for n in audit.METRICS}))
    out.mkdir(parents=True,exist_ok=False)
    for n,table in (("summary.csv",rows),("subgroups.csv",subgroup),("two_seed_summary.csv",means)):
        with (out/n).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    np.savez_compressed(out/"valid_predictions.npz",labels=y,ids=ids,groups=g,**preds)
    atomic(out/"report.json",dict(status="complete",protocol=PROTOCOL,
        jobs=[dict(variant=v,seed=s) for v,s in JOBS],results=results,contrasts=contrasts,
        replication=replication,stable_vs_v34a_shortlist=stable,
        single_seed_shortlist=single,matched_discrepancy_comparison=lookup["v123",18,"v122"],
        prior_hashes=PRIOR_PINS,n_valid=len(y),n_valid_groups=len(np.unique(g)),
        rules=dict(regression="MAE_exact gain >= .005; Non0 Acc2 and Corr gain >= -.01",
                   classification="MAE_exact gain >= -.003; Non0 Acc2 gain >= 0; mean Acc5/Acc7 gain >= .01",
                   replication="Both seeds pass same channel versus v34a. Single-seed candidates only eligible for replication.",
                   primary_mechanism="v123 vs v122 at seed18: same .25 AV budget, discrepancy weights vs equal AV weights",
                   primary_performance="v121 vs v34a on both seeds; no automatic Test release"),
        limitations=["Previously inspected Valid used for checkpoint selection and screening.",
                     "No Test loading/scoring; prior Test already inspected, not independent.",
                     "Two seeds share video groups; video bootstrap conditional on trained models.",
                     "Cosine distance in learned representations is not sentiment disagreement or calibrated reliability.",
                     "Original full-token mean pooling, padding, noise and capacity policy retained.",
                     "No proof of expert specialization or auxiliary modality utility from routing change alone.",
                     "Single-seed v122/v123 require replication; unadjusted intervals exploratory."]))
    print("V12_MATCHED_DISCREPANCY",lookup["v123",18,"v122"],flush=True)
    print("V12_STABLE_SHORTLIST",stable,flush=True)
    print("V12_SINGLE_SEED_SHORTLIST",[(r["variant"],r["screen"]) for r in single],flush=True)
    print("V12_VALID_COMPLETE",out.resolve(),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test")
    q=sub.add_parser("train")
    q.add_argument("--variant",choices=tuple(VARIANTS),required=True)
    q.add_argument("--seed",choices=SEEDS,type=int,required=True)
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

"""V11.7: heterogeneous visual attention heads, fixed four-job MOSI screen.

v117a: original audio + reverse visual with four semantic / four cycle heads.
v117b: same, six semantic / two cycle heads.
v115 seed1111: exact existing uniform-mix visual model as replication control.
All use original train/Valid protocol, MSE, fixed parameters and seed list.
No Test loading or scoring. Regression and classification screening rules
are fixed here before training; no second checkpoint selection.
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch

import TEXT_train_v3 as tr
import TEXT_train_v11 as old
import TEXT_train_v11_ext as ext
import TEXT_test_v3 as audit
import TEXT_utility_audit_v7 as v7
from TEXT_valid_audit import seed_all, sha256, metric_dict
from core.metric import MetricsTop
from model.module_layer import CrossTransformer

JOBS=(("v117a",18),("v117a",1111),("v117b",18),("v115",1111))
NEW={"v117a":("visual_heads_4_4","mse",0.),
     "v117b":("visual_heads_6_2","mse",0.)}
VARIANTS={**ext.VARIANTS,**NEW}
ROLE_COUNTS={"visual_heads_4_4":4,"visual_heads_6_2":2}
PROTOCOL="MOSI V11.7 heterogeneous visual heads; fixed jobs; Valid-only"
RECIPE="original audio; reverse visual; fixed head roles; original V3 trainer"
EPOCHS=200
PARAMS=113432226
REG_GAIN=.005
REG_MAX_DROP=.01
CLS_MAE_TOL=.003
CLS_GAIN=.01
require=audit.require
read=audit.read_json
atomic=tr.atomic_json


def role_attention(attn,q,k,v_clue,v_raw,head_mix):
    """One mix coefficient per head; separate softmax coordinates.
    A head with lambda=0 transports only clue values. A head with lambda=1
    transports only raw values through the clue-addressed bridge.
    Both still use raw queries and explanation keys. No added parameters.
    """
    h=attn.heads
    require(len(head_mix)==h and all(0.<=x<=1. for x in head_mix),"Invalid head roles")
    qh=old.split_heads(attn.to_q(q),h)
    kh=old.split_heads(attn.to_k(k),h)
    ve=old.split_heads(attn.to_v(v_clue),h)
    va=old.split_heads(attn.to_v(v_raw),h)
    l=(qh@kh.transpose(-1,-2))*attn.scale
    p=attn.attend(l)
    r=l.transpose(-1,-2).softmax(dim=-1)
    mix=ve.new_tensor(head_mix).reshape(1,h,1,1)
    values=(1.-mix)*ve+mix*(r@va)
    out=(p@values).transpose(1,2).contiguous().flatten(2)
    return attn.to_out(out)


def head_roles(n_cycle):
    require(n_cycle in (0,2,4,8),"Unexpected role count")
    return [0.]*(8-n_cycle)+[1.]*n_cycle


def role_cross(block,raw,clue,head_mix):
    require(block.token_len is None,"Unexpected cross token configuration")
    source=block.dropout(clue+block.pos_embedding_s[:,:clue.shape[1]])
    target=block.dropout(raw+block.pos_embedding_t[:,:raw.shape[1]])
    for attn,ff in block.CrossTransformerEncoder.layers:
        update=role_attention(attn.fn,attn.norm_q(target),attn.norm_k(source),
            attn.norm_v(source),attn.norm_v(target),head_mix)
        target=target+update
        target=target+ff(target)
    return target


class TEXTV117(old.BASE):
    def __init__(self,args,alignment):
        super().__init__(args,"reverse")
        require(alignment in ROLE_COUNTS,"Unknown heterogeneous alignment")
        self.alignment=alignment
        self.head_mix=head_roles(ROLE_COUNTS[alignment])
        require(all(a.fn.heads==8 for a,_ in self.corss_fusion_visual.CrossTransformerEncoder.layers),
                "Original visual attention must have eight heads")

    def forward(self,text,audio,visual,audio_clue,visual_clue):
        self.last_gate_stats=None
        t=self.proj_t(self.proj_t0(self.bertmodel(text)))
        a=self.proj_a_feat(self.proj_a0(audio))
        v=self.proj_v_feat(self.proj_v0(visual))
        ea=self.proj_a_clue(self.proj_a_clue0(self.bertmodel(audio_clue)))
        ev=self.proj_v_clue(self.proj_v_clue0(self.bertmodel(visual_clue)))
        ca=self.corss_fusion_audio(source_x=a,target_x=ea)
        cv=role_cross(self.corss_fusion_visual,v,ev,self.head_mix)
        av=self.cross_align_a_v(ca,cv)
        z=self.text_router_moe_trans(t,torch.cat((t,av),dim=1))
        return self.cls_head(z[:,0,:],z[:,51,:],z[:,102,:])


def model_for(args,alignment):
    if alignment in ROLE_COUNTS: return TEXTV117(args,alignment)
    require(alignment==ext.NEW["v115"][0],"Unexpected replication architecture")
    return ext.model_for(args,alignment)


def screen_rule(gains):
    """Two alternative predeclared channels, same minimum-MAE checkpoint."""
    fine=(gains["Mult_acc_5"]+gains["Mult_acc_7"])/2
    regression=(gains["MAE_exact"]>=REG_GAIN and gains["Non0_acc_2"]>=-REG_MAX_DROP
                and gains["Corr"]>=-REG_MAX_DROP)
    classification=(gains["MAE_exact"]>=-CLS_MAE_TOL and gains["Non0_acc_2"]>=-1e-12
                    and fine>=CLS_GAIN)
    return dict(regression=bool(regression),classification=bool(classification),
                fine_accuracy_mean_gain=float(fine))


def self_test():
    ext.self_test()
    seed_all(18)
    b=CrossTransformer(source_num_frames=7,tgt_num_frames=5,token_len=None,
        dim=128,depth=1,heads=8,mlp_dim=128,dropout=0.,emb_dropout=0.).eval()
    a=torch.randn(2,5,128,requires_grad=True)
    e=torch.randn(2,7,128,requires_grad=True)
    z0=role_cross(b,a,e,[0.]*8)
    z5=role_cross(b,a,e,[.5]*8)
    require(torch.allclose(z0,b(source_x=e,target_x=a),atol=2e-6,rtol=1e-5),
            "Reverse parity failed")
    require(torch.allclose(z5,old.cross_update(b,a,e,value_mix=.5),atol=2e-6,rtol=1e-5),
            "Uniform EMEA parity failed")
    x=role_cross(b,a,e,head_roles(4))
    y=role_cross(b,a,e,head_roles(2))
    require(x.shape==y.shape==a.shape and torch.isfinite(x).all() and torch.isfinite(y).all(),
            "Head role output invalid")
    require(not torch.allclose(x,y) and not torch.allclose(x,z5),"Role split inactive")
    (x.square().mean()+y.square().mean()).backward()
    require(all(t.grad is not None and torch.isfinite(t.grad).all()
                for t in (a,e,*b.parameters())),"Gradient failed")
    # Verify value isolation BEFORE output projection by using the same
    # original attention weights but an identity out projection in the test.
    attn=b.CrossTransformerEncoder.layers[0][0].fn
    original=attn.to_out
    attn.to_out=torch.nn.Identity()
    try:
        q=a.detach()
        k=e.detach()
        ve=e.detach()
        va=a.detach()
        roles=head_roles(4)
        with torch.no_grad():
            out=role_attention(attn,q,k,ve,va,roles)
            de=role_attention(attn,q,k,ve+torch.randn_like(ve),va,roles)
            da=role_attention(attn,q,k,ve,va+torch.randn_like(va),roles)
            width=out.shape[-1]//8
            require(torch.equal(out[:,:,:4*width],da[:,:,:4*width])
                    and torch.equal(out[:,:,4*width:],de[:,:,4*width:]),"Role isolation failed")
            require(not torch.allclose(out[:,:,:4*width],de[:,:,:4*width])
                    and not torch.allclose(out[:,:,4*width:],da[:,:,4*width:]),"Value paths inactive")
    finally:
        attn.to_out=original
    require(screen_rule(dict(MAE_exact=.006,Non0_acc_2=0.,Corr=0.,
                            Mult_acc_5=0.,Mult_acc_7=0.))["regression"],"Regression screen error")
    require(screen_rule(dict(MAE_exact=-.002,Non0_acc_2=0.,Corr=0.,
                            Mult_acc_5=.012,Mult_acc_7=.01))["classification"],"Classification screen error")
    require(not screen_rule(dict(MAE_exact=-.004,Non0_acc_2=0.,Corr=0.,
                            Mult_acc_5=.02,Mult_acc_7=.02))["classification"],"MAE guard error")
    print("V117_SELF_TEST_PASS",flush=True)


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
    args.audio_alignment="original"
    args.audio_value_mix=0.
    if args.variant=="v115":
        args.visual_alignment="cycle"
        args.visual_value_mix=.5
        args.visual_head_mix=[.5]*8
    else:
        args.visual_alignment="heterogeneous_cycle"
        args.visual_head_mix=head_roles(ROLE_COUNTS[NEW[args.variant][0]])
        args.visual_value_mix=sum(args.visual_head_mix)/8
    args.v11_protocol="parameter-matched asymmetric attention; fixed coefficients"
    args.v117_protocol=RECIPE
    args.device_obj=torch.device("cpu" if args.device<0 else f"cuda:{args.device}")
    args.out=str(Path(args.runs)/f"v11_mosi_{args.variant}_seed{args.seed}")
    tr.VARIANTS.update(VARIANTS)
    tr.TEXTV3=model_for
    tr.run(args)
    print("V117_TRAIN_COMPLETE",args.out,flush=True)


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
            and cfg["v117_protocol"]==RECIPE
            and cfg["primary_selection"]=="minimum unrounded Valid MAE; earliest tie"
            and r["n_train"]==1284 and r["n_valid"]==229,"Run configuration mismatch")
    require((cfg["alignment"],cfg["loss"],cfg["clue_drop_probability"])==VARIANTS[v]
            and cfg["audio_alignment"]=="original" and cfg["audio_value_mix"]==0.
            and cfg["query_scale"]==0. and cfg["value_mix"]==0.,"Architecture mismatch")
    roles=[.5]*8 if v=="v115" else head_roles(ROLE_COUNTS[NEW[v][0]])
    require(cfg["visual_head_mix"]==roles and cfg["visual_value_mix"]==sum(roles)/8
            and cfg["visual_alignment"]==("cycle" if v=="v115" else "heterogeneous_cycle"),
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


def key(v,s): return f"{v}_seed{s}"


def merge(args):
    root=Path(args.runs)
    out=Path(args.out)
    require(not out.exists(),"Output already exists")
    prior=root/"v11_ext_mosi_valid_screen"
    pr=read(prior/"report.json")
    require(pr["status"]=="complete" and pr["protocol"]=="MOSI V11 extension Valid-only"
            and pr["jobs"]==[dict(variant=v,seed=s) for v,s in ext.JOBS],
            "Previous screen mismatch")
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
        for s in (18,1111):
            for v in ("v30","v32","v34a","v112","v114")+(("v115",) if s==18 else ()):
                k=key(v,s)
                r=pr["results"][k]
                cfg=r["config"]
                p=z[k].reshape(-1)
                require(r["variant"]==v and r["seed"]==s and cfg["variant"]==v
                        and cfg["seed"]==s and cfg["dataset"]=="mosi"
                        and cfg["epochs"]==200 and cfg["batch_size"]==64
                        and cfg["trainable_parameters"]==PARAMS
                        and cfg["data_sha256"]==dh and cfg["bert_config_sha256"]==bh
                        and p.shape==y.shape and np.isfinite(p).all(),"Prior config/prediction mismatch")
                if cfg0 is None: cfg0=cfg
                require(all(cfg[k0]==cfg0[k0] for k0 in audit.MATCH if k0!="seed"),"Prior training mismatch")
                expected=VARIANTS[v] if v in VARIANTS else tr.VARIANTS[v]
                require((cfg["alignment"],cfg["loss"],cfg["clue_drop_probability"])==expected,"Prior architecture mismatch")
                audit.metric_match(metric_dict(metric,p,y),r["metrics"],1e-8)
                # Verify against the individual saved prediction, no old
                # checkpoint requirement (retired weights may be deleted).
                d=root/f"{'v11' if v in VARIANTS else 'v3'}_mosi_{v}_seed{s}"
                vp=d/"best_mae_valid.npz"
                require(sha256(vp)==r["valid_npz_sha256"],"Prior prediction hash mismatch")
                with np.load(vp,allow_pickle=False) as u:
                    require(np.array_equal(p,u["pred"].reshape(-1)) and
                            all(np.array_equal(a,u[name]) for a,name in zip((y,ids,g),("labels","ids","groups"))),
                            "Prior individual sample mismatch")
                results[k]=r
                preds[k]=p
    for v,s in JOBS:
        k=key(v,s)
        r,p,sample=load_new(root,v,s)
        cfg=r["config"]
        require(all(np.array_equal(a,b) for a,b in zip((y,ids,g),sample)),"New sample mismatch")
        require(cfg["data_sha256"]==dh and cfg["bert_config_sha256"]==bh and
                all(cfg[name]==cfg0[name] for name in audit.MATCH if name!="seed"),"New training mismatch")
        results[k]=r
        preds[k]=p
    errors={k:np.abs(p.astype(np.float64)-y) for k,p in preds.items()}
    pairs=[]
    for v,s in (("v115",18),("v115",1111),("v117a",18),("v117a",1111),("v117b",18)):
        bases=("v30","v32","v34a","v112")+(("v115",) if v.startswith("v117") else ())
        if v=="v117b": bases+=("v117a",)
        for b in bases:
            a,c=key(b,s),key(v,s)
            delta=errors[a]-errors[c]
            gains=audit.improvements(results[a]["metrics"],results[c]["metrics"])
            pairs.append(dict(variant=v,seed=s,baseline=b,mae_gain=float(delta.mean()),
                ci=v7.interval(delta,g),positive_groups=int(sum(delta[g==x].mean()>0 for x in np.unique(g))),
                metric_gains=gains,screen=screen_rule(gains)))
    lookup={(r["variant"],r["seed"],r["baseline"]):r for r in pairs}
    replication=[]
    for v in ("v115","v117a"):
        for b in (("v30","v32","v34a","v112","v115") if v=="v117a" else ("v30","v32","v34a","v112")):
            ds=np.stack([errors[key(b,s)]-errors[key(v,s)] for s in (18,1111)])
            r1,r2=[lookup[v,s,b] for s in (18,1111)]
            # Both seeds must pass the SAME channel, not an average that
            # hides one seed's failure. Report each comparator separately.
            replication.append(dict(variant=v,baseline=b,
                seed_gains={str(s):float(d.mean()) for s,d in zip((18,1111),ds)},
                mean_gain=float(ds.mean()),conditional_video_ci=v7.interval(ds.mean(0),g),
                both_seeds_positive=bool((ds.mean(1)>0).all()),
                both_regression=bool(r1["screen"]["regression"] and r2["screen"]["regression"]),
                both_classification=bool(r1["screen"]["classification"] and r2["screen"]["classification"])))
    rows=[]
    subgroup=[]
    for k,r in results.items():
        v,s=r["variant"],r["seed"]
        p=preds[k]
        rows.append(dict(variant=v,seed=s,epoch=r["epoch"],params=r["config"]["trainable_parameters"],
            **r["metrics"],top10_mae=r["top10_mae"],last20_mae=r["last20_mae"],
            gain_vs_v34a=float((errors[key("v34a",s)]-errors[k]).mean())))
        for name,mask in dict(negative=y<0,neutral=y==0,positive=y>0,weak=np.abs(y)<=.5,
            medium=(np.abs(y)>.5)&(np.abs(y)<2),strong=np.abs(y)>=2).items():
            if mask.any():
                subgroup.append(dict(variant=v,seed=s,region=name,n=int(mask.sum()),
                    mae=float(errors[k][mask].mean()),signed_bias=float((p[mask]-y[mask]).mean())))
    means=[]
    for v in ("v30","v32","v34a","v112","v114","v115","v117a"):
        ms=[results[key(v,s)]["metrics"] for s in (18,1111)]
        means.append(dict(variant=v,n_seeds=2,**{k+"_mean":float(np.mean([m[k] for m in ms])) for k in audit.METRICS},
            **{k+"_sd":float(np.std([m[k] for m in ms],ddof=1)) for k in audit.METRICS}))
    shortlist=[dict(variant=r["variant"],baseline=r["baseline"],regression=r["both_regression"],
                    classification=r["both_classification"])
        for r in replication if r["baseline"]=="v34a" and (r["both_regression"] or r["both_classification"])]
    mechanism=[r for r in replication if r["variant"]=="v117a" and r["baseline"]=="v115"][0]
    out.mkdir(parents=True,exist_ok=False)
    for name,table in (("summary.csv",rows),("subgroups.csv",subgroup),("two_seed_summary.csv",means)):
        with (out/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    np.savez_compressed(out/"valid_predictions.npz",labels=y,ids=ids,groups=g,**preds)
    atomic(out/"report.json",dict(status="complete",protocol=PROTOCOL,
        jobs=[dict(variant=v,seed=s) for v,s in JOBS],results=results,contrasts=pairs,
        replication=replication,matched_mean_mix_comparison=mechanism,
        stable_vs_v34a_shortlist=shortlist,
        single_seed_v117b_screen=[r for r in pairs if r["variant"]=="v117b"],
        rules=dict(regression="MAE_exact gain >= .005; Non0 Acc2 and Corr gain >= -.01",
                   classification="MAE_exact gain >= -.003; Non0 Acc2 gain >= 0; mean Acc5/Acc7 gain >= .01",
                   replication="Both seeds pass same channel against same baseline. v117b is single-seed exploratory.",
                   primary_mechanism="v117a vs v115 (equal mean mixing coefficient, different head allocation)",
                   primary_performance="v34a comparison; no automatic Test release"),
        n_valid=len(y),n_valid_groups=len(np.unique(g)),
        prior_report_sha256=sha256(prior/"report.json"),
        prior_predictions_sha256=sha256(prior/"valid_predictions.npz"),
        limitations=["Previously inspected Valid used for checkpoint selection and screening.",
                     "No new Test scoring; no independent holdout claim.",
                     "Two seeds share Valid videos; bootstrap conditional on fixed models, not seed uncertainty.",
                     "Matched mean mixing coefficient does not imply identical learned signal strength.",
                     "Head roles constrain value sources, not proof of semantic specialization or explanation correctness.",
                     "v117b single seed, different mean mixing coefficient from v117a.",
                     "Unadjusted exploratory intervals; original padding and masking behavior retained."]))
    print("V117_MATCHED_MIX",mechanism,flush=True)
    print("V117_STABLE_SHORTLIST",shortlist,flush=True)
    print("V117_VALID_COMPLETE",out.resolve(),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test")
    q=sub.add_parser("train")
    q.add_argument("--variant",choices=("v117a","v117b","v115"),required=True)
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

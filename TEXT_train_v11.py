"""V11 evidence-guided asymmetric attention (EGAA), MOSI screening.

v111: reverse audio alignment, original visual alignment.
v112: original audio alignment, reverse visual alignment.
v113: reverse alignment with text-conditioned query (no extra parameters).
v114: reverse alignment with explanation-addressed, evidence-mixed values.
All retain original backbone dimensions, parameters and MSE objective.
Train/Valid only. Compare against existing seed18 v30/v34a Valid artifacts.
No Test loading, checkpoint selection by Test, or new dataset.
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import TEXT_train_v3 as tr
import TEXT_test_v3 as audit
import TEXT_utility_audit_v7 as v7
from TEXT_valid_audit import sha256, metric_dict, seed_all
from core.metric import MetricsTop
from model.module_layer import CrossTransformer

BASE=tr.TEXTV3
VARIANTS={
    "v111":("audio_reverse","mse",0.),
    "v112":("visual_reverse","mse",0.),
    "v113":("context_query","mse",0.),
    "v114":("evidence_values","mse",0.),
}
QUERY_SCALE=.25
VALUE_MIX=.5
SEED=18
EPOCHS=200
MIN_GAIN=.005
require=audit.require
read=audit.read_json
atomic=tr.atomic_json


def split_heads(x,h):
    b,n,d=x.shape
    require(d%h==0,"Attention head shape mismatch")
    return x.reshape(b,n,h,d//h).transpose(1,2)


def bridged_attention(attn,q,k,v_clue,v_raw,mix):
    """K and V share the explanation coordinate, never raw frame indices.

    Forward logits L: raw-query x explanation-key.
    Reverse softmax over raw positions maps raw values into clue coordinates.
    P=softmax(L^T) gives each clue position its evidence-weighted raw value.
    Reuse the existing V projection for both inputs; no new parameters.
    """
    h=attn.heads
    qh=split_heads(attn.to_q(q),h)
    kh=split_heads(attn.to_k(k),h)
    vc=split_heads(attn.to_v(v_clue),h)
    vr=split_heads(attn.to_v(v_raw),h)
    logits=(qh@kh.transpose(-1,-2))*attn.scale
    weights=attn.attend(logits)
    bridge=logits.transpose(-1,-2).softmax(dim=-1)
    evidence=bridge@vr
    values=(1.-mix)*vc+mix*evidence
    out=weights@values
    out=out.transpose(1,2).contiguous().flatten(2)
    return attn.to_out(out)


def cross_update(block,raw,clue,text=None,query_scale=0.,value_mix=0.):
    """Reproduce original reverse cross block, changing Q or V only.

    The residual and output stay indexed by raw queries. Use precisely the
    original positional embeddings, normalizations and FFN. No extra
    masking compared to V3.4a: isolates the proposed attention change.
    """
    require(block.token_len is None,"Unexpected cross block token configuration")
    source=block.dropout(clue+block.pos_embedding_s[:,:clue.shape[1]])
    target=block.dropout(raw+block.pos_embedding_t[:,:raw.shape[1]])
    for attn,ff in block.CrossTransformerEncoder.layers:
        q=attn.norm_q(target)
        k=attn.norm_k(source)
        v=attn.norm_v(source)
        if query_scale:
            require(text is not None and text.shape[-1]==target.shape[-1],"Missing text context")
            q=q+query_scale*F.layer_norm(text[:,:1,:],(target.shape[-1],))
        if value_mix:
            update=bridged_attention(attn.fn,q,k,v,attn.norm_v(target),value_mix)
        else:
            update=attn.fn(q,k,v)
        target=target+update
        target=target+ff(target)
    return target


class TEXTV11(BASE):
    def __init__(self,args,alignment):
        # Preserve all parent module names, parameter initialization and size.
        super().__init__(args,"reverse")
        require(alignment in {x[0] for x in VARIANTS.values()},"Unknown V11 alignment")
        self.alignment=alignment

    def forward(self,text,audio,visual,audio_clue,visual_clue):
        self.last_gate_stats=None
        t=self.proj_t(self.proj_t0(self.bertmodel(text)))
        a=self.proj_a_feat(self.proj_a0(audio))
        v=self.proj_v_feat(self.proj_v0(visual))
        ea=self.proj_a_clue(self.proj_a_clue0(self.bertmodel(audio_clue)))
        ev=self.proj_v_clue(self.proj_v_clue0(self.bertmodel(visual_clue)))
        mode=self.alignment
        if mode=="audio_reverse":
            ca=self.corss_fusion_audio(source_x=ea,target_x=a)
            cv=self.corss_fusion_visual(source_x=v,target_x=ev)
        elif mode=="visual_reverse":
            ca=self.corss_fusion_audio(source_x=a,target_x=ea)
            cv=self.corss_fusion_visual(source_x=ev,target_x=v)
        elif mode=="context_query":
            ca=cross_update(self.corss_fusion_audio,a,ea,t,query_scale=QUERY_SCALE)
            cv=cross_update(self.corss_fusion_visual,v,ev,t,query_scale=QUERY_SCALE)
        elif mode=="evidence_values":
            ca=cross_update(self.corss_fusion_audio,a,ea,value_mix=VALUE_MIX)
            cv=cross_update(self.corss_fusion_visual,v,ev,value_mix=VALUE_MIX)
        else:
            raise ValueError(mode)
        av=self.cross_align_a_v(ca,cv)
        z=self.text_router_moe_trans(t,torch.cat((t,av),dim=1))
        return self.cls_head(z[:,0,:],z[:,51,:],z[:,102,:])


def self_test():
    seed_all(SEED)
    # Deliberately different sequence lengths: catches incorrect index pairing.
    b=CrossTransformer(source_num_frames=7,tgt_num_frames=5,token_len=None,
        dim=128,depth=1,heads=8,mlp_dim=128,dropout=0.,emb_dropout=0.).eval()
    a=torch.randn(2,5,128,requires_grad=True)
    e=torch.randn(2,7,128,requires_grad=True)
    t=torch.randn(2,4,128,requires_grad=True)
    ref=b(source_x=e,target_x=a)
    same=cross_update(b,a,e)
    require(torch.allclose(ref,same,atol=1e-6,rtol=1e-6),"Zero-change parity failed")
    p=cross_update(b,a,e,t,query_scale=QUERY_SCALE)
    q=cross_update(b,a,e,value_mix=VALUE_MIX)
    require(p.shape==q.shape==a.shape and torch.isfinite(p).all() and torch.isfinite(q).all(),
            "Cross shape/finiteness failed")
    require(not torch.allclose(p,ref) and not torch.allclose(q,ref),"Attention innovation inactive")
    (p.square().mean()+q.square().mean()).backward()
    require(all(x.grad is not None and torch.isfinite(x.grad).all() for x in (a,e,t)),
            "Input gradient failed")
    require(all(x.grad is not None and torch.isfinite(x.grad).all() for x in b.parameters()),
            "Parameter gradient failed")
    # At attention level, simultaneous permutation of explanation K/V must
    # leave output unchanged. Raw V remains in its own coordinate.
    attn=b.CrossTransformerEncoder.layers[0][0].fn
    with torch.no_grad():
        z=bridged_attention(attn,a,e,e,a,VALUE_MIX)
        ix=torch.tensor([6,4,2,0,5,3,1])
        z2=bridged_attention(attn,a,e[:,ix],e[:,ix],a,VALUE_MIX)
        require(torch.allclose(z,z2,atol=2e-6,rtol=1e-5),"Clue coordinate permutation failed")
        z0=bridged_attention(attn,a,e,e,a,0.)
        require(torch.allclose(z0,attn(a,e,e),atol=2e-6,rtol=1e-5),"Original value parity failed")
    print("V11_SELF_TEST_PASS",flush=True)


def train(args):
    args.dataset="mosi"
    args.seed=SEED
    args.epochs=EPOCHS
    args.batch_size=64
    args.depth=3
    args.num_experts=5
    args.top_k=3
    args.capacity_factor=1.
    args.text_bert="text_residual_bert"
    args.save_acc_checkpoint=False
    args.query_scale=QUERY_SCALE if args.variant=="v113" else 0.
    args.value_mix=VALUE_MIX if args.variant=="v114" else 0.
    args.v11_protocol="parameter-matched asymmetric attention; fixed coefficients"
    args.device_obj=torch.device("cpu" if args.device<0 else f"cuda:{args.device}")
    tr.VARIANTS.update(VARIANTS)
    tr.TEXTV3=TEXTV11
    tr.run(args)
    print("V11_TRAIN_COMPLETE",args.out,flush=True)


def load_result(root,v):
    prefix="v11" if v in VARIANTS else "v3"
    d=root/f"{prefix}_mosi_{v}_seed{SEED}"
    cfg=read(d/"config.json")
    r=read(d/"report.json")
    prog=read(d/"progress.json")
    require(r["status"]=="complete" and r["config"]==cfg
            and cfg["variant"]==v and cfg["dataset"]=="mosi" and cfg["seed"]==SEED
            and cfg["epochs"]==EPOCHS and cfg["batch_size"]==64 and cfg["depth"]==3
            and cfg["num_experts"]==5 and cfg["top_k"]==3 and cfg["capacity_factor"]==1.
            and cfg["protocol"]=="train only; validation only; no test scoring"
            and cfg["primary_selection"]=="minimum unrounded Valid MAE; earliest tie"
            and cfg["valid_routing"]=="deterministic no-drop, fixed sample order"
            and r["n_train"]==1284 and r["n_valid"]==229,"Incomplete/unmatched run")
    expected=VARIANTS[v] if v in VARIANTS else tr.VARIANTS[v]
    require((cfg["alignment"],cfg["loss"],cfg["clue_drop_probability"])==expected,"Variant mismatch")
    if v in VARIANTS:
        require(cfg["query_scale"]==(QUERY_SCALE if v=="v113" else 0.)
                and cfg["value_mix"]==(VALUE_MIX if v=="v114" else 0.),"Coefficient mismatch")
    with (d/"history.csv").open(newline="") as f: hist=list(csv.DictReader(f))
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
    result=dict(config=cfg,epoch=int(best["epoch"]),metrics=m,valid_npz_sha256=sha256(path),
        top10_mae=float(np.mean(sorted(float(x["MAE_exact"]) for x in hist)[:10])),
        last20_mae=float(np.mean([float(x["MAE_exact"]) for x in hist[-20:]])))
    if v in VARIANTS:
        ck=d/"best_mae.pth"
        require(ck.is_file(),"New checkpoint missing")
        result["checkpoint_sha256"]=sha256(ck)
    return result,p,(y,ids,g)


def merge(args):
    root=Path(args.runs)
    out=Path(args.out)
    require(not out.exists(),"Output already exists")
    names=("v30","v34a",*VARIANTS)
    results={}
    preds={}
    ref=None
    cfg=None
    for v in names:
        r,p,s=load_result(root,v)
        if ref is None: ref=s
        if cfg is None: cfg=r["config"]
        require(all(np.array_equal(a,b) for a,b in zip(ref,s)),"Valid sample mismatch")
        require(all(r["config"][k]==cfg[k] for k in (*audit.MATCH,"trainable_parameters")),
                "Unmatched model size/training configuration")
        results[v]=r
        preds[v]=p
    y,ids,g=ref
    require(cfg["data_sha256"]==sha256(args.data) and cfg["bert_config_sha256"]==
            sha256(Path(args.bert_path)/"config.json"),"Dataset/BERT fingerprint mismatch")
    errs={v:np.abs(p.astype(np.float64)-y) for v,p in preds.items()}
    contrasts=[]
    for v in names[1:]:
        for base in ("v30","v34a"):
            if v==base: continue
            delta=errs[base]-errs[v]
            gain=audit.improvements(results[base]["metrics"],results[v]["metrics"])
            contrasts.append(dict(variant=v,baseline=base,mae_gain=float(delta.mean()),
                ci=v7.interval(delta,g),metric_gains=gain,
                positive_groups=int(sum(delta[g==k].mean()>0 for k in np.unique(g)))))
    # 2x2 alignment factorial: both positive gains and interaction are
    # descriptive on this single previously inspected validation split.
    interaction=errs["v111"]+errs["v112"]-errs["v30"]-errs["v34a"]
    factorial=dict(audio_reverse_gain_visual_original=float((errs["v30"]-errs["v111"]).mean()),
        visual_reverse_gain_audio_original=float((errs["v30"]-errs["v112"]).mean()),
        audio_reverse_gain_visual_reverse=float((errs["v112"]-errs["v34a"]).mean()),
        visual_reverse_gain_audio_reverse=float((errs["v111"]-errs["v34a"]).mean()),
        interaction_gain=float(interaction.mean()),interaction_ci=v7.interval(interaction,g))
    shortlist=[]
    for r in contrasts:
        if r["baseline"]!="v34a" or r["variant"] not in VARIANTS: continue
        if (r["mae_gain"]>=MIN_GAIN and r["metric_gains"]["Non0_acc_2"]>=-.01
                and r["metric_gains"]["Corr"]>=-.01):
            shortlist.append(r["variant"])
    rows=[]
    for v in names:
        r=results[v]
        rows.append(dict(variant=v,epoch=r["epoch"],params=r["config"]["trainable_parameters"],
                         **r["metrics"],top10_mae=r["top10_mae"],last20_mae=r["last20_mae"],
                         gain_vs_v30=float((errs["v30"]-errs[v]).mean()),
                         gain_vs_v34a=float((errs["v34a"]-errs[v]).mean())))
    out.mkdir(parents=True,exist_ok=False)
    with (out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(out/"valid_predictions.npz",labels=y,ids=ids,groups=g,**preds)
    atomic(out/"report.json",dict(status="complete",protocol="MOSI Valid-only V11 screen",
        results=results,contrasts=contrasts,factorial=factorial,shortlist=shortlist,
        shortlist_rule="gain vs v34a >= .005, Non0 Acc2 and Corr each decline <= .01; "
                       "development screen only, no Test release or automatic promotion",
        n_valid=len(y),n_valid_groups=len(np.unique(g)),
        limitations=["Seed18 only; original Valid reused for selection and evaluation.",
                     "No new Test scoring; historical Test is not an independent final holdout.",
                     "Cross attention uses original unmasked token handling; no known frame-word correspondence assumed.",
                     "V114 learned attention bridge is not verified physical alignment or explanation correctness.",
                     "Intervals exploratory and unadjusted; only ten Valid groups."]))
    for row in rows: print(row["variant"],row["MAE_exact"],row["gain_vs_v34a"],flush=True)
    print("V11_SHORTLIST",shortlist,flush=True)
    print("V11_VALID_SCREEN_COMPLETE",out.resolve(),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test")
    q=sub.add_parser("train")
    q.add_argument("--variant",choices=tuple(VARIANTS),required=True)
    q.add_argument("--data",required=True)
    q.add_argument("--bert-path",required=True)
    q.add_argument("--out",required=True)
    q.add_argument("--device",type=int,default=0)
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

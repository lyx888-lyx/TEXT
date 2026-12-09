"""MOSI V5: four independent, train/valid-only experiments.

Reuses the V3 trainer, optimizer, epoch ordering, and checkpoint protocol.
No TEST scoring. Original V3 source files are not modified.
V51: mask explanation tokens in their encoder and evidence-query attention.
V52: V51 + text and conservative length-verified raw-frame masks through fusion.
V53: reverse alignment + matched-vs-mismatched embedding ranking and corrupt MSE.
V54: original alignment + MSE + smooth MAE (Charbonnier).
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange

import TEXT_train_v3 as v3
from TEXT_valid_audit import seed_all, metric_dict
from core.metric import MetricsTop

VARIANTS = {
    "v51": ("mask_clue", "mse", 0.0),
    "v52": ("mask_full", "mse", 0.0),
    "v53": ("counterfactual", "mse_cf", 0.0),
    "v54": ("original", "smooth_hybrid", 0.0),
}
ORIGINAL_MODEL = v3.TEXTV3
ORIGINAL_LOAD = v3.load_split
ORIGINAL_TRAIN = v3.train_epoch
ORIGINAL_LOSS = v3.loss_value
MASK_AUDIT = {}
GROUPS = {}


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def with_cls(mask):
    return torch.cat((torch.ones_like(mask[:, :1], dtype=torch.bool), mask.bool()), dim=1)


def token_mask(tokens):
    return tokens[:, 1, :] > 0


def zero_invalid(x, mask):
    return x.masked_fill(~mask[:, :, None], 0.0)


def masked_attention(block, q, k, v, key_mask):
    """Same weights and scaling as original PreNormAttention; mask K/V only."""
    a = block.fn
    q = a.to_q(block.norm_q(q))
    k = a.to_k(block.norm_k(k))
    v = a.to_v(block.norm_v(v))
    q, k, v = [rearrange(z, "b n (h d) -> b h n d", h=a.heads) for z in (q,k,v)]
    scores = torch.einsum("bhid,bhjd->bhij", q, k)*a.scale
    # All callers preserve at least the extra summary token.
    scores = scores.masked_fill(~key_mask[:,None,None,:], torch.finfo(scores.dtype).min)
    out = torch.einsum("bhij,bhjd->bhid", a.attend(scores), v)
    return a.to_out(rearrange(out,"b h n d -> b n (h d)"))


def masked_encoder(module, x, mask):
    """Original Transformer with explicit masks after positional embedding and residuals."""
    require(module.token_len == 1 and not module.save_hidden, "Unexpected encoder layout")
    x = torch.cat((module.extra_token.expand(len(x),-1,-1),x),dim=1)
    mask = with_cls(mask)
    x = zero_invalid(module.dropout(x+module.pos_embedding[:,:x.shape[1]]),mask)
    for attn,ff in module.encoder.layers:
        x = zero_invalid(x+masked_attention(attn,x,x,x,mask),mask)
        x = zero_invalid(x+ff(x),mask)
    return x


def masked_cross(module, source, target, smask, tmask=None):
    """Evidence queries; explanation keys and values. Preserve evidence positions."""
    require(module.token_len is None,"Unexpected cross-attention layout")
    source = zero_invalid(module.dropout(source+module.pos_embedding_s[:,:source.shape[1]]),smask)
    target = module.dropout(target+module.pos_embedding_t[:,:target.shape[1]])
    if tmask is not None: target=zero_invalid(target,tmask)
    for attn,ff in module.CrossTransformerEncoder.layers:
        target = target+masked_attention(attn,target,source,source,smask)
        if tmask is not None: target=zero_invalid(target,tmask)
        target=target+ff(target)
        if tmask is not None: target=zero_invalid(target,tmask)
    return target


def masked_fusion(module, text, x, tmask, mask):
    require(module.token_len is None,"Unexpected MoE layout")
    x=zero_invalid(module.dropout(x+module.pos_embedding[:,:x.shape[1]]),mask)
    # Both the original noisy router and V3 deterministic router average
    # along the sequence. Rescale zero-padded text so mean == valid-token mean.
    router_input=zero_invalid(text,tmask)*(
        text.shape[1]/tmask.sum(dim=1).clamp_min(1).to(text.dtype))[:,None,None]
    for attn,ff in module.encoder.layers:
        x=zero_invalid(x+masked_attention(attn,x,x,x,mask),mask)
        x=zero_invalid(x+ff(router_input,x),mask)
    return x


def conservative_mask(raw, lengths, expected):
    """Reproduce original crop exactly; preserve all uncertain/ambiguous frames.

    Length metadata alone does not establish padding orientation. Consider
    both left- and right-padded contiguous spans compatible with zero exterior.
    Take their union, not intersection. Missing/inconsistent lengths -> keep all.
    Internal zero-valued frames are never discarded solely because they are zero.
    """
    raw=np.asarray(raw,dtype=np.float32).copy()
    raw[raw==-np.inf]=0
    n,width,dim=raw.shape
    require(width>=50 and expected.shape==(n,50,dim),"Unexpected original crop shape")
    masks=np.ones((n,50),dtype=bool)
    counts=dict(verified_unique_span=0,ambiguous_union=0,unverified_keep_all=0,
                masked_frames=0,total_frames=n*50,all_zero_input=0)
    if lengths is not None:
        lengths=np.asarray(lengths).reshape(-1)
        if len(lengths)!=n: lengths=None
    for i,x in enumerate(raw):
        nonzero=np.any(x!=0,axis=1)
        if not nonzero.any(): counts["all_zero_input"]+=1
        # The V3 original loader stops at first nonzero or last legal crop start.
        start=0 if width==50 else min(int(np.argmax(nonzero)) if nonzero.any() else width-50,width-50)
        require(np.array_equal(x[start:start+50],expected[i]),f"Original crop replay mismatch row={i}")
        if lengths is None:
            counts["unverified_keep_all"]+=1
            continue
        try: L=float(lengths[i])
        except (ValueError,TypeError): L=float("nan")
        if not np.isfinite(L) or L!=int(L) or not 0<=L<=width:
            counts["unverified_keep_all"]+=1
            continue
        L=int(L)
        pos=np.arange(width)
        options=[]
        for candidate in (pos<L,pos>=width-L):
            if not nonzero[~candidate].any() and not any(np.array_equal(candidate,o) for o in options):
                options.append(candidate)
        if not options:
            counts["unverified_keep_all"]+=1
            continue
        counts["verified_unique_span" if len(options)==1 else "ambiguous_union"]+=1
        masks[i]=np.logical_or.reduce(options)[start:start+50]
    counts["masked_frames"]=int((~masks).sum())
    return torch.from_numpy(masks),counts


def load_split(args, split):
    t,y,ids,groups=ORIGINAL_LOAD(args,split)
    GROUPS[split]=groups
    if args.variant=="v52":
        # Trusted original dataset; use only the requested Train/Valid split.
        with open(args.data,"rb") as f:
            data=pickle.load(f)[split]
        for name,key,length_key in (("audio","audio","audio_lengths"),
                                    ("visual","vision","vision_lengths")):
            mask,stats=conservative_mask(data[key],data.get(length_key),t[name].numpy())
            t[name+"_mask"]=mask
            MASK_AUDIT[split+"_"+name]=stats
            print("FRAME_MASK_AUDIT",split,name,json.dumps(stats),flush=True)
        del data
    return t,y,ids,groups


def make_batch(t,y,ix,device):
    return {k:v[ix].to(device) for k,v in t.items()},y[ix].to(device)


class TEXTV5(ORIGINAL_MODEL):
    def __init__(self,args,alignment):
        super().__init__(args,"original" if alignment=="original" else "reverse")
        self.v5_alignment=alignment

    def encode_plain(self,text,audio,visual,audio_clue,visual_clue):
        # Same order as V3.4a, including BERT calls.
        t=self.proj_t(self.proj_t0(self.bertmodel(text)))
        a=self.proj_a_feat(self.proj_a0(audio))
        v=self.proj_v_feat(self.proj_v0(visual))
        ea=self.proj_a_clue(self.proj_a_clue0(self.bertmodel(audio_clue)))
        ev=self.proj_v_clue(self.proj_v_clue0(self.bertmodel(visual_clue)))
        return t,a,v,ea,ev

    def fuse_plain(self,t,a,v,ea,ev):
        ca=self.corss_fusion_audio(source_x=ea,target_x=a)
        cv=self.corss_fusion_visual(source_x=ev,target_x=v)
        av=self.cross_align_a_v(ca,cv)
        z=self.text_router_moe_trans(t,torch.cat((t,av),dim=1))
        return self.cls_head(z[:,0,:],z[:,51,:],z[:,102,:])

    def forward(self,text,audio,visual,audio_clue,visual_clue,
                audio_mask=None,visual_mask=None,donor=None):
        self.last_gate_stats=None
        mode=self.v5_alignment
        if mode=="original":
            return super().forward(text,audio,visual,audio_clue,visual_clue)
        if mode=="counterfactual":
            t,a,v,ea,ev=self.encode_plain(text,audio,visual,audio_clue,visual_clue)
            clean=self.fuse_plain(t,a,v,ea,ev)
            if donor is None: return clean
            # Reuse BERT encodings; corruption changes only explanation assignment.
            corrupt=self.fuse_plain(t,a,v,ea[donor],ev[donor])
            # Ranking on pre-fusion summaries; a mismatched explanation is not
            # necessarily false, so this is a weak matching proxy, not truth labels.
            def ranking(raw,clue):
                pos=F.cosine_similarity(raw[:,0,:],clue[:,0,:],dim=-1)
                neg=F.cosine_similarity(raw[:,0,:],clue[donor,0,:],dim=-1)
                return F.relu(.10-pos+neg).mean()
            rank=.5*(ranking(a,ea)+ranking(v,ev))
            return clean,corrupt,rank
        full=mode=="mask_full"
        tm=token_mask(text)
        eam,evm=token_mask(audio_clue),token_mask(visual_clue)
        require(not full or (audio_mask is not None and visual_mask is not None),
                "V52 requires audited frame masks")
        t0=self.proj_t0(self.bertmodel(text))
        t=masked_encoder(self.proj_t,t0,tm) if full else self.proj_t(t0)
        a0=self.proj_a0(audio)
        v0=self.proj_v0(visual)
        a=masked_encoder(self.proj_a_feat,a0,audio_mask) if full else self.proj_a_feat(a0)
        v=masked_encoder(self.proj_v_feat,v0,visual_mask) if full else self.proj_v_feat(v0)
        ea=masked_encoder(self.proj_a_clue,self.proj_a_clue0(self.bertmodel(audio_clue)),eam)
        ev=masked_encoder(self.proj_v_clue,self.proj_v_clue0(self.bertmodel(visual_clue)),evm)
        am=with_cls(audio_mask) if full else None
        vm=with_cls(visual_mask) if full else None
        ca=masked_cross(self.corss_fusion_audio,ea,a,with_cls(eam),am)
        cv=masked_cross(self.corss_fusion_visual,ev,v,with_cls(evm),vm)
        # Invalid evidence positions zero before and after temporal convolution.
        av=self.cross_align_a_v(ca,cv)
        if full:
            av=zero_invalid(av,torch.cat((am,vm),dim=1))
            z=masked_fusion(self.text_router_moe_trans,t,torch.cat((t,av),dim=1),
                            with_cls(tm),torch.cat((with_cls(tm),am,vm),dim=1))
        else:
            z=self.text_router_moe_trans(t,torch.cat((t,av),dim=1))
        return self.cls_head(z[:,0,:],z[:,51,:],z[:,102,:])


def loss_value(pred,y,name):
    if name=="smooth_hybrid":
        err=pred-y
        return (err.square()+.5*(torch.sqrt(err.square()+.1**2)-.1)).mean()
    return ORIGINAL_LOSS(pred,y,name)


def choose_donors(groups,rng):
    donors=[]
    for g in groups:
        candidates=np.flatnonzero(groups!=g)
        if not len(candidates): return None
        donors.append(rng.choice(candidates))
    return np.asarray(donors,dtype=np.int64)


def train_epoch(model,optimizer,data,y,args,loss_name,drop,epoch,blank):
    if args.variant!="v53":
        return ORIGINAL_TRAIN(model,optimizer,data,y,args,loss_name,drop,epoch,blank)
    model.train()
    order=np.random.default_rng(args.seed+100000+epoch).permutation(len(y))
    rng=np.random.default_rng(args.seed+400000+epoch)
    sums=np.zeros(4)
    used=0
    for start in range(0,len(order),args.batch_size):
        ix=order[start:start+args.batch_size]
        b,target=make_batch(data,y,ix,args.device_obj)
        donor=choose_donors(GROUPS["train"][ix],rng)
        optimizer.zero_grad(set_to_none=True)
        if donor is None:
            clean=model(**b).reshape(-1)
            clean_loss=F.mse_loss(clean,target)
            corrupt_loss=rank=clean_loss*0
        else:
            clean,corrupt,rank=model(**b,donor=torch.as_tensor(donor,device=args.device_obj))
            clean_loss=F.mse_loss(clean.reshape(-1),target)
            corrupt_loss=F.mse_loss(corrupt.reshape(-1),target)
            used+=len(ix)
        loss=clean_loss+.20*corrupt_loss+.10*rank
        require(torch.isfinite(loss).item(),"Nonfinite counterfactual loss")
        loss.backward()
        optimizer.step()
        sums+=np.array([float(z.detach()) for z in (loss,clean_loss,corrupt_loss,rank)])*len(ix)
    print("CF_TRAIN",epoch,"total/clean/corrupt/rank",(sums/len(y)).tolist(),
          "donor_coverage",used/len(y),flush=True)
    return float(sums[0]/len(y))


def install():
    # Runtime-local adapter; on-disk V3 files and previous runs stay unchanged.
    v3.VARIANTS.update(VARIANTS)
    v3.TEXTV3=TEXTV5
    v3.load_split=load_split
    v3.make_batch=make_batch
    v3.train_epoch=train_epoch
    v3.loss_value=loss_value


def valid_stress(args):
    """Fixed best Valid checkpoint, clean/blank/5 cross-video swap diagnostics."""
    out=Path(args.out)
    source=Path(args.baseline_run) if args.baseline_run else out
    ck=torch.load(source/"best_mae.pth",map_location="cpu")
    if args.baseline_run:
        cfg=ck["config"]
        require(cfg["variant"]=="v34a" and cfg["seed"]==args.seed and cfg["dataset"]=="mosi", "Expected matching V3.4a checkpoint")
        from TEXT_valid_audit import sha256
        require(cfg["data_sha256"]==sha256(args.data) and cfg["bert_config_sha256"]==sha256(Path(args.bert_path)/"config.json"),"Baseline fingerprint mismatch")
        require(cfg["batch_size"]==args.batch_size and cfg["depth"]==args.depth and cfg["top_k"]==args.top_k and cfg["num_experts"]==args.num_experts and cfg["capacity_factor"]==args.capacity_factor and cfg["text_bert"]==args.text_bert,"Baseline configuration mismatch")
        report=json.loads((source/"report.json").read_text())
        require(report["status"]=="complete" and report["config"]==cfg and ck["epoch"]==report["best_mae"]["epoch"],"Baseline selection mismatch")
        model=ORIGINAL_MODEL(args,"reverse")
    else:
        model=TEXTV5(args,VARIANTS[args.variant][0])
    model.load_state_dict(ck["state_dict"],strict=True)
    model.to(args.device_obj).eval().requires_grad_(False)
    del ck
    t,y,ids,groups=load_split(args,"valid")
    metric=MetricsTop().getMetics("mosi")
    m,p,_=v3.evaluate(model,t,y,args,metric)
    with np.load(source/"best_mae_valid.npz",allow_pickle=False) as z:
        require(np.array_equal(ids,z["ids"]) and np.array_equal(y.numpy(),z["labels"]),"Valid ID mismatch")
        require(np.max(np.abs(p-z["pred"]))<=.002,"Best Valid replay mismatch")
    arrays=dict(clean=p,labels=y.numpy(),ids=ids,groups=groups)
    results=dict(clean=m)
    blank=v3.blank_token(model)
    rng=np.random.default_rng(args.seed+500000)
    for kind in ("blank","swap"):
        for rep in range(1 if kind=="blank" else 5):
            changed=dict(t)
            if kind=="blank":
                for k in ("audio_clue","visual_clue"):
                    changed[k]=blank.expand(len(y),-1,-1).clone()
            else:
                donor=choose_donors(groups,rng)
                require(donor is not None,"No cross-video donor")
                for k in ("audio_clue","visual_clue"):
                    changed[k]=t[k][donor]
                arrays[f"donor_{rep}"]=donor
            name=f"{kind}_{rep}"
            m,p,_=v3.evaluate(model,changed,y,args,metric)
            results[name]=m
            arrays[name]=p
    v3.atomic_json(out/"valid_stress.json",dict(protocol="exploratory Valid-only; no selection",
                   metrics=results,frame_mask_audit=MASK_AUDIT,
                   limitations=["Cross-video mismatch is not a verified incorrect explanation.",
                                "Smaller corruption penalty alone may reflect explanation ignoring."]))
    np.savez_compressed(out/"valid_stress.npz",**arrays)
    print("V5_VALID_STRESS_COMPLETE",out,flush=True)


def self_test():
    from model.module_layer import Transformer,CrossTransformer,LanguageRouterMoeTransformer
    seed_all(18)
    x=torch.randn(2,50,128)
    all_valid=torch.ones(2,50,dtype=torch.bool)
    m=all_valid.clone()
    m[:,20:]=False
    x2=x.clone()
    x2[:,20:]=torch.randn_like(x2[:,20:])*100
    enc=Transformer(num_frames=50,token_len=1,save_hidden=False,dim=128,depth=1,heads=8,mlp_dim=128).eval()
    with torch.no_grad():
        require(torch.allclose(enc(x),masked_encoder(enc,x,all_valid),atol=2e-5,rtol=1e-5),
                "All-valid encoder equivalence failed")
        a=masked_encoder(enc,x,m)
        b=masked_encoder(enc,x2,m)
        require(torch.allclose(a,b,atol=2e-5,rtol=1e-5),"Masked encoder invariance failed")
        cross=CrossTransformer(source_num_frames=51,tgt_num_frames=51,token_len=None,
                               dim=128,depth=1,heads=8,mlp_dim=128).eval()
        full=enc(x)
        require(torch.allclose(cross(full,full),masked_cross(cross,full,full,with_cls(all_valid)),
                               atol=2e-5,rtol=1e-5),"All-valid cross equivalence failed")
        altered=full.clone()
        altered[:,21:]=100
        require(torch.allclose(masked_cross(cross,full,full,with_cls(m)),
                               masked_cross(cross,altered,full,with_cls(m)),atol=2e-5,rtol=1e-5),
                "Cross masked invariance failed")
        moe=LanguageRouterMoeTransformer(num_frames=153,token_len=None,dim=128,depth=1,
                                        heads=8,mlp_dim=128,num_experts=5,top_k=3).eval()
        z=torch.cat((full,full,full),dim=1)
        mask=with_cls(all_valid)
        with v3.validation_routing(moe):
            require(torch.allclose(moe(full,z),masked_fusion(moe,full,z,mask,mask.repeat(1,3)),
                                   atol=3e-5,rtol=1e-5),"All-valid MoE equivalence failed")
    raw=np.zeros((2,60,2),dtype=np.float32)
    raw[0,40:]=1
    raw[0,45]=0
    raw[1,:20]=1
    expected=np.stack((raw[0,10:60],raw[1,:50]))
    mask,stats=conservative_mask(raw,[20,20],expected)
    require(mask[0,35] and mask[0].sum()==20 and mask[1].sum()==20,"Frame-mask crop test failed")
    require(stats["masked_frames"]==60,"Frame count mismatch")
    print("V5_SELF_TEST_PASS",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--variant",choices=sorted(VARIANTS))
    p.add_argument("--data")
    p.add_argument("--bert-path")
    p.add_argument("--out")
    p.add_argument("--device",type=int,default=0)
    p.add_argument("--seed",type=int,default=18)
    p.add_argument("--epochs",type=int,default=200)
    p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--stress",action="store_true")
    p.add_argument("--baseline-run",help="Run only Valid stress diagnostic for a completed V3.4a run")
    args=p.parse_args()
    if args.self_test:
        self_test()
        return
    if not all((args.variant or args.baseline_run,args.data,args.bert_path,args.out)) or args.epochs<1 or args.batch_size<1:
        p.error("Training requires --variant --data --bert-path --out and positive epochs/batch-size")
    args.dataset="mosi"
    args.depth=3
    args.num_experts=5
    args.top_k=3
    args.capacity_factor=1.0
    args.text_bert="text_residual_bert"
    args.save_acc_checkpoint=False
    args.device_obj=torch.device("cpu" if args.device<0 else f"cuda:{args.device}")
    args.v5_protocol="v51 clue mask; v52 conservative frame/text mask; v53 clean+0.2 corrupt MSE+0.1 ranking; v54 smooth eps=0.1"
    install()
    if args.baseline_run:
        args.variant="v34a"
        Path(args.out).mkdir(parents=True,exist_ok=False)
        valid_stress(args)
        return
    v3.run(args)
    v3.atomic_json(Path(args.out)/"frame_mask_audit.json",MASK_AUDIT)
    if args.stress:
        valid_stress(args)
    print("V5_TRAIN_COMPLETE",args.out,flush=True)


if __name__=="__main__":
    main()

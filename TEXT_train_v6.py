"""V6 MOSI polarity/magnitude heads, train/Valid only.

v61: reverse alignment, scalar regression + independent polarity auxiliary.
v62: reverse alignment, soft signed magnitude reconstruction.
v63: reverse alignment, scalar regression + bounded reconstruction residual.
v64: original alignment, same head and objectives as v62.

Fixed lambda_p=.2, lambda_m=.2, residual coefficient=.25.
Reuse V3 trainer, routing, optimizer, scheduler and best Valid MAE selection.
No Test inference or new dataset. Only trusted local dataset/checkpoints.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import TEXT_train_v3 as v3
from TEXT_valid_audit import seed_all

VARIANTS = {
    "v61": ("reverse", "polarity_aux", 0.0),
    "v62": ("reverse", "signed_magnitude", 0.0),
    "v63": ("reverse", "residual_reconstruction", 0.0),
    "v64": ("original", "signed_magnitude", 0.0),
}
LAMBDA_P = .2
LAMBDA_M = .2
RESIDUAL = .25
ORIGINAL_MODEL = v3.TEXTV3


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def reconstruct(logit, magnitude):
    return (2 * torch.sigmoid(logit) - 1) * magnitude


def scalar_head(mode, direct, logit, magnitude):
    if mode == "polarity_aux":
        return direct
    r = reconstruct(logit, magnitude)
    if mode == "signed_magnitude":
        return r
    if mode == "residual_reconstruction":
        return direct + RESIDUAL * (r - direct)
    raise ValueError(mode)


def objectives(pred, logit, magnitude, y, mode):
    require(pred.shape == logit.shape == y.shape, "Unexpected head shape")
    nonzero = y != 0
    polarity = (F.binary_cross_entropy_with_logits(logit[nonzero],
                 (y[nonzero] > 0).to(logit.dtype)) if nonzero.any()
                else logit.sum() * 0.)
    reg = F.mse_loss(pred, y)
    mag = pred.sum() * 0.
    if mode != "polarity_aux":
        require(magnitude is not None and magnitude.shape == y.shape,
                "Unexpected magnitude shape")
        mag = F.mse_loss(magnitude, y.abs())
    return reg + LAMBDA_P * polarity + LAMBDA_M * mag, (reg, polarity, mag)


class TEXTV6(ORIGINAL_MODEL):
    """Keep original fusion gate and shared 64-d MLP representation.

    Retain the existing regression projection for v61/v63. Remove the
    unused scalar projection for v62/v64 rather than train dead parameters.
    New polarity and magnitude heads are independent linear projections
    from the same shared representation, not fully independent encoders.
    """
    def __init__(self, args, alignment):
        super().__init__(args, alignment)
        require(args.variant in VARIANTS, "Unknown V6 variant")
        self.mode = VARIANTS[args.variant][1]
        self.polarity_head = nn.Linear(64, 1)
        if self.mode != "polarity_aux":
            self.magnitude_head = nn.Linear(64, 1)
        if self.mode == "signed_magnitude":
            self.cls_head.cls_head[3] = nn.Identity()

    def features(self, text, audio, visual, audio_clue, visual_clue):
        # Match the parent forward order, including original vs reverse
        # BERT/projection ordering; all backbone parameters are unchanged.
        if self.alignment == "original":
            t = self.bertmodel(text)
            ea = self.bertmodel(audio_clue)
            ev = self.bertmodel(visual_clue)
            t = self.proj_t0(t)
            a = self.proj_a0(audio)
            v = self.proj_v0(visual)
            ea = self.proj_a_clue0(ea)
            ev = self.proj_v_clue0(ev)
            t = self.proj_t(t)
            a = self.proj_a_feat(a)
            ea = self.proj_a_clue(ea)
            v = self.proj_v_feat(v)
            ev = self.proj_v_clue(ev)
            ca = self.corss_fusion_audio(source_x=a, target_x=ea)
            cv = self.corss_fusion_visual(source_x=v, target_x=ev)
        else:
            t = self.proj_t(self.proj_t0(self.bertmodel(text)))
            a = self.proj_a_feat(self.proj_a0(audio))
            v = self.proj_v_feat(self.proj_v0(visual))
            ea = self.proj_a_clue(self.proj_a_clue0(self.bertmodel(audio_clue)))
            ev = self.proj_v_clue(self.proj_v_clue0(self.bertmodel(visual_clue)))
            ca = self.corss_fusion_audio(source_x=ea, target_x=a)
            cv = self.corss_fusion_visual(source_x=ev, target_x=v)
        av = self.cross_align_a_v(ca, cv)
        z = self.text_router_moe_trans(t, torch.cat((t, av), dim=1))
        t, a, v = z[:,0,:], z[:,51,:], z[:,102,:]
        gates = self.cls_head.gate(torch.cat((t,a,v),dim=1))
        fused = gates[:,0:1]*t + gates[:,1:2]*a + gates[:,2:3]*v
        # Use original Linear/GELU/Dropout exactly once, shared across heads.
        h = fused
        for layer in list(self.cls_head.cls_head.children())[:3]:
            h = layer(h)
        return h

    def forward(self, text, audio, visual, audio_clue, visual_clue, return_aux=False):
        self.last_gate_stats = None
        h = self.features(text,audio,visual,audio_clue,visual_clue)
        logit = self.polarity_head(h).reshape(-1)
        magnitude = (3*torch.sigmoid(self.magnitude_head(h).reshape(-1))
                     if self.mode != "polarity_aux" else None)
        direct = (self.cls_head.cls_head[3](h).reshape(-1)
                  if self.mode != "signed_magnitude" else None)
        pred = scalar_head(self.mode,direct,logit,magnitude)
        if return_aux:
            return pred,logit,magnitude,direct
        return pred[:,None]


def train_epoch(model, optimizer, data, y, args, loss_name, drop, epoch, blank):
    require(drop == 0 and loss_name == model.mode, "Unexpected objective")
    model.train()
    order=np.random.default_rng(args.seed+100000+epoch).permutation(len(y))
    totals=np.zeros(4,dtype=np.float64)
    for start in range(0,len(order),args.batch_size):
        ix=order[start:start+args.batch_size]
        b,target=v3.make_batch(data,y,ix,args.device_obj)
        optimizer.zero_grad(set_to_none=True)
        pred,logit,mag,_=model(**b,return_aux=True)
        loss,parts=objectives(pred,logit,mag,target,model.mode)
        require(torch.isfinite(loss).item(),f"Nonfinite loss epoch={epoch}")
        loss.backward()
        optimizer.step()
        totals+=np.array([float(x.detach()) for x in (loss,*parts)])*len(ix)
    totals/=len(y)
    path=Path(args.out)/"head_train_history.csv"
    with path.open("a",newline="") as f:
        w=csv.writer(f)
        if epoch==1: w.writerow(("epoch","total","reg_mse","polarity_bce","magnitude_mse"))
        w.writerow((epoch,*totals.tolist()))
    return float(totals[0])


def install():
    v3.VARIANTS.update(VARIANTS)
    v3.TEXTV3=TEXTV6
    v3.train_epoch=train_epoch


def diagnostics(args):
    """One extra Valid pass with best-MAE checkpoint; no selection change."""
    out=Path(args.out)
    ck=torch.load(out/"best_mae.pth",map_location="cpu")
    cfg=ck["config"]
    model=TEXTV6(args,cfg["alignment"])
    model.load_state_dict(ck["state_dict"],strict=True)
    del ck
    model.to(args.device_obj).eval().requires_grad_(False)
    data,y,ids,groups=v3.load_split(args,"valid")
    parts={k:[] for k in ("pred","logit","magnitude","direct")}
    with v3.validation_routing(model),torch.no_grad():
        for start in range(0,len(y),args.batch_size):
            ix=np.arange(start,min(start+args.batch_size,len(y)))
            b,_=v3.make_batch(data,y,ix,args.device_obj)
            for key,val in zip(parts,model(**b,return_aux=True)):
                if val is not None: parts[key].append(val.cpu().numpy())
    arrays={k:np.concatenate(v) for k,v in parts.items() if v}
    with np.load(out/"best_mae_valid.npz",allow_pickle=False) as z:
        require(np.array_equal(ids,z["ids"]) and np.array_equal(groups,z["groups"])
                and np.array_equal(y.numpy(),z["labels"]),"Valid ID mismatch")
        diff=np.abs(arrays["pred"]-z["pred"].reshape(-1))
    require(float(diff.max())<=.002 and float(diff.mean())<=.0002,"Valid replay failed")
    require(all(np.isfinite(v).all() for v in arrays.values()),"Nonfinite head prediction")
    labels=y.numpy()
    pred=arrays["pred"]
    logit=arrays["logit"]
    prob=torch.sigmoid(torch.from_numpy(logit)).numpy()
    arrays["positive_probability"]=prob
    nonzero=labels!=0
    report=dict(protocol="fixed best Valid MAE; diagnostic only",
                replay_max_abs=float(diff.max()),replay_mean_abs=float(diff.mean()),
                pred_mean=float(pred.mean()),label_mean=float(labels.mean()),
                pred_abs_mean=float(np.abs(pred).mean()),label_abs_mean=float(np.abs(labels).mean()),
                pred_std=float(pred.std()),label_std=float(labels.std()),
                polarity_head_nonzero_acc=float(((logit[nonzero]>=0)==(labels[nonzero]>0)).mean()),
                polarity_head_nonzero_brier=float(np.mean((prob[nonzero]-(labels[nonzero]>0))**2)),
                scalar_polarity_nonzero_acc=float(((pred[nonzero]>=0)==(labels[nonzero]>0)).mean()),
                polarity_scalar_disagreement=float(((pred>=0)!=(logit>=0)).mean()),
                subgroup={})
    if "magnitude" in arrays:
        mag=arrays["magnitude"]
        rec=(2*prob-1)*mag
        arrays["reconstruction"]=rec
        report.update(magnitude_mae=float(np.abs(mag-np.abs(labels)).mean()),
                      magnitude_mean=float(mag.mean()),
                      reconstruction_mae=float(np.abs(rec-labels).mean()),
                      sign_confidence_abs_mean=float(np.abs(2*prob-1).mean()))
    if "direct" in arrays:
        report["direct_mae"]=float(np.abs(arrays["direct"]-labels).mean())
    for name,mask in dict(negative=labels<0,neutral=labels==0,positive=labels>0,
                          weak=np.abs(labels)<=.5,
                          medium=(np.abs(labels)>.5)&(np.abs(labels)<2),
                          strong=np.abs(labels)>=2).items():
        if mask.any():
            report["subgroup"][name]=dict(n=int(mask.sum()),
                mae=float(np.abs(pred[mask]-labels[mask]).mean()),
                signed_bias=float((pred[mask]-labels[mask]).mean()),
                pred_abs_mean=float(np.abs(pred[mask]).mean()),
                label_abs_mean=float(np.abs(labels[mask]).mean()))
    np.savez_compressed(out/"head_valid.npz",**arrays,labels=labels,ids=ids,groups=groups)
    v3.atomic_json(out/"head_valid.json",report)
    print("V6_VALID_DIAGNOSTICS_COMPLETE",out,flush=True)


def self_test():
    seed_all(18)
    # Test algebra, boundary behavior and gradients without BERT or data.
    p=torch.tensor([-12.,0.,12.],requires_grad=True)
    m=torch.tensor([2.,2.,2.],requires_grad=True)
    r=reconstruct(p,m)
    require(r[0]<-1.99 and r[1]==0 and r[2]>1.99,"Reconstruction signs failed")
    for mode in ("polarity_aux","signed_magnitude","residual_reconstruction"):
        for labels in (torch.tensor([-2.,0.,1.]),torch.zeros(3)):
            direct=torch.tensor([-.4,.3,.7],requires_grad=True)
            logit=torch.tensor([-.5,.1,.4],requires_grad=True)
            raw_mag=torch.tensor([-.2,.1,.5],requires_grad=True)
            mag=3*raw_mag.sigmoid() if mode!="polarity_aux" else None
            pred=scalar_head(mode,direct,logit,mag)
            loss,_=objectives(pred,logit,mag,labels,mode)
            loss.backward()
            require(torch.isfinite(loss).item() and logit.grad is not None
                    and torch.isfinite(logit.grad).all().item(),"Polarity gradient failed")
            if mag is not None:
                require(raw_mag.grad is not None and torch.isfinite(raw_mag.grad).all().item(),
                        "Magnitude gradient failed")
                require(torch.all((mag>0)&(mag<3)).item(),"Magnitude bounds failed")
            if mode!="signed_magnitude":
                require(direct.grad is not None and torch.isfinite(direct.grad).all().item(),
                        "Direct gradient failed")
            if mode=="polarity_aux":
                require(torch.equal(pred,direct),"Auxiliary altered direct inference")
            if mode=="signed_magnitude":
                require(torch.all(pred.abs()<=3).item(),"Prediction bounds failed")
    print("V6_SELF_TEST_PASS",flush=True)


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
    args=p.parse_args()
    if args.self_test:
        self_test()
        return
    if not all((args.variant,args.data,args.bert_path,args.out)) or min(args.epochs,args.batch_size)<1:
        p.error("Training requires --variant --data --bert-path --out and positive epochs/batch-size")
    args.dataset="mosi"
    args.depth=3
    args.num_experts=5
    args.top_k=3
    args.capacity_factor=1.
    args.text_bert="text_residual_bert"
    args.save_acc_checkpoint=False
    args.lambda_p=LAMBDA_P
    args.lambda_m=LAMBDA_M if args.variant!="v61" else 0.
    args.residual_weight=RESIDUAL if args.variant=="v63" else 0.
    args.v6_protocol="shared original fusion MLP; independent scalar heads; fixed coefficients"
    args.device_obj=torch.device("cpu" if args.device<0 else f"cuda:{args.device}")
    install()
    v3.run(args)
    diagnostics(args)
    print("V6_TRAIN_COMPLETE",args.out,flush=True)


if __name__=="__main__":
    main()

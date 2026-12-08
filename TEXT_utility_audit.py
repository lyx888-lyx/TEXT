"""Stage 2: explanation utility probe and optional train-only group OOF.

Run from repository root. No test loader, no test scoring. Probe grouped CV
uses valid labels ONLY for exploratory cross-validation, never final fitting.
OOF mode trains fresh fold models on train groups, then fits fixed policies
on train OOF predictions and applies them to the supplied full-train anchor.
Only load trusted datasets/checkpoints.
"""
import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace, MethodType
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from core.dataset import MMDataset
from core.metric import MetricsTop
from core.scheduler import get_scheduler
from model.TEXT import TEXT
from model.module_layer import Sample_SparseMoE
from TEXT_valid_audit import seed_all, deterministic_router, sha256, metric_dict

NAMES = ("full", "audio_only", "visual_only", "blank")
FEATURES = ("full", "audio_only", "visual_only", "blank", "abs_full",
            "audio_only_minus_full", "visual_only_minus_full", "blank_minus_full",
            "abs_audio_delta", "abs_visual_delta", "abs_blank_delta",
            "audio_cos", "visual_cos", "audio_norm", "visual_norm",
            "audio_clue_norm", "visual_clue_norm",
            "text_len", "audio_clue_len", "visual_clue_len",
            "audio_nonzero_frames", "visual_nonzero_frames")


def load_split(args, split):
    assert split in ("train", "valid")
    opt = SimpleNamespace(dataPath=args.data, datasetName=args.dataset,
                          use_bert=True, text_bert=args.text_bert,
                          train_mode="regression", need_data_aligned=True,
                          need_truncated=True, need_normalize=False,
                          seq_lens=[50, 50, 50])
    ds = MMDataset(opt, mode=split)
    ids = np.asarray([str(x) for x in ds.ids])
    if not all("$_$" in s for s in ids):
        raise RuntimeError("Unknown ID format; need verified video grouping before proceeding")
    groups = np.asarray([s.split("$_$", 1)[0] for s in ids])
    if len(np.unique(ids)) != len(ids):
        raise RuntimeError("Duplicate sample IDs")
    t = {k: torch.as_tensor(v, dtype=torch.float32) for k,v in
         dict(text=ds.text, audio=ds.audio, visual=ds.vision,
              audio_clue=ds.audio_clue_bert, visual_clue=ds.visual_clue_bert).items()}
    y = np.asarray(ds.labels["M"], dtype=np.float32).reshape(-1)
    if not np.isfinite(y).all() or any(not torch.isfinite(v).all() for v in t.values()):
        raise RuntimeError("Non-finite input or label")
    if any(len(v)!=len(y) for v in t.values()) or len(ids)!=len(y):
        raise RuntimeError("Sample count mismatch")
    print(f"{split}: {len(y)} samples, {len(np.unique(groups))} video groups", flush=True)
    return t,y,ids,groups


def new_model(args):
    return TEXT(dataset=args.dataset, fusion_layer_depth=args.depth,
                num_experts=args.num_experts, top_k=args.top_k,
                capacity_factor=args.capacity_factor, dropout=0.0,
                bert_pretrained=args.bert_path)


def stable_eval(model):
    model.eval()
    model.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, Sample_SparseMoE):
            m.router.forward = MethodType(deterministic_router, m.router)
            m.capacity_factor = m.num_experts + 1.0


def blank_token(model):
    tok = model.bertmodel.get_tokenizer()
    enc = tok("", max_length=50, truncation=True, padding="max_length", return_tensors="pt")
    return torch.stack([enc[k][0] for k in ("input_ids","attention_mask","token_type_ids")]).float()


def infer(args, model, t, rows, condition, donor=None, stats=False):
    blank = blank_token(model)
    capture = {}
    hooks = []
    if stats:
        def grab(name):
            def hook(m, inp, out):
                capture[name] = out[:,0,:].detach()
            return hook
        for name in ("proj_a_feat","proj_v_feat","proj_a_clue","proj_v_clue"):
            hooks.append(getattr(model,name).register_forward_hook(grab(name)))
    pred, features = [], []
    try:
        with torch.no_grad():
            for start in range(0,len(rows),args.batch_size):
                ix = np.asarray(rows[start:start+args.batch_size])
                b = {k: v[ix].to(args.device_obj) for k,v in t.items()}
                if condition in ("visual_only","blank"):
                    b["audio_clue"] = blank.expand(len(ix),-1,-1).to(args.device_obj)
                if condition in ("audio_only","blank"):
                    b["visual_clue"] = blank.expand(len(ix),-1,-1).to(args.device_obj)
                if donor is not None:
                    for key in ("audio_clue","visual_clue"):
                        if condition=="swap_both" or condition=="swap_"+key.split("_")[0]:
                            b[key] = t[key][donor[ix]].to(args.device_obj)
                p = model(**b).reshape(-1).cpu().numpy()
                pred.append(p)
                if stats:
                    a,v,ae,ve = [capture[k] for k in ("proj_a_feat","proj_v_feat",
                                                      "proj_a_clue","proj_v_clue")]
                    f = torch.stack([F.cosine_similarity(a,ae), F.cosine_similarity(v,ve),
                                     a.norm(dim=-1),v.norm(dim=-1),ae.norm(dim=-1),ve.norm(dim=-1),
                                     b["text"][:,1,:].sum(-1),
                                     b["audio_clue"][:,1,:].sum(-1),
                                     b["visual_clue"][:,1,:].sum(-1),
                                     (b["audio"].abs().sum(-1)>0).sum(-1),
                                     (b["visual"].abs().sum(-1)>0).sum(-1)],dim=1)
                    features.append(f.cpu().numpy())
    finally:
        for h in hooks: h.remove()
    p = np.concatenate(pred)
    if not np.isfinite(p).all(): raise RuntimeError("Non-finite prediction")
    return p, np.concatenate(features) if stats else None


def collect(args, model, t, rows):
    stable_eval(model)
    p0, auxiliary = infer(args,model,t,rows,"full",stats=True)
    p = np.column_stack([p0]+[infer(args,model,t,rows,name)[0] for name in NAMES[1:]])
    d = p[:,1:]-p[:,[0]]
    x = np.column_stack([p,np.abs(p0),d,np.abs(d),auxiliary])
    if x.shape[1]!=len(FEATURES) or not np.isfinite(x).all():
        raise RuntimeError("Feature extraction failed")
    return p,x


def gains(p,y):
    return np.abs(p[:,[0]]-y[:,None])-np.abs(p[:,1:]-y[:,None])


def fit_policy(x,p,y,kind):
    # Fixed regularization and features; no grid search or validation tuning.
    cols = slice(0,11) if kind=="prediction_only" else slice(None)
    reg = make_pipeline(StandardScaler(),Ridge(alpha=30.0))
    reg.fit(x[:,cols],gains(p,y))
    return reg,cols


def policy_scores(fitted,x):
    reg,cols=fitted
    return reg.predict(x[:,cols])


def apply_policy(p,scores,threshold=0.03):
    chosen=np.argmax(scores,axis=1)
    accepted=scores[np.arange(len(p)),chosen]>threshold
    idx=np.where(accepted,chosen+1,0)
    return p[np.arange(len(p)),idx],idx


def group_ci(delta,groups,seed):
    rng=np.random.default_rng(seed)
    g=np.unique(groups)
    sums=np.array([delta[groups==k].sum() for k in g])
    counts=np.array([(groups==k).sum() for k in g])
    idx=rng.integers(0,len(g),(5000,len(g)))
    means=sums[idx].sum(1)/counts[idx].sum(1)
    return np.quantile(means,[.025,.975]).tolist()


def evaluate(args,p,x,y,groups,scores=None):
    metric=MetricsTop().getMetics(args.dataset)
    result={}
    base=np.abs(p[:,0]-y)
    for i,name in enumerate(NAMES):
        delta=base-np.abs(p[:,i]-y)
        result[name]=dict(metrics=metric_dict(metric,p[:,i],y),
                          mae_gain=float(delta.mean()),group_bootstrap_ci=group_ci(delta,groups,args.seed),
                          improved_gt_001=int((delta>.01).sum()),worse_gt_001=int((delta<-.01).sum()))
    oracle_idx=np.argmin(np.abs(p-y[:,None]),axis=1)
    oracle=p[np.arange(len(p)),oracle_idx]
    result["oracle_label_using_not_deployable"]=metric_dict(metric,oracle,y)
    g=gains(p,y)
    if scores is not None:
        for name,s in scores.items():
            pred,idx=apply_policy(p,s)
            delta=base-np.abs(pred-y)
            auc=[]
            for j in range(3):
                target=g[:,j]>0
                auc.append(float(roc_auc_score(target,s[:,j])) if len(np.unique(target))==2 else None)
            result[name]=dict(metrics=metric_dict(metric,pred,y),mae_gain=float(delta.mean()),
                              group_bootstrap_ci=group_ci(delta,groups,args.seed),
                              counts=dict(zip(NAMES,np.bincount(idx,minlength=4).tolist())),
                              utility_auroc=auc,threshold=0.03)
    return result


def grouped_probe(args,p,x,y,groups):
    scores={k:np.zeros((len(y),3)) for k in ("prediction_only","all_features")}
    splitter=GroupKFold(n_splits=min(5,len(np.unique(groups))))
    for train,hold in splitter.split(x,y,groups):
        assert not set(groups[train]) & set(groups[hold])
        for k in scores:
            scores[k][hold]=policy_scores(fit_policy(x[train],p[train],y[train],k),x[hold])
    return scores


def fold_train(args,t,y,rows,fold):
    # Fresh initialization from local pretrained BERT; NEVER load the full-data anchor.
    seed_all(args.seed+fold+100)
    model=new_model(args).to(args.device_obj)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
    scheduler=get_scheduler(optimizer,SimpleNamespace(n_epochs=200))
    rng=np.random.default_rng(args.seed+fold+100)
    labels=torch.as_tensor(y,dtype=torch.float32)
    for ep in range(1,args.fold_epochs+1):
        model.train()
        order=rng.permutation(rows)
        loss_sum=0.
        for start in range(0,len(order),args.batch_size):
            ix=order[start:start+args.batch_size]
            b={k:v[ix].to(args.device_obj) for k,v in t.items()}
            target=labels[ix].to(args.device_obj)
            optimizer.zero_grad(set_to_none=True)
            pred=model(**b).reshape(-1)
            loss=F.mse_loss(pred,target)
            if not torch.isfinite(loss): raise RuntimeError("Non-finite fold training loss")
            loss.backward()
            optimizer.step()
            loss_sum+=float(loss.detach())*len(ix)
        scheduler.step()
        if ep==1 or ep%10==0 or ep==args.fold_epochs:
            print(f"fold={fold} epoch={ep}/{args.fold_epochs} train_mse={loss_sum/len(rows):.6f}",flush=True)
    del optimizer,scheduler
    return model


def train_oof(args,out):
    t,y,ids,groups=load_split(args,"train")
    p=np.full((len(y),4),np.nan)
    x=np.full((len(y),len(FEATURES)),np.nan)
    fold_id=np.full(len(y),-1)
    fingerprint=sha256(args.data)
    # Resume only matching data and hyperparameters; validate held-out IDs.
    config=dict(data_sha256=fingerprint,dataset=args.dataset,seed=args.seed,folds=args.folds,
                epochs=args.fold_epochs,depth=args.depth,num_experts=args.num_experts,
                top_k=args.top_k,capacity_factor=args.capacity_factor,batch_size=args.batch_size,
                text_bert=args.text_bert,bert_path=str(Path(args.bert_path).resolve()),
                bert_config_sha256=sha256(Path(args.bert_path)/"config.json"))
    cache=out/"fold_cache"
    cache.mkdir(exist_ok=True)
    config_file=cache/"config.json"
    if config_file.exists():
        if json.loads(config_file.read_text())!=config:
            raise RuntimeError("OOF cache config mismatch; use new output directory")
    else:
        config_file.write_text(json.dumps(config,indent=2))
    for fold,(train,hold) in enumerate(GroupKFold(n_splits=args.folds).split(x,y,groups),1):
        assert not set(groups[train]) & set(groups[hold])
        path=cache/f"fold_{fold}.npz"
        print(f"OOF fold {fold}/{args.folds}: train={len(train)} heldout={len(hold)}",flush=True)
        if path.exists():
            with np.load(path,allow_pickle=False) as z:
                if not np.array_equal(z["ids"],ids[hold]):
                    raise RuntimeError("OOF cache held-out IDs mismatch")
                ph,xh=z["pred"],z["features"]
            print("Reusing completed fold cache",flush=True)
        else:
            model=fold_train(args,t,y,train,fold)
            ph,xh=collect(args,model,t,hold)
            tmp=path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,ids=ids[hold],pred=ph,features=xh)
            tmp.replace(path)
            del model
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        if ph.shape!=(len(hold),4) or xh.shape!=(len(hold),len(FEATURES)):
            raise RuntimeError("OOF fold shape mismatch")
        if not np.isfinite(ph).all() or not np.isfinite(xh).all():
            raise RuntimeError("Non-finite OOF cache")
        if (fold_id[hold]!=-1).any(): raise RuntimeError("Overlapping OOF predictions")
        p[hold],x[hold],fold_id[hold]=ph,xh,fold
    assert (fold_id>0).all() and np.isfinite(x).all() and np.isfinite(p).all()
    np.savez_compressed(out/"train_oof.npz",pred=p,features=x,labels=y,ids=ids,groups=groups,
                        fold_id=fold_id,feature_names=np.asarray(FEATURES))
    fitted={k:fit_policy(x,p,y,k) for k in ("prediction_only","all_features")}
    return fitted,groups


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage",choices=["probe","oof"],default="probe")
    ap.add_argument("--dataset",choices=["mosi","mosei"],default="mosi")
    ap.add_argument("--data",required=True)
    ap.add_argument("--checkpoint",required=True)
    ap.add_argument("--bert-path",required=True)
    ap.add_argument("--out",required=True)
    ap.add_argument("--device",type=int,default=0)
    ap.add_argument("--batch-size",type=int,default=64)
    ap.add_argument("--seed",type=int,default=18)
    ap.add_argument("--depth",type=int)
    ap.add_argument("--num-experts",type=int,default=5)
    ap.add_argument("--top-k",type=int,default=3)
    ap.add_argument("--capacity-factor",type=float,default=1.0)
    ap.add_argument("--text-bert",default="text_residual_bert")
    ap.add_argument("--swap-repeats",type=int,default=5)
    ap.add_argument("--folds",type=int,default=4)
    ap.add_argument("--fold-epochs",type=int,default=85)
    args=ap.parse_args()
    if args.batch_size<1 or args.swap_repeats<2 or args.folds<2 or not 1<=args.fold_epochs<=200:
        ap.error("Invalid batch/repeat/fold/epoch settings")
    args.depth=args.depth or {"mosi":3,"mosei":2}[args.dataset]
    args.device_obj=torch.device("cpu" if args.device<0 else f"cuda:{args.device}")
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    if (out/"report.json").exists(): raise RuntimeError("Completed output exists; use another directory")
    seed_all(args.seed)
    fitted=None
    if args.stage=="oof":
        fitted,train_groups=train_oof(args,out)
    t,y,ids,groups=load_split(args,"valid")
    if fitted is not None and set(groups)&set(train_groups):
        raise RuntimeError("Train/valid video overlap")
    model=new_model(args)
    ckpt=torch.load(args.checkpoint,map_location="cpu")
    model.load_state_dict(ckpt["state_dict"],strict=True)
    del ckpt
    model.to(args.device_obj)
    rows=np.arange(len(y))
    p,x=collect(args,model,t,rows)
    if fitted is None:
        scores=grouped_probe(args,p,x,y,groups)
        protocol="exploratory valid group-CV; NOT an independent deployment test"
    else:
        scores={k:policy_scores(v,x) for k,v in fitted.items()}
        protocol="train-only group OOF fitted policy; valid scored once per fixed policy"
    result=evaluate(args,p,x,y,groups,scores)
    swap={}
    swap_arrays={}
    if args.stage=="probe":
        rng=np.random.default_rng(args.seed+202)
        for k in ("audio","visual","both"):
            vals=[]
            for rep in range(args.swap_repeats):
                order=rng.permutation(len(y))
                donor=np.empty(len(y),dtype=np.int64)
                donor[order]=np.roll(order,1)
                pred,_=infer(args,model,t,rows,"swap_"+k,donor=donor)
                vals.append(float(np.abs(pred-y).mean()))
                swap_arrays[f"swap_{k}_{rep}"]=pred
                swap_arrays[f"donor_{k}_{rep}"]=donor
            swap[k]=dict(maes=vals,mean=float(np.mean(vals)),std=float(np.std(vals)))
            print(f"swap {k}: MAE {swap[k]['mean']:.6f}",flush=True)
    report=dict(protocol=protocol,config={k:v for k,v in vars(args).items() if k!="device_obj"},
                n_valid=len(y),n_valid_groups=len(np.unique(groups)),feature_names=FEATURES,
                checkpoint_sha256=sha256(args.checkpoint),data_sha256=sha256(args.data),
                result=result,swaps=swap,
                limitations=["The anchor was selected using original valid; this is not a fresh external holdout.",
                             "Blank clue is not a separately trained no-explanation model.",
                             "Utility is model-specific, not explanation truth.",
                             "Group bootstrap is exploratory with few videos.",
                             "OOF folds use fixed epoch budget; no valid-based fold selection.",
                             "Fold vs full-anchor feature distribution may differ."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    np.savez_compressed(out/"valid_predictions.npz",pred=p,features=x,labels=y,ids=ids,groups=groups,
                        feature_names=np.asarray(FEATURES),**scores,**swap_arrays)
    lines=[protocol,"condition                        MAE       gain     Non0 Acc2   Corr"]
    for name,r in result.items():
        m=r.get("metrics",r)
        lines.append(f"{name:32s} {m['MAE_exact']:.6f} {r.get('mae_gain',0):+.6f} "
                     f"{m['Non0_acc_2']:.4f} {m['Corr']:.4f}")
    lines.append(json.dumps(result,indent=2))
    lines.append("SWAPS\n"+json.dumps(swap,indent=2))
    (out/"summary.txt").write_text("\n".join(lines))
    print("\n".join(lines[:2+len(result)]))
    print("UTILITY_AUDIT_COMPLETE",out.resolve(),flush=True)


if __name__=="__main__":
    main()

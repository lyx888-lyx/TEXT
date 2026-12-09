"""V8.0 frozen evidence-information audit: MOSI Train/Valid only.

No backbone update, no Test loading/scoring, no new checkpoints.
Fixed block-normalized Ridge probes fitted exclusively on Train. Primary
raw-availability contrast uses label-independent hashed lexical features.
Contextual contrasts use frozen pre-fusion text + explanation summaries.
Compare accessible information, not causal information loss.
"""
import argparse
import csv
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.linear_model import Ridge

import TEXT_test_v3 as audit
import TEXT_train_v3 as tr
import TEXT_utility_audit_v7 as v7
from TEXT_valid_audit import sha256, metric_dict
from core.metric import MetricsTop

JOBS=v7.JOBS
PROTOCOL="V8.0 frozen evidence-information audit; Train fit; Valid evaluation only"
ALPHA=10.
ALPHAS=(1.,10.,100.)
MIN_GAIN=.005
LEX_DIM=1024
STAGES=("encoded","cross","temporal","moe","fused","hidden")
PAIRS={"encoded":("enc_a","enc_v"),"cross":("cross_a","cross_v"),
       "temporal":("temporal_a","temporal_v"),"moe":("moe_a","moe_v"),
       "fused":("fused",),"hidden":("hidden",)}
CONTEXT=("text","clue_a","clue_v")
RAW=("raw_a","raw_v")
CONDITIONS=("clean","raw_swap","clue_swap")
require=audit.require
read=audit.read_json
atomic=tr.atomic_json


def plans():
    p={"constant":((),ALPHA),"raw_only":(RAW,ALPHA),
       "lexical":(("lexical",),ALPHA),
       "lexical_raw_a":(("lexical","raw_a"),ALPHA),
       "lexical_raw_v":(("lexical","raw_v"),ALPHA),
       "lexical_raw":(("lexical",*RAW),ALPHA),
       "lexical_flat":(("lexical","flat_a","flat_v"),ALPHA),
       "text":(("text",),ALPHA),"text_raw":(("text",*RAW),ALPHA),
       "context":(CONTEXT,ALPHA),"context_raw_a":((*CONTEXT,"raw_a"),ALPHA),
       "context_raw_v":((*CONTEXT,"raw_v"),ALPHA),
       "context_raw":((*CONTEXT,*RAW),ALPHA)}
    for alpha in (1.,100.):
        p[f"lexical_alpha{int(alpha)}"]=(("lexical",),alpha)
        p[f"lexical_raw_alpha{int(alpha)}"]=(("lexical",*RAW),alpha)
    for stage in STAGES:
        keys=PAIRS[stage]
        p[stage]=(keys,ALPHA)
        p["context_"+stage]=((*CONTEXT,*keys),ALPHA)
        p["context_"+stage+"_raw"]=((*CONTEXT,*keys,*RAW),ALPHA)
        if len(keys)==2:
            for key,mod in zip(keys,("a","v")):
                p["context_"+stage+"_"+mod]=((*CONTEXT,key),ALPHA)
    return p


def comparisons():
    p=[("raw_only_vs_constant","constant","raw_only"),
       ("raw_lexical_a","lexical","lexical_raw_a"),
       ("raw_lexical_v","lexical","lexical_raw_v"),
       ("raw_lexical_joint","lexical","lexical_raw"),
       ("raw_lexical_flat","lexical","lexical_flat"),
       ("raw_lexical_alpha1","lexical_alpha1","lexical_raw_alpha1"),
       ("raw_lexical_alpha100","lexical_alpha100","lexical_raw_alpha100"),
       ("raw_frozen_text","text","text_raw"),
       ("raw_context_a","context","context_raw_a"),
       ("raw_context_v","context","context_raw_v"),
       ("raw_context_joint","context","context_raw")]
    for stage in STAGES:
        s="context_"+stage
        p.extend([(stage+"_increment","context",s),(stage+"_remaining_raw",s,s+"_raw")])
        if len(PAIRS[stage])==2:
            p.extend([(stage+"_a_increment","context",s+"_a"),
                      (stage+"_v_increment","context",s+"_v")])
    for prev,nxt in zip(STAGES[:-1],STAGES[1:]):
        p.append((prev+"_to_"+nxt,"context_"+prev,"context_"+nxt))
    return p


def prepare(args):
    old=audit.CANDIDATES
    items={}
    try:
        audit.CANDIDATES=("v30","v34a")
        for seed in (18,1111):
            a=SimpleNamespace(runs=args.runs,data=args.data,bert_path=args.bert_path,seed=seed)
            manifest,_=audit.preflight(a)
            for i in manifest: items[f"{i['variant']}_seed{seed}"]=i
    finally:
        audit.CANDIDATES=old
    require(set(items)==set(JOBS),"Incomplete model set")
    prior=Path(args.prior_v7).resolve()
    pl=read(prior/"locked_manifest.json")
    pr=read(prior/"audit_report.json")
    require(pl["protocol"]==v7.PROTOCOL and pr["status"]=="complete"
            and set(pl["items"])==set(JOBS),"Prior V7 binding mismatch")
    cfg=items[JOBS[0]]["config"]
    keys=tuple(k for k in audit.MATCH if k!="seed")+("trainable_parameters",)
    sample=None
    for job,i in items.items():
        require(all(i["config"][k]==cfg[k] for k in keys),"Unmatched training config")
        for k in ("variant","config","checkpoint_sha256","valid_npz_sha256","selected_epoch"):
            require(i[k]==pl["items"][job][k],f"V7 checkpoint binding mismatch: {job}/{k}")
        require(i["config"]["batch_size"]==64,"Unexpected batch size")
        with np.load(i["valid_npz"],allow_pickle=False) as z:
            y,ids,g=(z[k] for k in ("labels","ids","groups"))
            require(y.shape==(229,) and len(np.unique(ids))==229 and len(g)==229,"Valid sample mismatch")
            require(np.isfinite(y).all() and np.isfinite(z["pred"]).all(),"Nonfinite saved Valid data")
            audit.metric_match(metric_dict(MetricsTop().getMetics("mosi"),z["pred"].reshape(-1),y),
                               i["valid_metrics"],1e-8)
            if sample is None: sample=(y,ids,g)
            require(all(np.array_equal(x,b) for x,b in zip(sample,(y,ids,g))),"Unmatched Valid samples")
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    (out/"jobs").mkdir()
    atomic(out/"locked_manifest.json",dict(protocol=PROTOCOL,jobs=JOBS,items=items,
        git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        data=str(Path(args.data).resolve()),data_sha256=sha256(args.data),
        bert_path=str(Path(args.bert_path).resolve()),bert_config_sha256=sha256(Path(args.bert_path)/"config.json"),
        prior=str(prior),prior_hashes={n:sha256(prior/n) for n in ("locked_manifest.json","audit_report.json")},
        plans={n:dict(blocks=k,alpha=a) for n,(k,a) in plans().items()},
        comparisons=comparisons(),conditions=CONDITIONS,stages=STAGES,
        primary_rule="Raw lexical joint gain >= .005, primary video bootstrap lower bound > 0, "
                     "and positive gains at both alpha 1 and 100. Identical lexical/raw probes across four jobs.",
        contextual_rule="Frozen text+clue joint raw gain >= .005, pooled video bootstrap lower bound > 0, "
                        "and positive gains for at least 3 of 4 checkpoints. Descriptive secondary gate.",
        limitations=["Train features from supervised frozen encoders are in-sample, not OOF.",
                     "Independent hashed lexical baseline is not an optimal text-only model.",
                     "Fixed linear probes test accessible information under this readout, not total information.",
                     "Raw summaries/flat inputs have different dimensionality and inductive biases from learned tokens.",
                     "Cross/temporal/MoE slot names are not pure modalities; later slots may contain text/clue information.",
                     "Adding raw features can change regularization and redundancy; no causal attribution.",
                     "Perturbations may be out of distribution; feature sensitivity is not usefulness.",
                     "Stage contrasts and contextual gate are exploratory, not multiplicity-adjusted.",
                     "Four checkpoints share videos; bootstrap does not model training-seed uncertainty.",
                     "Valid previously used for checkpoint selection; no independent final holdout claim.",
                     "No new Test access; original pickle loader deserializes container but only train/valid used."]))
    print("V8_PREPARE_COMPLETE",out.resolve(),flush=True)


def get_lock(out):
    lock=read(out/"locked_manifest.json")
    require(lock["protocol"]==PROTOCOL and tuple(lock["jobs"])==JOBS
            and set(lock["items"])==set(JOBS) and tuple(lock["conditions"])==CONDITIONS
            and tuple(lock["stages"])==STAGES,"Manifest mismatch")
    expected={n:dict(blocks=list(k),alpha=a) for n,(k,a) in plans().items()}
    require(lock["plans"]==expected and lock["comparisons"]==[list(x) for x in comparisons()],"Probe plan mismatch")
    require(subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()==lock["git_commit"],"Git changed")
    require(sha256(lock["data"])==lock["data_sha256"],"Data changed")
    require(sha256(Path(lock["bert_path"])/"config.json")==lock["bert_config_sha256"],"BERT config changed")
    return lock


def lexical_features(t):
    # BERT input IDs with their supplied masks. Drop first/last active special
    # token. Deterministic hashed unigram/bigram counts, no fitted text encoder.
    x=t.detach().cpu().numpy()
    require(x.ndim==3 and x.shape[1]==3,"Unexpected BERT input")
    out=np.zeros((len(x),2*LEX_DIM),dtype=np.float32)
    for i,row in enumerate(x):
        ids=row[0,row[1]>0].astype(np.int64)[1:-1]
        if len(ids):
            np.add.at(out[i],(ids*2654435761)%LEX_DIM,1.)
        if len(ids)>1:
            h=((ids[:-1]*73856093)^(ids[1:]*19349663))%LEX_DIM
            np.add.at(out[i],LEX_DIM+h,1.)
    return np.log1p(out)


def raw_features(t):
    # All-frame stats plus separately named nonzero-frame stats; zero is not
    # assumed to mean padding. Fixed contiguous 10-frame means retain coarse timing.
    x=t.detach().cpu().numpy().astype(np.float64)
    require(x.ndim==3 and x.shape[1]==50,"Unexpected raw input")
    mask=np.any(x!=0,axis=2)
    count=mask.sum(axis=1)
    den=np.maximum(count,1)[:,None]
    mu=(x*mask[:,:,None]).sum(axis=1)/den
    sd=np.sqrt((((x-mu[:,None,:])**2)*mask[:,:,None]).sum(axis=1)/den)
    coarse=x.reshape(len(x),5,10,x.shape[-1]).mean(axis=2).reshape(len(x),-1)
    return np.concatenate((x.mean(1),x.std(1),x.min(1),x.max(1),
                           mu,sd,coarse,count[:,None]/50.),axis=1).astype(np.float32)


def input_features(data):
    return dict(lexical=lexical_features(data["text"]),
        raw_a=raw_features(data["audio"]),raw_v=raw_features(data["visual"]),
        flat_a=data["audio"].cpu().numpy().reshape(len(data["audio"]),-1),
        flat_v=data["visual"].cpu().numpy().reshape(len(data["visual"]),-1))


def pool(x):
    require(x.ndim==3 and x.shape[1:]==(51,128),"Unexpected token sequence")
    # Actual summary slot plus unmasked mean of remaining tokens; same pooling
    # for every sequence stage, matching what the original model can see.
    return torch.cat((x[:,0,:],x[:,1:,:].mean(1)),dim=1)


def collect(model,data,y,ma):
    feats=input_features(data)
    captured={}
    handles=[]
    rows={}
    pred=[]
    def save(k,x):
        require(k not in captured,f"Duplicate hook: {k}")
        captured[k]=x.detach().cpu().numpy()
    def seqhook(k):
        return lambda _m,_i,o:save(k,pool(o))
    for attr,key in (("proj_t","text"),("proj_a_feat","enc_a"),("proj_v_feat","enc_v"),
                     ("proj_a_clue","clue_a"),("proj_v_clue","clue_v"),
                     ("corss_fusion_audio","cross_a"),("corss_fusion_visual","cross_v")):
        handles.append(getattr(model,attr).register_forward_hook(seqhook(key)))
    def temporal(_m,_i,o):
        require(o.ndim==3 and o.shape[1:]==(102,128),"Unexpected temporal shape")
        save("temporal_a",pool(o[:,:51,:]))
        save("temporal_v",pool(o[:,51:,:]))
    def moe(_m,_i,o):
        require(o.ndim==3 and o.shape[1:]==(153,128),"Unexpected MoE shape")
        for j,k in enumerate(("moe_t","moe_a","moe_v")): save(k,pool(o[:,51*j:51*(j+1),:]))
    handles.append(model.cross_align_a_v.register_forward_hook(temporal))
    handles.append(model.text_router_moe_trans.register_forward_hook(moe))
    handles.append(model.cls_head.cls_head[0].register_forward_pre_hook(lambda _m,i:save("fused",i[0])))
    handles.append(model.cls_head.cls_head[3].register_forward_pre_hook(lambda _m,i:save("hidden",i[0])))
    expected={"text","enc_a","enc_v","clue_a","clue_v","cross_a","cross_v",
              "temporal_a","temporal_v","moe_t","moe_a","moe_v","fused","hidden"}
    try:
        model.eval()
        with tr.validation_routing(model),torch.no_grad():
            for start in range(0,len(y),ma.batch_size):
                ix=np.arange(start,min(start+ma.batch_size,len(y)))
                b,_=tr.make_batch(data,y,ix,ma.device_obj)
                captured.clear()
                pred.append(model(**b).reshape(-1).cpu().numpy())
                require(set(captured)==expected,"Incomplete hook capture")
                for k,v in captured.items(): rows.setdefault(k,[]).append(v)
    finally:
        for h in handles: h.remove()
    feats.update({k:np.concatenate(v,axis=0) for k,v in rows.items()})
    require(all(x.ndim==2 and len(x)==len(y) and np.isfinite(x).all() for x in feats.values()),
            "Invalid features")
    require(feats["fused"].shape[1]==128 and feats["hidden"].shape[1]==64,"Unexpected head shape")
    p=np.concatenate(pred)
    require(p.shape==(len(y),) and np.isfinite(p).all(),"Invalid scalar predictions")
    return feats,p


def normalizer(x):
    x=x.astype(np.float64)
    mu=x.mean(axis=0)
    sd=x.std(axis=0)
    active=sd>1e-6
    return mu,np.where(active,sd,1.),active


def standardize(x,params):
    mu,sd,active=params
    z=(x.astype(np.float64)-mu)/sd
    z[:,~active]=0.
    return np.clip(z,-10.,10.)


def normalized_blocks(train,valid):
    # Standardization fitted only on Train, each block scaled by sqrt(dim)
    # so that duplicating a wide representation is not automatically preferred.
    params={k:normalizer(v) for k,v in train.items()}
    a={k:standardize(x,params[k])/np.sqrt(x.shape[1]) for k,x in train.items()}
    b={cond:{k:standardize(x,params[k])/np.sqrt(x.shape[1]) for k,x in data.items()}
       for cond,data in valid.items()}
    return a,b,params


def fit_probe(keys,alpha,train,valid,y):
    targets=np.column_stack((y,np.abs(y))).astype(np.float64)
    if not keys:
        return {c:np.broadcast_to(targets.mean(axis=0),(len(next(iter(d.values()))),2)).copy()
                for c,d in valid.items()}
    x=np.concatenate([train[k] for k in keys],axis=1)
    ridge=Ridge(alpha=alpha,fit_intercept=True,solver="cholesky")
    ridge.fit(x,targets)
    return {c:ridge.predict(np.concatenate([d[k] for k in keys],axis=1))
            for c,d in valid.items()}


def metrics(p,y):
    require(p.shape==(len(y),2) and np.isfinite(p).all(),"Invalid probe prediction")
    signed=p[:,0]
    nz=y!=0
    return dict(mae=float(np.abs(signed-y).mean()),
                magnitude_mae_from_signed=float(np.abs(np.abs(signed)-np.abs(y)).mean()),
                explicit_magnitude_mae=float(np.abs(p[:,1]-np.abs(y)).mean()),
                nonzero_acc=float(((signed[nz]>=0)==(y[nz]>0)).mean()),
                corr=float(np.corrcoef(signed,y)[0,1]) if signed.std()>1e-12 and y.std()>1e-12 else None)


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
    train,ty,tids,tg=tr.load_split(ma,"train")
    require(len(vy)==229 and len(ty)==1284 and not set(tg)&set(vg)
            and not set(tids)&set(vids),"Train/Valid split mismatch")
    fvalid,pvalid=collect(model,valid,vy,ma)
    require(sha256(item["valid_npz"])==item["valid_npz_sha256"],"Saved Valid changed")
    with np.load(item["valid_npz"],allow_pickle=False) as z:
        require(np.array_equal(vids,z["ids"]) and np.array_equal(vy.numpy(),z["labels"])
                and np.array_equal(vg,z["groups"]),"Valid sample mismatch")
        diff=np.abs(pvalid-z["pred"].reshape(-1))
    vm=metric_dict(metric,pvalid,vy.numpy())
    replay=dict(max_abs=float(diff.max()),mean_abs=float(diff.mean()),metrics=vm)
    require(replay["max_abs"]<=.002 and replay["mean_abs"]<=.0002
            and abs(vm["MAE_exact"]-item["valid_metrics"]["MAE_exact"])<=.0002,"Valid replay failed")
    print("VALID_REPLAY_PASS",args.job,flush=True)
    ftrain,ptrain=collect(model,train,ty,ma)
    print("V8_TRAIN_FEATURES_COMPLETE",args.job,flush=True)
    donor=v7.donors(vg,"valid")[0]
    conditions={"clean":fvalid}
    model_preds={"clean":pvalid}
    for cond,keys in (("raw_swap",("audio","visual")),("clue_swap",("audio_clue","visual_clue"))):
        d=dict(valid)
        for k in keys: d[k]=valid[k][donor]
        conditions[cond],model_preds[cond]=collect(model,d,vy,ma)
        print("V8_VALID_FEATURES_COMPLETE",args.job,cond,flush=True)
    # Validate unaffected early representations under controlled input swaps.
    for cond,keys in (("raw_swap",("lexical","text","clue_a","clue_v")),
                      ("clue_swap",("lexical","text","raw_a","raw_v","flat_a","flat_v","enc_a","enc_v"))):
        for k in keys:
            require(np.allclose(fvalid[k],conditions[cond][k],rtol=1e-5,atol=2e-5),
                    f"Unexpected early feature change: {cond}/{k}")
    del model,train,valid
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    nt,nv,params=normalized_blocks(ftrain,conditions)
    trace=[]
    for k in ftrain:
        z=standardize(fvalid[k],params[k])
        row=dict(block=k,dim=int(z.shape[1]),active_dim=int(params[k][2].sum()))
        for cond in CONDITIONS[1:]:
            delta=standardize(conditions[cond][k],params[k])-z
            row[cond+"_rms"]=float(np.sqrt(np.mean(delta**2)))
        trace.append(row)
    arrays=dict(labels=vy.numpy(),ids=vids,groups=vg,train_labels=ty.numpy(),
                train_ids=tids,train_groups=tg,donor=donor,train_scalar=ptrain)
    arrays.update({"model_"+c:p for c,p in model_preds.items()})
    for name,(keys,alpha) in plans().items():
        ps=fit_probe(keys,alpha,nt,nv,ty.numpy())
        for c,p in ps.items():
            require(p.shape==(len(vy),2) and np.isfinite(p).all(),"Nonfinite probe")
            arrays[f"{name}__{c}"]=p
        print("V8_PROBE",args.job,name,metrics(ps["clean"],vy.numpy()),flush=True)
    path=dest/"predictions.npz"
    np.savez_compressed(path,**arrays)
    atomic(dest/"report.json",dict(status="complete",job=args.job,protocol=PROTOCOL,
        manifest_sha256=sha256(out/"locked_manifest.json"),checkpoint_sha256=item["checkpoint_sha256"],
        selected_epoch=item["selected_epoch"],replay=replay,predictions_sha256=sha256(path),
        feature_trace=trace,feature_dims={k:int(x.shape[1]) for k,x in ftrain.items()},
        n_train=len(ty),n_valid=len(vy)))
    print("V8_JOB_COMPLETE",args.job,flush=True)


def merge(args):
    out=Path(args.out)
    lock=get_lock(out)
    require(not (out/"audit_report.json").exists(),"Already merged")
    for n,h in lock["prior_hashes"].items():
        require(sha256(Path(lock["prior"])/n)==h,"V7 report changed")
    jobs={}
    reports={}
    ref=None
    rows=[]
    traces=[]
    metric=MetricsTop().getMetics("mosi")
    expected=set(f"{n}__{c}" for n in plans() for c in CONDITIONS)
    expected|={"labels","ids","groups","train_labels","train_ids","train_groups","donor","train_scalar"}
    expected|={"model_"+c for c in CONDITIONS}
    for job in JOBS:
        dest=out/"jobs"/job
        r=read(dest/"report.json")
        item=lock["items"][job]
        require(r["status"]=="complete" and r["job"]==job and r["protocol"]==PROTOCOL
                and r["manifest_sha256"]==sha256(out/"locked_manifest.json")
                and r["checkpoint_sha256"]==item["checkpoint_sha256"]
                and r["selected_epoch"]==item["selected_epoch"],"Worker binding mismatch")
        require(r["replay"]["max_abs"]<=.002 and r["replay"]["mean_abs"]<=.0002,"Replay mismatch")
        require(sha256(dest/"predictions.npz")==r["predictions_sha256"],"Predictions changed")
        with np.load(dest/"predictions.npz",allow_pickle=False) as z:
            a={k:z[k] for k in z.files}
        require(set(a)==expected,"Prediction keys mismatch")
        sample=tuple(a[k] for k in ("labels","ids","groups","train_labels","train_ids","train_groups","donor"))
        y,ids,g,ty,ti,tg,donor=sample
        require(y.shape==(229,) and ty.shape==(1284,) and len(np.unique(ids))==229
                and len(np.unique(ti))==1284 and len(g)==229 and len(tg)==1284
                and np.isfinite(y).all() and np.isfinite(ty).all()
                and not set(tg)&set(g) and not set(ti)&set(ids)
                and np.array_equal(donor,v7.donors(g,"valid")[0]),"Invalid samples")
        if ref is None: ref=sample
        require(all(np.array_equal(x,b) for x,b in zip(ref,sample)),"Cross-job samples differ")
        with np.load(item["valid_npz"],allow_pickle=False) as z:
            require(all(np.array_equal(a[k],z[k]) for k in ("labels","ids","groups")),"Saved Valid mismatch")
            diff=np.abs(a["model_clean"]-z["pred"].reshape(-1))
            require(diff.max()<=.002 and diff.mean()<=.0002,"Clean replay mismatch")
        audit.metric_match(metric_dict(metric,a["model_clean"],y),r["replay"]["metrics"],1e-8)
        for c in CONDITIONS:
            p=a["model_"+c]
            require(p.shape==y.shape and np.isfinite(p).all(),"Invalid model prediction")
        for n in plans():
            clean=a[n+"__clean"]
            for c in CONDITIONS:
                p=a[n+"__"+c]
                m=metrics(p,y)
                rows.append(dict(job=job,probe=n,condition=c,**m,
                    signed_mae_change=m["mae"]-metrics(clean,y)["mae"],
                    prediction_shift=float(np.abs(p[:,0]-clean[:,0]).mean())))
        traces.extend(dict(job=job,**x) for x in r["feature_trace"])
        jobs[job]=a
        reports[job]=r
    y,ids,g,ty,ti,tg,donor=ref
    # Input-only probes are repeated for pipeline integrity, not independent evidence.
    independent=[n for n,(keys,_) in plans().items()
                 if set(keys)<=set(("lexical","raw_a","raw_v","flat_a","flat_v"))]
    for n in independent:
        for c in CONDITIONS:
            require(all(np.allclose(jobs[j][n+"__"+c],jobs[JOBS[0]][n+"__"+c],
                                    rtol=1e-7,atol=1e-7) for j in JOBS),
                    f"Input-only probe should be checkpoint invariant: {n}/{c}")
    def loss(p,task):
        if task=="signed": return np.abs(p[:,0]-y)
        if task=="explicit_magnitude": return np.abs(p[:,1]-np.abs(y))
        if task=="abs_signed": return np.abs(np.abs(p[:,0])-np.abs(y))
        nz=y!=0
        return ((p[nz,0]>=0)!=(y[nz]>0)).astype(np.float64)
    effects=[]
    for name,base,cand in comparisons():
        for task in ("signed","explicit_magnitude","abs_signed","polarity"):
            ds=np.stack([loss(jobs[j][base+"__clean"],task)-loss(jobs[j][cand+"__clean"],task)
                         for j in JOBS])
            pooled=ds.mean(axis=0)
            ci=v7.interval(pooled,g[y!=0] if task=="polarity" else g)
            effects.append(dict(comparison=name,baseline=base,candidate=cand,task=task,
                pooled_gain=float(pooled.mean()),ci_low=ci[0],ci_high=ci[1],
                positive_models=int((ds.mean(axis=1)>0).sum()),
                independent_input_only=base in independent and cand in independent,
                **{j:float(d.mean()) for j,d in zip(JOBS,ds)}))
    ef={r["comparison"]:r for r in effects if r["task"]=="signed"}
    primary=ef["raw_lexical_joint"]
    raw_pass=(primary["pooled_gain"]>=MIN_GAIN and primary["ci_low"]>0
              and ef["raw_lexical_alpha1"]["pooled_gain"]>0
              and ef["raw_lexical_alpha100"]["pooled_gain"]>0)
    context=ef["raw_context_joint"]
    context_pass=(context["pooled_gain"]>=MIN_GAIN and context["ci_low"]>0
                  and context["positive_models"]>=3)
    gate=("RAW_INCREMENTAL_SIGNAL_SUPPORTED" if raw_pass else "RAW_INCREMENTAL_SIGNAL_NOT_ESTABLISHED")
    contextual_gate=("CONTEXTUAL_RAW_GAIN_SUPPORTED" if context_pass else "CONTEXTUAL_RAW_GAIN_NOT_ESTABLISHED")
    def write(name,rs):
        with (out/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
    write("probe_metrics.csv",rows)
    write("paired_probe_gains.csv",effects)
    write("feature_trace.csv",traces)
    pooled=[]
    for n in plans():
        for c in CONDITIONS:
            ms=[metrics(jobs[j][n+"__"+c],y) for j in JOBS]
            pooled.append(dict(probe=n,condition=c,**{k:float(np.mean([m[k] for m in ms if m[k] is not None]))
                if any(m[k] is not None for m in ms) else None for k in ms[0]}))
    write("probe_summary.csv",pooled)
    atomic(out/"audit_report.json",dict(status="complete",protocol=PROTOCOL,gate=gate,
        contextual_gate=contextual_gate,primary=primary,contextual=context,
        primary_rule=lock["primary_rule"],contextual_rule=lock["contextual_rule"],
        n_train=len(ty),n_valid=len(y),n_valid_groups=len(np.unique(g)),n_models=len(JOBS),
        effects=effects,summary=pooled,feature_trace=traces,limitations=lock["limitations"]))
    for k in ("raw_lexical_joint","raw_context_joint",*(s+"_increment" for s in STAGES),
              *(s+"_remaining_raw" for s in STAGES)):
        r=ef[k]
        print(k,round(r["pooled_gain"],6),[r["ci_low"],r["ci_high"]],flush=True)
    print("V8_GATE",gate,contextual_gate,flush=True)
    print("V8_AUDIT_COMPLETE",out.resolve(),flush=True)


def self_test():
    x=torch.zeros(4,50,5)
    x[:,10:20,:]=2.
    r=raw_features(x)
    require(r.shape==(4,56) and np.allclose(r[:,-1],.2),"Raw summary failed")
    t=torch.zeros(4,3,50)
    t[:,0,:4]=torch.tensor([101,1000,2000,102])
    t[:,1,:4]=1.
    a=lexical_features(t)
    require(a.shape==(4,2*LEX_DIM) and np.all((a>0).sum(1)==3),"Lexical feature test failed")
    require(pool(torch.ones(4,51,128)).shape==(4,256),"Pooling failed")
    trn={"x":np.arange(16,dtype=np.float64).reshape(8,2)}
    va={"clean":{"x":np.array([[10.,11.],[12.,13.]])}}
    nt,nv,pa=normalized_blocks(trn,va)
    require(np.allclose(pa["x"][0],[7.,8.]),"Train-only scaling failed")
    y=np.arange(8,dtype=np.float64)-4
    ps=fit_probe(("x",),ALPHA,nt,nv,y)
    require(ps["clean"].shape==(2,2) and np.isfinite(ps["clean"]).all(),"Probe fit failed")
    require(all(b in plans() and c in plans() for _,b,c in comparisons()),"Invalid comparison")
    print("V8_SELF_TEST_PASS",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test")
    q=sub.add_parser("prepare")
    q.add_argument("--runs",default="audit_outputs")
    q.add_argument("--prior-v7",required=True)
    q.add_argument("--data",required=True)
    q.add_argument("--bert-path",required=True)
    q.add_argument("--out",required=True)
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

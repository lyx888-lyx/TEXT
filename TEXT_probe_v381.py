"""V38A.1: pre-trained (never MOSI-finetuned) evidence identifiability +
one fixed, bounded native-prediction actionability screen. Original Train only.
Run with V28 tracked HEAD; use historical V38A arrays as native references.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
for _k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[_k]="1"
import argparse, gc, hashlib, json, subprocess, sys, tarfile, time
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss
import TEXT_probe_v38a as prev
from TEXT_probe_v38a import require,sha256,read,atomic,save_npz,load_npz,donor_perm,cv_plan

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"audit_outputs/v381_audio_evidence_identifiability"
LOG=ROOT/"audit_logs/v381"
ARCHIVE=ROOT/"TEXT_v381_audio_evidence_identifiability_results.tar.gz"
V38=ROOT/"audit_outputs/v38a_audio_intensity_probe"
PINS={"report.json":"7968bbd200c21c07f6507b28dabf0da671fdedf011f0db2d3a8bcd1c44ed2036",
      "locked_manifest.json":"d9bcb0a274c7b809663ea01b4b1a0e127f247bb9450ced9411aeeeb9ca3b4ece",
      "selection_lock.json":"9ce34df31c83860bcfa34d1d75c0f4596590e8a3660a8a1ffc8c80ea7cde812d"}
PREV_SCRIPT_PIN="ed7944511f670178f5f8b5642dc4a48bbc3478797ee20afcc2ab6f69a05a0d96"
FOLDS=("D","E"); SEEDS=tuple(prev.SEEDS)
CASES={k:tuple(v) for k,v in prev.CASES.items()}
FEATURE_KEYS=("T","A","E","V","Q")
EXTRA={"TAE_eval_donor":"TAE","TAVQE_eval_donor":"TAVQE"}
PROBS=tuple(CASES)+tuple(EXTRA)
ACTIONS=("TAVQ","TAVQE","TAVQX","TAVQE_eval_donor")
PRIMARY="TAVQE"
LAMBDAS=(.0001,.001,.01,.1,1.)
TARGET=-2.
CAP=.25
QUANTILE=.90
MAE_MIN=.003
AP_MIN=.02
SPEC=dict(protocol="V38A.1 pretrained audio evidence identifiability plus fixed actionability",
    target="1[y < -2]",features=dict(T="pretrained BERT text CLS + masked mean",
        E="pretrained BERT audio clue CLS + masked mean",Q="pretrained BERT visual clue CLS + masked mean",
        A="raw audio full 50 frame per-channel mean/std/min/max",
        V="raw visual full 50 frame per-channel mean/std/min/max"),
    cases={k:list(v) for k,v in CASES.items()},same_head_donor=EXTRA,
    preprocessing="per-column fit-only standardization and per-modality divide by sqrt(block dimension); no global or holdout fit",
    estimator="unweighted binary L2 logistic regression with intercept; C=1/(n_fit*lambda)",
    lambda_grid=list(LAMBDAS),lambda_selection="min pooled group OOF unweighted log loss; exact tie stronger regularization",
    cv="V38A fixed five-fold group-size balancing, label-free; donors separately permuted within each train/heldout partition",
    threshold="90th percentile fit-only OOF score of each probe (same-head donor uses matched model threshold); no heldout labels",
    action="p - min(0.25,max(p+2,0)) if q>=locked threshold; otherwise p; same rule in all correction controls",
    cap=CAP,target_boundary=TARGET,quantile=QUANTILE,primary=PRIMARY,action_controls=list(ACTIONS),
    gate=dict(stages=["selection","outer"],ap_gain_vs_full_no_clue_and_donor=AP_MIN,ap_gain_each_fold_strict=True,
              matched_same_head_donor_ap_strict=True,
              pooled_ap_vs_mean_native_ranking_nondecrease=True,brier_vs_full_no_clue_nondecrease=True,
              selection_outer_native_mae_gain=MAE_MIN,each_fold_positive=True,min_positive_seeds=2,
              other_seven_nondecrease=True,strong_negative_mae_gain_each_fold_strict=True,
              action_mae_gain_vs_no_clue_and_donor_strict=True),
    original_train_only=True,original_valid_access=False,original_test_access=False,neural_optimizer_steps=0)
LIMITS=[
    "Fixed diagnostic/pilot, not a new deployable final model, not a license to release Test.",
    "D/E reused Train-derived development folds, overlapping fit groups and shared samples across seed native heads.",
    "Unlike V38A, BERT features come from the pinned original pretrained local checkpoint; no MOSI supervised neural training.",
    "Only fit data used to fit scalers, classifiers, lambdas and thresholds. One heldout fold can contain zero strong negatives; OOF log loss is pooled.",
    "Strong negative target is rare. AP/AUC and group estimates may be unstable; q is an estimated score, not proven calibrated confidence.",
    "The baseline native rank is -native prediction; AP averaged separately over the three V27 native seeds. Pretrained classifiers themselves have no seed repeats.",
    "Donor replacement changes content and matching. Cross-video donor is diagnostic only.",
    "The action is a single bounded downward shift toward -2 chosen before new scoring, not proof of a general optimal correction; no sweeps.",
    "Original data loader deserializes trusted local pickle; only Train split is used. No formal MOSI Valid/Test scoring."
]

def stable_sigmoid(x):
    return 1./(1.+np.exp(-np.clip(x,-50.,50.)))

def design(features,g,case,ix=None,eval_donor=False):
    if ix is None: ix=np.arange(len(g))
    ix=np.asarray(ix); keys=CASES[case]
    if eval_donor: keys=tuple("X" if k=="E" else k for k in keys)
    blocks={k:features[k][ix] for k in FEATURE_KEYS}
    if "X" in keys: blocks["X"]=blocks["E"][donor_perm(g[ix])]
    sizes=[blocks[k].shape[1] for k in keys]
    return np.ascontiguousarray(np.concatenate([blocks[k] for k in keys],axis=1),dtype=np.float64),sizes

def prepare_scale(x,sizes):
    mu=x.mean(0); sd=x.std(0); sd[sd<1e-8]=1.
    divisor=sd*np.repeat(np.sqrt(np.asarray(sizes,dtype=np.float64)),sizes)
    return (x-mu)/divisor,mu,divisor

def fit_path(x,y,sizes,lambdas):
    require(set(np.unique(y))=={0,1},"Both strong-negative target classes required in fit")
    z,mu,divisor=prepare_scale(x,sizes); results=[]
    for lam in lambdas:
        reg=LogisticRegression(C=1./(len(y)*lam),solver="lbfgs",max_iter=1000,tol=1e-7)
        reg.fit(z,y)
        require(reg.n_iter_.max()<reg.max_iter,"Logistic regression failed to converge")
        w=reg.coef_[0]/divisor; b=float(reg.intercept_[0]-mu@w)
        require(np.isfinite(w).all() and np.isfinite(b),"Invalid coefficients")
        results.append((w,b))
    return results

def predict(x,params):
    p=stable_sigmoid(x@params[0]+params[1])
    require(p.shape==(len(x),) and np.isfinite(p).all(),"Invalid probability")
    return p

def prob_stats(y,p):
    y=np.asarray(y,dtype=int); p=np.asarray(p,dtype=float)
    require(y.shape==p.shape and len(set(y))==2 and np.isfinite(p).all(),"Invalid heldout binary metric input")
    return dict(n=len(y),positives=int(y.sum()),prevalence=float(y.mean()),
        ap=float(average_precision_score(y,p)),auc=float(roc_auc_score(y,p)),
        brier=float(np.mean((p-y)**2)),logloss=float(log_loss(y,np.clip(p,1e-12,1-1e-12),labels=[0,1])))

def fit_probes(features,y,g):
    target=(y<TARGET).astype(int); hold=cv_plan(g); records={}; weights={}; oof={}
    for case in CASES:
        pred=np.full((len(LAMBDAS),len(y)),np.nan)
        for k in range(prev.N_CV):
            a=np.where(hold!=k)[0]; b=np.where(hold==k)[0]
            require(not set(g[a])&set(g[b]),"CV video overlap")
            xa,sz=design(features,g,case,a); xb,ts=design(features,g,case,b)
            require(sz==ts,"CV block sizes")
            for i,params in enumerate(fit_path(xa,target[a],sz,LAMBDAS)):
                pred[i,b]=predict(xb,params)
        require(np.isfinite(pred).all(),"Missing OOF predictions")
        losses=[prob_stats(target,p)["logloss"] for p in pred]
        k=min(range(len(LAMBDAS)),key=lambda i:(losses[i],-LAMBDAS[i]))
        x,sz=design(features,g,case); w,b=fit_path(x,target,sz,(LAMBDAS[k],))[0]
        q=pred[k]; threshold=float(np.quantile(q,QUANTILE))
        weights[case+"_w"]=w; weights[case+"_b"]=np.asarray(b)
        oof[case]=q; records[case]=dict(lam=LAMBDAS[k],cv_logloss=losses,threshold=threshold,
            oof=prob_stats(target,q),dim=len(w),sizes=sz,fit_selected=int((q>=threshold).sum()))
    return records,weights,oof,hold

def probabilities(features,g,weights):
    require(set(weights)=={k+s for k in CASES for s in ("_w","_b")},"Coefficient key set")
    result={}
    for k in CASES:
        x,_=design(features,g,k)
        result[k]=predict(x,(weights[k+"_w"],float(weights[k+"_b"])))
    for name,k in EXTRA.items():
        x,_=design(features,g,k,eval_donor=True)
        result[name]=predict(x,(weights[k+"_w"],float(weights[k+"_b"])))
    return result

def correction(p,q,t):
    # A fixed, bounded direction; no true label or heldout statistics used.
    change=(q>=t)*np.minimum(CAP,np.maximum(p-TARGET,0.))
    new=p.astype(np.float64)-change
    require(np.all(new<=p+1e-12) and np.all(p-new<=CAP+1e-12),"Correction cap")
    return new

def action_predictions(probs,native,records):
    result={}
    for seed,p in native.items():
        require(p.shape==(len(probs[PRIMARY]),) and np.isfinite(p).all(),"Native predictions")
        result["native_"+seed]=p
        for k in ACTIONS:
            t=records[EXTRA.get(k,k)]["threshold"]
            result[k+"_"+seed]=correction(p,probs[k],t)
    return result

def deps():
    return prev.dependencies()

def history():
    require(sha256(ROOT/"TEXT_probe_v38a.py")==PREV_SCRIPT_PIN,"V38A helper code changed")
    prev.context()
    for n,h in PINS.items(): require(sha256(V38/n)==h,"V38A artifact changed "+n)
    r=read(V38/"report.json"); l=read(V38/"locked_manifest.json"); s=read(V38/"selection_lock.json")
    require(r["status"]=="complete" and r["decision"]=="STOP_SAFE_V38A_EVIDENCE_NOT_CONFIRMED"
        and r["original_valid_access"] is False and r["original_test_release"] is False
        and r["manifest_sha256"]==PINS["locked_manifest.json"]
        and r["selection_lock_sha256"]==PINS["selection_lock.json"],"V38A history")
    return r,l,s

def bound_native(f,stage,hist):
    r,l,s=hist; out={}; pair=None
    for seed in SEEDS:
        job=f+"_"+seed; d=V38/"jobs"/job
        if stage=="fit":
            q=read(d/"fit_selection.json"); name="fit_oof.npz"; key="fit_oof_sha256"
            require(sha256(d/"fit_selection.json")==s["reports"][job],"Fit report binding")
        elif stage=="selection":
            q=read(d/"fit_selection.json"); name="selection.npz"; key="selection_sha256"
            require(sha256(d/"fit_selection.json")==s["reports"][job],"Selection report binding")
        else:
            q=read(d/"outer.json"); name="outer.npz"; key="outer_sha256"
            require(sha256(d/"outer.json")==r["outer_reports"][job]
                  and q["selection_lock_sha256"]==PINS["selection_lock.json"],"Outer report binding")
        require(q["state_unchanged"] is True and q["native_replay_max_abs"]==0.
             and q["checkpoint"]==l["refs"][job]["choice"] and sha256(d/name)==q[key],"V38A native binding")
        z=load_npz(d/name); ids=z["ids"]
        require(ids.tolist()==l["refs"][job]["fold"]["ids"][stage],"Native IDs")
        if stage=="outer":
            ref=prev.PRIOR/f/"jobs"/("shared_pbr_"+seed)/"single_outer.npz"
            require(sha256(ref)==l["refs"][job]["outer_sha256"],"V27 native reference changed")
            ar=load_npz(ref)
            require(all(np.array_equal(z[k],ar[k]) for k in ("labels","ids","groups"))
                 and np.array_equal(z["native"],ar["pred"]),"V27/V38A Outer pairing")
        if pair is None: pair={k:z[k] for k in ("ids","groups","labels")}
        else: require(all(np.array_equal(pair[k],z[k]) for k in pair),"Seed pairing")
        if stage!="fit": out[seed]=z["native"]
    return pair,out

def bert_core_hashes(l):
    # Whole directory fingerprint is checked at preflight/run. Every worker
    # rechecks model/config bytes actually needed by local BertModel.
    files=l["bert_hashes"]
    keys=[k for k in ("config.json","model.safetensors","pytorch_model.bin") if k in files]
    require("config.json" in keys and len(keys)>=2,"Pretrained BERT files missing")
    for k in keys: require(sha256(Path(l["bert_path"])/k)==files[k],"Pretrained BERT changed "+k)
    return {k:files[k] for k in keys}

def manifest_record():
    _,old=deps(); hist=history(); prev.preserve_check()
    refs={}; first=None
    for f in FOLDS:
        p=prev.PRIOR/f/"locked_manifest.json"
        require(sha256(p)==prev.V27_MANIFEST_PINS[f],"Historical V27 manifest changed")
        l=read(p); m=hist[1]["refs"][f+"_s18a"]
        require(l["fold"]==m["fold"] and sha256(l["data"])==l["data_sha256"]==old.v15.DATA_SHA,
                "Fold/data changed")
        if first is None: first=l
        else:
            require(all(l[k]==first[k] for k in ("data","data_sha256","bert_path","bert_hashes")),"D/E input mismatch")
        # Check historical file hashes before new work; no model weights loaded.
        for seed in SEEDS:
            job=f+"_"+seed; d=V38/"jobs"/job
            for name,key in (("fit_selection.json","reports"),("outer.json","outer_reports")):
                h=hist[2][key][job] if key=="reports" else hist[0][key][job]
                require(sha256(d/name)==h,"Historical report changed")
            fs=read(d/"fit_selection.json"); oo=read(d/"outer.json")
            for name,hashkey,q in (("fit_oof.npz","fit_oof_sha256",fs),("selection.npz","selection_sha256",fs),
             ("outer.npz","outer_sha256",oo),("probe_weights.npz","weights_sha256",fs)):
                require(sha256(d/name)==q[hashkey],"V38A file changed "+job+"/"+name)
        refs[f]=dict(fold=l["fold"],manifest_sha256=sha256(p))
    for stage in ("selection","outer"):
        require(not set(refs["D"]["fold"]["groups"][stage])&set(refs["E"]["fold"]["groups"][stage]),"D/E "+stage+" overlap")
    require(old.det.fingerprint_bert(first["bert_path"])==first["bert_hashes"],"Original pretrained BERT directory changed")
    return dict(spec=SPEC,limitations=LIMITS,refs=refs,history=PINS,script_sha256=sha256(__file__),
        prev_script_sha256=PREV_SCRIPT_PIN,head=prev.HEAD,data=first["data"],data_sha256=first["data_sha256"],
        bert_path=first["bert_path"],bert_hashes=first["bert_hashes"],bert_core=bert_core_hashes(first))

def check_manifest():
    m=read(OUT/"locked_manifest.json")
    require(m["spec"]==SPEC and m["script_sha256"]==sha256(__file__)
         and m["prev_script_sha256"]==PREV_SCRIPT_PIN and m["history"]==PINS,"V381 manifest changed")
    return m

def part(full,old,l,stage,hist,f):
    data,y,ids,g=full
    indices=old.v15.partition(ids,g,l["fold"]["groups"])
    x,y,ids,g=old.v15.subset(*full,indices[stage]); ids=np.asarray(ids,dtype=str); g=np.asarray(g,dtype=str)
    pair,native=bound_native(f,stage,hist)
    require(ids.tolist()==l["fold"]["ids"][stage] and np.array_equal(ids,pair["ids"])
        and np.array_equal(g,pair["groups"]) and np.array_equal(y.numpy(),pair["labels"]),"Data/reference pairing")
    return x,y.numpy(),ids,g,native

def get_bert(torch,old,m,gpu):
    from transformers import BertModel
    bert_core_hashes(m)
    torch.cuda.set_device(gpu); torch.use_deterministic_algorithms(True,warn_only=False); old.seed_all(18)
    dev=torch.device("cuda:"+str(gpu))
    model,info=BertModel.from_pretrained(m["bert_path"],local_files_only=True,
        add_pooling_layer=False,output_loading_info=True)
    require(not info.get("error_msgs") and not info.get("mismatched_keys")
        and not [k for k in info.get("missing_keys",[]) if not k.endswith(("position_ids","token_type_ids"))],
        "Pretrained encoder missing/mismatched weights: "+str(info))
    model=model.to(dev).eval().requires_grad_(False)
    return model,dev,old.det.full_state(model),{k:[str(v) for v in info.get(k,[])] for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")}

def raw_stats(x):
    a=x.detach().cpu().numpy().astype(np.float64)
    require(a.ndim==3 and a.shape[1]==50 and np.isfinite(a).all(),"Raw modality shape")
    return np.concatenate((a.mean(1),a.std(1),a.min(1),a.max(1)),axis=1).astype(np.float32)

def extract(model,dev,x,torch):
    result={"A":raw_stats(x["audio"]),"V":raw_stats(x["visual"])}
    for k,name in (("T","text"),("E","audio_clue"),("Q","visual_clue")):
        arr=x[name]; cache=[]
        with torch.no_grad():
            for start in range(0,len(arr),64):
                a=arr[start:start+64].to(dev)
                ids=a[:,0,:].long(); mask=a[:,1,:].long(); typ=a[:,2,:].long()
                require(bool(((mask==0)|(mask==1)).all()) and bool((mask.sum(1)>0).all()),"Invalid BERT mask")
                h=model(input_ids=ids,attention_mask=mask,token_type_ids=typ).last_hidden_state
                require(h.ndim==3 and tuple(h.shape[1:])==(50,768),"BERT feature shape")
                w=mask.to(h.dtype).unsqueeze(-1)
                pooled=torch.cat((h[:,0,:],(h*w).sum(1)/w.sum(1)),dim=1)
                cache.append(pooled.cpu().numpy())
        result[k]=np.concatenate(cache,axis=0)
    require(set(result)==set(FEATURE_KEYS) and all(np.isfinite(v).all() for v in result.values()),"Invalid features")
    return result

def worker(f,gpu,stage):
    torch,old=deps(); hist=history(); m=check_manifest()
    if stage=="outer": check_lock()
    d=OUT/"jobs"/f; require(not (d/(stage+".json")).exists(),"Output exists")
    l=read(prev.PRIOR/f/"locked_manifest.json")
    require(sha256(prev.PRIOR/f/"locked_manifest.json")==m["refs"][f]["manifest_sha256"]
            and sha256(m["data"])==m["data_sha256"],"Data/fold changed")
    ma=old.v15.args_for(m["data"],m["bert_path"],gpu); full=old.v15.dataset(ma)
    model,dev,state,loading=get_bert(torch,old,m,gpu)
    if stage=="fit_selection":
        x,y,ids,g,_=part(full,old,l,"fit",hist,f); feats=extract(model,dev,x,torch)
        records,weights,oof,hold=fit_probes(feats,y,g)
        save_npz(d/"fit_oof.npz",labels=y,ids=ids,groups=g,cv_fold=hold,**oof)
        save_npz(d/"probe_weights.npz",**weights)
        q=dict(probes=records,fit_sha256=sha256(d/"fit_oof.npz"),weights_sha256=sha256(d/"probe_weights.npz"),
            fit_features=prev.feature_record(feats),cv_counts=np.bincount(hold).tolist(),
            cv_positive_counts=np.bincount(hold,weights=(y<TARGET).astype(int)).astype(int).tolist())
        partname="selection"; del feats,x,y,ids,g
    else:
        lock=check_lock(); r=read(d/"fit_selection.json")
        records=r["probes"]; weights=load_npz(d/"probe_weights.npz")
        q=dict(selection_lock_sha256=sha256(OUT/"selection_lock.json"),weights_sha256=r["weights_sha256"])
        partname="outer"
    x,y,ids,g,native=part(full,old,l,partname,hist,f); feats=extract(model,dev,x,torch)
    probs=probabilities(feats,g,weights); actions=action_predictions(probs,native,records)
    require(old.det.full_state(model)==state and all(not p.requires_grad for p in model.parameters()),"Pretrained encoder state changed")
    save_npz(d/(partname+".npz"),labels=y,ids=ids,groups=g,donor_perm=donor_perm(g),**probs,**actions)
    q.update(stage=stage,fold=f,manifest_sha256=sha256(OUT/"locked_manifest.json"),
        predictions_sha256=sha256(d/(partname+".npz")),features=prev.feature_record(feats),
        bert_state=state,bert_loading_info=loading,neural_optimizer_steps=0,state_unchanged=True,
        environment=old.det.environment(dev,True))
    atomic(d/(stage+".json"),q)
    print("V381_JOB_COMPLETE",stage,f,"AP",{k:round(prob_stats((y<TARGET).astype(int),v)["ap"],5) for k,v in probs.items()},flush=True)
    del model,full,feats; gc.collect(); torch.cuda.empty_cache()

def stage_arrays(stage):
    m=check_manifest(); hist=history(); result={}; jobstage="fit_selection" if stage=="selection" else "outer"
    for f in FOLDS:
        d=OUT/"jobs"/f; q=read(d/(jobstage+".json"))
        require(q["stage"]==jobstage and q["fold"]==f and q["manifest_sha256"]==sha256(OUT/"locked_manifest.json")
            and q["neural_optimizer_steps"]==0 and q["state_unchanged"] is True and q["predictions_sha256"]==sha256(d/(stage+".npz"))
            and q["weights_sha256"]==sha256(d/"probe_weights.npz"),"Stage report binding")
        train=read(d/"fit_selection.json")
        require(train["fit_sha256"]==sha256(d/"fit_oof.npz"),"Fit OOF changed")
        fit=load_npz(d/"fit_oof.npz")
        fitpair,_=bound_native(f,"fit",hist)
        require(all(np.array_equal(fit[k],fitpair[k]) for k in fitpair)
            and np.array_equal(fit["cv_fold"],cv_plan(fit["groups"])),"Fit sample/CV mismatch")
        for k in CASES:
            rec=train["probes"][k]
            require(rec["threshold"]==float(np.quantile(fit[k],QUANTILE))
                and rec["oof"]==prob_stats((fit["labels"]<TARGET).astype(int),fit[k]),"OOF metric/threshold changed")
        if stage=="outer":
            require(q["selection_lock_sha256"]==sha256(OUT/"selection_lock.json")
                and q["bert_state"]==train["bert_state"],"Outer state lock changed")
        z=load_npz(d/(stage+".npz")); pair,natives=bound_native(f,stage,hist)
        require(all(np.array_equal(z[k],pair[k]) for k in pair)
             and np.array_equal(z["donor_perm"],donor_perm(z["groups"])),"Heldout samples changed")
        rebuilt=action_predictions({k:z[k] for k in PROBS},natives,train["probes"])
        require(all(np.array_equal(z[k],v) for k,v in rebuilt.items()),"Frozen action changed")
        result[f]=z
    require(not set(result["D"]["groups"])&set(result["E"]["groups"]),"D/E heldout overlap")
    require(read(OUT/"jobs"/"D"/(jobstage+".json"))["bert_state"]==read(OUT/"jobs"/"E"/(jobstage+".json"))["bert_state"],"D/E pretrained encoders differ")
    return result

METRIC_KEYS=("MAE_exact","Corr","Mult_acc_7","Mult_acc_5","Has0_acc_2","Has0_F1_score","Non0_acc_2","Non0_F1_score")
def summarize(a,folds):
    _,old=deps()
    z={k:np.concatenate([a[f][k] for f in folds]) for k in a[folds[0]] if k!="donor_perm"}
    y=z["labels"]; target=(y<TARGET).astype(int)
    diag={k:prob_stats(target,z[k]) for k in PROBS}; rankings={}
    for s in SEEDS:
        p=z["native_"+s]
        rankings[s]=dict(ap=float(average_precision_score(target,-p)),auc=float(roc_auc_score(target,-p)))
    native_ap=float(np.mean([v["ap"] for v in rankings.values()]))
    metrics={}; regions={}; change={}
    reg=dict(all=np.ones(len(y),bool),strong_negative=y<TARGET,negative=y<0,
        weak_negative=(y>=-1)&(y<0),medium_negative=(y>=-2)&(y<-1),neutral=y==0,positive=y>0)
    for k in ("native",)+ACTIONS:
        pp=[z[k+"_"+s] for s in SEEDS]; mm=[old.v15.both_metrics(p,y) for p in pp]
        metrics[k]={key:float(np.mean([m[key] for m in mm])) for key in mm[0]}
        regions[k]={name:dict(n=int(mask.sum()),mae=float(np.mean([np.abs(p[mask]-y[mask]).mean() for p in pp])))
                    for name,mask in reg.items() if mask.any()}
        change[k]=dict(per_seed_mae=[float(np.mean(abs(p.astype(float)-y))) for p in pp],
            per_seed_adjusted=[int((p!=z["native_"+s]).sum()) for p,s in zip(pp,SEEDS)])
    op={}
    for k in ACTIONS:
        actual=[]
        for f in folds:
            r=read(OUT/"jobs"/f/"fit_selection.json"); threshold=r["probes"][EXTRA.get(k,k)]["threshold"]
            actual.append(a[f][k]>=threshold)
        mask=np.concatenate(actual)
        op[k]=dict(selected=int(mask.sum()),selected_strong_negative=int((mask&target.astype(bool)).sum()),
            precision=float(target[mask].mean()) if mask.any() else None,
            recall=float((mask&target.astype(bool)).sum()/target.sum()))
    return dict(probabilities=diag,native_rankings=rankings,native_mean_ap=native_ap,metrics=metrics,regions=regions,
        changes=change,operating_points=op,ap_gains=dict(full_no_clue=diag[PRIMARY]["ap"]-diag["TAVQ"]["ap"],
            donor=diag[PRIMARY]["ap"]-diag["TAVQX"]["ap"],
            same_head_donor=diag[PRIMARY]["ap"]-diag["TAVQE_eval_donor"]["ap"],
            native=diag[PRIMARY]["ap"]-native_ap))

def report_for(a):
    return dict(pooled=summarize(a,FOLDS),folds={f:summarize(a,(f,)) for f in FOLDS})

def screen(sel,out):
    checks={}
    for st,r in (("selection",sel),("outer",out)):
        p=r["pooled"]; g=p["ap_gains"]; m=p["metrics"]; d=p["probabilities"]; c=p["changes"]
        checks[st+"_ap_increment"]=g["full_no_clue"]>=AP_MIN
        checks[st+"_ap_match"]=g["donor"]>=AP_MIN
        checks[st+"_same_head"]=g["same_head_donor"]>0
        checks[st+"_ap_folds"]=all(r["folds"][f]["ap_gains"][k]>0 for f in FOLDS for k in ("full_no_clue","donor"))
        checks[st+"_ap_native"]=g["native"]>=0
        checks[st+"_brier"]=d[PRIMARY]["brier"]<=d["TAVQ"]["brier"]+1e-12
        checks[st+"_mae"]=m["native"]["MAE_exact"]-m[PRIMARY]["MAE_exact"]>=MAE_MIN
        checks[st+"_mae_folds"]=all(r["folds"][f]["metrics"]["native"]["MAE_exact"]>
                                          r["folds"][f]["metrics"][PRIMARY]["MAE_exact"] for f in FOLDS)
        checks[st+"_mae_seeds"]=sum(a>b for a,b in zip(c["native"]["per_seed_mae"],c[PRIMARY]["per_seed_mae"]))>=2
        checks[st+"_seven"]=all(m[PRIMARY][k]>=m["native"][k]-1e-12 for k in METRIC_KEYS[1:])
        checks[st+"_strong_negative"]=all(r["folds"][f]["regions"]["native"]["strong_negative"]["mae"]>
                                          r["folds"][f]["regions"][PRIMARY]["strong_negative"]["mae"] for f in FOLDS)
        checks[st+"_action_controls"]=all(m[PRIMARY]["MAE_exact"]<m[k]["MAE_exact"]
                                           for k in ("TAVQ","TAVQX","TAVQE_eval_donor"))
    return dict(checks=checks,passed=all(checks.values()))

def lock_record():
    a=stage_arrays("selection")
    return dict(manifest_sha256=sha256(OUT/"locked_manifest.json"),
        reports={f:sha256(OUT/"jobs"/f/"fit_selection.json") for f in FOLDS},
        weights={f:sha256(OUT/"jobs"/f/"probe_weights.npz") for f in FOLDS},
        selection=report_for(a),candidate=PRIMARY,
        policy="One preregistered fixed action and all controls. No retuning after Selection.")

def check_lock():
    q=read(OUT/"selection_lock.json")
    require(q["manifest_sha256"]==sha256(OUT/"locked_manifest.json") and q["candidate"]==PRIMARY
        and set(q["reports"])==set(q["weights"])==set(FOLDS),"Selection lock")
    for f in FOLDS:
        d=OUT/"jobs"/f; r=read(d/"fit_selection.json")
        require(q["reports"][f]==sha256(d/"fit_selection.json")
             and q["weights"][f]==r["weights_sha256"]==sha256(d/"probe_weights.npz")
             and r["predictions_sha256"]==sha256(d/"selection.npz")
             and r["fit_sha256"]==sha256(d/"fit_oof.npz"),"Locked fit/selection changed")
    return q

def merge():
    lock=check_lock(); require(lock==lock_record(),"Selection reaggregation")
    a=stage_arrays("outer"); outer=report_for(a); gate=screen(lock["selection"],outer)
    result="V381_ACTIONABLE_EVIDENCE_PASS_FOLLOWUP_ONLY" if gate["passed"] else "STOP_SAFE_V381_EVIDENCE_NOT_ACTIONABLE"
    atomic(OUT/"report.json",dict(status="complete",decision=result,spec=SPEC,limitations=LIMITS,
        manifest_sha256=sha256(OUT/"locked_manifest.json"),selection_lock_sha256=sha256(OUT/"selection_lock.json"),
        selection=lock["selection"],outer=outer,screen=gate,outer_reports={f:sha256(OUT/"jobs"/f/"outer.json") for f in FOLDS},
        original_valid_access=False,original_test_release=False,neural_optimizer_steps=0))
    print("V381_SELECTION",lock["selection"]["pooled"]["ap_gains"],flush=True)
    print("V381_OUTER",outer["pooled"]["ap_gains"],flush=True)
    print(result,gate,flush=True); print("V381_COMPLETE",flush=True)

def self_test():
    rng=np.random.default_rng(381); g=np.repeat(np.arange(25),8).astype(str)
    feat={k:rng.normal(size=(len(g),4)) for k in FEATURE_KEYS}
    y=np.where(feat["E"][:,0]>1.,-2.5,-.5)
    r,w,oo,h=fit_probes(feat,y,g)
    require(r["TAE"]["oof"]["ap"]>r["TA"]["oof"]["ap"]+.25
        and r["TAVQE"]["oof"]["ap"]>r["TAVQX"]["oof"]["ap"]+.25,"Synthetic incremental evidence")
    q=probabilities(feat,g,w)
    require(prob_stats((y<TARGET).astype(int),q[PRIMARY])["ap"]>prob_stats((y<TARGET).astype(int),q["TAVQE_eval_donor"])["ap"],"Matched/donor test")
    p=np.array([-2.5,-2.,-1.9,-1.,0.,2.,1.]); score=np.array([1,1,1,1,1,1,0.])
    require(np.allclose(correction(p,score,.5),[-2.5,-2.,-2.,-1.25,-.25,1.75,1.]),"Fixed bounded action semantics")
    require(all(len(set(h[g==k]))==1 for k in set(g)),"Video fold leak")
    # Pooled OOF selection deliberately supports an individual holdout with zero positives.
    g2=np.repeat(np.arange(15),8).astype(str); h2=cv_plan(g2)
    yy=np.where((h2!=0)&(np.arange(len(g2))%5==0),-2.5,0.)
    f2={k:rng.normal(size=(len(g2),3)) for k in FEATURE_KEYS}
    fit_probes(f2,yy,g2)
    print("V381_CPU_SELF_TEST_PASS",flush=True)

def phase(stage,gpus):
    fs=list(FOLDS)
    for start in range(0,len(fs),len(gpus)):
        ps=[]
        for f,gpu in zip(fs[start:start+len(gpus)],gpus):
            p=LOG/(stage+"_"+f+".log")
            with p.open("w") as log: proc=subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),stage,"--fold",f,"--device",str(gpu)],stdout=log,stderr=subprocess.STDOUT)
            ps.append((proc,p)); print("START",stage,f,"GPU",gpu,flush=True)
        bad=[p for proc,p in ps if proc.wait()!=0]
        for p in bad: print("FAILED",p,"\n"+"\n".join(p.read_text(errors="replace").splitlines()[-70:]),flush=True)
        require(not bad,"STOP_SAFE_V381_PHASE_FAILED "+stage)

def pack(p):
    tmp=Path(str(p)+".tmp"); require(not p.exists() and not tmp.exists(),"Archive exists")
    with tarfile.open(tmp,"w:gz") as t:
        for d in (OUT,LOG):
            if d.exists(): t.add(d,arcname=str(d.relative_to(ROOT)),filter=lambda i:None if i.name.endswith((".pth",".tmp")) else i)
        t.add(Path(__file__),arcname=Path(__file__).name)
    with tarfile.open(tmp,"r:gz") as t:
        if p==ARCHIVE: require(str((OUT/"report.json").relative_to(ROOT)) in t.getnames(),"Archive missing report")
    tmp.rename(p)

def run(gpus):
    self_test(); torch,_=deps()
    require(torch.cuda.is_available() and len(gpus)>0 and len(set(gpus))==len(gpus)
        and all(0<=i<torch.cuda.device_count() for i in gpus),"GPU list")
    require(not any(p.exists() for p in (OUT,LOG,ARCHIVE,Path(str(ARCHIVE)+".tmp"))),"Existing output; preserve it")
    m=manifest_record(); OUT.mkdir(parents=True); LOG.mkdir(parents=True)
    for f in FOLDS: (OUT/"jobs"/f).mkdir(parents=True)
    try:
        atomic(OUT/"locked_manifest.json",m); phase("fit_selection",gpus)
        atomic(OUT/"selection_lock.json",lock_record()); print("V381_SELECTION_LOCK_COMPLETE",flush=True)
        phase("outer",gpus); merge(); prev.preserve_check(); pack(ARCHIVE)
        print("V381_ARCHIVE_CHECK_PASS",ARCHIVE,flush=True)
    except Exception:
        p=ROOT/("TEXT_v381_failed_"+time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid())+".tar.gz")
        try: pack(p); print("Failure archive",p,flush=True)
        except Exception as e: print("Failure archive error",e,flush=True)
        raise

def main():
    os.chdir(ROOT); p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test"); sub.add_parser("preflight")
    q=sub.add_parser("run"); q.add_argument("--gpus",default="1,2")
    for stage in ("fit_selection","outer"):
        q=sub.add_parser(stage); q.add_argument("--fold",choices=FOLDS,required=True); q.add_argument("--device",type=int,required=True)
    a=p.parse_args()
    if a.mode=="self-test": self_test()
    elif a.mode=="preflight":
        self_test(); m=manifest_record()
        print("V381_PREFLIGHT_PASS",{f:m["refs"][f]["fold"]["counts"] for f in FOLDS},flush=True)
    elif a.mode=="run": run([int(v) for v in a.gpus.split(",")])
    else: worker(a.fold,a.device,a.mode)
if __name__=="__main__": main()

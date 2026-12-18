"""V38A: frozen EACA audio-explanation incremental-intensity probe.
Train-derived D/E only. No neural training, no Original Valid or Test scoring.
Run on the unchanged V28 runtime HEAD; this independent script is untracked there.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
# Small ridge problems; prevent six workers from oversubscribing host BLAS.
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_k] = "1"
import argparse
import gc
import hashlib
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "audit_outputs/v38a_audio_intensity_probe"
LOG = ROOT / "audit_logs/v38a"
ARCHIVE = ROOT / "TEXT_v38a_audio_intensity_probe_results.tar.gz"
PRIOR = ROOT / "audit_outputs/v27_mosi_eaca_polarity_boundary"
HEAD = "5a17ae9ed747d1444373bd5d9195d82bb3a0ad14"
V27_HEAD = "bc474a18ef1e1efd98adaaf68e0657567c3924be"
V27_PIN = "f45c3c2de0df27d5fa4b2fd4a591ae2c5b605bc0c5be5fba82002641fefe2459"
V27_MANIFEST_PINS = {
    "D": "fc899989ab578f9274b7bc5b72c5a11cc14b8f84ebf34bd14c10d84dfb9f85af",
    "E": "8aaaa159ed33f9f3bf922648db1dd43bb72582c37bed28824d38a82e0c40aff0",
}
HISTORY = {
    "v33_modality_diagnostic/report.json": "bbd8c24208b76da134e192f19d7adf56e7929612e6dfc5ea34db248bd4470d6c",
    "v37_negative_underestimation/report.json": "e0c9f732474a05cc7ffce4ce6197abeb9ee0c55aede46c936fe5c825a642ee96",
    "v28_mosi_eaca_full_train/report.json": "a022892ac842ba6726b0283312dc070677616d6272137a80577ff38fe5feb80a",
}
V28_WEIGHTS = {
    "shared_pbr18": "4cce5950bc0c651670a6130ffaa294b996cf825d191d71ad1721435c85fb6685",
    "shared_pbr1111": "21fb9343c6e0bfddabc9022afd498659d73917e6f7836952d9bc3eaa4dde416e",
    "shared_pbr1112": "caeac21543ee390738e098cd2a57b1fc5e0724fd21496f84215ad16a146d4a4a",
}
FOLDS = ("D", "E")
SEEDS = {"s18a": 18, "s1111": 1111, "s1112": 1112}
JOBS = {f+"_"+s: (f,s) for f in FOLDS for s in SEEDS}
FEATURES = {"T": "proj_t", "A": "proj_a_feat", "E": "proj_a_clue",
            "V": "proj_v_feat", "Q": "proj_v_clue"}
# E = matched audio explanation; X = its label-free cross-video permutation.
CASES = {"T": ("T",), "TA": ("T","A"), "TAE": ("T","A","E"),
         "TAX": ("T","A","X"), "TAVQ": ("T","A","V","Q"),
         "TAVQE": ("T","A","V","Q","E"), "TAVQX": ("T","A","V","Q","X")}
EXTRA = {"TAE_eval_donor": "TAE", "TAVQE_eval_donor": "TAVQE"}
ALL_CASES = ("native",) + tuple(CASES) + tuple(EXTRA)
ALPHAS = (.001, .01, .1, 1., 10.)
N_CV = 5
PRIMARY = {"audio_increment": ("TA","TAE"), "audio_match": ("TAX","TAE"),
           "full_increment": ("TAVQ","TAVQE"), "full_match": ("TAVQX","TAVQE")}
GATE = dict(selection_pooled_min=0., outer_pooled_min=.005,
            outer_each_fold_strict=True, min_pooled_positive_seeds=2,
            strong_negative_full_increment_min=0.,
            matched_same_head_outer_min=0., max_pooled_binary_drop=.005, max_pooled_corr_drop=.002)
SPEC = dict(protocol="V38A fixed frozen audio explanation evidence probe",
    features=FEATURES, pooling="pre-cross modality projection; summary token + mean of all 50 tail tokens; no inferred padding mask",
    cases={k:list(v) for k,v in CASES.items()}, extra=EXTRA, cv_folds=N_CV,
    alpha_relative=list(ALPHAS), ridge_alpha="relative alpha * number of training samples",
    selection="alpha per case by lowest sample-pooled fit-only group-OOF MAE; exact ties prefer larger regularization",
    donor="deterministic label-free bijection across videos, independently inside every fit/CV-train/CV-heldout/selection/outer subset",
    output="unclipped continuous ridge prediction; native frozen single checkpoint is reference only",
    original_train_only=True, original_valid_access=False, original_test_access=False,
    neural_optimizer_steps=0, bootstrap="2000 paired stratified video resamples, seed-averaged effects, descriptive only", gate=GATE, comparisons={k:list(v) for k,v in PRIMARY.items()})
LIMITS = [
    "Evidence probe, not a new TEXT head or candidate for Test. No promotion or V38B training automatically.",
    "D/E are repeatedly inspected Train-derived development folds. Fit sets overlap; Outer groups disjoint; seeds share samples.",
    "Frozen V27 encoders were trained on fit labels and checkpoint-selected on Selection. Inner OOF excludes videos from probe fit/scaling/donors only, not historical encoder training.",
    "No residual targets from in-sample native predictions. Predict labels directly from frozen features.",
    "Pre-cross projected raw modality representations do not exhaust raw input information; probe failure is not proof of absence of information.",
    "Donor contrasts jointly vary matching/content and can induce distribution shift; same-head donor is supplementary.",
    "Strong negative means y < -2, used only in evaluation, not in a prediction, donor, or alpha rule.",
    "No proof of causal attribution or paper-level generalization."
]

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def atomic(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+"\n")
    os.replace(tmp,path)

def save_npz(path, **items):
    path = Path(path)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **items)
    os.replace(tmp,path)

def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k:z[k] for k in z.files}

def donor_perm(g):
    g = np.asarray(g)
    o = np.argsort(g, kind="stable")
    n = len(g)
    require(n>1 and np.unique(g,return_counts=True)[1].max() <= n//2, "Cross-video donor infeasible")
    p = np.empty(n, dtype=np.int64)
    p[o] = np.roll(o,n//2)
    require(np.array_equal(np.sort(p),np.arange(n)) and np.all(g[p]!=g), "Donor leak")
    return p

def cv_plan(g):
    # Greedy group-size balancing (deterministic ties); no labels.
    names, counts = np.unique(g,return_counts=True)
    require(len(names)>=N_CV,"Too few video groups")
    bins = [[] for _ in range(N_CV)]
    mass = [0]*N_CV
    for name,n in sorted(zip(names,counts),key=lambda t:(-int(t[1]),str(t[0]))):
        k = min(range(N_CV),key=lambda j:(mass[j],j))
        bins[k].append(name); mass[k]+=int(n)
    hold = np.full(len(g),-1,dtype=np.int64)
    for k, groups in enumerate(bins):
        hold[np.isin(g,groups)] = k
    require(np.all(hold>=0) and len(set(hold))==N_CV,"CV assignment")
    for k in range(N_CV):
        a,b = hold!=k, hold==k
        require(not set(g[a])&set(g[b]),"Video CV leak")
        donor_perm(g[a]); donor_perm(g[b])
    return hold

def design(features, g, case, ix=None, donor_eval=False):
    if ix is None: ix=np.arange(len(g))
    f={k:features[k][ix] for k in FEATURES}
    f["X"]=f["E"][donor_perm(g[ix])]
    keys=CASES[case]
    if donor_eval: keys=tuple("X" if k=="E" else k for k in keys)
    return np.concatenate([f[k] for k in keys],axis=1).astype(np.float64,copy=False)

def ridge_path(x,y,alphas):
    """Train-only centering / feature scaling. Solve all alphas in one eigensystem."""
    x=np.asarray(x,dtype=np.float64); y=np.asarray(y,dtype=np.float64).reshape(-1)
    require(x.ndim==2 and len(y)==len(x) and np.isfinite(x).all() and np.isfinite(y).all(),"Ridge input")
    mu=x.mean(0); s=x.std(0); s[s<1e-8]=1.
    z=(x-mu)/s; ym=float(y.mean()); yc=y-ym
    if z.shape[1] <= len(z):
        eig,u=np.linalg.eigh(z.T@z); rhs=u.T@(z.T@yc)
        def solve(a): return u@(rhs/(np.maximum(eig,0.)+a*len(z)))
    else:
        eig,u=np.linalg.eigh(z@z.T); rhs=u.T@yc
        def solve(a): return z.T@(u@(rhs/(np.maximum(eig,0.)+a*len(z))))
    result=[]
    for a in alphas:
        require(a>0,"Nonpositive ridge weight")
        w=solve(a)/s; b=ym-float(mu@w)
        require(np.isfinite(w).all() and np.isfinite(b),"Nonfinite coefficient")
        result.append((w,b))
    return result

def predict(x, params):
    w,b=params
    p=x@w+b
    require(p.shape==(len(x),) and np.isfinite(p).all(),"Prediction shape")
    return p

def fit_probes(features,y,g):
    hold=cv_plan(g); records={}; weights={}; oof={}
    for case in CASES:
        preds=np.full((len(ALPHAS),len(y)),np.nan,dtype=np.float64)
        for k in range(N_CV):
            a=np.flatnonzero(hold!=k); b=np.flatnonzero(hold==k)
            xa=design(features,g,case,a); xb=design(features,g,case,b)
            for i,params in enumerate(ridge_path(xa,y[a],ALPHAS)):
                preds[i,b]=predict(xb,params)
        require(np.isfinite(preds).all(),"OOF omission")
        scores=np.mean(np.abs(preds-y[None,:]),axis=1)
        idx=min(range(len(ALPHAS)),key=lambda i:(float(scores[i]),-ALPHAS[i]))
        w,b=ridge_path(design(features,g,case),y,(ALPHAS[idx],))[0]
        weights[case+"_w"]=w; weights[case+"_b"]=np.asarray(b)
        oof[case]=preds[idx]
        records[case]=dict(alpha=ALPHAS[idx],oof_mae=float(scores[idx]),cv_mae=scores.tolist(),dimension=len(w))
    return records,weights,oof,hold

def probe_predictions(features,g,weights):
    require(set(weights)=={c+s for c in CASES for s in ("_w","_b")},"Weight keys")
    p={}
    for case in CASES:
        params=weights[case+"_w"],float(weights[case+"_b"])
        p[case]=predict(design(features,g,case),params)
    for name,case in EXTRA.items():
        p[name]=predict(design(features,g,case,donor_eval=True),
                        (weights[case+"_w"],float(weights[case+"_b"])))
    return p

def dependencies():
    import torch
    import TEXT_train_v27 as old
    return torch,old

def context():
    _,old=dependencies()
    require(old.v15.head()==HEAD and not subprocess.check_output(
        ["git","status","--porcelain","--untracked-files=no"],text=True).strip(),"Keep clean tracked V28 HEAD")
    require(os.environ.get("PYTHONHASHSEED")=="18" and os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8"
        and "CUDA_VISIBLE_DEVICES" not in os.environ,"Launch environment")
    require(sha256(PRIOR/"report.json")==V27_PIN,"V27 report changed")
    for n,h in HISTORY.items():
        require(sha256(ROOT/"audit_outputs"/n)==h,"Historical report changed: "+n)
    h=read(PRIOR/"report.json")
    require(h["status"]=="complete" and h["original_test_release"] is False
        and old.SEEDS==SEEDS and old.v15.BATCH==64,"Historical protocol")
    return h

def preserve_check():
    for name,h in V28_WEIGHTS.items():
        require(sha256(ROOT/"audit_outputs/v28_mosi_eaca_full_train/jobs"/name/"mae.pth")==h,
                "Historical V28 weight changed "+name)

def reference(job,history):
    _,old=dependencies()
    f,s=JOBS[job]; old.configure(f); root=PRIOR/f; bind=history["bindings"][f]
    for name,key in (("locked_manifest.json","manifest"),("training_lock.json","lock"),("release.json","release")):
        require(sha256(root/name)==bind[key],"V27 binding "+f+"/"+name)
    l=read(root/"locked_manifest.json")
    base=old.historical(l)
    expected=base["fold"] if f=="D" else read(Path(l["v26_prior"])/"locked_manifest.json")["fold"]
    require(sha256(root/"locked_manifest.json")==V27_MANIFEST_PINS[f] and l["git_commit"]==V27_HEAD
        and l["protocol"]==old.PROTOCOL and l["jobs"]==old.JOBS and l["rules"]==list(old.RULES)
        and l["epochs"]==old.EPOCHS and l["spec"]==old.SPEC and l["gate"]==old.GATE
        and l["v25_pins"]==old.v26.V25_PINS and l["v26_pins"]==old.V26_PINS
        and l["bert_hashes"]==base["bert_hashes"] and l["fold"]==expected,"Historical V27 manifest mismatch")
    require(sha256(l["data"])==l["data_sha256"]==old.v15.DATA_SHA,"Data changed")
    j="shared_pbr_"+s; d=root/"jobs"/j
    lock=read(root/"training_lock.json"); rel=read(root/"release.json")
    require(sha256(d/"training_report.json")==lock["reports"][j] and sha256(d/"replay.json")==rel["replays"][j]
        and sha256(d/"outer_report.json")==bind["outer_reports"][j],"V27 job binding "+job)
    r=read(d/"training_report.json"); b=r["best"]["single"]; q=read(d/"outer_report.json")["rules"]["single"]
    require(r["status"]=="complete" and r["config"]["variant"]=="shared_pbr" and r["config"]["seed"]==SEEDS[s]
        and r["config"]["manifest_sha256"]==bind["manifest"] and q["epoch"]==b["epoch"]
        and q["checkpoint_sha256"]==b["checkpoint_sha256"] and q["max_abs"]==0.,"V27 metadata")
    for n,h in r["files"].items(): require(sha256(d/n)==h,"Historical file changed "+job+"/"+n)
    require(sha256(d/"single.pth")==b["checkpoint_sha256"] and sha256(d/"single_outer.npz")==q["predictions_sha256"],
            "V27 checkpoint/Outer artifact changed")
    hold=cv_plan(np.asarray([i.split("$_$",1)[0] for i in l["fold"]["ids"]["fit"]]))
    meta=dict(choice=b,manifest_sha256=bind["manifest"],training_report_sha256=sha256(d/"training_report.json"),
        outer_sha256=q["predictions_sha256"],fold=l["fold"],fit_cv_counts=np.bincount(hold).tolist())
    return l,d,r,meta

def manifest_record():
    hist=context()
    refs={j:reference(j,hist)[3] for j in JOBS}
    require(not set(refs["D_s18a"]["fold"]["groups"]["outer"])&set(refs["E_s18a"]["fold"]["groups"]["outer"]),"Outer overlap")
    return dict(spec=SPEC,limitations=LIMITS,refs=refs,script_sha256=sha256(__file__),head=HEAD,
                history=HISTORY,v27_pin=V27_PIN)

def check_manifest():
    m=read(OUT/"locked_manifest.json")
    require(m["spec"]==SPEC and m["script_sha256"]==sha256(__file__) and m["head"]==HEAD,"Manifest changed")
    return m

def extract(model,x,y,ma,old,torch):
    # Hook only pre-cross projection outputs, never alter the forward value.
    observed={k:[] for k in FEATURES}; handles=[]
    def hook(k):
        def capture(module,args,out):
            require(isinstance(out,torch.Tensor) and out.ndim==3 and tuple(out.shape[1:])==(51,128),"Unexpected "+k+" shape")
            require(bool(torch.isfinite(out).all()),"Nonfinite "+k)
            v=torch.cat((out[:,0,:],out[:,1:,:].mean(1)),dim=1)
            observed[k].append(v.detach().cpu().numpy().copy())
        return capture
    try:
        for k,m in FEATURES.items():
            handles.append(getattr(model,m).register_forward_hook(hook(k)))
        with old.patch(model,"shared_pbr"):
            _,pred,_=old.tr.evaluate(model,x,y,ma,old.MetricsTop().getMetics("mosi"))
    finally:
        for h in handles: h.remove()
    features={k:np.concatenate(v,axis=0) for k,v in observed.items()}
    require(all(v.shape==(len(y),256) and np.isfinite(v).all() for v in features.values()),"Captured feature shape")
    return features,pred

def load_model(job,gpu):
    torch,old=dependencies(); m=check_manifest(); l,d,r,meta=reference(job,context())
    require(meta==m["refs"][job],"Job reference changed")
    f,s=JOBS[job]
    ma,full,ix,_=old.setup(l,s,gpu); h=old.det.lines(d/"epoch_trace.jsonl"); b=r["best"]["single"]
    require(len(h)==old.EPOCHS and b["epoch"]==int(np.argmin([e["metrics"]["MAE_exact"] for e in h]))+1,"Selection checkpoint")
    z=old.dual.load_npz(d/"selection_epochs.npz")
    require(old.det.array_hash(z["pred"][b["epoch"]-1])==h[b["epoch"]-1]["selection_sha256"],"Selection prediction hash")
    # Same flags as strict historical V33 replay; evaluation always no_grad.
    model=old.v25.load_weights(l,s,ma,d,r,h,"single").requires_grad_(True)
    state=old.det.full_state(model)
    require(state==h[b["epoch"]-1]["full_state"],"Initial tensor hash")
    return torch,old,l,d,b,ma,full,ix,model,state,z

def source_part(old,full,ix,l,part):
    x,y,ids,g=old.v15.subset(*full,ix[part])
    ids=np.asarray(ids,dtype=str); g=np.asarray(g,dtype=str)
    require(ids.tolist()==l["fold"]["ids"][part] and set(g)==set(l["fold"]["groups"][part])
        and len(y)==l["fold"]["counts"][part],"Split assignment")
    return x,y,ids,g

def feature_record(feats):
    out={}
    for k,v in feats.items():
        a=np.ascontiguousarray(v)
        h=hashlib.sha256()
        h.update((str(a.shape)+"|"+str(a.dtype)).encode()); h.update(a.tobytes())
        out[k]=dict(sha256=h.hexdigest(),shape=list(a.shape),dtype=str(a.dtype),
                    mean=float(a.mean()),std=float(a.std()))
    return out

def metric_map(old,y,preds):
    return {k:old.v15.both_metrics(v,y) for k,v in preds.items()}

def worker(job,gpu,stage):
    djob=OUT/"jobs"/job; require(not (djob/(stage+".json")).exists(),"Job already exists")
    if stage=="outer": selection_lock()
    torch,old,l,d,b,ma,full,ix,model,state,z=load_model(job,gpu)
    x,y,ids,g=source_part(old,full,ix,l,"selection")
    old.dual.paired(dict(ids=ids,groups=g,labels=y.numpy()),z)
    expected=z["pred"][b["epoch"]-1]
    if stage=="fit_selection":
        # Capture Selection in the same numerical pass used for the exact replay.
        selection_feats,native=extract(model,x,y,ma,old,torch)
        require(np.array_equal(native,expected),"Selection native replay failed")
        xf,yf,fi,fg=source_part(old,full,ix,l,"fit")
        require(not set(fg)&set(g),"Fit/Selection video overlap")
        feats,fit_native=extract(model,xf,yf,ma,old,torch)
        records,weights,oof,hold=fit_probes(feats,yf.numpy().astype(float),fg)
        save_npz(djob/"probe_weights.npz",**weights)
        save_npz(djob/"fit_oof.npz",labels=yf.numpy(),ids=fi,groups=fg,cv_fold=hold,
                 donor_perm=donor_perm(fg),native_in_sample=fit_native,**oof)
        preds=probe_predictions(selection_feats,g,weights)
        path=djob/"selection.npz"
        save_npz(path,labels=y.numpy(),ids=ids,groups=g,donor_perm=donor_perm(g),native=native,**preds)
        metas=dict(probes=records,weights_sha256=sha256(djob/"probe_weights.npz"),
                   fit_oof_sha256=sha256(djob/"fit_oof.npz"),cv_counts=np.bincount(hold).tolist(),
                   fit_features=feature_record(feats),selection_features=feature_record(selection_feats))
        metrics=metric_map(old,y.numpy(),dict(native=native,**preds))
        q=dict(stage=stage,job=job,checkpoint=b,manifest_sha256=sha256(OUT/"locked_manifest.json"),
               selection_sha256=sha256(path),metrics=metrics,**metas)
    else:
        # Recheck native Selection before any new Outer forward.
        with old.patch(model,"shared_pbr"):
            _,p,_=old.tr.evaluate(model,x,y,ma,old.MetricsTop().getMetics("mosi"))
        require(np.array_equal(p,expected),"Selection replay on Outer worker")
        x,y,ids,g=source_part(old,full,ix,l,"outer")
        historical=old.dual.load_npz(d/"single_outer.npz")
        old.dual.paired(dict(ids=ids,groups=g,labels=y.numpy()),historical)
        feats,native=extract(model,x,y,ma,old,torch)
        require(np.array_equal(native,historical["pred"]),"Historical Outer replay failed")
        locked=read(djob/"fit_selection.json")
        require(sha256(djob/"probe_weights.npz")==locked["weights_sha256"],"Probe weights changed")
        weights=load_npz(djob/"probe_weights.npz")
        preds=probe_predictions(feats,g,weights)
        path=djob/"outer.npz"
        save_npz(path,labels=y.numpy(),ids=ids,groups=g,donor_perm=donor_perm(g),native=native,**preds)
        q=dict(stage=stage,job=job,checkpoint=b,manifest_sha256=sha256(OUT/"locked_manifest.json"),
               outer_sha256=sha256(path),metrics=metric_map(old,y.numpy(),dict(native=native,**preds)),
               selection_lock_sha256=sha256(OUT/"selection_lock.json"),weights_sha256=locked["weights_sha256"],
               outer_features=feature_record(feats))
    require(old.det.full_state(model)==state,"Frozen model state changed")
    q.update(native_replay_max_abs=0.,state_unchanged=True,neural_optimizer_steps=0)
    atomic(djob/(stage+".json"),q)
    print("V38A_JOB_COMPLETE",stage,job,{k:round(m["MAE_exact"],6) for k,m in q["metrics"].items()},flush=True)
    del model,full; gc.collect(); torch.cuda.empty_cache()

def arrays(stage):
    _,old=dependencies(); m=check_manifest(); out={}
    reportstage="fit_selection" if stage=="selection" else "outer"
    for j in JOBS:
        d=OUT/"jobs"/j; q=read(d/(reportstage+".json")); p=d/(stage+".npz")
        require(q["stage"]==reportstage and q["job"]==j and q["checkpoint"]==m["refs"][j]["choice"]
            and q["manifest_sha256"]==sha256(OUT/"locked_manifest.json")
            and q[stage+"_sha256"]==sha256(p) and q["state_unchanged"] is True
            and q["native_replay_max_abs"]==0. and q["neural_optimizer_steps"]==0,"Stage binding "+j)
        if stage=="selection":
            require(q["weights_sha256"]==sha256(d/"probe_weights.npz") and q["fit_oof_sha256"]==sha256(d/"fit_oof.npz"),"Fit artifacts changed")
            zf=load_npz(d/"fit_oof.npz"); fold=m["refs"][j]["fold"]
            require(zf["ids"].tolist()==fold["ids"]["fit"] and np.array_equal(zf["cv_fold"],cv_plan(zf["groups"]))
                and np.array_equal(zf["donor_perm"],donor_perm(zf["groups"])),"OOF assignment changed")
            for k in CASES:
                require(np.isclose(np.mean(np.abs(zf[k]-zf["labels"])),q["probes"][k]["oof_mae"],rtol=0,atol=1e-12),"OOF score changed")
        else:
            require(q["selection_lock_sha256"]==sha256(OUT/"selection_lock.json")
                and q["weights_sha256"]==sha256(d/"probe_weights.npz"),"Outer lock changed")
        z=load_npz(p)
        require(set(z)=={"labels","ids","groups","donor_perm"}|set(ALL_CASES)
            and z["ids"].tolist()==m["refs"][j]["fold"]["ids"][stage]
            and np.array_equal(z["donor_perm"],donor_perm(z["groups"])),"Array assignment")
        require(metric_map(old,z["labels"],{k:z[k] for k in ALL_CASES})==q["metrics"],"Metrics changed")
        if stage=="outer":
            f,s=JOBS[j]; ref=PRIOR/f/"jobs"/("shared_pbr_"+s)/"single_outer.npz"
            require(sha256(ref)==m["refs"][j]["outer_sha256"],"Historical Outer changed")
            base=old.dual.load_npz(ref); old.dual.paired(base,z)
            require(np.array_equal(z["native"],base["pred"]),"Native changed")
        out[j]=z
    for f in FOLDS:
        for s in list(SEEDS)[1:]: old.dual.paired(out[f+"_s18a"],out[f+"_"+s])
    require(not set(out["D_s18a"]["groups"])&set(out["E_s18a"]["groups"]),"D/E overlap")
    return out

def video_interval(d, g, boundaries):
    # Seed-average sample effect first. Resample videos within each fold;
    # count weighting preserves the sample-weighted estimand.
    rng=np.random.default_rng(3801); num=np.zeros(2000); den=np.zeros(2000)
    start=0
    for end in boundaries:
        x=d[start:end]; gs=g[start:end]; names,idx,cnt=np.unique(gs,return_inverse=True,return_counts=True)
        sums=np.bincount(idx,weights=x); draws=rng.integers(len(names),size=(2000,len(names)))
        num+=sums[draws].sum(1); den+=cnt[draws].sum(1); start=end
    require(start==len(d),"Bootstrap boundaries")
    return [float(v) for v in np.quantile(num/den,[.025,.975])]

def summarize(a,folds):
    _,old=dependencies()
    zz=[{k:np.concatenate([a[f+"_"+s][k] for f in folds]) for k in ("labels","groups")+ALL_CASES} for s in SEEDS]
    y=zz[0]["labels"]
    require(all(np.array_equal(z["labels"],y) for z in zz),"Seed labels")
    masks=dict(all=np.ones(len(y),bool),negative=y<0,positive=y>0,neutral=y==0,
        strong_negative=y<-2,strong_positive=y>2,weak_negative=(y<0)&(y>=-1),
        weak_positive=(y>0)&(y<=1),mid_negative=(y>=-2)&(y<-1),mid_positive=(y>1)&(y<=2))
    metrics={}; regions={}
    for k in ALL_CASES:
        m=[old.v15.both_metrics(z[k],y) for z in zz]
        metrics[k]={n:float(np.mean([r[n] for r in m])) for n in m[0]}
        regions[k]={name:dict(n=int(mask.sum()),mae=float(np.mean([abs(z[k][mask]-y[mask]).mean() for z in zz])),
            bias=float(np.mean([(z[k][mask]-y[mask]).mean() for z in zz]))) for name,mask in masks.items() if mask.any()}
    comparisons={}
    for name,(b,k) in {**PRIMARY,"audio_same_head":("TAE_eval_donor","TAE"),
                       "full_same_head":("TAVQE_eval_donor","TAVQE")}.items():
        diffs=[abs(z[b].astype(float)-y)-abs(z[k].astype(float)-y) for z in zz]
        gains=[float(d.mean()) for d in diffs]
        comparisons[name]=dict(base=b,matched=k,mae_gain=float(np.mean(gains)),per_seed_mae_gain=gains,
            positive_seeds=sum(g>0 for g in gains),
            ci95_video_bootstrap=video_interval(np.mean(diffs,axis=0),zz[0]["groups"],
                np.cumsum([len(a[f+"_s18a"]["labels"]) for f in folds])),
            subgroup={n:dict(n=int(mask.sum()),mae_gain=float(np.mean([d[mask].mean() for d in diffs])))
                      for n,mask in masks.items() if mask.any()},
            metric_gains={n:(metrics[b][n]-metrics[k][n] if n.startswith("MAE") else metrics[k][n]-metrics[b][n])
                          for n in metrics[k]})
    return dict(metrics=metrics,regions=regions,comparisons=comparisons)

def report_for(a):
    return dict(pooled=summarize(a,FOLDS),folds={f:summarize(a,(f,)) for f in FOLDS})

def screen(sel,outer):
    p=outer["pooled"]["comparisons"]; s=sel["pooled"]["comparisons"]; checks={}
    for name in PRIMARY:
        checks[name+"_selection"]=s[name]["mae_gain"]>GATE["selection_pooled_min"]
        checks[name+"_outer_pooled"]=p[name]["mae_gain"]>=GATE["outer_pooled_min"]
        checks[name+"_outer_folds"]=all(outer["folds"][f]["comparisons"][name]["mae_gain"]>0. for f in FOLDS)
        checks[name+"_outer_seeds"]=p[name]["positive_seeds"]>=GATE["min_pooled_positive_seeds"]
    checks["strong_negative_full_increment"]=all(
        outer["folds"][f]["comparisons"]["full_increment"]["subgroup"].get("strong_negative",{}).get("mae_gain",-1)>0.
        for f in FOLDS)
    checks["matched_same_head"]=p["full_same_head"]["mae_gain"]>GATE["matched_same_head_outer_min"]
    # The probe is not a replacement for native TEXT. Require added audio explanation
    # not to materially damage binary metrics relative to the full no-audio-clue probe.
    metric_gains=p["full_increment"]["metric_gains"]
    checks["full_increment_binary_guard"]=all(metric_gains[k]>=-GATE["max_pooled_binary_drop"]-1e-12
        for k in ("Has0_acc_2","Has0_F1_score","Non0_acc_2","Non0_F1_score"))
    checks["full_increment_corr_guard"]=metric_gains["Corr"]>=-GATE["max_pooled_corr_drop"]-1e-12
    return dict(passed=all(checks.values()),checks=checks)

def lock_record():
    a=arrays("selection")
    return dict(manifest_sha256=sha256(OUT/"locked_manifest.json"),
                reports={j:sha256(OUT/"jobs"/j/"fit_selection.json") for j in JOBS},
                weights={j:sha256(OUT/"jobs"/j/"probe_weights.npz") for j in JOBS},
                selection_summary=report_for(a),policy="All cases fixed; no selection of candidate; one diagnostic Outer pass.")

def selection_lock():
    q=read(OUT/"selection_lock.json")
    require(q["manifest_sha256"]==sha256(OUT/"locked_manifest.json")
            and set(q["reports"])==set(q["weights"])==set(JOBS),"Selection lock mismatch")
    for j in JOBS:
        d=OUT/"jobs"/j
        r=read(d/"fit_selection.json")
        require(q["reports"][j]==sha256(d/"fit_selection.json")
            and q["weights"][j]==sha256(d/"probe_weights.npz")==r["weights_sha256"]
            and r["selection_sha256"]==sha256(d/"selection.npz")
            and r["fit_oof_sha256"]==sha256(d/"fit_oof.npz"),"Selection artifacts changed "+j)
    return q

def merge():
    locked=selection_lock()
    require(locked==lock_record(),"Selection lock replay")
    out=report_for(arrays("outer")); score=screen(locked["selection_summary"],out)
    decision="V38A_EVIDENCE_PASS_FOLLOWUP_V38B_ONLY" if score["passed"] else "STOP_SAFE_V38A_EVIDENCE_NOT_CONFIRMED"
    atomic(OUT/"report.json",dict(status="complete",decision=decision,spec=SPEC,limitations=LIMITS,
        manifest_sha256=sha256(OUT/"locked_manifest.json"),selection_lock_sha256=sha256(OUT/"selection_lock.json"),
        selection=locked["selection_summary"],outer=out,screen=score,
        outer_reports={j:sha256(OUT/"jobs"/j/"outer.json") for j in JOBS},
        original_valid_access=False,original_test_release=False,neural_optimizer_steps=0))
    print(decision,score,flush=True)
    for name,q in out["pooled"]["comparisons"].items(): print("V38A_OUTER",name,q["mae_gain"],flush=True)
    print("V38A_COMPLETE",flush=True)

def self_test():
    # No torch or TEXT dependencies needed for this mathematical test.
    from sklearn.linear_model import Ridge
    rng=np.random.default_rng(38)
    for n,d in ((50,8),(20,32)):
        x=rng.normal(size=(n,d)); x[:,0]=1.; y=rng.normal(size=n); alpha=.1
        mu=x.mean(0); s=x.std(0); s[s<1e-8]=1.
        ref=Ridge(alpha=n*alpha).fit((x-mu)/s,y).predict((x-mu)/s)
        require(np.allclose(predict(x,ridge_path(x,y,(alpha,))[0]),ref,atol=1e-9),"Ridge reference parity")
    g=np.repeat(np.arange(20),8).astype(str); p=donor_perm(g); cv_plan(g)
    require(np.all(g[p]!=g),"Donor self-test")
    feats={k:rng.normal(size=(len(g),4)) for k in FEATURES}
    y=2*feats["E"][:,0]+.1*rng.normal(size=len(g))
    records,w,oof,hold=fit_probes(feats,y,g)
    require(records["TAE"]["oof_mae"]<records["TA"]["oof_mae"]*.3
            and records["TAE"]["oof_mae"]<records["TAX"]["oof_mae"]*.3,"Synthetic incremental signal")
    preds=probe_predictions(feats,g,w)
    require(np.mean(abs(preds["TAE"]-y))<np.mean(abs(preds["TAE_eval_donor"]-y)),"Same-head donor test")
    require(all(len(set(hold[g==k]))==1 for k in set(g)),"Video overlap test")
    require(video_interval(np.ones(len(g)),g,[len(g)])==[1.,1.],"Bootstrap constant-effect test")
    try: donor_perm(np.asarray(["a","a","a","b"]))
    except RuntimeError: pass
    else: raise RuntimeError("Infeasible donor accepted")
    print("V38A_CPU_SELF_TEST_PASS",flush=True)

def phase(stage,gpus):
    js=list(JOBS)
    for start in range(0,len(js),len(gpus)):
        ps=[]
        for job,gpu in zip(js[start:start+len(gpus)],gpus):
            p=LOG/(stage+"_"+job+".log")
            with p.open("w") as f:
                proc=subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),stage,"--job",job,"--device",str(gpu)],
                                      stdout=f,stderr=subprocess.STDOUT)
            ps.append((proc,p)); print("START",stage,job,"GPU",gpu,flush=True)
        bad=[p for proc,p in ps if proc.wait()!=0]
        for p in bad: print("FAILED",p,"\n"+"\n".join(p.read_text(errors="replace").splitlines()[-70:]),flush=True)
        require(not bad,"STOP_SAFE_V38A_PHASE_FAILED "+stage)

def pack(path):
    tmp=Path(str(path)+".tmp"); require(not path.exists() and not tmp.exists(),"Archive exists")
    with tarfile.open(tmp,"w:gz") as t:
        for d in (OUT,LOG):
            if d.exists(): t.add(d,arcname=str(d.relative_to(ROOT)),filter=lambda i:None if i.name.endswith((".pth",".tmp")) else i)
        t.add(Path(__file__),arcname=Path(__file__).name)
    with tarfile.open(tmp,"r:gz") as t:
        if path==ARCHIVE: require(str((OUT/"report.json").relative_to(ROOT)) in t.getnames(),"Archive missing report")
    tmp.rename(path)

def run(gpus):
    self_test(); torch,_=dependencies()
    require(torch.cuda.is_available() and len(gpus)>0 and len(set(gpus))==len(gpus)
            and all(0<=i<torch.cuda.device_count() for i in gpus),"GPU list")
    require(not any(p.exists() for p in (OUT,LOG,ARCHIVE,Path(str(ARCHIVE)+".tmp"))),"Existing output; preserve it")
    preserve_check(); l=manifest_record()
    OUT.mkdir(parents=True); LOG.mkdir(parents=True)
    for j in JOBS: (OUT/"jobs"/j).mkdir(parents=True)
    try:
        atomic(OUT/"locked_manifest.json",l)
        phase("fit_selection",gpus); atomic(OUT/"selection_lock.json",lock_record())
        print("V38A_SELECTION_LOCK_COMPLETE",flush=True)
        phase("outer",gpus); merge(); preserve_check()
        pack(ARCHIVE); print("V38A_ARCHIVE_CHECK_PASS",ARCHIVE,flush=True)
    except Exception:
        p=ROOT/("TEXT_v38a_failed_"+time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid())+".tar.gz")
        try: pack(p); print("Failure archive",p,flush=True)
        except Exception as e: print("Failure archive error",e,flush=True)
        raise

def main():
    os.chdir(ROOT)
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test"); sub.add_parser("preflight")
    q=sub.add_parser("run"); q.add_argument("--gpus",default="1,2,3")
    for stage in ("fit_selection","outer"):
        q=sub.add_parser(stage); q.add_argument("--job",choices=JOBS,required=True); q.add_argument("--device",type=int,required=True)
    a=p.parse_args()
    if a.mode=="self-test": self_test()
    elif a.mode=="preflight":
        self_test(); preserve_check(); l=manifest_record()
        print("V38A_PREFLIGHT_PASS",{j:dict(epoch=v["choice"]["epoch"],cv_counts=v["fit_cv_counts"]) for j,v in l["refs"].items()},flush=True)
    elif a.mode=="run": run([int(x) for x in a.gpus.split(",")])
    else: worker(a.job,a.device,a.mode)
if __name__=="__main__": main()

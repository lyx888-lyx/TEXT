"""V58C frozen-expert utility-signal / PFC feasibility probe.
No new expert training. Selection-router group cross-fitting only, not full expert OOF.
D/E Outer used once after the complete router/calibration lock. No official Valid/Test.
"""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k]="1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse, importlib.util, json, math, subprocess, sys, time, tarfile
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parent
PILOT=ROOT/"audit_outputs/v58b_20261221_143819_1770122"
HELPER_SHA="1e3a5b98ac7a95d5e0db55fe1a2ff3bfcc986948c4a2625e52a0dd0f107e6efc"
FOLDS=("D","E")
PARTS=("selection","outer")
K=8
SEED=18
VARIANTS=("prediction_only","prediction_mc")
PRIMARY="prediction_mc"
GATE=dict(outer_gain=.005,each_fold_gain=0.,better_fixed_cal=.002,
    auc=.55,each_fold_auc=.50,non0_acc_nondecrease=True,has0_acc_nondecrease=True,
    corr_max_drop=.002,acc7_acc5_max_drop=.01)
SPEC=dict(protocol="V58C frozen specialist MC dropout and relative-utility pilot",
    seed=SEED,gpu=3,draws=K,
    note="MC-dropout variability is a stochastic sensitivity proxy, not UAER deep-ensemble or aleatoric variance",
    features=dict(prediction_only=["anchor","raw","abs_anchor","abs_raw","abs_gap","positive_sign_conflict"],
        prediction_mc=["prediction_only","anchor_std","anchor_mc_offset","anchor_flip_fraction","raw_std","raw_mc_offset","raw_flip_fraction"]),
    target="hard relative MAE win per sample, excluding ties <=1e-4; no use of label at inference",
    logistic="fixed L2 C=0.1, no class weighting, standardization fit on training groups only",
    pfc="positive slope grid [1,.5,2], bias [0,-1,-2,-3,-4,1], scale [1,.97,1.03], min MAE from router group-OOF predictions",
    fixed_cal="same scale grid and constant raw weight [0,.1,.25,.5,.75,1]",
    selection="nested group CV of router+PFC inside each cached Selection; final fit on all Selection, calibrate using group-OOF preference",
    expert_oof=False,original_valid_access=False,original_test_access=False,gate=GATE,
    limits=["Selection was used for historical expert checkpoint selection; it is out-of-fit but not strict expert OOF.",
        "D/E were repeatedly inspected development groups; Outer is only an exploratory held-out router score, not independent generalization.",
        "MC dropout only enables existing nn.Dropout modules, while fixed MoE inference routing remains deterministic.",
        "Fit and PFC locked before Outer scoring; compare primary to prediction-only, fixed calibration, anchored historical controls.",
        "Passing permits consideration of fresh expert-level OOF; no automatic Test, no three-seed claim."])

def req(ok,msg):
    if not ok:raise RuntimeError(msg)

def helper():
    import hashlib
    path=Path(os.environ["V58C_V58B_SOURCE"]).resolve()
    req(path.parent==ROOT and hashlib.sha256(path.read_bytes()).hexdigest()==HELPER_SHA,"V58B helper hash")
    s=importlib.util.spec_from_file_location("_v58b_pinned",path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
    return m

def binding(b):
    b.check_runtime(); m=b.load_manifest(PILOT); r=b.read(PILOT/"report.json")
    req(r["status"]=="complete" and r["decision"]=="V58B_COMPLEMENTARITY_PILOT_PASS" and
        r["test_release"] is False and all(r["checks"].values()),"V58B not passed")
    req(b.read(PILOT/"release.json")==b.release_record(PILOT),"V58B release mismatch")
    jobs={}
    for f in FOLDS:
        l,refs=b.history(f);req(refs==m["refs"][f],"Historical references")
        tr=b.verify_training(PILOT,f);d=PILOT/"jobs"/f; o=b.read(d/"outer_report.json")
        req(o["release_sha"]==b.sha(PILOT/"release.json") and o["max_abs"]==0. and
            o["training_sha"]==b.sha(d/"training_report.json"),"Raw Outer binding")
        b.binding(d/"single_outer.npz",o["prediction_sha"])
        jobs[f]=dict(raw_report=b.sha(d/"training_report.json"),raw_outer=o["prediction_sha"],
                    raw_weight=tr["files"]["single.pth"],raw_epoch=tr["best"]["epoch"],refs=refs)
    return dict(spec=SPEC,script_sha=b.sha(__file__),pilot_report=b.sha(PILOT/"report.json"),
        pilot_manifest=b.sha(PILOT/"locked_manifest.json"),pilot_release=b.sha(PILOT/"release.json"),jobs=jobs)

def lock(b,out):
    m=b.read(out/"locked_manifest.json");req(m["spec"]==SPEC and m["script_sha"]==b.sha(__file__),"Manifest")
    return m

def pred_arrays(b,f,part):
    l,r=b.history(f);a=b.cached(l,r,part);d=PILOT/"jobs"/f
    if part=="selection":
        tr=b.verify_training(PILOT,f);z=b.npz(d/"selection_epochs.npz");z["pred"]=z["pred"][tr["best"]["epoch"]-1]
    else:
        o=b.read(d/"outer_report.json");b.binding(d/"single_outer.npz",o["prediction_sha"]);z=b.npz(d/"single_outer.npz")
    b.array_check(z,l,part);b.pair(a["shared_pbr"],z);a["raw"]=z
    return l,a

@contextmanager
def mc_dropout(model,torch):
    model.eval()
    mods=[m for m in model.modules() if isinstance(m,(torch.nn.Dropout,torch.nn.Dropout1d,torch.nn.Dropout2d,torch.nn.Dropout3d)) and m.p>0]
    req(len(mods)>0,"No active dropout modules")
    try:
        for m in mods:m.train(True)
        yield len(mods)
    finally:
        model.eval()

def summarize_draws(p,draws):
    z=np.asarray(draws,dtype=np.float64);p=np.asarray(p,dtype=np.float64)
    req(z.shape==(K,len(p)) and np.isfinite(z).all(),"Draw shape")
    std=z.std(0,ddof=1);offset=z.mean(0)-p;flip=((z>0)!=(p[None,:]>0)).mean(0)
    req(float(std.mean())>0.,"MC dropout did not perturb predictions")
    return np.column_stack([std,offset,flip])

def sample_mc(b,torch,model,part,f,p,predict_fn):
    draws=[];first_seed=SEED*100000+(0 if f=="D" else 10000)+(0 if part=="selection" else 1000)
    for i in range(K):
        b.seed(torch,first_seed+i)
        with mc_dropout(model,torch) as count:q=predict_fn()
        req(q.shape==p.shape and np.isfinite(q).all(),"MC output")
        if i==0 and part=="selection":
            b.seed(torch,first_seed+i)
            with mc_dropout(model,torch):q2=predict_fn()
            req(np.array_equal(q,q2),"MC deterministic replay failed")
        draws.append(q)
    feats=summarize_draws(p,draws)
    print("MC",f,part,"dropout_modules",count,"mean_std",float(feats[:,0].mean()),
          "mean_flip",float(feats[:,2].mean()),flush=True)
    return feats

def extract(b,out,f):
    m=lock(b,out);l,refs=b.history(f);req(refs==m["jobs"][f]["refs"],"History mismatch")
    b.verify_inputs(l);cat=b.catalog(l)
    torch,device=b.gpu_setup(); d=out/f;d.mkdir(exist_ok=False)
    arrays={part:pred_arrays(b,f,part)[1] for part in PARTS}
    # 1. Raw expert, independently loaded from its locked checkpoint.
    model,opt=b.build(torch,device,l);del opt
    pth=PILOT/"jobs"/f/"single.pth";b.binding(pth,m["jobs"][f]["raw_weight"])
    ck=torch.load(pth,map_location="cpu",weights_only=True)
    req(ck["epoch"]==m["jobs"][f]["raw_epoch"],"Raw epoch")
    model.load_state_dict(ck["state_dict"],strict=True);del ck
    raw_mc={}
    for part in PARTS:
        x,y,i,g=b.subset(cat,l,part);z=arrays[part]["raw"];b.pair(dict(labels=y,ids=i,groups=g),z)
        p=b.predict(torch,device,model,x)
        req(np.array_equal(p,z["pred"]),"Raw exact replay failed "+part)
        def raw_predict():
            ans=[]
            with torch.no_grad():
                for j in range(0,len(x),b.BATCH):
                    batch=torch.as_tensor(x[j:j+b.BATCH],dtype=torch.long,device=device)
                    ans.append(model(batch).detach().cpu().numpy().copy())
            return np.concatenate(ans)
        raw_mc[part]=sample_mc(b,torch,model,part,f,p,raw_predict)
    del model,cat
    import gc
    gc.collect();torch.cuda.empty_cache()
    # 2. Full historical EACA expert, preserve exact historical evaluation route.
    import TEXT_train_v27 as old
    old.configure(f)
    # V58B deliberately disables cuDNN TF32. The archived EACA protocol may
    # use a different flag. Restore its recorded value before strict setup;
    # do NOT skip the historical environment comparison or exact replay.
    ref_env = b.read(Path(l["prior"])/"jobs"/"s18a"/"environment.json")
    historical_tf32 = ref_env["tf32_cudnn"]
    req(type(historical_tf32) is bool, "Invalid historical cuDNN TF32 flag")
    previous_tf32 = bool(torch.backends.cudnn.allow_tf32)
    torch.backends.cudnn.allow_tf32 = historical_tf32
    req(torch.backends.cudnn.allow_tf32 == historical_tf32, "Cannot restore historical cuDNN TF32")
    print("V58C_RESTORE_HISTORICAL_CUDNN_TF32",f,previous_tf32,"->",historical_tf32,flush=True)
    ma,full,ix,_=old.setup(l,"s18a",b.GPU)
    w=b.HIST/f/"jobs/shared_pbr_s18a";r=b.read(w/"training_report.json");h=old.det.lines(w/"epoch_trace.jsonl")
    model=old.v25.load_weights(l,"s18a",ma,w,r,h,"single").requires_grad_(True)
    initial_state=old.det.full_state(model)
    for part in PARTS:
        x,y,i,g=old.v15.subset(*full,ix[part]);z=arrays[part]["shared_pbr"];b.pair(dict(labels=y.numpy(),ids=i,groups=g),z)
        with old.patch(model,"shared_pbr"):
            _,p,_=old.tr.evaluate(model,x,y,ma,old.MetricsTop().getMetics("mosi"))
            req(np.array_equal(p,z["pred"]),"EACA exact replay failed "+part)
            def native_predict():
                ans=[]
                with old.tr.validation_routing(model),torch.no_grad():
                    for j in range(0,len(y),ma.batch_size):
                        ids=np.arange(j,min(j+ma.batch_size,len(y)))
                        bb,_=old.tr.make_batch(x,y,ids,ma.device_obj)
                        ans.append(model(**bb).reshape(-1).detach().cpu().numpy().copy())
                return np.concatenate(ans)
            amc=sample_mc(b,torch,model,part,f,p,native_predict)
        a=arrays[part]
        b.save_npz(d/f"{part}.npz",anchor=a["shared_pbr"]["pred"],raw=a["raw"]["pred"],
            labels=z["labels"],ids=z["ids"],groups=z["groups"],anchor_mc=amc,raw_mc=raw_mc[part])
        print("V58C_FEATURES",f,part,len(p),flush=True)
    req(old.det.full_state(model)==initial_state,"Historical weights changed in memory")
    b.atomic(d/"features.json",dict(manifest=b.sha(out/"locked_manifest.json"),files={p:b.sha(d/f"{p}.npz") for p in PARTS},
        exact_native_replay=True,exact_raw_replay=True,draws=K))
    print("V58C_EXTRACT_PASS",f,flush=True)

def data(b,out,f,part):
    d=out/f; rec=b.read(d/"features.json")
    req(rec["manifest"]==b.sha(out/"locked_manifest.json") and rec["draws"]==K and rec["exact_native_replay"] and rec["exact_raw_replay"],"Feature manifest")
    b.binding(d/f"{part}.npz",rec["files"][part])
    z=b.npz(d/f"{part}.npz");l,a=pred_arrays(b,f,part)
    b.pair(z,a["raw"]);req(np.array_equal(z["raw"],a["raw"]["pred"]) and np.array_equal(z["anchor"],a["shared_pbr"]["pred"]),"Prediction mismatch")
    for name in ("raw_mc","anchor_mc"):req(z[name].shape==(len(z["raw"]),3) and np.isfinite(z[name]).all(),"MC feature shape")
    return z

def features(z,mode):
    p,q=z["anchor"].astype(float),z["raw"].astype(float)
    x=np.column_stack((p,q,np.abs(p),np.abs(q),np.abs(q-p),(p>0)!=(q>0)))
    if mode=="prediction_mc":x=np.column_stack((x,z["anchor_mc"],z["raw_mc"]))
    return x

def utility(z):
    y=z["labels"].astype(float)
    delta=np.abs(z["anchor"]-y)-np.abs(z["raw"]-y)
    return (delta>0).astype(int),np.abs(delta)>1e-4

def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-40,40)))

def fit_router(x,y,decisive):
    xx=x[decisive]; yy=y[decisive]
    req(len(np.unique(yy))==2,"Insufficient utility classes")
    mu=xx.mean(0);sd=xx.std(0);sd=np.where(sd>1e-8,sd,1.)
    model=LogisticRegression(C=.1,solver="lbfgs",max_iter=1000,random_state=SEED)
    model.fit((xx-mu)/sd,yy)
    req(int(model.n_iter_[0])<1000,"Router not converged")
    return dict(mean=mu.tolist(),std=sd.tolist(),coef=model.coef_[0].tolist(),intercept=float(model.intercept_[0]))

def prefer(model,x):
    return sigmoid((x-np.asarray(model["mean"]))/np.asarray(model["std"])@np.asarray(model["coef"])+model["intercept"])

def group_splits(groups,k):
    req(len(set(groups))>=k,"Not enough groups")
    for t,v in GroupKFold(k).split(np.zeros(len(groups)),groups=groups):
        req(not set(groups[t])&set(groups[v]),"OOF group overlap")
        yield t,v

def crossfit(x,y,decisive,groups,k):
    p=np.full(len(y),np.nan)
    for t,v in group_splits(groups,k):
        p[v]=prefer(fit_router(x[t],y[t],decisive[t]),x[v])
    req(np.isfinite(p).all(),"OOF preference coverage")
    return p

def fusion(p,q,pref,c):
    if c["kind"]=="fixed":w=np.full(len(p),c["weight"])
    else:
        v=np.clip(pref,1e-6,1-1e-6);w=sigmoid(c["a"]*np.log(v/(1-v))+c["b"])
    return c["s"]*((1-w)*p+w*q),w

def calibration(p,q,y,pref=None):
    opts=[]
    for s in (1.,.97,1.03):
        if pref is None:
            for w in (0.,.1,.25,.5,.75,1.):opts.append(dict(kind="fixed",weight=w,s=s))
        else:
            for a in (1.,.5,2.):
                for b in (0.,-1.,-2.,-3.,-4.,1.):opts.append(dict(kind="pfc",a=a,b=b,s=s))
    return min(opts,key=lambda c:float(np.abs(fusion(p,q,pref,c)[0]-y).mean()))

def fit_fold(b,out,f):
    z=data(b,out,f,"selection");groups=z["groups"];p,q,y=(z[k].astype(float) for k in ("anchor","raw","labels"))
    u,valid=utility(z)
    req(len(set(groups))>=4,"Selection group count")
    scores={k:np.full(len(y),np.nan) for k in (*VARIANTS,"fixed_cal")}
    prefs={k:np.full(len(y),np.nan) for k in VARIANTS}
    weights={k:np.full(len(y),np.nan) for k in scores}
    # Nested router-only group CV: outer holdout group excluded by both preference fit and PFC.
    for t,v in group_splits(groups,4):
        const=calibration(p[t],q[t],y[t])
        scores["fixed_cal"][v],weights["fixed_cal"][v]=fusion(p[v],q[v],None,const)
        for name in VARIANTS:
            x=features(z,name);inner=crossfit(x[t],u[t],valid[t],groups[t],3)
            c=calibration(p[t],q[t],y[t],inner)
            pref=prefer(fit_router(x[t],u[t],valid[t]),x[v]);prefs[name][v]=pref
            scores[name][v],weights[name][v]=fusion(p[v],q[v],pref,c)
    models={}
    for name in VARIANTS:
        x=features(z,name);oof=crossfit(x,u,valid,groups,4)
        models[name]=dict(router=fit_router(x,u,valid),calibration=calibration(p,q,y,oof))
    models["fixed_cal"]=dict(calibration=calibration(p,q,y))
    req(all(np.isfinite(v).all() for v in (*scores.values(),*prefs.values(),*weights.values())),"Nested coverage")
    d=out/f
    b.atomic(d/"fit.json",dict(manifest=b.sha(out/"locked_manifest.json"),selection_sha=b.sha(d/"selection.npz"),
                              feature_sha=b.sha(d/"features.json"),models=models))
    b.save_npz(d/"selection_oof.npz",ids=z["ids"],groups=groups,labels=z["labels"],
        **scores,**{k+"_pref":v for k,v in prefs.items()},**{k+"_weight":v for k,v in weights.items()})
    print("V58C_FIT_LOCK_READY",f,models,flush=True)

def lock_fits(b,out):
    return dict(manifest=b.sha(out/"locked_manifest.json"),fits={f:{n:b.sha(out/f/n) for n in ("fit.json","selection_oof.npz","features.json")} for f in FOLDS})

def evaluate_fold(b,out,f):
    req(b.read(out/"fit_lock.json")==lock_fits(b,out),"Fit lock changed")
    z=data(b,out,f,"outer");m=b.read(out/f/"fit.json");req(m["feature_sha"]==b.sha(out/f/"features.json") and
        m["selection_sha"]==b.sha(out/f/"selection.npz"),"Fit binding")
    p,q=(z[k].astype(float) for k in ("anchor","raw"))
    a=dict(ids=z["ids"],groups=z["groups"],labels=z["labels"])
    for name in (*VARIANTS,"fixed_cal"):
        pref=prefer(m["models"][name]["router"],features(z,name)) if name in VARIANTS else None
        pred,w=fusion(p,q,pref,m["models"][name]["calibration"])
        a[name]=pred;a[name+"_weight"]=w
        if pref is not None:a[name+"_pref"]=pref
    b.save_npz(out/f/"outer_scored.npz",**a)
    print("V58C_SCORE",f,flush=True)

def auroc(z,a,name):
    u,valid=utility(z);return float(roc_auc_score(u[valid],a[name+"_pref"][valid]))

def details(y,p,q,w):
    nz=y!=0;before=nz&((p>0)!=(y>0));after=nz&((q>0)!=(y>0))
    return dict(mean_weight=float(w.mean()),weight_std=float(w.std()),fixed=int((before&~after).sum()),
        introduced=int((~before&after).sum()),sign_changes=int((nz&((p>0)!=(q>0))).sum()))

def summary(b,out):
    from TEXT_train_v15 import both_metrics
    req(b.read(out/"fit_lock.json")==lock_fits(b,out),"Fit lock changed")
    result={}; lines=["=== V58C_RESULT_BEGIN ===",f"RUN {out} SEED18 DIAGNOSTIC_ROUTER_ONLY TEST_RELEASE=False",
        "METRICS MAE Corr Acc7 Acc5 Has0Acc Has0F1 Non0Acc Non0F1 (classification %)"]
    def fmt(m):return " ".join(f"{m[k]:.6f}" if i==0 else f"{m[k]:.5f}" if i==1 else f"{100*m[k]:.2f}" for i,k in enumerate(b.METRICS))
    keys=("base","shared","base_pbr","shared_pbr","raw","fixed_mean","fixed_cal",*VARIANTS)
    for part in PARTS:
        result[part]={};zz=[];aa=[];vv=[]
        for f in FOLDS:
            z=data(b,out,f,part);l,hist=pred_arrays(b,f,part)
            a=b.npz(out/f/("selection_oof.npz" if part=="selection" else "outer_scored.npz"))
            b.pair(z,a)
            p={k:hist[k]["pred"] for k in b.CONTROLS};p.update(raw=z["raw"],fixed_mean=(z["raw"]+z["anchor"])*.5)
            p.update({k:a[k] for k in (*VARIANTS,"fixed_cal")})
            zz.append(z);aa.append(a);vv.append(p)
        for idx,f in enumerate((*FOLDS,"pooled")):
            if f=="pooled":
                z={k:np.concatenate([v[k] for v in zz]) for k in zz[0]};a={k:np.concatenate([v[k] for v in aa]) for k in aa[0]};p={k:np.concatenate([v[k] for v in vv]) for k in keys}
                req(len(set(z["ids"]))==len(z["ids"]),"Pooled IDs overlap")
            else:z,a,p=zz[idx],aa[idx],vv[idx]
            y=z["labels"]; metrics={k:both_metrics(v,y) for k,v in p.items()}
            auc={k:auroc(z,a,k) for k in VARIANTS}
            diagnostics={k:details(y,z["anchor"],p[k],a[k+"_weight"]) for k in (*VARIANTS,"fixed_cal")}
            result[part][f]=dict(metrics=metrics,auroc=auc,diagnostics=diagnostics)
            lines.append(f"SPLIT {part} {f}")
            for k in keys:lines.append(f"ARM {k} {fmt(metrics[k])}")
            lines.append("UTILITY_AUROC "+str(auc))
            lines.append("DIAGNOSTIC "+json.dumps(diagnostics,separators=(",",":")))
    o=result["outer"];mm=o["pooled"]["metrics"];anchor=mm["shared_pbr"];cand=mm[PRIMARY]
    checks=dict(outer_mae_gain=anchor["MAE_exact"]-cand["MAE_exact"]>=GATE["outer_gain"],
        both_outer_positive=all(o[f]["metrics"]["shared_pbr"]["MAE_exact"]>o[f]["metrics"][PRIMARY]["MAE_exact"] for f in FOLDS),
        beats_fixed_cal=mm["fixed_cal"]["MAE_exact"]-cand["MAE_exact"]>=GATE["better_fixed_cal"],
        better_base=cand["MAE_exact"]<mm["base"]["MAE_exact"],
        utility_auc=o["pooled"]["auroc"][PRIMARY]>=GATE["auc"] and all(o[f]["auroc"][PRIMARY]>=GATE["each_fold_auc"] for f in FOLDS),
        better_prediction_only_auc=o["pooled"]["auroc"][PRIMARY]>o["pooled"]["auroc"]["prediction_only"],
        binary_nondecrease=all(cand[k]>=anchor[k] for k in b.METRICS[4:]),
        corr_and_ordinal_preserved=cand["Corr"]>=anchor["Corr"]-GATE["corr_max_drop"] and all(cand[k]>=anchor[k]-GATE["acc7_acc5_max_drop"] for k in ("Mult_acc_7","Mult_acc_5")))
    decision="V58C_UTILITY_PILOT_PASS" if all(checks.values()) else "STOP_SAFE_V58C_UTILITY_SCREEN_FAILED"
    lines.insert(2,"DECISION "+decision+" CHECKS "+str(checks))
    for f in FOLDS:
        m=b.read(out/f/"fit.json");lines.append("CALIBRATION "+f+" "+str({k:v["calibration"] for k,v in m["models"].items()}))
    lines.append("=== V58C_RESULT_END ===")
    b.atomic(out/"report.json",dict(status="complete",decision=decision,checks=checks,result=result,spec=SPEC,test_release=False))
    (out/"terminal_result.txt").write_text("\n".join(lines)+"\n"); print("\n".join(lines),flush=True)

def self_test():
    rg=np.random.default_rng(18);g=np.repeat(np.arange(8),12);n=len(g);x=rg.normal(size=(n,3));y=(x[:,0]+.1*rg.normal(size=n)>0).astype(int);valid=np.ones(n,bool)
    p=crossfit(x,y,valid,g,4);req(roc_auc_score(y,p)>.8,"Synthetic relative utility")
    p1=np.zeros(n);p2=np.ones(n);labels=y.astype(float);c=calibration(p1,p2,labels,p)
    f,w=fusion(p1,p2,p,c);req(c["a"]>0 and np.isfinite(f).all() and np.all((w>=0)&(w<=1)),"PFC")
    draws=rg.normal(size=(K,10));req(summarize_draws(np.zeros(10),draws).shape==(10,3),"MC feature shape")
    print("V58C_CPU_SELF_TEST_PASS",flush=True)

def archive(out,log,failed):
    path=ROOT/("TEXT_"+out.name+"_results"+("_failed" if failed else "")+".tar.gz")
    with tarfile.open(path,"w:gz") as t:
        for p in (out,log):t.add(p,arcname=str(p.relative_to(ROOT)))
        t.add(Path(__file__),arcname=Path(__file__).name)
    print("V58C_ARCHIVE",path,flush=True)

def run(b):
    m=binding(b);tag=time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid());out=ROOT/"audit_outputs"/("v58c_"+tag);log=ROOT/"audit_logs"/out.name
    out.mkdir(parents=True,exist_ok=False);log.mkdir(parents=True,exist_ok=False);b.atomic(out/"locked_manifest.json",m);print("V58C_RUN",out,"LOG",log,flush=True)
    try:
        for f in FOLDS:
            b.ensure_free(10000)
            path=log/f"extract_{f}.log";print("START frozen extract",f,"GPU3",flush=True)
            with path.open("w") as fp:
                q=subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),"extract","--out",str(out),"--fold",f],stdout=fp,stderr=subprocess.STDOUT)
            if q.returncode:print(path.read_text(errors="replace")[-8000:],flush=True)
            req(q.returncode==0,"Feature extraction failed "+f)
        for f in FOLDS:fit_fold(b,out,f)
        b.atomic(out/"fit_lock.json",lock_fits(b,out))
        for f in FOLDS:evaluate_fold(b,out,f)
        req(m==binding(b),"Historical anchors changed");summary(b,out);archive(out,log,False)
    except BaseException:
        archive(out,log,True);raise

def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest="stage",required=True)
    for k in ("self-test","preflight","run"):s.add_parser(k)
    x=s.add_parser("extract");x.add_argument("--out",required=True,type=Path);x.add_argument("--fold",required=True,choices=FOLDS)
    a=p.parse_args()
    if a.stage=="self-test":self_test();return
    b=helper()
    if a.stage=="preflight":self_test();m=binding(b);print("V58C_PREFLIGHT_PASS",m["pilot_report"],flush=True)
    elif a.stage=="run":self_test();run(b)
    else:extract(b,a.out,a.fold)
if __name__=="__main__":main()

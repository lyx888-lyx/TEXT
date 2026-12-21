"""V58D: one final CPU-only loss-aligned V58 fusion-action screen.
No GPU, no new expert training, no MC, no new features. Not full expert OOF.
"""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k]="1"
import argparse, hashlib, importlib.util, time, tarfile
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from sklearn.model_selection import GroupKFold

ROOT=Path(__file__).resolve().parent
PRIOR=ROOT/"audit_outputs/v58c_20261221_150505_1771203"
C_SHA="8cb66c31b549c4d7eacf8d5dd1928ecd4df95aef18c946cfa4df92fe885df50f"
FOLDS=("D","E")
ARMS=("constant_mae","constant_risk","affine_mae","affine_risk")
PRIMARY="affine_risk"
CLIP=2.
REG=.02
POL=.5
SPEC=dict(protocol="V58D final cached decision-utility feasibility; CPU only",
    seed=18, source="locked V58B/V58C exact replay cache; Selection router-only video-group OOF",
    target="direct scalar fused MAE plus optional nonzero label-capped polarity hinge",
    model="w=intercept+beta*clip(zscore(prediction-only features),-2,2), globally constrained to [0,1]; yhat=anchor+w*(raw-anchor)",
    features=["anchor","raw","abs_anchor","abs_raw","abs_gap","positive_sign_conflict"],
    risk="MAE + 0.5*mean(max(0,min(abs(y),.25)-sign(y)*yhat)); neutral hinge identically 0",
    slope_penalty=REG,feature_clip=CLIP,solver="scipy HiGHS linear program; no hyperparameter search",
    arms=list(ARMS),primary=PRIMARY,scale=1.,selection="4-fold grouped router-only crossfit; fit final on Selection and lock both folds before Outer score",
    expert_oof=False,test_release=False,
    limits=["Repeatedly inspected D/E are development splits, not independent test.",
        "Selection was used for expert checkpoint choice; not strict expert-level OOF.",
        "This tests regret-sensitive action optimization, not UAER probability/deep-ensemble modeling.",
        "No calibration scale, MC, sign override, or expert parameter updates. No further automatic promotion."])

def req(ok,msg):
    if not ok:raise RuntimeError(msg)

def helpers():
    p=Path(os.environ["V58D_V58C_SOURCE"]).resolve()
    req(p.parent==ROOT and hashlib.sha256(p.read_bytes()).hexdigest()==C_SHA,"V58C helper hash")
    s=importlib.util.spec_from_file_location("_v58c_pinned",p);c=importlib.util.module_from_spec(s);s.loader.exec_module(c)
    return c,c.helper()

def source(c,b):
    b.check_runtime();m=c.lock(b,PRIOR);r=b.read(PRIOR/"report.json")
    req(r["status"]=="complete" and r["decision"]=="STOP_SAFE_V58C_UTILITY_SCREEN_FAILED" and
        r["test_release"] is False and not any(r["checks"].values()),"Unexpected V58C decision")
    req(m==c.binding(b),"V58C historical binding changed")
    req(b.read(PRIOR/"fit_lock.json")==c.lock_fits(b,PRIOR),"V58C fit lock changed")
    return dict(spec=SPEC,script_sha=b.sha(__file__),prior_report=b.sha(PRIOR/"report.json"),
        prior_manifest=b.sha(PRIOR/"locked_manifest.json"),prior_fit_lock=b.sha(PRIOR/"fit_lock.json"),
        feature_manifests={f:b.sha(PRIOR/f/"features.json") for f in FOLDS})

def matrix(z):
    p,q=(np.asarray(z[k],dtype=np.float64) for k in ("anchor","raw"))
    return np.column_stack([p,q,np.abs(p),np.abs(q),np.abs(q-p),(p>0)!=(q>0)])

def transform(x,mu,sd):
    return np.clip((x-np.asarray(mu))/np.asarray(sd),-CLIP,CLIP)

def fit(x,p,q,y,arm):
    x,p,q,y=map(lambda a:np.asarray(a,dtype=np.float64),(x,p,q,y))
    req(len(y)>0 and len(p)==len(q)==len(x)==len(y) and np.isfinite(x).all() and
        all(np.isfinite(v).all() for v in (p,q,y)),"Bad fit arrays")
    n=len(y);dynamic=arm.startswith("affine");pol=POL if arm.endswith("risk") else 0.
    if dynamic:
        mu=x.mean(0);sd=x.std(0);sd=np.where(sd<1e-8,1.,sd);xx=transform(x,mu,sd)
    else:
        mu=np.empty(0);sd=np.empty(0);xx=np.empty((n,0))
    d=xx.shape[1];k=1+2*d
    # Nonnegative [w0, beta+, beta-, residual slacks, nonzero polarity slacks].
    nz=np.flatnonzero(y!=0) if pol else np.empty(0,dtype=int);h=len(nz);N=k+n+h
    design=np.column_stack([np.ones(n),xx,-xx]);ad=(q-p)[:,None]*design
    A=np.zeros((2+2*n+h,N));rhs=np.empty(len(A))
    # Global bounds for every clipped input (not just fit examples).
    A[0,0]=-1;A[0,1:k]=CLIP;rhs[0]=0
    A[1,0]=1;A[1,1:k]=CLIP;rhs[1]=1
    i=np.arange(n)
    A[2:2+n,:k]=-ad;A[2+i,k+i]=-1;rhs[2:2+n]=p-y
    A[2+n:2+2*n,:k]=ad;A[2+n+i,k+i]=-1;rhs[2+n:2+2*n]=y-p
    if h:
        sign=np.sign(y[nz]);margin=np.minimum(np.abs(y[nz]),.25);j=np.arange(h)
        A[2+2*n:,:k]=-sign[:,None]*ad[nz]
        A[2+2*n+j,k+n+j]=-1;rhs[2+2*n:]=sign*p[nz]-margin
    obj=np.zeros(N);obj[1:k]=REG;obj[k:k+n]=1/n
    if h:obj[k+n:]=pol/n
    sol=linprog(obj,A_ub=A,b_ub=rhs,bounds=(0,None),method="highs")
    req(sol.success and sol.x is not None and np.isfinite(sol.x).all(),"LP failed: "+str(sol.message))
    coef=sol.x[1:1+d]-sol.x[1+d:k];w0=float(sol.x[0])
    req(w0-CLIP*np.abs(coef).sum()>=-1e-7 and w0+CLIP*np.abs(coef).sum()<=1+1e-7,"Global weight bound")
    result=dict(arm=arm,intercept=w0,coef=coef.tolist(),mean=mu.tolist(),std=sd.tolist(),objective=float(sol.fun))
    pred,w=apply(x,p,q,result);r=np.abs(pred-y).mean()+REG*np.abs(coef).sum()
    if pol:r+=pol*np.maximum(0,np.minimum(np.abs(y),.25)-np.sign(y)*pred).mean()
    req(abs(float(r)-sol.fun)<1e-6,"Exact risk/LP mismatch")
    return result

def apply(x,p,q,model):
    w=np.full(len(p),model["intercept"],dtype=float)
    if model["coef"]:w+=transform(x,model["mean"],model["std"])@np.asarray(model["coef"])
    req(np.isfinite(w).all() and w.min()>=-1e-7 and w.max()<=1+1e-7,"Weight bound")
    w=np.clip(w,0,1)
    return np.asarray(p)+w*(np.asarray(q)-np.asarray(p)),w

def crossfit(z):
    x=matrix(z);p,q,y=(z[k].astype(float) for k in ("anchor","raw","labels"));g=z["groups"]
    req(len(set(g))>=4,"Insufficient groups")
    a={}
    for arm in ARMS:a[arm]=np.full(len(y),np.nan);a[arm+"_w"]=np.full(len(y),np.nan)
    for t,v in GroupKFold(4).split(x,groups=g):
        req(not set(g[t])&set(g[v]),"Group overlap")
        for arm in ARMS:
            model=fit(x[t],p[t],q[t],y[t],arm)
            a[arm][v],a[arm+"_w"][v]=apply(x[v],p[v],q[v],model)
    req(all(np.isfinite(v).all() for v in a.values()),"Crossfit coverage")
    return a,{arm:fit(x,p,q,y,arm) for arm in ARMS}

def projection(p,q,y):
    p,q,y=map(lambda x:np.asarray(x,dtype=float),(p,q,y))
    lo=np.minimum(p,q);hi=np.maximum(p,q)
    hard=np.minimum(np.abs(p-y),np.abs(q-y)).mean()
    convex=np.abs(np.clip(y,lo,hi)-y).mean()
    return dict(hard_oracle=float(hard),convex_oracle=float(convex),interpolation_support=int(((y>=lo)&(y<=hi)).sum()),
        n=len(y),anchor_mae=float(np.abs(p-y).mean()))

def diagnostics(p,q,y,w):
    p,q,y=map(np.asarray,(p,q,y));nz=y!=0
    before=nz&((p>0)!=(y>0));after=nz&((q>0)!=(y>0))
    return dict(mean_w=float(np.mean(w)),std_w=float(np.std(w)),fixed=int((before&~after).sum()),
        introduced=int((~before&after).sum()),sign_changes=int((nz&((p>0)!=(q>0))).sum()))

def fit_stage(c,b,out,f):
    z=c.data(b,PRIOR,f,"selection");a,models=crossfit(z);d=out/f;d.mkdir(exist_ok=False)
    b.save_npz(d/"selection_oof.npz",ids=z["ids"],groups=z["groups"],labels=z["labels"],**a)
    b.atomic(d/"fit.json",dict(source_manifest=b.sha(out/"locked_manifest.json"),
        prior_selection=b.sha(PRIOR/f/"selection.npz"),models=models))
    print("V58D_FIT_LOCK_READY",f,models,flush=True)

def fit_lock(b,out):
    return dict(manifest=b.sha(out/"locked_manifest.json"),jobs={f:{n:b.sha(out/f/n) for n in ("fit.json","selection_oof.npz")} for f in FOLDS})

def score_stage(c,b,out,f):
    req(b.read(out/"fit_lock.json")==fit_lock(b,out),"Fit lock changed")
    m=b.read(out/f/"fit.json")
    req(m["source_manifest"]==b.sha(out/"locked_manifest.json") and
        m["prior_selection"]==b.sha(PRIOR/f/"selection.npz"),"Fit source binding")
    z=c.data(b,PRIOR,f,"outer");x=matrix(z);a={k:z[k] for k in ("ids","groups","labels")}
    for arm in ARMS:a[arm],a[arm+"_w"]=apply(x,z["anchor"],z["raw"],m["models"][arm])
    b.save_npz(out/f/"outer.npz",**a)
    print("V58D_SCORE",f,flush=True)

def summarize(c,b,out):
    from TEXT_train_v15 import both_metrics
    req(b.read(out/"fit_lock.json")==fit_lock(b,out),"Fit lock changed")
    result={};lines=["=== V58D_RESULT_BEGIN ===",f"RUN {out} SEED18 CPU_CACHED_ACTION_RISK TEST_RELEASE=False",
        "METRICS MAE Corr Acc7 Acc5 Has0Acc Has0F1 Non0Acc Non0F1 (classification %)"]
    def fmt(m):return " ".join(f"{m[k]:.6f}" if i==0 else f"{m[k]:.5f}" if i==1 else f"{100*m[k]:.2f}" for i,k in enumerate(b.METRICS))
    for part in ("selection","outer"):
        result[part]={};zz=[];aa=[];vv=[]
        for f in FOLDS:
            z=c.data(b,PRIOR,f,part);_,hist=c.pred_arrays(b,f,part)
            a=b.npz(out/f/("selection_oof.npz" if part=="selection" else "outer.npz"));b.pair(z,a)
            p={k:hist[k]["pred"] for k in b.CONTROLS};p.update(raw=z["raw"],fixed_mean=(z["raw"]+z["anchor"])*.5)
            p.update({k:a[k] for k in ARMS})
            zz.append(z);aa.append(a);vv.append(p)
        for i,f in enumerate((*FOLDS,"pooled")):
            if f=="pooled":
                z={k:np.concatenate([v[k] for v in zz]) for k in zz[0]}
                a={k:np.concatenate([v[k] for v in aa]) for k in aa[0]}
                p={k:np.concatenate([v[k] for v in vv]) for k in vv[0]}
                req(len(set(z["ids"]))==len(z["ids"]),"Duplicate pooled IDs")
            else:z,a,p=zz[i],aa[i],vv[i]
            y=z["labels"];metrics={k:both_metrics(v,y) for k,v in p.items()}
            diag={k:diagnostics(z["anchor"],p[k],y,a[k+"_w"]) for k in ARMS}
            oracle=projection(z["anchor"],z["raw"],y)
            result[part][f]=dict(metrics=metrics,diagnostics=diag,oracle=oracle)
            lines.append(f"SPLIT {part} {f}")
            for k,v in metrics.items():lines.append("ARM "+k+" "+fmt(v))
            lines.append("ORACLE_DIAGNOSTIC "+str(oracle));lines.append("DIAGNOSTIC "+str(diag))
    o=result["outer"];v=o["pooled"]["metrics"];s=result["selection"]["pooled"]["metrics"];cnd=v[PRIMARY];anc=v["shared_pbr"]
    checks=dict(selection_gain=s[PRIMARY]["MAE_exact"]<s["shared_pbr"]["MAE_exact"],
        selection_better_constant=s[PRIMARY]["MAE_exact"]<s["constant_risk"]["MAE_exact"],
        outer_gain=anc["MAE_exact"]-cnd["MAE_exact"]>=.005,
        both_outer_positive=all(o[f]["metrics"]["shared_pbr"]["MAE_exact"]>o[f]["metrics"][PRIMARY]["MAE_exact"] for f in FOLDS),
        beats_constant_risk=v["constant_risk"]["MAE_exact"]-cnd["MAE_exact"]>=.002,
        beats_base=cnd["MAE_exact"]<v["base"]["MAE_exact"],
        binary_nondecrease=all(cnd[k]>=max(anc[k],v["base"][k]) for k in b.METRICS[4:]),
        corr_ordinal_preserved=cnd["Corr"]>=anc["Corr"]-.002 and all(cnd[k]>=anc[k]-.01 for k in ("Mult_acc_7","Mult_acc_5")))
    decision="V58D_LOSS_ALIGNED_PILOT_PASS" if all(checks.values()) else "STOP_SAFE_V58D_LOSS_ALIGNED_FAILED"
    lines.insert(2,"DECISION "+decision+" CHECKS "+str(checks));lines.append("=== V58D_RESULT_END ===")
    b.atomic(out/"report.json",dict(status="complete",decision=decision,checks=checks,result=result,spec=SPEC,test_release=False))
    (out/"terminal_result.txt").write_text("\n".join(lines)+"\n");print("\n".join(lines),flush=True)

def self_test():
    # Analytic convex interpolation and synthetic content-dependent expert value.
    pp=np.array([-2.,0.,1.]);qq=np.array([2.,2.,3.]);yy=np.array([1.,1.,5.])
    r=projection(pp,qq,yy);req(abs(r["convex_oracle"]-2/3)<1e-10 and r["hard_oracle"]>=r["convex_oracle"],"Oracle")
    rg=np.random.default_rng(18);x=rg.normal(size=(96,2));p=np.full(96,-1.);q=np.full(96,1.);y=2*np.clip(.5+.2*np.clip(x[:,0],-2,2),0,1)-1.
    c=fit(x,p,q,y,"constant_mae");a=fit(x,p,q,y,"affine_mae")
    pc,_=apply(x,p,q,c);pa,w=apply(x,p,q,a)
    req(np.abs(pa-y).mean()<np.abs(pc-y).mean() and w.min()>=0 and w.max()<=1,"Dynamic synthetic risk")
    for arm in ARMS:
        z=dict(anchor=rg.normal(size=96),raw=rg.normal(size=96),labels=rg.uniform(-3,3,96),groups=np.repeat(np.arange(8),12))
        model=fit(matrix(z),z["anchor"],z["raw"],z["labels"],arm);pr,wt=apply(matrix(z),z["anchor"],z["raw"],model)
        req(np.isfinite(pr).all() and wt.min()>=0 and wt.max()<=1,"Arm finite")
    print("V58D_CPU_SELF_TEST_PASS",flush=True)

def run(c,b):
    m=source(c,b);tag=time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid());out=ROOT/"audit_outputs"/("v58d_"+tag);out.mkdir(parents=True,exist_ok=False)
    b.atomic(out/"locked_manifest.json",m);print("V58D_RUN",out,flush=True)
    try:
        for f in FOLDS:fit_stage(c,b,out,f)
        b.atomic(out/"fit_lock.json",fit_lock(b,out))
        for f in FOLDS:score_stage(c,b,out,f)
        req(m==source(c,b),"Prior artifacts changed")
        summarize(c,b,out)
    finally:
        path=ROOT/("TEXT_"+out.name+"_results"+("" if (out/"report.json").exists() else "_failed")+".tar.gz")
        with tarfile.open(path,"w:gz") as t:
            t.add(out,arcname=str(out.relative_to(ROOT)));t.add(Path(__file__),arcname=Path(__file__).name)
        print("V58D_ARCHIVE",path,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("self-test","preflight","run"));a=p.parse_args();self_test()
    if a.stage=="self-test":return
    c,b=helpers()
    if a.stage=="preflight":m=source(c,b);print("V58D_PREFLIGHT_PASS",m["prior_report"],flush=True)
    else:run(c,b)
if __name__=="__main__":main()

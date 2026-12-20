"""V51 last readout feasibility test: video-OOF calibration from cached V50 features.
Seed 18; CPU only; original Train-derived D/E. No Test, original Valid, GPU,
backbone refit or checkpoint reselection. Selection already selected the checkpoint:
OOF applies to the readout only, not the full model.
"""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[k]="1"
import argparse,importlib.util,time
from pathlib import Path
import numpy as np
import TEXT_probe_v38a as prev
ROOT=Path(__file__).resolve().parent
req,sha,read,atomic=prev.require,prev.sha256,prev.read,prev.atomic
HELPER_SHA="fe97af547dd8811bb3df4ed367351b210120da3582bd22e753988d6624f9fc61"
SRC=ROOT/"audit_outputs/v50_fix1_20261220_145501_1748837"
FOLDS=("D","E")
MODES=("native","v50","bias_pbr","mse_readout","v51")
SPEC=dict(seed=18,source=str(SRC.name),candidate="same V50 anchored PBR correction, fitted using backbone-held-out selection features instead of in-sample fit features",
    objective_unchanged=True,controls=["native","V50 fit-only readout","selection bias-only PBR","selection anchored MSE"],
    oof="leave-one-selection-video-out, coefficient fitting and feature standardization exclude that video; backbone checkpoint selection used the entire Selection",
    selection_fit="no candidate or hyperparameter search; fixed fit on all selection only after OOF gate",
    outer_fit=False,original_valid=False,test_release=False,gpu=False,
    gate_oof=dict(mean_mae_gain=.001,both_fold_mae_positive=True,other_seven_and_standard_f1_nondecrease=True,binary_strict=True),
    gate_outer=dict(mae_gain=.003,both_fold_mae_positive=True,other_seven_and_standard_f1_nondecrease=True,binary_strict=True,better_bias=True))
def helper():
    p=Path(os.environ["V51_V50_HELPER"]).resolve();req(p.parent==ROOT and sha(p)==HELPER_SHA,"V50 Fix1 helper fingerprint")
    spec=importlib.util.spec_from_file_location("_v50_pinned",p);q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
    req(q.SPEC["implementation"]=="fix1_exact_mse_damped_newton_pbr" and q.REG==.05,"Solver protocol")
    return q
def validate(a):
    n=len(a["labels"]);req(n>0 and a["features"].shape==(n,64) and a["labels"].shape==a["native"].shape==a["v50"].shape==a["ids"].shape==a["groups"].shape==(n,),"Cache shape mismatch")
    req(len(set(a["ids"]))==n and all(np.isfinite(a[k]).all() for k in ("features","native","v50","labels")),"Cache integrity")
def fit(q,a,ix):
    h=a["features"][ix].astype(float);mu=h.mean(0);sd=np.maximum(h.std(0),.01)
    z=q.design(h,mu,sd);p=a["native"][ix];y=a["labels"][ix]
    params=dict(mu=mu,sd=sd);details={}
    for mode in ("bias_pbr","mse_readout","v51"):
        if mode=="bias_pbr":
            c,r=q.solve(z[:,-1:],p,y,"pbr");c=np.r_[np.zeros(64),c]
        else:c,r=q.solve(z,p,y,"mse" if mode=="mse_readout" else "pbr")
        params[mode+"_coef"]=c;details[mode]=r
    return params,details
def predict(q,a,ix,params,mode):
    z=q.design(a["features"][ix],params["mu"],params["sd"])
    c=params[mode+"_coef"];d=z@c
    p=(a["native"][ix].astype(float)+d).astype(np.float32)
    req(np.isfinite(p).all(),"Nonfinite readout")
    return p
def oof(q,a):
    n=len(a["labels"]);groups=a["groups"];req(len(np.unique(groups))==8,"Selection must have eight groups")
    got=np.zeros(n,np.int64);out={k:a[k].copy() for k in ("ids","groups","labels","native","v50")}
    for k in MODES[2:]:out[k]=np.full(n,np.nan,np.float32)
    records=[]
    for v in sorted(set(groups)):
        tr=np.flatnonzero(groups!=v);va=np.flatnonzero(groups==v)
        req(not set(groups[tr])&set(groups[va]) and len(va)>0,"Video OOF overlap")
        param,details=fit(q,a,tr)
        for mode in MODES[2:]:out[mode][va]=predict(q,a,va,param,mode)
        got[va]+=1
        records.append(dict(heldout=str(v),train_n=len(tr),heldout_n=len(va),solvers=details))
    req(np.all(got==1) and all(np.isfinite(out[k]).all() for k in MODES),"OOF coverage")
    return out,records
def self_test(q):
    rng=np.random.default_rng(51);n=96
    groups=np.array(["g"+str(i//12) for i in range(n)])
    a=dict(features=rng.normal(size=(n,64)),labels=rng.uniform(-3,3,n).astype(np.float32),
        native=rng.normal(size=n).astype(np.float32),ids=np.array([str(i) for i in range(n)]),groups=groups)
    a["v50"]=a["native"].copy()
    validate(a);z,r=oof(q,a)
    # Perturb the held-out group's labels; predictions on that video cannot change.
    b=dict(a,labels=a["labels"].copy());b["labels"][groups=="g0"]*=-1
    zz,_=oof(q,b);req(all(np.array_equal(z[k][groups=="g0"],zz[k][groups=="g0"]) for k in MODES),"OOF label leak")
    print("V51_NUMPY_GROUP_OOF_SELF_TEST_PASS",flush=True)

def source_binding(q):
    req(SRC.is_dir(),"Required V50 Fix1 cache missing: "+str(SRC))
    r=read(SRC/"report.json");req(r["spec"]==q.SPEC and r["decision"]=="STOP_SAFE_V50_SEED18_SCREEN_FAILED" and r["test_release"] is False,"V50 source report")
    locked=read(SRC/"fit_lock.json");req(locked==q.lock(SRC) and locked["script_sha256"]==HELPER_SHA,"V50 fit lock")
    return dict(v50_report=sha(SRC/"report.json"),v50_fit_lock=sha(SRC/"fit_lock.json"))
def checked_selection(old,l,d,b,f):
    a=prev.load_npz(SRC/(f+"_selection.npz"));validate(a)
    h=old.dual.load_npz(d/"selection_epochs.npz")
    old.dual.paired(a,h);req(a["ids"].tolist()==l["fold"]["ids"]["selection"] and np.array_equal(a["native"],h["pred"][b["epoch"]-1]),"Selection native binding")
    return a
def checked_outer(old,l,d,f):
    r=read(SRC/(f+"_outer.json"));path=SRC/(f+"_outer.npz")
    req(r["file_sha256"]==sha(path) and r["fit_lock_sha256"]==sha(SRC/"fit_lock.json") and r["replay_exact"] and r["state_unchanged"],"V50 Outer cache binding")
    a=prev.load_npz(path);validate(a);h=old.dual.load_npz(d/"single_outer.npz")
    old.dual.paired(a,h);req(a["ids"].tolist()==l["fold"]["ids"]["outer"] and np.array_equal(a["native"],h["pred"]),"Outer native binding")
    return a
def metrics(old,z,modes):
    return {k:old.v15.both_metrics(z[k],z["labels"]) for k in modes}
def keys(old):return ("MAE_exact","Corr","Mult_acc_7","Mult_acc_5")+old.BINARY+("Has0_F1_standard_weighted","Non0_F1_standard_weighted")
def gain(old,a,b):return {k:float(a[k]-b[k] if k=="MAE_exact" else b[k]-a[k]) for k in keys(old)}
def fmt(old,m):
    k=keys(old);return " ".join([f"{m[k[0]]:.6f}",f"{m[k[1]]:.5f}"]+[f"{100*m[x]:.2f}" for x in k[2:8]])
def diag(z):
    y=z["labels"];p=z["native"];q=z["v51"];nw=y!=0;a=(p>0)!=(y>0);b=(q>0)!=(y>0)
    er=abs(y-p)-abs(y-q)
    return dict(n=len(y),native_wrong=int((nw&a).sum()),fixed=int((nw&a&~b).sum()),introduced=int((nw&~a&b).sum()),
        mean_abs_shift=float(abs(q-p).mean()),strength={k:float(er[m].mean()) if m.any() else None for k,m in (("neutral",y==0),("weak",(abs(y)>0)&(abs(y)<=1)),("mid",(abs(y)>1)&(abs(y)<=2)),("strong",abs(y)>2))})
def summarize(old,folds,part,modes,min_gain,bias=False):
    res={};gs={}
    for f,z in folds.items():
        mm=metrics(old,z,modes);gg=gain(old,mm["native"],mm["v51"]);gs[f]=gg
        print("FOLD",f,part)
        for m in modes:print("ARM",m,fmt(old,mm[m]))
        print("GAIN v51",fmt(old,gg),"DIAGNOSTIC",diag(z));res[f]=dict(metrics=mm,gain=gg,diagnostic=diag(z))
    req(not set(folds["D"]["groups"])&set(folds["E"]["groups"]),"D/E group overlap")
    z={k:np.concatenate([folds[f][k] for f in FOLDS]) for k in ("labels",*modes)}
    mm=metrics(old,z,modes);gg=gain(old,mm["native"],mm["v51"])
    print("POOLED",part)
    for m in modes:print("ARM",m,fmt(old,mm[m]))
    print("GAIN v51",fmt(old,gg),"STD_F1_GAIN",*[round(100*gg[k],4) for k in keys(old)[8:]])
    print("DIAGNOSTIC",diag(z))
    checks=dict(mae_gain=gg["MAE_exact"]>=min_gain,both_fold_mae_positive=all(gs[f]["MAE_exact"]>0 for f in FOLDS),
        other_seven_and_standard_f1_nondecrease=all(gg[k]>=-1e-12 for k in keys(old)[1:]),
        binary_strict=any(gg[k]>1e-12 for k in old.BINARY))
    if bias:checks["better_bias"]=mm["v51"]["MAE_exact"]<mm["bias_pbr"]["MAE_exact"]
    res["pooled"]=dict(metrics=mm,gain=gg,diagnostic=diag(z),checks=checks);print("CHECKS",part,checks)
    return res,all(checks.values())

def run(q):
    bind=source_binding(q);_,old=prev.dependencies();hist=prev.context()
    refs={};selection={}
    for f in FOLDS:
        l,d,r,meta=prev.reference(f+"_s18a",hist);b=r["best"]["single"]
        fit_rec=read(SRC/(f+"_fit.json"));req(fit_rec["epoch"]==b["epoch"] and fit_rec["checkpoint"]==b["checkpoint_sha256"],"Source checkpoint")
        refs[f]=(l,d,b);selection[f]=checked_selection(old,l,d,b,f)
    out=ROOT/"audit_outputs"/("v51_"+time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid()));out.mkdir(parents=True)
    atomic(out/"manifest.json",dict(spec=SPEC,source_binding=bind,script_sha256=sha(__file__),helper_sha256=HELPER_SHA))
    print("=== V51_RESULT_BEGIN ===");print("RUN",out,"SEED 18 CPU CACHED READOUT ONLY TEST_RELEASE=False")
    print("METRICS MAE Corr Acc7 Acc5 Has0Acc Has0F1 Non0Acc Non0F1 (classification %)")
    oo={}; files={}
    for f,a in selection.items():
        z,recs=oof(q,a);oo[f]=z
        path=out/(f+"_oof.npz");prev.save_npz(path,**z);files[path.name]=sha(path)
        atomic(out/(f+"_oof.json"),recs)
        print("OOF_GROUPS",f,len(recs),"N",len(z["labels"]))
    rr,passed=summarize(old,oo,"selection_readout_oof",MODES,.001)
    report=dict(spec=SPEC,source_binding=bind,oof=rr,oof_files=files,test_release=False)
    if not passed:
        report["decision"]="STOP_SAFE_V51_OOF_SCREEN_FAILED";report["outer_scored"]=False
    else:
        params={};fit_hash={}
        for f,a in selection.items():
            params[f],detail=fit(q,a,np.arange(len(a["labels"])))
            path=out/(f+"_head.npz");prev.save_npz(path,**params[f]);fit_hash[path.name]=sha(path)
            atomic(out/(f+"_head.json"),detail)
        lock=dict(spec=SPEC,source_binding=bind,oof_files=files,head_files=fit_hash)
        atomic(out/"readout_lock.json",lock)
        req(read(out/"readout_lock.json")==lock and source_binding(q)==bind,"Readout lock/source changed")
        oscores={};modes=("base","shared","base_pbr",*MODES)
        for f,(l,d,b) in refs.items():
            # Outer cache is opened only after both OOF and readout lock.
            old.configure(f);a=checked_outer(old,l,d,f)
            path=out/(f+"_head.npz");req(sha(path)==fit_hash[path.name],"Readout changed")
            p=prev.load_npz(path);z={k:a[k] for k in ("ids","groups","labels","native","v50")}
            for mode in MODES[2:]:z[mode]=predict(q,a,np.arange(len(a["labels"])),p,mode)
            for mode,v in q.controls(old,l,f,hist).items():
                his=v[1];old.dual.paired(a,his);z[mode]=his["pred"]
            oscores[f]=z;prev.save_npz(out/(f+"_outer.npz"),**z)
        rr,passed=summarize(old,oscores,"outer",modes,.003,True)
        report.update(outer=rr,outer_scored=True,decision="V51_SEED18_PROMISING_REVIEW_OTHER_SEEDS" if passed else "STOP_SAFE_V51_OUTER_SCREEN_FAILED")
    atomic(out/"report.json",report)
    print("DECISION",report["decision"],"OUTER_SCORED",report["outer_scored"],"TEST_RELEASE=False");print("=== V51_RESULT_END ===",flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("self-test","run"));a=p.parse_args();q=helper();self_test(q)
    if a.stage=="run":run(q)
if __name__=="__main__":main()

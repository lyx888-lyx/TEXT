"""V50: anchored polarity readout update, frozen EACA+Shared+PBR, seed18 only.
Fit on D/E fit only. Lock both readouts before Outer. No original Valid/Test.
The candidate is a replacement of the existing final linear weight and bias, not an ensemble.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[k]="1"
import argparse,sys,time,subprocess
from pathlib import Path
import numpy as np
import TEXT_probe_v38a as prev
ROOT=Path(__file__).resolve().parent
req,sha,read,atomic=prev.require,prev.sha256,prev.read,prev.atomic
FOLDS=("D","E"); MODES=("native","bias_pbr","mse_readout","v50")
REG=.05; TOL=2e-5
SPEC=dict(implementation="fix1_exact_mse_damped_newton_pbr",seed=18,train="existing final linear layer only, fixed features; no backbone optimizer or new parameters",
    reg=REG,anchor="mean((1+clip(abs(native),0,3))*delta**2)",candidate="anchor + label-capped PBR(p_native+delta) + .05*||coef||**2",
    controls=["native","same PBR with bias only","same anchor with MSE in place of PBR"],
    feature="input to cls_head.cls_head[-1], standardized fit-only std floor .01, bias included",
    fit_only=True,selection="fixed candidate, no search; both fit heads locked before Outer",test_release=False,
    gate=dict(outer_mae_gain=.003,both_outer_positive=True,both_selection_nondecrease=True,other_seven_and_standard_f1_nondecrease=True,binary_strict=True,better_bias_pbr=True))
def design(h,mu,sd):return np.column_stack(((h.astype(np.float64)-mu)/sd,np.ones(len(h))))
def solve(z,p,y,kind):
    z=np.asarray(z,np.float64);p=np.asarray(p,np.float64);y=np.asarray(y,np.float64)
    n=len(p)
    req(kind in ("mse","pbr") and z.ndim==2 and p.shape==y.shape==(n,) and len(z)==n and n>0
        and np.isfinite(z).all() and np.isfinite(p).all() and np.isfinite(y).all(),"Invalid convex solver inputs")
    w=1+np.minimum(abs(p),3.); s=np.sign(y); margin=np.minimum(abs(y),.25); nz=y!=0
    # The original objective is preserved exactly. The ridge term makes all
    # local Hessians positive definite, including with collinear features.
    A=z.T@(w[:,None]*z)/n+REG*np.eye(z.shape[1])
    def fg(c):
        d=z@c
        if kind=="mse":r=p+d-y;dr=r
        else:r=np.maximum(margin-s*(p+d),0)*nz;dr=-s*r
        return float(np.mean(w*d*d+r*r)+REG*(c@c)),2*(z.T@(w*d+dr)/n+REG*c)
    c=np.zeros(z.shape[1]);initial=fg(c)[0]; steps=0; backtracks=0
    if kind=="mse":
        # Solve the exact normal equations; no iterative convergence issue.
        c=np.linalg.solve(A+z.T@z/n,z.T@(y-p)/n)
        steps=1
    else:
        # Squared hinge is continuously differentiable and piecewise quadratic.
        # Recompute active constraints each step; Armijo damping ensures descent.
        for _ in range(200):
            value,g=fg(c)
            if float(abs(g).max())<1e-8:break
            active=(margin-s*(p+z@c)>0)&nz
            H=2*(A+z.T@(active[:,None]*z)/n)
            direction=np.linalg.solve(H,-g); descent=float(g@direction)
            req(np.isfinite(descent) and descent<0,"PBR Newton non-descent direction")
            step=1.
            for k in range(60):
                trial=c+step*direction; v,gg=fg(trial)
                # Near machine precision, permit a negligible rounding error
                # only if the first-order residual strictly improves.
                if v<=value+1e-4*step*descent or (v<=value+1e-14*max(1.,abs(value)) and abs(gg).max()<abs(g).max()):
                    c=trial;steps+=1;backtracks+=k;break
                step*=.5
            else:raise RuntimeError(f"PBR Newton line search failed: objective={value:.17g} grad={abs(g).max():.9g}")
    loss,grad=fg(c);gm=float(abs(grad).max())
    req(np.isfinite(c).all() and loss<=initial+1e-12 and gm<1e-7,
        f"Convex solver convergence kind={kind} steps={steps} objective={loss:.17g} initial={initial:.17g} grad={gm:.9g}")
    return c,dict(solver="exact_normal_equations" if kind=="mse" else "damped_active_set_newton",
        iterations=steps,backtracks=backtracks,objective_before=initial,objective_after=loss,gradient_max=gm)
def selftest():
    rng=np.random.default_rng(18)
    # General case plus stress cases resembling real hidden activations:
    # 850 rows, collinear/constant/nearly constant and sparse columns.
    simple=rng.normal(size=(80,64))
    latent=rng.normal(size=(850,3));correlated=latent@rng.normal(size=(3,64))+1e-7*rng.normal(size=(850,64))
    correlated[:,0]=1.;correlated[:,1]=1.+1e-9*rng.normal(size=850)
    correlated[:,2]=0.;correlated[0,2]=100.
    sparse=np.zeros((849,64))
    for k in range(64):sparse[rng.choice(len(sparse),size=2+k%7,replace=False),k]=rng.uniform(-3,3,size=2+k%7)
    for h in (simple,correlated,sparse):
        p=rng.normal(size=len(h));y=rng.uniform(-3,3,len(h)); y[::11]=0.
        mu=h.mean(0);sd=np.maximum(h.std(0),.01);z=design(h,mu,sd)
        for mode in ("pbr","mse"):
            c,q=solve(z,p,y,mode);req(q["objective_after"]<q["objective_before"],"Solver self-test")
            dw=c[:-1]/sd;db=c[-1]-mu@dw
            req(np.allclose(h@dw+db,z@c,atol=1e-12,rtol=0),"Head merge equivalence")
        c,q=solve(z,np.ones(len(h)),np.ones(len(h)),"pbr")
        req(np.array_equal(c,np.zeros(65)),"Already-correct anchor should not change")
        c,q=solve(z[:,-1:],p,y,"pbr");req(q["gradient_max"]<1e-7,"Bias-only solver")
    print("V50_FIX1_NUMPY_STRESS_TEST_PASS",flush=True)
def setup(f,g):
    torch,old=prev.dependencies();hist=prev.context();l,d,r,meta=prev.reference(f+"_s18a",hist)
    ma,full,ix,_=old.setup(l,"s18a",g); h=old.det.lines(d/"epoch_trace.jsonl");b=r["best"]["single"]
    req(len(h)==old.EPOCHS and b["epoch"]==int(np.argmin([e["metrics"]["MAE_exact"] for e in h]))+1,"Historical checkpoint selection")
    z=old.dual.load_npz(d/"selection_epochs.npz")
    req(old.det.array_hash(z["pred"][b["epoch"]-1])==h[b["epoch"]-1]["selection_sha256"],"Historical selection hash")
    m=old.v25.load_weights(l,"s18a",ma,d,r,h,"single").requires_grad_(True)
    state=old.det.full_state(m);req(state==h[b["epoch"]-1]["full_state"],"Original checkpoint state")
    lin=m.cls_head.cls_head[-1];req(isinstance(lin,torch.nn.Linear) and lin.in_features==64 and lin.out_features==1 and lin.bias is not None,"Head structure")
    return torch,old,l,d,b,ma,full,ix,m,lin,state,z
def capture(torch,old,m,lin,ma,full,ix,l,part):
    x,y,ids,g=prev.source_part(old,full,ix,l,part)
    hs=[]; ps=[]
    def hook(module,args,out):
        req(len(args)==1 and args[0].ndim==2 and args[0].shape[1]==64 and out.shape==(len(args[0]),1),"Final head capture shape")
        hs.append(args[0].detach().cpu().numpy().copy());ps.append(out.detach().reshape(-1).cpu().numpy().copy())
    hh=lin.register_forward_hook(hook)
    try:
        with old.patch(m,"shared_pbr"): _,p,_=old.tr.evaluate(m,x,y,ma,old.MetricsTop().getMetics("mosi"))
    finally:hh.remove()
    req(np.array_equal(p,np.concatenate(ps)) and np.isfinite(np.concatenate(hs)).all(),"Final head output binding")
    return dict(ids=ids,groups=g,labels=y.numpy(),native=p,features=np.concatenate(hs))
def verify_native(old,ar,hist,p):
    old.dual.paired(ar,hist);req(np.array_equal(ar["native"],p),"Native historical replay failed")
def weights(lin,mu,sd,c):
    w=lin.weight.detach().cpu().numpy().copy();b=lin.bias.detach().cpu().numpy().copy()
    dw=c[:-1]/sd;db=c[-1]-mu@dw
    return (w.astype(np.float64)+dw[None,:]).astype(w.dtype),(b.astype(np.float64)+db).astype(b.dtype)
def predict(torch,lin,ma,ar,w,b):
    # Use actual PyTorch scalar readout in historical batch shapes, no backbone changes.
    with torch.no_grad():
        ww=torch.as_tensor(w,device=ma.device_obj);bb=torch.as_tensor(b,device=ma.device_obj)
        out=np.concatenate([torch.nn.functional.linear(torch.as_tensor(ar["features"][i:i+ma.batch_size],device=ma.device_obj),ww,bb).cpu().numpy().reshape(-1) for i in range(0,len(ar["native"]),ma.batch_size)])
    req(np.isfinite(out).all(),"Nonfinite readout");return out
def native_linear(torch,lin,ma,ar):
    p=predict(torch,lin,ma,ar,lin.weight.detach().cpu().numpy(),lin.bias.detach().cpu().numpy())
    req(np.max(abs(p-ar["native"]))<=TOL,"Cached native readout mismatch")
def apply(torch,lin,ma,ar,params):
    native_linear(torch,lin,ma,ar)
    z=design(ar["features"],params["mu"],params["sd"])
    for mode in MODES[1:]:
        c=params[mode+"_coef"];p=predict(torch,lin,ma,ar,params[mode+"_weight"],params[mode+"_bias"])
        req(np.max(abs(p-(ar["native"].astype(float)+z@c)))<=TOL,"Merged "+mode+" equivalence")
        ar[mode]=p
def fit(f,g,out):
    torch,old,l,d,b,ma,full,ix,m,lin,state,z=setup(f,g)
    sel=capture(torch,old,m,lin,ma,full,ix,l,"selection")
    verify_native(old,sel,z,z["pred"][b["epoch"]-1])
    x=capture(torch,old,m,lin,ma,full,ix,l,"fit");native_linear(torch,lin,ma,x)
    mu=x["features"].astype(float).mean(0);sd=np.maximum(x["features"].astype(float).std(0),.01)
    zz=design(x["features"],mu,sd); p=x["native"];y=x["labels"]
    params=dict(mu=mu,sd=sd);details={}
    for mode in MODES[1:]:
        print("V50_SOLVE_START",f,mode,flush=True)
        if mode=="bias_pbr":
            a,q=solve(zz[:,-1:],p,y,"pbr");c=np.r_[np.zeros(64),a]
        else:c,q=solve(zz,p,y,"mse" if mode=="mse_readout" else "pbr")
        w,bb=weights(lin,mu,sd,c)
        params.update({mode+"_coef":c,mode+"_weight":w,mode+"_bias":bb});details[mode]=q
        print("V50_SOLVE_PASS",f,mode,q,flush=True)
    apply(torch,lin,ma,x,params);apply(torch,lin,ma,sel,params)
    paths=[out/(f+"_"+name+".npz") for name in ("head","fit","selection")]
    for path,a in zip(paths,(params,x,sel)):prev.save_npz(path,**a)
    req(old.det.full_state(m)==state,"Native model changed")
    s=np.sign(y);viol=(y!=0)&(np.minimum(abs(y),.25)>s*p)
    atomic(out/(f+"_fit.json"),dict(epoch=b["epoch"],checkpoint=b["checkpoint_sha256"],files={a.name:sha(a) for a in paths},solver=details,
        fit_violations=int(viol.sum()),fit_n=len(y),fit_wrong=int(((p>0)!=(y>0))[y!=0].sum()),state_unchanged=True,replay_exact=True))
    print("V50_FIT_COMPLETE",f,"violations",int(viol.sum()),"fit_n",len(y),flush=True)
def lock(out):
    data={}
    for f in FOLDS:
        path=out/(f+"_fit.json");r=read(path);req(r["state_unchanged"] and r["replay_exact"],"Fit binding")
        for name,h in r["files"].items():req(sha(out/name)==h,"Fit artifact mismatch "+name)
        data[f]=sha(path)
    return dict(spec=SPEC,script_sha256=sha(__file__),fits=data)
def score(f,g,out):
    req(read(out/"fit_lock.json")==lock(out),"Fit lock changed")
    torch,old,l,d,b,ma,full,ix,m,lin,state,z=setup(f,g)
    r=read(out/(f+"_fit.json"));req(r["epoch"]==b["epoch"] and r["checkpoint"]==b["checkpoint_sha256"],"Checkpoint changed")
    params=prev.load_npz(out/(f+"_head.npz"))
    sel=capture(torch,old,m,lin,ma,full,ix,l,"selection");verify_native(old,sel,z,z["pred"][b["epoch"]-1])
    apply(torch,lin,ma,sel,params);before=prev.load_npz(out/(f+"_selection.npz"))
    req(all(np.array_equal(sel[k],before[k]) for k in ("ids","labels","groups",*MODES)),"Readout selection replay failed")
    ar=capture(torch,old,m,lin,ma,full,ix,l,"outer");hist=old.dual.load_npz(d/"single_outer.npz")
    verify_native(old,ar,hist,hist["pred"]);apply(torch,lin,ma,ar,params)
    path=out/(f+"_outer.npz");prev.save_npz(path,**ar)
    req(old.det.full_state(m)==state,"Native state changed")
    atomic(out/(f+"_outer.json"),dict(file_sha256=sha(path),fit_lock_sha256=sha(out/"fit_lock.json"),replay_exact=True,state_unchanged=True))
    print("V50_OUTER_COMPLETE",f,flush=True)
def controls(old,l,fold,hist):
    ret={}
    for mode in ("base","shared"):
        a,s,e=old.control(l,"s18a",mode)["single"];ret[mode]=(s,a)
    root=prev.PRIOR/fold;j="base_pbr_s18a";d=root/"jobs"/j
    b=hist["bindings"][fold];t=read(root/"training_lock.json");rel=read(root/"release.json")
    r=read(d/"training_report.json");o=read(d/"outer_report.json")["rules"]["single"]
    req(sha(d/"training_report.json")==t["reports"][j] and sha(d/"replay.json")==rel["replays"][j] and sha(d/"outer_report.json")==b["outer_reports"][j],"Base PBR binding")
    req(r["config"]["variant"]=="base_pbr" and r["config"]["seed"]==18 and r["status"]=="complete","Base PBR config")
    for name,h in r["files"].items():req(sha(d/name)==h,"Historical PBR artifact")
    bb=r["best"]["single"];req(bb["epoch"]==o["epoch"] and bb["checkpoint_sha256"]==o["checkpoint_sha256"] and o["max_abs"]==0 and sha(d/"single_outer.npz")==o["predictions_sha256"],"Base PBR choice")
    a=old.dual.load_npz(d/"single_outer.npz");s=old.dual.load_npz(d/"selection_epochs.npz")
    ret["base_pbr"]=(dict(s,pred=s["pred"][bb["epoch"]-1]),a)
    return ret
def summary(out):
    req(read(out/"fit_lock.json")==lock(out),"Fit lock changed")
    _,old=prev.dependencies();hist=prev.context()
    keys=("MAE_exact","Corr","Mult_acc_7","Mult_acc_5")+old.BINARY+("Has0_F1_standard_weighted","Non0_F1_standard_weighted")
    modes=("base","shared","base_pbr",*MODES)
    def met(p,y):return old.v15.both_metrics(p,y)
    def gain(a,b):return {k:float(a[k]-b[k] if k=="MAE_exact" else b[k]-a[k]) for k in keys}
    def fmt(m):return " ".join([f"{m[keys[0]]:.6f}",f"{m[keys[1]]:.5f}"]+[f"{100*m[k]:.2f}" for k in keys[2:8]])
    def diag(y,p,q):
        err=abs(y-p)-abs(y-q);nz=y!=0;a=(p>0)!=(y>0);b=(q>0)!=(y>0)
        return dict(fixed=int((nz&a&~b).sum()),introduced=int((nz&~a&b).sum()),mean_abs_shift=float(abs(q-p).mean()),
            magnitude_gain=float((abs(abs(y)-abs(p))-abs(abs(y)-abs(q))).mean()),
            strength={k:float(err[m].mean()) if m.any() else None for k,m in (("neutral",y==0),("weak",(abs(y)>0)&(abs(y)<=1)),("mid",(abs(y)>1)&(abs(y)<=2)),("strong",abs(y)>2))})
    print("=== V50_RESULT_BEGIN ===");print("RUN",out,"IMPLEMENTATION",SPEC["implementation"],"SEED 18 ONLY TEST_RELEASE=False")
    print("METRICS MAE Corr Acc7 Acc5 Has0Acc Has0F1 Non0Acc Non0F1 (classification %)")
    data={};report={};gs={}
    for f in FOLDS:
        l,_,_,_=prev.reference(f+"_s18a",hist)
        r=read(out/(f+"_fit.json"));q=read(out/(f+"_outer.json"))
        req(q["file_sha256"]==sha(out/(f+"_outer.npz")) and q["fit_lock_sha256"]==sha(out/"fit_lock.json") and q["replay_exact"] and q["state_unchanged"],"Outer binding")
        cs=controls(old,l,f,hist)
        print("FIT",f,"epoch",r["epoch"],"violations",r["fit_violations"],"/",r["fit_n"],"wrong",r["fit_wrong"],"solver",r["solver"])
        for i,part in enumerate(("selection","outer")):
            z=prev.load_npz(out/(f+"_"+part+".npz"))
            for mode,v in cs.items():
                a=v[i];old.dual.check_array(a,l,part);old.dual.paired(z,a);z[mode]=a["pred"]
            data[f,part]=z;mm={m:met(z[m],z["labels"]) for m in modes};gg=gain(mm["native"],mm["v50"]);gs[f,part]=gg
            print("FOLD",f,part)
            for mode in modes:print("ARM",mode,fmt(mm[mode]))
            print("GAIN v50",fmt(gg),"DIAGNOSTIC",diag(z["labels"],z["native"],z["v50"]))
            report[f+"_"+part]=dict(metrics=mm,gain=gg)
    for part in ("selection","outer"):
        req(not set(data["D",part]["groups"])&set(data["E",part]["groups"]),"Fold overlap")
        z={k:np.concatenate([data[f,part][k] for f in FOLDS]) for k in ("labels",*modes)}
        mm={m:met(z[m],z["labels"]) for m in modes};gg=gain(mm["native"],mm["v50"])
        print("POOLED",part)
        for mode in modes:print("ARM",mode,fmt(mm[mode]))
        print("GAIN v50",fmt(gg),"STD_F1_GAIN",*[round(100*gg[k],4) for k in keys[8:]])
        print("DIAGNOSTIC",diag(z["labels"],z["native"],z["v50"]))
        report["pooled_"+part]=dict(metrics=mm,gain=gg)
    mm=report["pooled_outer"]["metrics"];gg=report["pooled_outer"]["gain"]
    checks=dict(outer_mae_gain=gg["MAE_exact"]>=.003,both_outer_positive=all(gs[f,"outer"]["MAE_exact"]>0 for f in FOLDS),
        both_selection_nondecrease=all(gs[f,"selection"]["MAE_exact"]>=0 for f in FOLDS),other_seven_and_standard_f1_nondecrease=all(gg[k]>=-1e-12 for k in keys[1:]),
        binary_strict=any(gg[k]>1e-12 for k in old.BINARY),better_bias_pbr=mm["v50"]["MAE_exact"]<mm["bias_pbr"]["MAE_exact"])
    decision="V50_SEED18_PROMISING_REVIEW_OTHER_SEEDS" if all(checks.values()) else "STOP_SAFE_V50_SEED18_SCREEN_FAILED"
    print("CHECKS",checks);print("DECISION",decision,"TEST_RELEASE=False");print("=== V50_RESULT_END ===",flush=True)
    atomic(out/"report.json",dict(spec=SPEC,metrics=report,checks=checks,decision=decision,test_release=False))
def stage(s,gpus,out,log):
    for start in range(0,len(FOLDS),len(gpus)):
        procs=[]
        for f,g in zip(FOLDS[start:start+len(gpus)],gpus):
            path=log/(s+"_"+f+".log");fh=path.open("w")
            p=subprocess.Popen([sys.executable,"-u",__file__,s,"--fold",f,"--device",str(g),"--out",str(out)],stdout=fh,stderr=subprocess.STDOUT)
            procs.append((p,fh,path));print("START",s,f,"seed18 GPU",g,flush=True)
        errors=[]
        for p,fh,path in procs:
            rc=p.wait();fh.close()
            if rc:print("FAILED",path,"\n",path.read_text()[-6000:],flush=True);errors.append(str(path))
        req(not errors,"Worker failure "+str(errors))
def run(gpus):
    req(1<=len(gpus)<=2 and len(set(gpus))==len(gpus),"Provide one or two GPUs")
    prev.preserve_check();hist=prev.context()
    for f in FOLDS:prev.reference(f+"_s18a",hist)
    tag="v50_fix1_"+time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid());out=ROOT/"audit_outputs"/tag;log=ROOT/"audit_logs"/tag
    out.mkdir(parents=True);log.mkdir(parents=True);print("V50_RUN",out,"LOG",log,flush=True)
    stage("fit",gpus,out,log);atomic(out/"fit_lock.json",lock(out));stage("score",gpus,out,log)
    prev.preserve_check();summary(out)
def main():
    a=argparse.ArgumentParser();a.add_argument("stage",choices=("self-test","preflight","run","fit","score","summary"));a.add_argument("--gpus",default="1,2");a.add_argument("--fold",choices=FOLDS);a.add_argument("--device",type=int);a.add_argument("--out",type=Path);x=a.parse_args()
    selftest()
    if x.stage=="preflight":
        h=prev.context();prev.preserve_check()
        for f in FOLDS:prev.reference(f+"_s18a",h)
        print("V50_PREFLIGHT_PASS",flush=True)
    elif x.stage=="run":run([int(i) for i in x.gpus.split(",")])
    elif x.stage=="fit":fit(x.fold,x.device,x.out)
    elif x.stage=="score":score(x.fold,x.device,x.out)
    elif x.stage=="summary":summary(x.out)
if __name__=="__main__":main()

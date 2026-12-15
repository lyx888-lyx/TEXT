"""V21: CPU-only, locked affine output calibration of unchanged V3.4a.
Fit one common (scale,bias) on V163 D selection predictions; no original
Valid/Test fitting, no checkpoint reselection. D outer and original Valid
must both pass before explicit retrospective scoring of pinned V172 arrays.
No training, no MOSEI. This is a performance diagnostic, not a new EACA claim.
"""
import argparse
from pathlib import Path
import numpy as np
import TEXT_train_v163 as strict
import TEXT_train_v18 as fair
import TEXT_train_v20 as ema
import TEXT_train_v15 as v15
import TEXT_train_v161 as dual
import TEXT_utility_audit_v7 as v7
from TEXT_valid_audit import sha256

require, read, atomic = v15.require, v15.read, v15.atomic
PROTOCOL = "V21 frozen EACA shared affine calibration; D selection fit; D outer and original Valid gate"
SEEDS = (18,1111,1112)
D_JOBS = ("s18a","s1111","s1112")
RULES = ("mae","has0")
D_PINS = {
    "locked_manifest.json":"ab8f3de094e7894408ef1c7261785b2574cf07bab42cf9f6a58c9685d7965c2b",
    "training_lock.json":"d8e3b681aafd072d46bc2a32040156bc6fee0e5853ad4b75f3340fb3fd4c7fa2",
    "release.json":"dfc5542be00bb7c047d3ac3149016f8ebebe0ac31c247ff9be63c6fd99f11b5b",
    "report.json":"5c3407ca5ef01bdcbff3d07932ed011878fd975a395a42c2e10288346e212e16",
}
EMA_PINS = {
    "locked_manifest.json":"e3052373d9140d7f53f9ba77dfb339aa4613845c51088847f3f757d313beba79",
    "training_lock.json":"e4e6ac972ea3edb8ab5e657a3225981e867c576bec6fa8a475cf945a42eba543",
    "screen.json":"f9f39128c6574b62e82e76cead1e6e9769a9ba78e6a5c7df426b271a5b868fe7",
}
SPEC = dict(scale=[round(1+i*.025,3) for i in range(-6,7)],
            bias=[round(i*.025,3) for i in range(-6,7)], penalty=.02,
            fit="pooled ordinary exact MAE plus L1 distance from identity",
            tie="objective, distance, scale, bias", transform="float64 affine then float32; no clipping",
            checkpoint="D single and V172 original mae/has0; never reselect")
GATE = dict(mean_mae_gain=.005,min_positive_seeds=2,
            min_has0_acc=0.,min_has0_f1=0.,min_non0_acc=.003,min_non0_f1=.003,
            max_corr_drop=.005,max_acc5_drop=.01,max_acc7_drop=.01)
LIMITS = [
    "One common two-parameter transform fitted only on D selection predictions; same transform for all seeds and both rules.",
    "D selection labels were used for checkpoint choice. Leave-video-out calibration diagnostic does not remove that selection dependence.",
    "D outer has been used in previous research; original Valid used repeatedly. Neither is a pristine holdout.",
    "D fit models saw 850 training examples; full V172 models saw 1284. Transfer is an empirical hypothesis.",
    "Original Test previously observed; retrospective evaluation of archived predictions, not a fresh GPU forward or blind test.",
    "No architecture change, no new weights, no checkpoint search, no Test fitting. No MOSEI.",
    "Positive affine calibration cannot improve Pearson correlation except numerical rounding; it tests bias/scale, not representation.",
    "Video bootstrap conditions on three seeds; does not measure seed-population uncertainty.",
]
KEYS = ("Has0_acc_2","Has0_F1_score","Non0_acc_2","Non0_F1_score",
        "Mult_acc_5","Mult_acc_7","Corr","MAE_exact")

def pins(root, checks):
    for name, h in checks.items():
        require(sha256(root/name)==h, "Historical fingerprint changed: "+str(root/name))

def transform(p, ab):
    p=np.asarray(p)
    require(np.isfinite(p).all() and ab["scale"]>0, "Invalid prediction/calibration")
    return (p.astype(np.float64)*ab["scale"]+ab["bias"]).astype(np.float32)

def fit(p,y):
    p=np.asarray(p); y=np.asarray(y,dtype=np.float64)
    require(p.shape==y.shape and p.size>0 and np.isfinite(p).all() and np.isfinite(y).all(),"Bad fit arrays")
    rows=[]
    for a in SPEC["scale"]:
        for b in SPEC["bias"]:
            ab=dict(scale=a,bias=b)
            mae=float(np.abs(transform(p,ab).astype(float)-y).mean())
            dist=abs(a-1)+abs(b)
            rows.append((mae+SPEC["penalty"]*dist,dist,a,b))
    _,_,a,b=min(rows)
    return dict(scale=a,bias=b)

def stack(arrays):
    ref=arrays[0]
    for z in arrays: dual.paired(ref,z)
    return np.stack([z["pred"] for z in arrays]), np.broadcast_to(ref["labels"],(len(arrays),len(ref["labels"])))

def get_d(root):
    pins(root,D_PINS); l=read(root/"locked_manifest.json")
    require(l["git_commit"]=="85137ce7647e5d789ad4b09d3036011eee914cc9"
            and l["fold"]["counts"]==dict(fit=850,selection=173,outer=261),"D manifest changed")
    strict.locked(root,l)
    rel=read(root/"release.json")
    require(rel["lock_sha256"]==D_PINS["training_lock.json"] and rel["replays"]==strict.replay_hashes(root,l),"D release binding")
    return l

def d_selection(root):
    l=get_d(root); result=[]
    for j in D_JOBS:
        r,h,z,_=strict.verify(root,l,j,weights=False)
        p=z["pred"][r["best"]["single"]["epoch"]-1]
        result.append(dict(z,pred=p))
    stack(result)
    return result

def d_outer(root):
    l=get_d(root); result=[]
    for j in D_JOBS:
        d=root/"jobs"/j; r,h,z,_=strict.verify(root,l,j,weights=False)
        q=read(d/"outer_report.json"); b=r["best"]["single"]; k=q["rules"]["single"]
        path=d/"single_outer.npz"
        require(q["job"]==j and q["release_sha256"]==D_PINS["release.json"] and
                k["predictions_sha256"]==sha256(path) and k["checkpoint_sha256"]==b["checkpoint_sha256"]
                and k["epoch"]==b["epoch"],"D outer binding")
        ar=dual.load_npz(path); strict.v161.check_array(ar,l,"outer")
        require(v15.both_metrics(ar["pred"],ar["labels"])==k["metrics"],"D outer metrics mismatch")
        result.append(ar)
    stack(result)
    return result

def calibrate(root):
    arr=d_selection(root); p,y=stack(arr); g=arr[0]["groups"]
    require(len(np.unique(g))==8,"D selection video count")
    ab=fit(p,y)
    folds=[]; cv=np.empty_like(p,dtype=np.float32)
    for group in np.unique(g):
        m=g==group; local=fit(p[:,~m],y[:,~m]); cv[:,m]=transform(p[:,m],local)
        folds.append(dict(group=str(group),n=int(m.sum()),parameters=local))
    return dict(parameters=ab,fit_n=int(p.shape[1]),fit_groups=int(len(np.unique(g))),
                fit_mae_raw=float(np.abs(p.astype(float)-y).mean()),
                fit_mae_calibrated=float(np.abs(transform(p,ab).astype(float)-y).mean()),
                leave_video_out_calibration_mae=float(np.abs(cv.astype(float)-y).mean()),folds=folds,
                source_hashes={j:sha256(root/"jobs"/j/"selection_epochs.npz") for j in D_JOBS})

def decomposition(p,y):
    p=np.asarray(p,dtype=float); y=np.asarray(y,dtype=float)
    magnitude=np.abs(np.abs(p)-np.abs(y)); polarity=2*np.minimum(np.abs(p),np.abs(y))*(p*y<0)
    require(np.allclose(magnitude+polarity,np.abs(p-y)),"MAE decomposition")
    return dict(magnitude=float(magnitude.mean()),polarity=float(polarity.mean()),
                bias=float((p-y).mean()),sign_errors_nonzero=int(np.sum((y!=0)&((p>0)!=(y>0)))),
                strong_mae=float(np.abs(p-y)[np.abs(y)>=2].mean()) if np.any(np.abs(y)>=2) else None)

def compare(arrays, ab):
    p,y=stack(arrays); q=transform(p,ab); g=arrays[0]["groups"]
    m0=[v15.both_metrics(x,z) for x,z in zip(p,y)]
    m1=[v15.both_metrics(x,z) for x,z in zip(q,y)]
    def stats(ms):
        return {k:dict(mean=float(np.mean([m[k] for m in ms])),sd=float(np.std([m[k] for m in ms],ddof=1))) for k in ms[0]}
    a,b=stats(m0),stats(m1)
    gains={k:(a[k]["mean"]-b[k]["mean"] if k in ("MAE","MAE_exact") else b[k]["mean"]-a[k]["mean"]) for k in a}
    d=np.abs(p.astype(float)-y)-np.abs(q.astype(float)-y)
    by_seed=[dict(seed=s,raw=m0[i],calibrated=m1[i],mae_gain=float(d[i].mean()),
                  raw_decomposition=decomposition(p[i],y[i]),calibrated_decomposition=decomposition(q[i],y[i]))
             for i,s in enumerate(SEEDS)]
    return dict(n=p.shape[1],n_groups=len(np.unique(g)),raw=a,calibrated=b,mean_gains=gains,
                positive_seeds=sum(row["mae_gain"]>0 for row in by_seed),by_seed=by_seed,
                conditional_video_ci=v7.interval(d.mean(0),g))

def gate(r):
    g=r["mean_gains"]
    checks=dict(mae=g["MAE_exact"]>=GATE["mean_mae_gain"],seeds=r["positive_seeds"]>=GATE["min_positive_seeds"],
        has0=g["Has0_acc_2"]>=GATE["min_has0_acc"],has0_f1=g["Has0_F1_score"]>=GATE["min_has0_f1"],
        non0=g["Non0_acc_2"]>=GATE["min_non0_acc"],non0_f1=g["Non0_F1_score"]>=GATE["min_non0_f1"],
        corr=g["Corr"]>=-GATE["max_corr_drop"],acc5=g["Mult_acc_5"]>=-GATE["max_acc5_drop"],
        acc7=g["Mult_acc_7"]>=-GATE["max_acc7_drop"])
    return dict(passed=all(checks.values()),checks=checks)

def full_valid(droot,root,eroot):
    l=dict(fair.prior(droot,root),prior=str(droot))
    pins(eroot,EMA_PINS); el=read(eroot/"locked_manifest.json"); et=read(eroot/"training_lock.json")
    require(el["git_commit"]=="f730644827cd7a1446d9439372ebd9a5306269a2" and
            Path(el["v172_prior"]).resolve()==root and Path(el["prior"]).resolve()==droot,
            "EMA source mismatch")
    require(read(eroot/"screen.json")["passed"] is False,"Expected stopped V20")
    arrays={k:[] for k in RULES}; diagnostic=[]
    for s in SEEDS:
        j="base"+str(s); r,h,z=fair.verify(root,l,j,archived=True)
        ej="ema"+str(s)
        require(sha256(eroot/"jobs"/ej/"training_report.json")==et["reports"][ej],"EMA report changed")
        er,eh,ez=ema.verify(eroot,el,ej,archived=True)
        dual.paired(z,ez)
        for k in RULES:
            arrays[k].append(dict(z,pred=z["pred"][r["best"][k]["epoch"]-1]))
        y=z["labels"]
        # Descriptive all-epoch frontier: no calibration fitting or reselection.
        raw_mae=np.array([x["metrics"]["MAE_exact"] for x in h]); raw_non0=np.array([x["metrics"]["Non0_acc_2"] for x in h])
        em_mae=np.array([x["metrics"]["MAE_exact"] for x in eh]); em_non0=np.array([x["metrics"]["Non0_acc_2"] for x in eh])
        idx=r["best"]["mae"]["epoch"]-1; ei=er["best"]["mae"]["epoch"]-1
        diagnostic.append(dict(seed=s,raw_selected_epoch=idx+1,ema_selected_epoch=ei+1,
            raw_decomposition=decomposition(z["pred"][idx],y),ema_decomposition=decomposition(ez["pred"][ei],y),
            raw_near_best_mae_epochs=int((raw_mae<=raw_mae.min()+.005).sum()),
            raw_near_best_with_higher_non0=int(((raw_mae<=raw_mae.min()+.005)&(raw_non0>raw_non0[idx])).sum()),
            ema_near_best_mae_epochs=int((em_mae<=em_mae.min()+.005).sum()),
            ema_near_best_with_higher_non0=int(((em_mae<=em_mae.min()+.005)&(em_non0>em_non0[ei])).sum())))
    return l,arrays,diagnostic

def prepare(a):
    out=Path(a.out); d=Path(a.prior).resolve(); r=Path(a.v172_prior).resolve(); e=Path(a.v20_prior).resolve()
    result=calibrate(d)
    out.mkdir(parents=True,exist_ok=False)
    atomic(out/"locked_manifest.json",dict(protocol=PROTOCOL,commit=v15.head(),prior=str(d),v172_prior=str(r),v20_prior=str(e),
        spec=SPEC,gate=GATE,calibration=result,limitations=LIMITS))
    print("V21_CALIBRATION_LOCKED",result,flush=True)

def load_lock(out):
    l=read(out/"locked_manifest.json")
    require(l["protocol"]==PROTOCOL and l["commit"]==v15.head() and l["spec"]==SPEC and l["gate"]==GATE,"Lock mismatch")
    require(l["calibration"]==calibrate(Path(l["prior"])),"Calibration changed")
    return l

def screen_result(out,l):
    d,r,e=[Path(l[k]) for k in ("prior","v172_prior","v20_prior")]
    ab=l["calibration"]["parameters"]
    outer=compare(d_outer(d),ab)
    _,valid,diagnostic=full_valid(d,r,e)
    v={k:compare(valid[k],ab) for k in RULES}
    gates={"D_outer":gate(outer),"original_valid":gate(v["mae"])}
    return dict(status="complete",protocol=PROTOCOL,passed=all(x["passed"] for x in gates.values()),
                manifest_sha256=sha256(out/"locked_manifest.json"),gates=gates,D_outer=outer,
                original_valid=v,trajectory_diagnostics=diagnostic,limitations=LIMITS)

def screen(a):
    out=Path(a.out); l=load_lock(out)
    require(not (out/"screen.json").exists(),"Already screened")
    r=screen_result(out,l); atomic(out/"screen.json",r)
    print("V21_SCREEN_PASS" if r["passed"] else "STOP_SAFE_V21_SCREEN_FAILED",r["gates"],
          {k:r[k]["mean_gains"]["MAE_exact"] for k in ("D_outer",)},r["original_valid"]["mae"]["mean_gains"],flush=True)

def score(a):
    out=Path(a.out); l=load_lock(out)
    require(a.release_test,"Explicit --release-test required")
    require(not (out/"release.json").exists() and not (out/"report.json").exists(),"Already released")
    sc=read(out/"screen.json")
    require(sc["passed"] is True and sc==screen_result(out,l),"STOP_SAFE_V21_SCREEN_FAILED")
    root=Path(l["v172_prior"]); droot=Path(l["prior"])
    old=dict(fair.prior(droot,root),prior=str(droot)); pins(root,fair.PINS)
    atomic(out/"release.json",dict(explicit_test_authorization=True,screen_sha256=sha256(out/"screen.json"),
                                    manifest_sha256=sha256(out/"locked_manifest.json")))
    arrays={k:[] for k in RULES}; info=None
    for s in SEEDS:
        j="base"+str(s); d=root/"jobs"/j; r,h,z=fair.verify(root,old,j,archived=True)
        q=read(d/"test_report.json")
        require(q["job"]==j and q["lock_sha256"]==fair.PINS["training_lock.json"]
                and q["release_sha256"]==fair.PINS["release.json"] and set(q["rules"])==set(RULES),"Test report binding")
        if info is None: info=q["test_info"]
        require(info==q["test_info"] and info["n"]==686 and len(set(info["groups"]))==31,"Test split mismatch")
        for part in old["splits"].values(): ema.disjoint(info,part)
        for k in RULES:
            b=q["rules"][k]; chosen=r["best"][k]; path=d/(k+"_test.npz")
            require(b["epoch"]==chosen["epoch"] and b["checkpoint_sha256"]==chosen["checkpoint_sha256"]
                    and b["max_abs"]==0. and b["prob_max_abs"] is None and b["predictions_sha256"]==sha256(path),"Test array binding")
            ar=dual.load_npz(path); fair.bind(ar,info)
            require(v15.both_metrics(ar["pred"],ar["labels"])==b["metrics"],"Test metrics mismatch")
            arrays[k].append(ar)
    ab=l["calibration"]["parameters"]; report={k:compare(arrays[k],ab) for k in RULES}
    for r in report.values():
        r["paper_raw"]=ema.paper_compare({k:x["mean"] for k,x in r["raw"].items()})
        r["paper_calibrated"]=ema.paper_compare({k:x["mean"] for k,x in r["calibrated"].items()})
        r["all_eight_improved_vs_v34a"]=all(r["mean_gains"][k]>0 for k in KEYS)
    ref=arrays["mae"][0]; combined={k:ref[k] for k in ("labels","ids","groups")}
    for k in RULES:
        for s,ar in zip(SEEDS,arrays[k]):
            dual.paired(ref,ar); combined[f"base{s}_{k}"]=ar["pred"]; combined[f"cal{s}_{k}"]=transform(ar["pred"],ab)
    np.savez_compressed(out/"test_predictions.npz",**combined)
    atomic(out/"report.json",dict(status="complete",protocol=PROTOCOL,primary_rule="mae",secondary_rule="has0",
        parameters=ab,results=report,predictions_sha256=sha256(out/"test_predictions.npz"),
        release_sha256=sha256(out/"release.json"),limitations=LIMITS))
    print("V21_RETROSPECTIVE_TEST_COMPLETE",report["mae"]["paper_calibrated"],flush=True)

def self_test():
    p=np.array([-2.,-1.,0.,1.,2.],dtype=np.float32)
    require(np.array_equal(transform(p,dict(scale=1.,bias=0.)),p),"Identity")
    require(fit(p,p)==dict(scale=1.,bias=0.),"Identity fit")
    y=transform(p,dict(scale=1.1,bias=.1))
    require(fit(p,y)==dict(scale=1.1,bias=.1),"Known affine fit")
    require(np.all(np.diff(transform(p,dict(scale=.85,bias=-.15)))>0),"Monotonicity")
    require(abs(decomposition(p,-p)["polarity"]-2*np.abs(p).mean())<1e-7,"Decomposition")
    g={k:0. for k in KEYS}; g.update(MAE_exact=.006,Non0_acc_2=.004,Non0_F1_score=.004)
    require(gate(dict(mean_gains=g,positive_seeds=2))["passed"],"Gate positive case")
    g["MAE_exact"]=-.001
    require(not gate(dict(mean_gains=g,positive_seeds=3))["passed"],"Gate negative case")
    print("V21_CPU_SELF_TEST_PASS",flush=True)

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test")
    q=sub.add_parser("prepare")
    for name in ("out","prior","v172-prior","v20-prior"): q.add_argument("--"+name,required=True)
    q=sub.add_parser("screen"); q.add_argument("--out",required=True)
    q=sub.add_parser("score"); q.add_argument("--out",required=True); q.add_argument("--release-test",action="store_true")
    a=p.parse_args()
    if a.mode=="self-test": self_test()
    elif a.mode=="prepare": prepare(a)
    elif a.mode=="screen": screen(a)
    else: score(a)

if __name__=="__main__":
    main()

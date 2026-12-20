"""V53: read-only seed18 factorial complementarity audit.
No optimizer, no model inference, no original Valid/Test scoring, no selection
of a new model. All D/E outputs are already archived development predictions.
"""
import argparse
import json
import os
import time
from pathlib import Path
import numpy as np

MODES = ("base", "shared", "base_pbr", "shared_pbr")
KEYS = ("MAE_exact", "Corr", "Mult_acc_7", "Mult_acc_5", "Has0_acc_2",
        "Has0_F1_score", "Non0_acc_2", "Non0_F1_score",
        "Has0_F1_standard_weighted", "Non0_F1_standard_weighted")
FOLDS = ("D", "E")
PARTS = ("selection", "outer")

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def sign(x):
    return np.where(x >= 0, 1., -1.)

def audit(z):
    y = np.asarray(z["labels"], dtype=np.float64).reshape(-1)
    a = np.stack([np.asarray(z[k], dtype=np.float64).reshape(-1) for k in MODES])
    require(a.shape == (4, len(y)) and np.isfinite(a).all() and np.isfinite(y).all(), "Invalid predictions")
    p, b = a[3], a[0]
    nz = y != 0
    wrong = (p > 0) != (y > 0)
    w_all = (a > 0) != (y[None, :] > 0)
    err = abs(p-y)
    mag = abs(abs(p)-abs(y))
    ds = sign(a) != sign(p)
    unanimous = np.all(ds[:3], axis=0)
    # Fixed controls, not candidate screening or fitted policies.
    controls = {
        "base_sign": sign(b) * abs(p),
        "unanimous_other_sign": np.where(unanimous, -sign(p), sign(p))*abs(p),
        "max_margin_sign": sign(a[np.argmax(abs(a), axis=0), np.arange(len(y))])*abs(p),
    }
    def change(q, mask=None):
        if mask is None:
            mask = np.ones(len(y), dtype=bool)
        qw = (q>0)!=(y>0)
        return dict(n=int(mask.sum()), nonzero=int((mask&nz).sum()),
                    fixed=int((mask&nz&wrong&~qw).sum()),
                    introduced=int((mask&nz&~wrong&qw).sum()),
                    mae_gain=float(np.mean((err-abs(q-y))[mask])) if mask.any() else None)
    # Label-accessing oracles are descriptive upper bounds for specific choices.
    candidate_signs = sign(a)*abs(p)
    best_sign_err = np.min(abs(candidate_signs-y), axis=0)
    best_mag_err = np.min(abs(sign(p)*abs(a)-y), axis=0)
    best_model_err = np.min(abs(a-y),axis=0)
    all_correct_sign_err = abs(sign(y)*abs(p)-y)
    def slice_stats(mask):
        if not mask.any():
            return {"n":0}
        return dict(n=int(mask.sum()), anchor_mae=float(err[mask].mean()),
            magnitude_error=float(mag[mask].mean()),
            extra_polarity_error=float((err-mag)[mask].mean()),
            sign_oracle_gain=float((err-best_sign_err)[mask].mean()),
            mag_oracle_gain=float((err-best_mag_err)[mask].mean()),
            model_oracle_gain=float((err-best_model_err)[mask].mean()))
    result = dict(n=len(y), nonzero=int(nz.sum()),
        anchor_wrong=int((wrong&nz).sum()), 
        all_four_wrong=int((np.all(w_all, axis=0)&nz).sum()),
        anchor_wrong_recoverable=int((wrong&nz&np.any(~w_all[:3],axis=0)).sum()),
        pairwise_base=dict(disagree_nonzero=int((ds[0]&nz).sum()),
            base_correct_anchor_wrong=int((wrong&nz&~w_all[0]).sum()),
            anchor_correct_base_wrong=int((~wrong&nz&w_all[0]).sum())),
        unanimous=change(controls["unanimous_other_sign"],unanimous),
        confidence=dict(base_larger=change(controls["base_sign"],ds[0]&(abs(b)>abs(p))),
                        anchor_larger_or_equal=change(controls["base_sign"],ds[0]&(abs(b)<=abs(p)))),
        controls={k:change(q) for k,q in controls.items()},
        oracle=slice_stats(np.ones(len(y),dtype=bool)),
        ideal_any_sign_gain=float((err-all_correct_sign_err).mean()),
        strength={k:slice_stats(m) for k,m in {
            "neutral": y==0, "weak": nz&(abs(y)<=1),
            "mid": (abs(y)>1)&(abs(y)<=2), "strong": abs(y)>2}.items()})
    return result, controls

def selftest():
    z=dict(labels=np.array([-2.,1.,0.,3.]),base=np.array([-1.,-1.,.2,2.]),
           shared=np.array([-1.,-1.,.2,3.]),base_pbr=np.array([-1.,-1.,.2,3.]),
           shared_pbr=np.array([1.,1.,.2,1.]))
    r,c=audit(z)
    require(r["anchor_wrong"]==1 and r["all_four_wrong"]==0 and r["anchor_wrong_recoverable"]==1,"Oracle count")
    require(r["unanimous"]["fixed"]==1 and r["unanimous"]["introduced"]==1,"Control count")
    require(abs(r["oracle"]["sign_oracle_gain"]-.5)<1e-12,"Sign oracle")
    require(np.allclose(c["unanimous_other_sign"],[-1,-1,.2,1]),"Control sign")
    print("V53_NUMPY_SELF_TEST_PASS",flush=True)

def load_fold(prev,old,hist,fold):
    l,d,r,_=prev.reference(fold+"_s18a",hist)
    arms={}
    for mode in ("base","shared"):
        a,s,e=old.control(l,"s18a",mode)["single"]
        arms[mode]=(s,a,e)
    root=prev.PRIOR/fold
    for mode in ("base_pbr","shared_pbr"):
        j=mode+"_s18a"; d=root/"jobs"/j
        b=hist["bindings"][fold]; t=prev.read(root/"training_lock.json"); rel=prev.read(root/"release.json")
        r=prev.read(d/"training_report.json"); o=prev.read(d/"outer_report.json")["rules"]["single"]
        require(prev.sha256(d/"training_report.json")==t["reports"][j]
             and prev.sha256(d/"replay.json")==rel["replays"][j]
             and prev.sha256(d/"outer_report.json")==b["outer_reports"][j],"Artifact binding "+j)
        require(r["config"]["variant"]==mode and r["config"]["seed"]==18 and r["status"]=="complete","Config "+j)
        for name,h in r["files"].items():
            require(prev.sha256(d/name)==h,"Historical file changed "+j+"/"+name)
        bb=r["best"]["single"]
        require(bb["epoch"]==o["epoch"] and bb["checkpoint_sha256"]==o["checkpoint_sha256"]
                and o["max_abs"]==0 and prev.sha256(d/"single_outer.npz")==o["predictions_sha256"],"Outer choice "+j)
        a=old.dual.load_npz(d/"single_outer.npz"); s=old.dual.load_npz(d/"selection_epochs.npz")
        arms[mode]=(dict(s,pred=s["pred"][bb["epoch"]-1]),a,bb["epoch"])
    out={}
    for i,part in enumerate(PARTS):
        ref=arms["shared_pbr"][i]
        z={k:ref[k] for k in ("ids","labels","groups")}
        for mode in MODES:
            a=arms[mode][i]
            old.dual.check_array(a,l,part);old.dual.paired(ref,a)
            z[mode]=a["pred"]
        out[part]=z
    return out,{k:int(v[2]) for k,v in arms.items()}

def summarize(z,met):
    d,ctrl=audit(z)
    mm={k:met(np.asarray(p,dtype=np.float32),z["labels"]) for k,p in
        {**{k:z[k] for k in MODES},**ctrl}.items()}
    return dict(diagnostic=d,metrics=mm)

def fmt(m):
    return " ".join([f"{m[KEYS[0]]:.6f}",f"{m[KEYS[1]]:.5f}"]+[f"{100*m[k]:.2f}" for k in KEYS[2:8]])

def run():
    import TEXT_probe_v38a as prev
    _,old=prev.dependencies()
    hist=prev.context()
    out=prev.ROOT/"audit_outputs"/("v53_"+time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid()))
    out.mkdir(parents=True,exist_ok=False)
    data={};epochs={};report={}
    for f in FOLDS:
        data[f],epochs[f]=load_fold(prev,old,hist,f)
    for part in PARTS:
        require(not set(data["D"][part]["groups"])&set(data["E"][part]["groups"]),"Fold overlap")
        for f in FOLDS:
            z=data[f][part];report[f+"_"+part]=summarize(z,old.v15.both_metrics)
            prev.save_npz(out/(f+"_"+part+".npz"),**z)
        z={k:np.concatenate([data[f][part][k] for f in FOLDS]) for k in data["D"][part]}
        report["pooled_"+part]=summarize(z,old.v15.both_metrics)
    result=dict(spec="V53 seed18 archived factorial complementarity diagnostic, no fitting or promotion",
                epochs=epochs,report=report,original_test_release=False,
                original_valid_access=False,neural_optimizer_steps=0,
                artifact_hashes={p.name:prev.sha256(p) for p in out.glob("*.npz")})
    prev.atomic(out/"report.json",result)
    print("=== V53_RESULT_BEGIN ===")
    print("RUN",out,"SEED 18 CPU ARCHIVED PREDICTIONS ONLY TEST_RELEASE=False")
    print("METRICS MAE Corr Acc7 Acc5 Has0Acc Has0F1 Non0Acc Non0F1 (classification %)")
    print("EPOCHS",epochs)
    for name,r in report.items():
        print("SPLIT",name)
        for k,m in r["metrics"].items():print("ARM",k,fmt(m))
        d=r["diagnostic"]
        print("WRONG",d["anchor_wrong"],"all_four_wrong",d["all_four_wrong"],"recoverable",d["anchor_wrong_recoverable"],"nonzero",d["nonzero"])
        print("PAIRWISE",json.dumps(d["pairwise_base"]))
        print("CONFIDENCE",json.dumps(d["confidence"]))
        print("UNANIMOUS",json.dumps(d["unanimous"]))
        print("ORACLE",json.dumps(d["oracle"]),"ideal_any_sign_gain",d["ideal_any_sign_gain"])
        print("CONTROLS",json.dumps(d["controls"]))
        print("STRENGTH",json.dumps(d["strength"]))
    print("DECISION DIAGNOSTIC_ONLY_NO_AUTOMATIC_PROMOTION TEST_RELEASE=False")
    print("=== V53_RESULT_END ===",flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("selftest","run"))
    a=ap.parse_args();selftest()
    if a.stage=="run":run()

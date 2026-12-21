"""V57A: fixed, no-fit, paired fusion-path polarity/magnitude diagnostic.
V56 and native order use the SAME trained V56 model, gate, and inputs.
Also show a two-checkpoint sign/magnitude combination as diagnostic only.
Only historical Train-derived Selection and Outer, no official Valid/Test.
"""
import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time
import numpy as np

ROOT=Path(__file__).resolve().parent
PILOT_TAG="20261221_040451_1755381"
CONFIRM_TAG="20261221_065905_1758612"
CONFIRM_SHA="6c59cb4ce3371593639401daa4c9bafb155378241724e66151809ec221823af7"
ARMS=("shared_pbr","v56","same_model_native","same_model_sign_v56_mag","historical_sign_v56_mag")
SEEDS=(18,1111,1112)
FOLDS=("D","E")

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def load_confirm():
    p=Path(os.environ["V56C_SCRIPT"]).resolve()
    require(p.parent==ROOT and sha(p)==CONFIRM_SHA,"Confirmation script hash")
    spec=importlib.util.spec_from_file_location("_v56c_locked",p)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.locations(CONFIRM_TAG)
    return m

def anchor_sign(anchor,magnitude):
    # No label or fitted coefficient; an exactly zero anchor remains zero.
    return np.sign(anchor)*np.abs(magnitude)

def error_diag(y,p,q):
    y,p,q=(np.asarray(x,dtype=np.float64) for x in (y,p,q))
    nz=y!=0
    w=nz&((p>0)!=(y>0)); ww=nz&((q>0)!=(y>0))
    e=np.abs(p-y)-np.abs(q-y)
    mag=np.abs(np.abs(p)-np.abs(y))-np.abs(np.abs(q)-np.abs(y))
    return dict(mae_gain=float(e.mean()),magnitude_gain=float(mag.mean()),
        extra_polarity_gain=float((e-mag).mean()),fixed=int((w&~ww).sum()),
        introduced=int((~w&ww).sum()),nonzero_wrong=int(ww.sum()),
        sign_disagreements=int((nz&((p>0)!=(q>0))).sum()))

def self_test():
    a=np.array([-2.,0.,3.,-1.],dtype=np.float32)
    b=np.array([1.,2.,-2.,0.],dtype=np.float32)
    q=anchor_sign(a,b)
    require(np.array_equal(q,[-1.,0.,2.,0.]),"sign anchor")
    d=error_diag(np.array([-1.,0.,2.,1.]),b,q)
    require(d["fixed"]==2 and d["introduced"]==0,"error counts")
    require(abs(d["mae_gain"]-d["magnitude_gain"]-d["extra_polarity_gain"])<1e-12,"error decomposition")

def bind(m):
    m.preserve_check()
    r=m.read(m.OUT/"report.json")
    require(r["status"]=="complete" and r["decision"]=="STOP_SAFE_V56C_THREE_SEED_SCREEN_FAILED"
       and r["original_test_release"] is False and r["original_valid_access"] is False
       and r["spec"]==m.SPEC,"Unexpected confirmation record")
    for n,h in r["comparison_sha256"].items():require(sha(m.OUT/n)==h,"Comparison changed")
    m.gate_audit()
    require(m.read(m.OUT/"release.json")==m.release_record(),"Confirmation lock")
    pilot=m.archived_module()
    require(m.seed18_record(pilot)==m.get_lock()["seed18"]==r["seed18"],"Pilot binding")
    return pilot,r

def examine(m,pilot,job,gpu,output):
    c=m.ALL_JOBS[job]; f,ref,seed=c["fold"],c["ref"],c["seed"]
    active=pilot if seed==18 else m
    d=active.OUT/"jobs"/job
    r,h,z=active.verify(job); l,ma,full,ix,_=active.setup(job,gpu)
    b=r["best"]["single"]
    report=active.read(d/"outer_report.json")
    require(report["job"]==job and report["choice"]==b and report["max_abs"]==0.
      and report["state_unchanged"] is True and report["release_sha256"]==sha(active.OUT/"release.json")
      and report["predictions_sha256"]==sha(d/"single_outer.npz"),"Outer binding")
    _,historical,hr,_=active.reference(job)
    hb=hr["best"]["single"]
    historical_sel=active.dual.load_npz(historical/"selection_epochs.npz")
    historical_outer=active.dual.load_npz(historical/"single_outer.npz")
    model=active.v25.load_weights(l,ref,ma,d,r,h,"single").requires_grad_(True)
    metric=active.MetricsTop().getMetics("mosi")
    saved_outer=active.dual.load_npz(d/"single_outer.npz")
    records={}
    with active.old.patch(model,"shared_pbr"):
        for split in ("selection","outer"):
            x,target,i,g=active.v15.subset(*full,ix[split]); y=target.numpy()
            # Keep the original selection/outer order for exact checkpoint replay.
            meta=dict(ids=i,groups=g,labels=y)
            saved=dict(z,pred=z["pred"][b["epoch"]-1]) if split=="selection" else saved_outer
            hist=dict(historical_sel,pred=historical_sel["pred"][hb["epoch"]-1]) if split=="selection" else historical_outer
            active.dual.paired(meta,saved);active.dual.paired(meta,hist)
            active.dual.check_array(saved,l,split);active.dual.check_array(hist,l,split)
            mm,p,_=active.candidate_eval(model,x,target,ma,metric,inspect=True)
            require(np.array_equal(p,saved["pred"]),"V56 exact replay "+job+" "+split)
            if split=="selection":require(mm==b["metrics"],"Selection metric")
            else:require(active.v15.both_metrics(p,y)==report["metrics"],"Outer metric")
            _,native,_=active.tr.evaluate(model,x,target,ma,metric)
            _,repeat,_=active.candidate_eval(model,x,target,ma,metric)
            require(np.array_equal(p,repeat),"Native path affected V56 replay")
            q=anchor_sign(native,p)
            v=anchor_sign(hist["pred"],p)
            arr=dict(meta,shared_pbr=hist["pred"],v56=p,same_model_native=native,
                same_model_sign_v56_mag=q,historical_sign_v56_mag=v)
            require(all(np.isfinite(arr[k]).all() for k in ARMS),"Nonfinite prediction")
            path=output/(job+"_"+split+".npz")
            np.savez_compressed(path,**arr)
            records[split]=dict(file=path.name,sha256=sha(path),n=len(y),replay_max_abs=0.)
            print("REPLAY",job,split,"N",len(y),"exact",True,flush=True)
    require(active.det.full_state(model)==h[b["epoch"]-1]["full_state"],"Checkpoint state changed")
    del model,full,x,target
    gc.collect()
    active.torch.cuda.empty_cache()
    return dict(epoch=b["epoch"],checkpoint_sha256=b["checkpoint_sha256"],records=records)

def summarize(m,pilot,out,records):
    # Selection folds may overlap; summarize separately then take equal-fold mean.
    # Outer is disjoint; concatenate within seed and average seed metrics.
    table={}; diags={}
    for split in ("selection","outer"):
        for seed in SEEDS:
            ref="s18a" if seed==18 else "s"+str(seed)
            folds=[]
            for f in FOLDS:
                k=f+"_"+ref; rec=records[k]["records"][split]
                p=out/rec["file"]; require(sha(p)==rec["sha256"],"Probe changed")
                folds.append(m.dual.load_npz(p))
            if split=="outer":
                require(not set(folds[0]["groups"])&set(folds[1]["groups"]),"Outer group overlap")
                pool={k:np.concatenate([z[k] for z in folds]) for k in ("labels",*ARMS)}
                samples=[pool]
            else:samples=folds
            for arm in ARMS:
                ms=[m.v15.both_metrics(z[arm],z["labels"]) for z in samples]
                mm=m.mean([{k:d[k] for k in m.METRICS} for d in ms])
                table[split,seed,arm]=mm
            if split=="outer":
                y=pool["labels"]; p=pool["v56"]; a=pool["same_model_native"]
                nz=y!=0; diff=nz&((p>0)!=(a>0))
                diags[str(seed)]=dict(disagreement_nonzero=int(diff.sum()),
                    native_correct_on_disagreement=int((diff&((a>0)==(y>0))).sum()),
                    v56_correct_on_disagreement=int((diff&((p>0)==(y>0))).sum()),
                    per_arm={arm:error_diag(y,p,pool[arm]) for arm in ARMS if arm!="v56"})
    def fmt(mm):
        return " ".join([f"{mm[m.METRICS[0]]:.6f}",f"{mm[m.METRICS[1]]:.5f}"]+
                        [f"{mm[k]*100:.2f}" for k in m.METRICS[2:8]])
    rows=[dict(split=s,seed=seed,arm=a,metrics=mm) for (s,seed,a),mm in table.items()]
    means={}
    for split in ("selection","outer"):
        means[split]={a:m.mean([table[split,seed,a] for seed in SEEDS]) for a in ARMS}
    diag_report=dict(status="complete",diagnostic_only=True,training_steps=0,official_valid_access=False,
        official_test_release=False,records=records,metrics=rows,means=means,diagnostics=diags,
        limitations=["Same-model native path was not directly optimized during V56 training.",
          "Sign-magnitude hybrids are descriptive only, not trained methods or promotion candidates.",
          "Historical sign hybrid uses two checkpoints; no final deployment claim.",
          "All D/E folds have been repeatedly viewed; seeds share videos."])
    m.atomic(out/"report.json",diag_report)
    print("=== V57A_RESULT_BEGIN ===")
    print("RUN",out,"DIAGNOSTIC_ONLY","TRAIN_STEPS=0","TEST_RELEASE=False")
    print("METRICS MAE Corr Acc7 Acc5 Has0Acc Has0F1 Non0Acc Non0F1 (classification %)")
    for split in ("selection","outer"):
        print("SPLIT",split,"FOLD_MEAN" if split=="selection" else "POOLED_DE")
        for seed in SEEDS:
            for a in ARMS:print("SEED",seed,a,fmt(table[split,seed,a]))
        for a in ARMS:print("MEAN3",a,fmt(means[split][a]))
        for a in ARMS[2:]:
            print("GAIN_VS_V56",a,fmt(m.gain(means[split]["v56"],means[split][a])))
            print("GAIN_VS_SHARED_PBR",a,fmt(m.gain(means[split]["shared_pbr"],means[split][a])))
    print("DIAGNOSTIC",json.dumps(diags,sort_keys=True,separators=(",",":")))
    print("=== V57A_RESULT_END ===",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--device",type=int,default=0);p.add_argument("--self-test",action="store_true")
    a=p.parse_args(); self_test()
    if a.self_test:
        print("V57A_NUMPY_SELF_TEST_PASS");return
    os.chdir(ROOT)
    m=load_confirm(); pilot,r=bind(m)
    require(m.torch.cuda.is_available() and 0<=a.device<m.torch.cuda.device_count(),"GPU unavailable")
    out=ROOT/"audit_outputs"/("v57a_"+time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid()))
    out.mkdir(parents=True,exist_ok=False)
    print("V57A_RUN",out,"GPU",a.device,flush=True)
    records={}
    for job in m.ALL_JOBS:
        records[job]=examine(m,pilot,job,a.device,out)
        m.atomic(out/"progress.json",records)
    m.preserve_check()
    summarize(m,pilot,out,records)

if __name__=="__main__":main()

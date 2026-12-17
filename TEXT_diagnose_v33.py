"""V33: locked, frozen D/E three-seed modality intervention diagnostic.
No new training, no Original Valid/Test access. One candidate locked on
Selection before any new Outer inference; all other Outer contrasts diagnostic.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse, gc, subprocess, sys, tarfile, time
from pathlib import Path
from contextlib import contextmanager
from types import SimpleNamespace
import numpy as np
import torch
import TEXT_train_v27 as old
from TEXT_train_v27 import v25,v15,dual,tr,det,sha256,MetricsTop,require,read,atomic

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"audit_outputs/v33_modality_diagnostic"
LOG=ROOT/"audit_logs/v33"
ARCHIVE=ROOT/"TEXT_v33_modality_diagnostic_results.tar.gz"
PRIOR=ROOT/"audit_outputs/v27_mosi_eaca_polarity_boundary"
HEAD="5a17ae9ed747d1444373bd5d9195d82bb3a0ad14"
V27_HEAD="bc474a18ef1e1efd98adaaf68e0657567c3924be"
V27_PIN="f45c3c2de0df27d5fa4b2fd4a591ae2c5b605bc0c5be5fba82002641fefe2459"
V27_MANIFEST_PINS={"D":"fc899989ab578f9274b7bc5b72c5a11cc14b8f84ebf34bd14c10d84dfb9f85af",
                   "E":"8aaaa159ed33f9f3bf922648db1dd43bb72582c37bed28824d38a82e0c40aff0"}
V32=ROOT/"audit_outputs/v32_intensity_ranking/report.json"
V32_PIN="cf14df810ed043fe4e9939a35374462aca2ac52167b83f00fc56d0ea5ff21da0"
FOLDS=("D","E")
SEEDS=("s18a","s1111","s1112")
JOBS={f+"_"+s:dict(fold=f,ref=s,seed=old.SEEDS[s]) for f in FOLDS for s in SEEDS}
# raw_update: raw feature K/V cross-attention update before addition to explanation target.
# gate: post-MoE audio/visual mixture weights; all three weights renormalized.
CASES={"native":dict(raw_update=[1.,1.],gate=[1.,1.,1.],swap=[])}
for kind in ("raw_update","gate"):
    for target in ("a","v","av"):
        for value,tag in ((.5,"half"),(0.,"off")):
            c=dict(raw_update=[1.,1.],gate=[1.,1.,1.],swap=[])
            ix=(0,1) if target=="av" else ((0,) if target=="a" else (1,))
            for k in ix: c[kind][k+(kind=="gate")]=value
            CASES[kind+"_"+target+"_"+tag]=c
for name,keys in {
    "donor_raw_a":["audio"],"donor_raw_v":["visual"],"donor_raw_av":["audio","visual"],
    "donor_clue_a":["audio_clue"],"donor_clue_v":["visual_clue"],"donor_clue_av":["audio_clue","visual_clue"],
    "donor_bundle_a":["audio","audio_clue"],"donor_bundle_v":["visual","visual_clue"],
}.items():
    CASES[name]=dict(raw_update=[1.,1.],gate=[1.,1.,1.],swap=keys)
CANDIDATES=tuple(k for k in CASES if k.endswith("_half"))
SEL_CASES=("native",)+CANDIDATES
OUT_CASES=tuple(CASES)
BINARY=old.BINARY
ORDINAL=("Mult_acc_5","Mult_acc_7")
GATE=dict(selection_mae_gain=.003,outer_mae_gain=.005,each_fold_mae_gain=0.,
    min_pooled_positive_seeds=2,max_corr_drop=.002,binary_nondecrease=True,
    acc5_acc7_nondecrease=True)
SPEC=dict(protocol="V33 frozen modality diagnostic",folds=list(FOLDS),jobs=JOBS,
    cases=CASES,candidate_cases=list(CANDIDATES),selection_cases=list(SEL_CASES),outer_cases=list(OUT_CASES),
    checkpoint="V27 Shared+PBR single best selection MAE, exact replay",
    donor="label-free deterministic cross-video bijection within each split; same donors for all swap cases",
    gate=GATE,selection="one common half case: select only if all Selection checks pass; maximum mean MAE gain, lexical tie",
    outer="lock candidate (or None) before all Outer inference. No case swapping after scoring.",
    original_valid_access=False,original_test_access=False,optimizer_steps=0)
LIMITS=[
 "D/E are reused Train-derived development partitions; their fit groups overlap, not independent test sets.",
 "Frozen intervention only, not a retrained model. Selection and Outer previously inspected in prior work.",
 "The source raw A/V K/V update is added to the explanation target residual. Scaling it is not removal of explanations.",
 "Gate weights are post-MoE mixture weights; each stream can contain mixed modalities. Not causal modality importance.",
 "Donor interventions change alignment and content jointly and can produce distribution shift.",
 "Off and donor cases are diagnostics only, excluded from pre-Outer candidate selection.",
 "Both label-conditional gains and sample oracle are descriptive, not deployable.",
 "Three seeds share samples; aggregate across seeds, do not treat them as independent observations.",
 "No optimizer steps, no Test scoring, no automatic promotion. Future candidate requires confirmatory development screen."
]

def context():
    require(v15.head()==HEAD and not subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],text=True).strip(),"Keep V28 tracked HEAD")
    require(os.environ.get("PYTHONHASHSEED")=="18" and os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8" and "CUDA_VISIBLE_DEVICES" not in os.environ,"Launch environment")
    require(sha256(PRIOR/"report.json")==V27_PIN and sha256(V32)==V32_PIN,"Historical report changed")
    h=read(PRIOR/"report.json"); q=read(V32)
    require(h["status"]==q["status"]=="complete" and h["original_test_release"] is False
        and q["original_test_release"] is False and q["original_valid_access"] is False
        and q["decision"]=="STOP_SAFE_V32_SCREEN_FAILED","History binding")
    require(old.SEEDS=={"s18a":18,"s1111":1111,"s1112":1112},"Seed protocol")
    return h

def historical_manifest(root,f):
    # Archived V27 commit is distinct from current V33 runtime HEAD.
    l=read(root/"locked_manifest.json")
    base=old.historical(l)
    expected=base["fold"] if f=="D" else read(Path(l["v26_prior"])/"locked_manifest.json")["fold"]
    checks=dict(protocol=l["protocol"]==old.PROTOCOL,
        historical_commit=l["git_commit"]==V27_HEAD,
        jobs=l["jobs"]==old.JOBS,rules=l["rules"]==list(old.RULES),
        epochs=l["epochs"]==old.EPOCHS,spec=l["spec"]==old.SPEC,gate=l["gate"]==old.GATE,
        v25_pins=l["v25_pins"]==old.v26.V25_PINS,v26_pins=l["v26_pins"]==old.V26_PINS,
        bert_hashes=l["bert_hashes"]==base["bert_hashes"],fold=l["fold"]==expected,
        manifest_pin=sha256(root/"locked_manifest.json")==V27_MANIFEST_PINS[f])
    require(all(checks.values()),"Historical V27 manifest mismatch "+f+": "+str([k for k,x in checks.items() if not x]))
    require(sha256(l["data"])==l["data_sha256"]==v15.DATA_SHA,"Data changed")
    return l

def reference(job,history):
    c=JOBS[job]; f=c["fold"]; s=c["ref"]; old.configure(f)
    root=PRIOR/f; bind=history["bindings"][f]; j="shared_pbr_"+s; d=root/"jobs"/j
    for name,key in (("locked_manifest.json","manifest"),("training_lock.json","lock"),("release.json","release")):
        require(sha256(root/name)==bind[key],"V27 binding "+f+"/"+name)
    l=historical_manifest(root,f); t=read(root/"training_lock.json"); rel=read(root/"release.json")
    require(sha256(d/"training_report.json")==t["reports"][j] and sha256(d/"replay.json")==rel["replays"][j]
        and sha256(d/"outer_report.json")==bind["outer_reports"][j],"V27 job binding "+job)
    r=read(d/"training_report.json"); b=r["best"]["single"]; q=read(d/"outer_report.json")["rules"]["single"]
    require(r["status"]=="complete" and r["config"]["variant"]=="shared_pbr" and r["config"]["seed"]==c["seed"]
        and r["config"]["manifest_sha256"]==bind["manifest"] and q["epoch"]==b["epoch"]
        and q["checkpoint_sha256"]==b["checkpoint_sha256"] and q["max_abs"]==0.,"V27 metadata "+job)
    for n,h in r["files"].items(): require(sha256(d/n)==h,"Historical file changed "+job+"/"+n)
    require(sha256(d/"single_outer.npz")==q["predictions_sha256"],"Outer artifact changed")
    require((d/"single.pth").is_file(),"Missing preserved checkpoint "+str(d/"single.pth"))
    return l,d,r,q

def manifest():
    hist=context(); refs={}
    for j in JOBS:
        l,d,r,q=reference(j,hist)
        refs[j]=dict(choice=r["best"]["single"],report_sha256=sha256(d/"training_report.json"),
            manifest_sha256=sha256(PRIOR/JOBS[j]["fold"]/"locked_manifest.json"),
            outer_sha256=q["predictions_sha256"],fold=l["fold"])
    require(not set(refs["D_s18a"]["fold"]["groups"]["outer"])&set(refs["E_s18a"]["fold"]["groups"]["outer"]),"Outer overlap")
    return dict(spec=SPEC,limitations=LIMITS,refs=refs,script_sha256=sha256(Path(__file__)),head=HEAD,
                v27_pin=V27_PIN,v32_pin=V32_PIN)

def job_context(job):
    m=read(OUT/"locked_manifest.json")
    require(m["spec"]==SPEC and m["script_sha256"]==sha256(Path(__file__)),"V33 manifest changed")
    l,d,r,q=reference(job,context()); c=JOBS[job]; ref=m["refs"][job]
    require(ref["choice"]==r["best"]["single"] and ref["report_sha256"]==sha256(d/"training_report.json")
        and ref["manifest_sha256"]==sha256(PRIOR/c["fold"]/"locked_manifest.json") and ref["outer_sha256"]==q["predictions_sha256"],"V33 job reference changed")
    return l,d,r,q

def donor_perm(g):
    g=np.asarray(g); order=np.argsort(g,kind="stable"); n=len(g)
    require(n>1 and np.unique(g,return_counts=True)[1].max()<=n//2,"Donor grouping infeasible")
    p=np.empty(n,dtype=np.int64); p[order]=np.roll(order,n//2)
    require(np.array_equal(np.sort(p),np.arange(n)) and np.all(g[p]!=g),"Invalid cross-video permutation")
    return p

@contextmanager
def intervention(model,case,observation=None):
    handles=[]
    try:
        for block,w in zip((model.corss_fusion_audio,model.corss_fusion_visual),case["raw_update"]):
            require(len(block.CrossTransformerEncoder.layers)==1,"Cross depth changed")
            pre=block.CrossTransformerEncoder.layers[0][0]
            if w!=1.:
                def scale(mod,args,p,w=w):
                    require(p.ndim==3 and p.shape[1:]==(51,128),"Unexpected cross attention shape")
                    return p*w
                handles.append(pre.register_forward_hook(scale))
        weights=case["gate"]
        if weights!=[1.,1.,1.] or observation is not None:
            def gate(mod,args,p):
                require(p.ndim==2 and p.shape[1]==3 and bool(torch.isfinite(p).all()),"Gate shape")
                if observation is not None: observation.append(p.detach().cpu().numpy().copy())
                if weights==[1.,1.,1.]: return None
                w=torch.as_tensor(weights,dtype=p.dtype,device=p.device)
                z=p*w; denom=z.sum(1,keepdim=True)
                require(bool((denom>0).all()),"Gate normalization")
                return z/denom
            handles.append(model.cls_head.gate.register_forward_hook(gate))
        yield
    finally:
        for h in handles: h.remove()

def evaluate(model,x,y,g,ma,case,observe=False):
    p=donor_perm(g) if case["swap"] else None
    data=dict(x)
    for k in case["swap"]:
        require(k in data,"Missing input "+k); data[k]=x[k][p]
    obs=[] if observe else None
    with old.patch(model,"shared_pbr"), intervention(model,case,obs):
        _,pred,_=tr.evaluate(model,data,y,ma,MetricsTop().getMetics("mosi"))
    require(pred.shape==(len(y),) and np.isfinite(pred).all(),"Invalid prediction")
    return pred,np.concatenate(obs,axis=0) if observe else None

def worker(job,gpu,stage):
    require(stage in ("selection","outer"),"Stage")
    if stage=="outer": check_release()
    l,d,r,q=job_context(job); c=JOBS[job]; s=c["ref"]; out=OUT/"jobs"/job
    require(out.is_dir() and not (out/(stage+".json")).exists(),"Output exists")
    ma,full,ix,_=old.setup(l,s,gpu); h=det.lines(d/"epoch_trace.jsonl"); b=r["best"]["single"]
    z=dual.load_npz(d/"selection_epochs.npz")
    require(len(h)==old.EPOCHS and b["epoch"]==int(np.argmin([e["metrics"]["MAE_exact"] for e in h]))+1,"Selection checkpoint")
    require(det.array_hash(z["pred"][b["epoch"]-1])==h[b["epoch"]-1]["selection_sha256"],"Selection prediction hash")
    model=v25.load_weights(l,s,ma,d,r,h,"single").requires_grad_(True)
    state=det.full_state(model); require(state==h[b["epoch"]-1]["full_state"],"Initial tensor hash")
    x,y,ids,g=v15.subset(*full,ix["selection"])
    dual.paired(dict(ids=ids,groups=g,labels=y.numpy()),z)
    dual.check_array(dict(ids=ids,groups=g,labels=y.numpy(),pred=z["pred"][b["epoch"]-1]),l,"selection")
    pred,_=evaluate(model,x,y,g,ma,CASES["native"])
    require(np.array_equal(pred,z["pred"][b["epoch"]-1]),"Strict Selection replay failed")
    if stage=="outer":
        x,y,ids,g=v15.subset(*full,ix["outer"])
        z=dual.load_npz(d/"single_outer.npz"); dual.paired(dict(ids=ids,groups=g,labels=y.numpy()),z)
        dual.check_array(z,l,"outer")
        expected=z["pred"]; cases=OUT_CASES
    else:
        expected=pred; cases=SEL_CASES
    del full
    preds={}; metrics={}; gates=None
    for k in cases:
        p,o=evaluate(model,x,y,g,ma,CASES[k],observe=k=="native")
        if k=="native":
            require(np.array_equal(p,expected),"Native "+stage+" replay failed")
            gates=o
            require(gates.shape==(len(y),3) and np.isfinite(gates).all() and np.allclose(gates.sum(1),1.,atol=1e-6),"Gate observation")
        preds[k]=p; metrics[k]=v15.both_metrics(p,y.numpy())
        print("V33_CASE",stage,job,k,metrics[k]["MAE_exact"],flush=True)
    p,_=evaluate(model,x,y,g,ma,CASES["native"])
    require(np.array_equal(p,expected) and det.full_state(model)==state,"Restoration failed")
    path=out/(stage+".npz")
    np.savez_compressed(path,labels=y.numpy(),ids=ids,groups=g,donor_perm=donor_perm(g),
        native_gates=gates,**preds)
    atomic(out/(stage+".json"),dict(job=job,stage=stage,metrics=metrics,checkpoint=b,
        manifest_sha256=sha256(OUT/"locked_manifest.json"),predictions_sha256=sha256(path),
        release_sha256=sha256(OUT/"selection_lock.json") if stage=="outer" else None,
        native_replay_max_abs=0.,restored=True,state_unchanged=True))
    print("V33_JOB_COMPLETE",stage,job,flush=True)
    del model,x; gc.collect(); torch.cuda.empty_cache()

def arrays(stage):
    cases=SEL_CASES if stage=="selection" else OUT_CASES
    m=read(OUT/"locked_manifest.json"); out={}
    for j in JOBS:
        d=OUT/"jobs"/j; q=read(d/(stage+".json")); path=d/(stage+".npz")
        require(q["job"]==j and q["stage"]==stage and q["manifest_sha256"]==sha256(OUT/"locked_manifest.json")
            and q["checkpoint"]==m["refs"][j]["choice"] and q["predictions_sha256"]==sha256(path)
            and q["restored"] is True and q["state_unchanged"] is True and q["native_replay_max_abs"]==0.,"Job binding")
        if stage=="outer": require(q["release_sha256"]==sha256(OUT/"selection_lock.json"),"Outer lock binding")
        with np.load(path,allow_pickle=False) as a: z={k:a[k] for k in a.files}
        require(set(z)=={"labels","ids","groups","donor_perm","native_gates"}|set(cases),"Case set")
        require(np.array_equal(z["donor_perm"],donor_perm(z["groups"])),"Donor changed")
        require(all(v15.both_metrics(z[k],z["labels"])==q["metrics"][k] for k in cases),"Metric changed")
        if stage=="outer":
            f=JOBS[j]["fold"]; s=JOBS[j]["ref"]
            p=PRIOR/f/"jobs"/("shared_pbr_"+s)/"single_outer.npz"
            require(sha256(p)==m["refs"][j]["outer_sha256"],"Historical Outer changed")
            base=dual.load_npz(p); dual.paired(base,z); require(np.array_equal(base["pred"],z["native"]),"Historical baseline mismatch")
        out[j]=z
    for f in FOLDS:
        for s in SEEDS[1:]: dual.paired(out[f+"_"+SEEDS[0]],out[f+"_"+s])
    require(not set(out["D_s18a"]["groups"])&set(out["E_s18a"]["groups"]),"Split overlap across folds")
    return out

def joined(a,s,folds):
    keys=("labels","ids","groups","native_gates")+tuple(k for k in OUT_CASES if k in a[folds[0]+"_"+s])
    return {k:np.concatenate([a[f+"_"+s][k] for f in folds],axis=0) for k in keys}

def stats(p,y):
    p=p.astype(float); y=y.astype(float); e=np.abs(p-y); mag=np.abs(np.abs(p)-np.abs(y))
    return dict(mae=float(e.mean()),magnitude=float(mag.mean()),extra_polarity=float((e-mag).mean()),
        sign_acc=float(((p>0)==(y>0)).mean()),bias=float((p-y).mean()))

def regions(y):
    return dict(all=np.ones(len(y),bool),negative=y<0,positive=y>0,neutral=y==0,
        weak_negative=(y<0)&(abs(y)<=.5),weak_positive=(y>0)&(abs(y)<=.5),
        medium_negative=(y<-.5)&(y>=-2),medium_positive=(y>.5)&(y<=2),
        strong_negative=y<-2,strong_positive=y>2)

def summarize(a,cases,folds):
    zz=[joined(a,s,folds) for s in SEEDS]; y=zz[0]["labels"]; masks=regions(y)
    for z in zz[1:]: require(np.array_equal(y,z["labels"]),"Seed label mismatch")
    metrics={}; contrasts={}; subgroup={}
    for k in cases:
        mm=[v15.both_metrics(z[k],y) for z in zz]
        metrics[k]={n:float(np.mean([q[n] for q in mm])) for n in mm[0]}
        ds=[np.abs(z["native"].astype(float)-y)-np.abs(z[k].astype(float)-y) for z in zz]
        gains=[float(d.mean()) for d in ds]
        contrasts[k]=dict(mae_gain=float(np.mean(gains)),per_seed_mae_gain=gains,positive_seeds=sum(g>0 for g in gains),
            metric_gains={n:metrics[k][n]-metrics["native"][n] for n in mm[0]},
            video_macro_gain=float(np.mean([np.mean([d[z["groups"]==g].mean() for g in sorted(set(z["groups"]))]) for z,d in zip(zz,ds)])))
        subgroup[k]={}
        for name,mask in masks.items():
            if not mask.any(): continue
            ss=[stats(z[k][mask],y[mask]) for z in zz]
            subgroup[k][name]=dict(n=int(mask.sum()),**{n:float(np.mean([q[n] for q in ss])) for n in ss[0]},
                gain=float(np.mean([d[mask].mean() for d in ds])),per_seed_gain=[float(d[mask].mean()) for d in ds],
                mean_abs_prediction_change=float(np.mean([abs(z[k][mask].astype(float)-z["native"][mask]).mean() for z in zz])))
    gate_by_region={name:dict(n=int(mask.sum()),mean_gate=np.mean([z["native_gates"][mask].mean(0) for z in zz],0).tolist())
        for name,mask in masks.items() if mask.any()}
    return dict(metrics=metrics,contrasts=contrasts,subgroups=subgroup,native_gate_by_region=gate_by_region)

def report_for(a,stage):
    cases=SEL_CASES if stage=="selection" else OUT_CASES
    return dict(pooled=summarize(a,cases,FOLDS),folds={f:summarize(a,cases,(f,)) for f in FOLDS})

def screen(report,k,stage):
    q=report["pooled"]["contrasts"][k]; mg=q["metric_gains"]; t=1e-12
    checks=dict(mae=q["mae_gain"]>=GATE[stage+"_mae_gain"],
        each_fold_mae=all(report["folds"][f]["contrasts"][k]["mae_gain"]>=0. for f in FOLDS),
        seeds=q["positive_seeds"]>=GATE["min_pooled_positive_seeds"],
        **{n:mg[n]>=-t for n in BINARY+ORDINAL},corr=mg["Corr"]>=-GATE["max_corr_drop"]-t)
    return dict(passed=all(checks.values()),checks=checks,mae_gain=q["mae_gain"])

def lock_record():
    a=arrays("selection"); r=report_for(a,"selection")
    screens={k:screen(r,k,"selection") for k in CANDIDATES}
    passing=[k for k in CANDIDATES if screens[k]["passed"]]
    choice=sorted(passing,key=lambda k:(-screens[k]["mae_gain"],k))[0] if passing else None
    return dict(manifest_sha256=sha256(OUT/"locked_manifest.json"),candidate=choice,screens=screens,
        reports={j:sha256(OUT/"jobs"/j/"selection.json") for j in JOBS},selection_summary=r)

def check_release():
    q=read(OUT/"selection_lock.json")
    require(q["manifest_sha256"]==sha256(OUT/"locked_manifest.json") and q["candidate"] in (None,)+CANDIDATES,"Selection lock")
    for j,h in q["reports"].items():
        require(sha256(OUT/"jobs"/j/"selection.json")==h,"Selection report changed")
    require(set(q["reports"])==set(JOBS),"Selection lock job set")
    return q

def merge():
    q=check_release(); require(q==lock_record(),"Selection lock reproducibility")
    a=arrays("outer"); r=report_for(a,"outer"); k=q["candidate"]
    screen_result=screen(r,k,"outer") if k else None
    # Label oracle for the SAME fixed three-by-two set of half attenuation cases; not a deployed method.
    oracle={}
    for name,folds in [("pooled",FOLDS)]+[(f,(f,)) for f in FOLDS]:
        vals=[]
        for s in SEEDS:
            z=joined(a,s,folds); y=z["labels"]; e=np.abs(z["native"].astype(float)-y)
            best=np.min(np.stack([np.abs(z[k].astype(float)-y) for k in SEL_CASES]),axis=0)
            vals.append(float((e-best).mean()))
        oracle[name]=dict(per_seed_mae_gain=vals,mean_mae_gain=float(np.mean(vals)))
    atomic(OUT/"report.json",dict(status="complete",spec=SPEC,limitations=LIMITS,
        manifest_sha256=sha256(OUT/"locked_manifest.json"),selection_lock_sha256=sha256(OUT/"selection_lock.json"),
        selected_case=k,outer_screen=screen_result,outer=r,oracle_half_cases=oracle,
        original_valid_access=False,original_test_release=False,optimizer_steps=0,
        decision="FOLLOWUP_FRESH_DEVELOPMENT_ONLY" if screen_result and screen_result["passed"] else "STOP_SAFE_V33_FIXED_ATTENUATION_NOT_CONFIRMED"))
    print("V33_COMPLETE",k,screen_result,flush=True)

def self_test():
    g=np.repeat(np.arange(5),[2,3,4,3,1]); donor_perm(g)
    require(len(CANDIDATES)==6 and len(OUT_CASES)==21 and set(SEL_CASES)<=set(OUT_CASES),"Case definitions")
    for k,c in CASES.items():
        require(c["gate"][0]==1. and all(0.<=w<=1. for w in c["raw_update"]+c["gate"]),"Intervention weights")
    # Tensor-hook self-test independent of checkpoints and training data.
    a=torch.nn.Identity(); v=torch.nn.Identity(); gate=torch.nn.Identity()
    blocks=lambda mod:SimpleNamespace(CrossTransformerEncoder=SimpleNamespace(layers=[[mod]]))
    toy=SimpleNamespace(corss_fusion_audio=blocks(a),corss_fusion_visual=blocks(v),cls_head=SimpleNamespace(gate=gate))
    h=torch.ones(2,51,128); p=torch.tensor([[.2,.3,.5],[.4,.4,.2]])
    with intervention(toy,CASES["raw_update_a_half"]):
        require(torch.equal(a(h),h*.5) and torch.equal(v(h),h) and torch.equal(gate(p),p),"Raw intervention")
    with intervention(toy,CASES["gate_v_half"]):
        z=p*torch.tensor([1.,1.,.5]); z=z/z.sum(1,keepdim=True)
        require(torch.allclose(gate(p),z) and torch.equal(a(h),h),"Gate intervention")
    with intervention(toy,CASES["gate_av_off"]):
        require(torch.allclose(gate(p),torch.tensor([[1.,0.,0.],[1.,0.,0.]])),"Gate off")
    require(torch.equal(a(h),h) and torch.equal(v(h),h) and torch.equal(gate(p),p),"Hook restoration")
    print("V33_CPU_SELF_TEST_PASS",flush=True)

def phase(stage,gpus):
    jobs=list(JOBS)
    for start in range(0,len(jobs),len(gpus)):
        ps=[]
        for j,gpu in zip(jobs[start:start+len(gpus)],gpus):
            path=LOG/(stage+"_"+j+".log")
            with path.open("w") as f:
                p=subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),stage,"--job",j,"--device",str(gpu)],stdout=f,stderr=subprocess.STDOUT)
            ps.append((p,path)); print("START",stage,j,"GPU",gpu,flush=True)
        bad=[path for p,path in ps if p.wait()!=0]
        for path in bad: print("FAILED",path,"\n"+"\n".join(path.read_text(errors="replace").splitlines()[-60:]),flush=True)
        require(not bad,"STOP_SAFE_V33_PHASE_FAILED "+stage)

def pack(path):
    tmp=Path(str(path)+".tmp"); require(not path.exists() and not tmp.exists(),"Archive exists")
    with tarfile.open(tmp,"w:gz") as t:
        for d in (OUT,LOG):
            if d.exists(): t.add(d,arcname=str(d.relative_to(ROOT)))
        t.add(Path(__file__),arcname=Path(__file__).name)
    with tarfile.open(tmp,"r:gz") as t:
        if path==ARCHIVE: require(str((OUT/"report.json").relative_to(ROOT)) in t.getnames(),"Archive incomplete")
    tmp.rename(path)

def run(gpus):
    self_test()
    require(torch.cuda.is_available() and len(gpus)>0 and len(set(gpus))==len(gpus) and all(0<=i<torch.cuda.device_count() for i in gpus),"GPU list")
    require(not any(p.exists() for p in (OUT,LOG,ARCHIVE,Path(str(ARCHIVE)+".tmp"))),"Existing output; preserve it")
    l=manifest(); OUT.mkdir(parents=True); LOG.mkdir(parents=True); (OUT/"jobs").mkdir()
    for j in JOBS: (OUT/"jobs"/j).mkdir()
    try:
        atomic(OUT/"locked_manifest.json",l)
        phase("selection",gpus); atomic(OUT/"selection_lock.json",lock_record())
        print("V33_SELECTION_LOCK_COMPLETE",read(OUT/"selection_lock.json")["candidate"],flush=True)
        phase("outer",gpus); merge(); pack(ARCHIVE); print("V33_ARCHIVE_CHECK_PASS",ARCHIVE,flush=True)
    except Exception:
        p=ROOT/("TEXT_v33_failed_"+time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid())+".tar.gz")
        try: pack(p); print("Failure archive",p,flush=True)
        except Exception as e: print("Failure archive error",e,flush=True)
        raise

def main():
    os.chdir(ROOT); p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test"); sub.add_parser("preflight")
    q=sub.add_parser("run"); q.add_argument("--gpus",default="1,2,3")
    for stage in ("selection","outer"):
        q=sub.add_parser(stage); q.add_argument("--job",choices=JOBS,required=True); q.add_argument("--device",type=int,required=True)
    a=p.parse_args()
    if a.mode=="self-test": self_test()
    elif a.mode=="preflight":
        l=manifest(); print("V33_PREFLIGHT_PASS",{j:l["refs"][j]["choice"]["epoch"] for j in JOBS},flush=True)
    elif a.mode=="run": run([int(x) for x in a.gpus.split(",")])
    else: worker(a.job,a.device,a.mode)
if __name__=="__main__": main()

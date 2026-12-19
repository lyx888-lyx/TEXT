"""V41A: shared BERT role-gradient intervention, Train-derived D/E only."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
for _k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[_k]="1"
import argparse,csv,hashlib,gc,sys,subprocess,tarfile,time
from pathlib import Path
import numpy as np
import TEXT_diagnose_v40a as p40
import TEXT_probe_v38a as prev
from TEXT_probe_v38a import require,sha256,read,atomic,load_npz,save_npz
from TEXT_diagnose_v40a import mean,gain,metric8,write_csv,group_report

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"audit_outputs/v41a_bert_role_gradient"
LOG=ROOT/"audit_logs/v41a"
ARCHIVE=ROOT/"TEXT_v41a_bert_role_gradient_results.tar.gz"
V40=ROOT/"audit_outputs/v40a_valid_token_evidence"
HEAD=prev.HEAD
FOLDS=prev.FOLDS
SEEDS=prev.SEEDS
JOBS=prev.JOBS
METRICS=p40.METRICS
ROLES=("text","audio_clue","visual_clue")
LAYERS=("0","5","11")
CASES=("native","joint_step","text_only_step","protected_step")
HIST_MODES=p40.HIST_MODES+p40.CASES[1:]
FIT_N=256; BATCH=32; RMS=5e-5
PINS={
    "TEXT_diagnose_v40a.py":"de3a1957b49d1d8bce735753f9d44f0ebb9ae701407edefd123a284b50d8e8d4",
    "TEXT_probe_v38a.py":"ed7944511f670178f5f8b5642dc4a48bbc3478797ee20afcc2ab6f69a05a0d96",
    "audit_outputs/v40a_valid_token_evidence/report.json":"5ad89ec882286b26c0729e08407daac0edfcaa95fc2a9a27c14beb0252b5dade",
    "audit_outputs/v40a_valid_token_evidence/locked_manifest.json":"4d279f24ac287961a8825d547e1d12f6ee3edcc904eb5f5a144e10981478f9e2",
}
SPEC=dict(protocol="V41A shared BERT role-gradient evidence and local intervention",
    baseline="V27 exact Shared+PBR single checkpoint six D/E-seed jobs",
    fit="first 256 Fit samples ordered by SHA256('V41A|fit|'+sample_id), 8 equal batches of 32",
    roles=list(ROLES),layers_zero_indexed=list(LAYERS),cases=list(CASES),
    objective="historical Shared+PBR loss; eval-mode deterministic no-drop routing; no dropout",
    decomposition="role output cotangent then vector-Jacobian product to selected shared BERT parameters; verify sum equals direct gradient",
    direction="T,A,V averaged equally across eight fixed Fit batches; U=A+V; joint=T+U; text_only=T; protected=T+U-min(0,<T,U>/||T||^2)*T",
    intervention="negative direction, same per-layer RMS parameter displacement 5e-5 in all three cases; restore original tensor bytes after each score; no optimizer",
    displacement_rms=RMS,parity_relative_max=5e-4,
    selection_lock="all six Selection and Fit plans locked; recompute Fit direction on same device and verify hashes before fixed Outer pass; no tuning",
    gate=dict(conflict_cos_max=-.05,conflict_norm_ratio_min=.1,conflict_negative_batches_min=4,
        conflict_min_seeds_each_fold=2,selection_vs_native_min=0.,outer_vs_native_min=.001,
        outer_vs_joint_min=.0005,min_positive_pooled_seeds=2,corr_drop_max=.0005,acc_f1_drop_max=.002),
    original_valid_access=False,original_test_access=False,neural_optimizer_steps=0)
LIMITS=[
    "Local temporary perturbation, not a trained candidate or a paper-level Test improvement.",
    "Role VJPs refer to three invocations of the same encoder, not isolated objectives or independent networks; role cotangents include all downstream interactions.",
    "Only BERT layers 1, 6, 12 are audited/intervened; eval-mode gradients are not actual noisy training gradients. Per-layer equal RMS is not Adam equivalence.",
    "Fit subset is deterministic and not held out from historical checkpoint pretraining/fitting. D/E are repeatedly inspected Train-derived development folds; seeds share samples.",
    "Negative cosine is descriptive and does not by itself establish harmful interference; independent local metric comparisons are required.",
    "Gain thresholds are fixed screening rules, not significance thresholds. Acc/F1 and Corr tolerance is for this local screen only; final formal Test target remains strict eight-metric improvement.",
    "The user-requested historical best v3.4a single-seed formal Test comparator is retained separately; never score it against D/E or reopen formal Test here.",
    "A pass permits V41B design only, no automatic neural training or Test release."
]
def context():
    for n,h in PINS.items(): require(sha256(ROOT/n)==h,"Pinned history changed "+n)
    h=p40.context(); r=read(V40/"report.json")
    require(r["decision"]=="STOP_SAFE_V40A_MASK_SCREEN_FAILED" and r["screen"]["passed"] is False
         and r["original_test_release"] is False,"V40A history mismatch")
    for n,v in r["comparison_sha256"].items(): require(sha256(V40/n)==v,"V40A comparison changed "+n)
    return h
def manifest_record():
    h=context(); refs={j:prev.reference(j,h)[3] for j in JOBS}
    require(not set(refs["D_s18a"]["fold"]["groups"]["outer"])&set(refs["E_s18a"]["fold"]["groups"]["outer"]),"Outer overlap")
    return dict(spec=SPEC,limitations=LIMITS,head=HEAD,script_sha256=sha256(__file__),
        pins=PINS,refs=refs,v28_weights=prev.V28_WEIGHTS)
def lock():
    m=read(OUT/"locked_manifest.json")
    require(m["spec"]==SPEC and m["head"]==HEAD and m["script_sha256"]==sha256(__file__)
        and m["pins"]==PINS and set(m["refs"])==set(JOBS),"Manifest changed")
    return m

def fit_indices(ids):
    ids=np.asarray(ids,dtype=str)
    require(len(ids)>=FIT_N and len(set(ids))==len(ids),"Fit IDs")
    return np.asarray(sorted(range(len(ids)),key=lambda i:(hashlib.sha256(("V41A|fit|"+ids[i]).encode()).digest(),ids[i]))[:FIT_N])
def array_digest(a):
    a=np.ascontiguousarray(a)
    h=hashlib.sha256(); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()
def parameter_groups(model):
    groups={l:[] for l in LAYERS}
    for n,p in model.named_parameters():
        for l in LAYERS:
            if n.startswith("bertmodel.model.encoder.layer."+l+"."):
                require(p.requires_grad and p.dtype.__str__()=="torch.float32","Unexpected BERT param type")
                groups[l].append((n,p))
    require(all(groups[l] for l in LAYERS),"BERT layer path missing")
    require(len({id(p) for entries in groups.values() for _,p in entries})==sum(map(len,groups.values())),"Duplicated parameter")
    return groups
def flatten_grads(torch,grads,groups):
    result={}; start=0
    for l in LAYERS:
        end=start+len(groups[l])
        v=torch.cat([g.detach().reshape(-1) for g in grads[start:end]]).cpu().numpy().astype(np.float64)
        require(np.isfinite(v).all(),"Nonfinite gradient")
        result[l]=v; start=end
    require(start==len(grads),"Parameter slicing")
    return result
def gram_stats(vecs):
    t,a,v=vecs; u=a+v
    gram=np.array([[np.dot(x,y) for y in vecs] for x in vecs])
    norms=np.sqrt(np.maximum(gram.diagonal(),0.))
    un=float(np.linalg.norm(u)); tn=float(norms[0]); den=tn*un
    cos=(gram/np.maximum(norms[:,None]*norms[None,:],1e-30)).clip(-1,1)
    return dict(gram=gram.tolist(),norms=norms.tolist(),cosine=cos.tolist(),
        text_av_cos=float(np.clip(np.dot(t,u)/max(den,1e-30),-1,1)),av_text_norm_ratio=un/max(tn,1e-30))
def normalized_directions(vecs):
    t,a,v=vecs; u=a+v; j=t+u
    tn=float(np.linalg.norm(t)); jn=float(np.linalg.norm(j))
    if tn<=1e-20 or jn<=1e-20:
        return {k:np.zeros_like(t,dtype=np.float32) for k in CASES[1:]},False
    p=j-min(0.,float(np.dot(t,u))/(tn*tn))*t
    raw=dict(joint_step=j,text_only_step=t,protected_step=p)
    ans={}
    for k,x in raw.items():
        n=float(np.linalg.norm(x)); require(n>1e-20 and np.isfinite(n),"Direction norm")
        ans[k]=(x*(RMS*np.sqrt(x.size)/n)).astype(np.float32)
        require(np.isclose(np.linalg.norm(ans[k].astype(np.float64))/np.sqrt(x.size),RMS,rtol=1e-6),"Direction RMS")
    return ans,True
def parity(direct,roles):
    return float(np.linalg.norm(direct-sum(roles))/max(np.linalg.norm(direct),
                  sum(np.linalg.norm(v) for v in roles)*1e-4,1e-20))

def load_model(job,gpu):
    torch,old=prev.dependencies(); m=lock(); l,d,r,meta=prev.reference(job,context())
    require(meta==m["refs"][job],"Historical reference changed")
    f,s=JOBS[job]; ma,full,ix,_=old.setup(l,s,gpu)
    h=old.det.lines(d/"epoch_trace.jsonl"); b=r["best"]["single"]; z=old.dual.load_npz(d/"selection_epochs.npz")
    require(len(h)==old.EPOCHS and b["epoch"]==int(np.argmin([e["metrics"]["MAE_exact"] for e in h]))+1
        and old.det.array_hash(z["pred"][b["epoch"]-1])==h[b["epoch"]-1]["selection_sha256"],"Historical selection mismatch")
    model=old.v25.load_weights(l,s,ma,d,r,h,"single").requires_grad_(True)
    state=old.det.full_state(model)
    require(state==h[b["epoch"]-1]["full_state"],"Initial state hash")
    return torch,old,l,d,b,ma,full,ix,model,state,z

def gradient_plan(torch,old,model,ma,full,ix,l,state):
    x,y,ids,g=prev.source_part(old,full,ix,l,"fit")
    ii=fit_indices(ids); groups=parameter_groups(model)
    params=tuple(p for l in LAYERS for _,p in groups[l])
    accum={l:[np.zeros(sum(p.numel() for _,p in groups[l]),dtype=np.float64) for _ in ROLES] for l in LAYERS}
    records=[]; cots=[]; preds=[]; seen=[]; current={}
    def hook(mod,args,out):
        n=len(seen); require(n<len(ROLES) and len(args)==1,"BERT invocation count")
        require(torch.equal(args[0],current[ROLES[n]]) and tuple(out.shape)==(BATCH,50,768)
            and out.requires_grad,"Unexpected BERT invocation "+ROLES[n])
        seen.append(out)
    handle=model.bertmodel.register_forward_hook(hook)
    model.eval()
    try:
        with old.patch(model,"shared_pbr"),old.tr.validation_routing(model),torch.enable_grad():
            for start in range(0,FIT_N,BATCH):
                b,target=old.tr.make_batch(x,y,ii[start:start+BATCH],ma.device_obj)
                current.update(b); seen.clear()
                pred=model(**b).reshape(-1)
                require(pred.shape==(BATCH,) and bool(torch.isfinite(pred).all()) and len(seen)==3,"Fit forward")
                loss=old.objective(pred,target)[0]
                require(bool(torch.isfinite(loss)),"Fit loss")
                cot=torch.autograd.grad(loss,tuple(seen),retain_graph=True)
                require(all(bool(torch.isfinite(c).all()) for c in cot),"Nonfinite cotangent")
                cots.append(torch.stack([torch.linalg.vector_norm(c.detach().reshape(BATCH,-1),dim=1) for c in cot],1).cpu().numpy())
                preds.append(pred.detach().cpu().numpy().copy())
                vecs=[]
                for out,c in zip(seen,cot):
                    grad=torch.autograd.grad(out,params,grad_outputs=c.detach(),retain_graph=True)
                    vecs.append(flatten_grads(torch,grad,groups)); del grad
                direct=flatten_grads(torch,torch.autograd.grad(loss,params),groups)
                rec=dict(batch=start//BATCH,loss=float(loss.detach()),layers={})
                for layer in LAYERS:
                    vs=[v[layer] for v in vecs]; err=parity(direct[layer],vs)
                    require(err<=SPEC["parity_relative_max"],"Gradient branch sum parity "+layer+" "+str(err))
                    rec["layers"][layer]=dict(gram_stats(vs),relative_parity=err)
                    for i,v in enumerate(vs): accum[layer][i]+=v/(FIT_N//BATCH)
                records.append(rec)
                print("FIT_BATCH",start//BATCH,"loss",rec["loss"],"T_AV_cos",{k:rec["layers"][k]["text_av_cos"] for k in LAYERS},flush=True)
                seen.clear(); current.clear(); del vecs,direct,vs,loss,cot,pred,out,c
    finally:
        handle.remove()
    require(old.det.full_state(model)==state,"Fit gradient changed weights or buffers")
    require(all(p.grad is None for p in params),"Parameter grads accumulated")
    arrays=dict(ids=ids[ii],groups=g[ii],labels=y.numpy()[ii],prediction=np.concatenate(preds),cotangent_norm=np.concatenate(cots))
    require(arrays["cotangent_norm"].shape==(FIT_N,3) and np.isfinite(arrays["cotangent_norm"]).all(),"Cotangent matrix")
    directions={}; audits={}
    for layer in LAYERS:
        vs=accum[layer]; st=gram_stats(vs); moves,active=normalized_directions(vs)
        st.update(active=active,negative_batches=sum(r["layers"][layer]["text_av_cos"]<0 for r in records),
            parameter_names=[n for n,_ in groups[layer]],n_parameters=len(vs[0]),
            direction_sha256={k:array_digest(d) for k,d in moves.items()})
        st["material_conflict"]=bool(active and st["text_av_cos"]<=SPEC["gate"]["conflict_cos_max"]
            and st["av_text_norm_ratio"]>=SPEC["gate"]["conflict_norm_ratio_min"]
            and st["negative_batches"]>=SPEC["gate"]["conflict_negative_batches_min"])
        directions[layer]=moves; audits[layer]=st
    del accum
    ab=np.abs(arrays["labels"].reshape(-1)); ct=arrays["cotangent_norm"]
    subgroup={k:dict(n=int(mask.sum()),mean_cotangent_norm=ct[mask].mean(0).tolist() if mask.any() else None)
        for k,mask in dict(all=np.ones(FIT_N,dtype=bool),neutral=ab==0,weak=(ab>0)&(ab<=1),medium=(ab>1)&(ab<=2),strong=ab>2).items()}
    report=dict(batches=records,layers=audits,fit_array_sha256={k:array_digest(v) for k,v in arrays.items()},cotangent_by_label_magnitude=subgroup)
    return groups,directions,arrays,report

def native_eval(old,model,x,y,ma):
    with old.patch(model,"shared_pbr"):
        return old.tr.evaluate(model,x,y,ma,old.MetricsTop().getMetics("mosi"))

def move_and_evaluate(torch,old,model,groups,directions,state,x,y,ma,expected):
    mm,p,_=native_eval(old,model,x,y,ma)
    require(np.array_equal(p,expected),"Native replay mismatch")
    preds={"native":p}; displacement={}
    originals={l:[p.detach().clone() for _,p in groups[l]] for l in LAYERS}
    for mode in CASES[1:]:
        try:
            displacement[mode]={}
            with torch.no_grad():
                for l in LAYERS:
                    d=directions[l][mode]; start=0; ss=0.
                    for (_,p),orig in zip(groups[l],originals[l]):
                        end=start+p.numel()
                        delta=torch.as_tensor(d[start:end],device=p.device).reshape_as(p)
                        p.copy_(orig-delta)
                        ss+=float((orig-p).double().square().sum())
                        start=end
                    require(start==d.size,"Delta size")
                    actual=float(np.sqrt(ss/start)); goal=RMS if np.any(d) else 0.
                    require(abs(actual-goal)<=max(1e-7,goal*1e-3),"Actual displacement RMS")
                    displacement[mode][l]=actual
            _,p,_=native_eval(old,model,x,y,ma)
            preds[mode]=p
        finally:
            with torch.no_grad():
                for l in LAYERS:
                    for (_,p),orig in zip(groups[l],originals[l]): p.copy_(orig)
            require(old.det.full_state(model)==state,"Restore failed "+mode)
    _,p,_=native_eval(old,model,x,y,ma)
    require(np.array_equal(p,expected) and old.det.full_state(model)==state,"Post-restore native replay failed")
    return preds,displacement

def metrics(old,y,preds): return {k:old.v15.both_metrics(v,y) for k,v in preds.items()}

def worker(job,gpu,stage):
    djob=OUT/"jobs"/job; require(not (djob/(stage+".json")).exists() and not (djob/(stage+".npz")).exists(),"Preserve existing job")
    if stage=="outer": selection_lock()
    torch,old,l,d,b,ma,full,ix,model,state,z=load_model(job,gpu)
    x,y,ids,g=prev.source_part(old,full,ix,l,"selection")
    old.dual.paired(dict(ids=ids,groups=g,labels=y.numpy()),z)
    expected=z["pred"][b["epoch"]-1]
    mm,p,_=native_eval(old,model,x,y,ma)
    require(mm==b["metrics"] and np.array_equal(p,expected),"Historical Selection replay failed")
    groups,directions,fit,plan=gradient_plan(torch,old,model,ma,full,ix,l,state)
    fitpath=djob/"fit_probe.npz"
    if stage=="selection":
        require(not fitpath.exists(),"Preserve fit probe"); save_npz(fitpath,**fit)
    else:
        q=read(djob/"selection.json"); orig=load_npz(fitpath)
        require(gpu==q["gpu"] and plan==q["gradient_plan"] and set(fit)==set(orig)
            and all(np.array_equal(fit[k],orig[k]) for k in fit),"Fit plan replay mismatch")
        x,y,ids,g=prev.source_part(old,full,ix,l,"outer")
        hist=old.dual.load_npz(d/"single_outer.npz")
        old.dual.paired(dict(ids=ids,groups=g,labels=y.numpy()),hist); expected=hist["pred"]
    preds,moves=move_and_evaluate(torch,old,model,groups,directions,state,x,y,ma,expected)
    values=dict(labels=y.numpy(),ids=ids,groups=g,**preds)
    path=djob/(stage+".npz"); save_npz(path,**values)
    q=dict(stage=stage,job=job,gpu=gpu,checkpoint=b,manifest_sha256=sha256(OUT/"locked_manifest.json"),
           arrays_sha256=sha256(path),fit_sha256=sha256(fitpath),metrics=metrics(old,y.numpy(),preds),
           gradient_plan=plan,actual_displacement_rms=moves,native_replay_max_abs=0.,state_unchanged=True,neural_optimizer_steps=0)
    if stage=="outer": q["selection_lock_sha256"]=sha256(OUT/"selection_lock.json")
    atomic(djob/(stage+".json"),q)
    print("V41A_JOB_COMPLETE",stage,job,{k:round(v["MAE_exact"],6) for k,v in q["metrics"].items()},flush=True)

def arrays(stage):
    _,old=prev.dependencies(); m=lock(); out={}
    for j in JOBS:
        d=OUT/"jobs"/j; q=read(d/(stage+".json")); p=d/(stage+".npz"); z=load_npz(p); fit=load_npz(d/"fit_probe.npz")
        require(q["stage"]==stage and q["job"]==j and q["checkpoint"]==m["refs"][j]["choice"]
            and q["manifest_sha256"]==sha256(OUT/"locked_manifest.json") and q["arrays_sha256"]==sha256(p)
            and q["fit_sha256"]==sha256(d/"fit_probe.npz") and q["state_unchanged"] is True
            and q["native_replay_max_abs"]==0. and q["neural_optimizer_steps"]==0,"Job binding")
        if stage=="outer":
            require(q["selection_lock_sha256"]==sha256(OUT/"selection_lock.json")
                and q["gradient_plan"]==read(d/"selection.json")["gradient_plan"],"Outer lock binding")
        l=dict(fold=m["refs"][j]["fold"])
        require(fit["ids"].tolist()==np.asarray(l["fold"]["ids"]["fit"])[fit_indices(l["fold"]["ids"]["fit"])].tolist()
            and q["gradient_plan"]["fit_array_sha256"]=={k:array_digest(v) for k,v in fit.items()},"Fit binding")
        for k in CASES: old.dual.check_array(dict(z,pred=z[k]),l,stage)
        require(metrics(old,z["labels"],{k:z[k] for k in CASES})==q["metrics"],"Metric replay")
        out[j]=z
    for f in FOLDS:
        for s in SEEDS: old.dual.paired(out[f+"_s18a"],out[f+"_"+s])
    if stage=="outer": require(not set(out["D_s18a"]["groups"])&set(out["E_s18a"]["groups"]),"Outer group overlap")
    return out
def selection_record():
    arrays("selection")
    return dict(manifest_sha256=sha256(OUT/"locked_manifest.json"),reports={j:sha256(OUT/"jobs"/j/"selection.json") for j in JOBS},
        arrays={j:sha256(OUT/"jobs"/j/"selection.npz") for j in JOBS},fits={j:sha256(OUT/"jobs"/j/"fit_probe.npz") for j in JOBS},
        policy=SPEC["selection_lock"])
def selection_lock():
    q=read(OUT/"selection_lock.json")
    require(q["manifest_sha256"]==sha256(OUT/"locked_manifest.json") and q["policy"]==SPEC["selection_lock"]
        and set(q["reports"])==set(q["arrays"])==set(q["fits"])==set(JOBS),"Selection lock invalid")
    for j in JOBS:
        d=OUT/"jobs"/j
        require(q["reports"][j]==sha256(d/"selection.json") and q["arrays"][j]==sha256(d/"selection.npz")
            and q["fits"][j]==sha256(d/"fit_probe.npz"),"Selection changed "+j)
    return q

def history_rows():
    context()
    with (V40/"comparison_per_seed.csv").open(newline="") as f: rows=list(csv.DictReader(f))
    require(len(rows)==126 and {r["variant"] for r in rows}==set(HIST_MODES),"Unexpected V40A rows")
    return rows

def merge():
    require(selection_lock()==selection_record(),"Selection lock replay")
    _,old=prev.dependencies(); a={stage:arrays(stage) for stage in ("selection","outer")}
    hr=history_rows(); mr={}; rows=[]; groups={}; plans={}
    for row in hr:
        split,fold,seed,mode=row["split"],row["fold"],int(row["seed"]),row["variant"]
        f=fold if fold in FOLDS else "DE"
        require((split,f,seed,mode) not in mr,"Duplicate historical row")
        mm={k:float(row[k]) for k in METRICS}; mr[split,f,seed,mode]=mm
        rows.append(dict(split=split,fold=fold,seed=seed,variant=mode,epoch=row["epoch"],**mm))
    for stage,zs in a.items():
        plans[stage]={j:read(OUT/"jobs"/j/(stage+".json"))["gradient_plan"] for j in zs}
        for ref,seed in SEEDS.items():
            for f in FOLDS:
                z=zs[f+"_"+ref]; y=z["labels"]
                for mode in CASES:
                    mm=metric8(old,z[mode],y)
                    if mode=="native":
                        require(all(abs(mm[k]-mr[stage,f,seed,"shared_pbr"][k])<1e-12 for k in METRICS),"V40A reference metric mismatch")
                        continue
                    mr[stage,f,seed,mode]=mm
                    rows.append(dict(split=stage,fold=f,seed=seed,variant=mode,epoch=lock()["refs"][f+"_"+ref]["choice"]["epoch"],**mm))
            for mode in CASES:
                if stage=="outer":
                    y=np.concatenate([zs[f+"_"+ref]["labels"] for f in FOLDS]); p=np.concatenate([zs[f+"_"+ref][mode] for f in FOLDS])
                    mm=metric8(old,p,y)
                else:
                    mm=mean([metric8(old,zs[f+"_"+ref][mode],zs[f+"_"+ref]["labels"]) for f in FOLDS])
                if mode=="native":
                    require(all(abs(mm[k]-mr[stage,"DE",seed,"shared_pbr"][k])<1e-12 for k in METRICS),"V40A pooled native metric mismatch")
                    continue
                mr[stage,"DE",seed,mode]=mm
                rows.append(dict(split=stage,fold="DE_pooled" if stage=="outer" else "DE_fold_mean",seed=seed,variant=mode,epoch="",**mm))
            if stage=="outer":
                groups[str(seed)]={}
                for base in ("native","joint_step","text_only_step"):
                    groups[str(seed)][base+"_vs_protected"]=group_report(y,np.concatenate([zs[f+"_"+ref][base] for f in FOLDS]),
                              np.concatenate([zs[f+"_"+ref]["protected_step"] for f in FOLDS]))
    means=[]; gains=[]; all_modes=HIST_MODES+CASES[1:]
    for stage in ("selection","outer"):
        for f in (*FOLDS,"DE"):
            for mode in all_modes:
                mm=mean([mr[stage,f,s,mode] for s in SEEDS.values()])
                means.append(dict(split=stage,fold=f,variant=mode,**mm))
                if mode=="protected_step": continue
                for s in SEEDS.values():
                    gains.append(dict(split=stage,fold=f,seed=s,reference=mode,**gain(mr[stage,f,s,mode],mr[stage,f,s,"protected_step"])))
                gains.append(dict(split=stage,fold=f,seed="mean",reference=mode,**gain(mm,mean([mr[stage,f,s,"protected_step"] for s in SEEDS.values()]))))
    def delta(stage,f,s,base): return gain(mr[stage,f,s,base],mr[stage,f,s,"protected_step"])
    def avg(stage,f,base): return mean([delta(stage,f,s,base) for s in SEEDS.values()])
    sel=avg("selection","DE","shared_pbr"); sel_j=avg("selection","DE","joint_step"); sel_t=avg("selection","DE","text_only_step")
    out=avg("outer","DE","shared_pbr"); out_j=avg("outer","DE","joint_step"); out_t=avg("outer","DE","text_only_step")
    conflict={f:{s:any(v["material_conflict"] for v in plans["selection"][f+"_"+s]["layers"].values()) for s in SEEDS} for f in FOLDS}
    g=SPEC["gate"]
    checks=dict(material_conflict_each_fold=all(sum(v.values())>=g["conflict_min_seeds_each_fold"] for v in conflict.values()),
        selection_native=sel["MAE_exact"]>=g["selection_vs_native_min"],
        selection_joint=sel_j["MAE_exact"]>0,selection_text_only=sel_t["MAE_exact"]>0,
        outer_native=out["MAE_exact"]>=g["outer_vs_native_min"],
        outer_joint=out_j["MAE_exact"]>=g["outer_vs_joint_min"],outer_text_only=out_t["MAE_exact"]>0,
        outer_both_folds_native=all(avg("outer",f,"shared_pbr")["MAE_exact"]>0 for f in FOLDS),
        outer_both_folds_joint=all(avg("outer",f,"joint_step")["MAE_exact"]>0 for f in FOLDS),
        positive_seeds=sum(delta("outer","DE",s,"shared_pbr")["MAE_exact"]>0 and delta("outer","DE",s,"joint_step")["MAE_exact"]>0 for s in SEEDS.values())>=g["min_positive_pooled_seeds"],
        corr_guard=out["Corr"]>=-g["corr_drop_max"],
        acc_f1_guard=all(out[k]>=-g["acc_f1_drop_max"] for k in METRICS if k not in ("MAE_exact","Corr")))
    write_csv(OUT/"comparison_per_seed.csv",rows); write_csv(OUT/"comparison_mean.csv",means); write_csv(OUT/"metric_gain.csv",gains)
    decision="V41A_ROLE_GRADIENT_EVIDENCE_PASS_FOLLOWUP_V41B_ONLY" if all(checks.values()) else "STOP_SAFE_V41A_ROLE_GRADIENT_SCREEN_FAILED"
    atomic(OUT/"report.json",dict(status="complete",decision=decision,spec=SPEC,limitations=LIMITS,
        manifest_sha256=sha256(OUT/"locked_manifest.json"),selection_lock_sha256=sha256(OUT/"selection_lock.json"),
        screen=dict(passed=all(checks.values()),checks=checks,selection_vs_native=sel,selection_vs_joint=sel_j,selection_vs_text_only=sel_t,
          outer_vs_native=out,outer_vs_joint=out_j,outer_vs_text_only=out_t,material_conflict=conflict,
          strict_other_seven_nondecrease=sum(out[k]>=0 for k in METRICS if k!="MAE_exact")),
        gradient_audit=plans["selection"],outer_subgroups=groups,
        comparison_sha256={n:sha256(OUT/n) for n in ("comparison_per_seed.csv","comparison_mean.csv","metric_gain.csv")},
        outer_reports={j:sha256(OUT/"jobs"/j/"outer.json") for j in JOBS},
        original_valid_access=False,original_test_release=False,neural_optimizer_steps=0))
    print(decision,checks,"Outer vs native",out,"Outer vs joint",out_j,"Outer vs text only",out_t,flush=True)

def self_test():
    t=np.array([1.,0.,0.]); a=np.array([-1.,1.,0.]); v=np.array([-.5,0.,.5])
    vs=[t,a,v]; q=gram_stats(vs); d,active=normalized_directions(vs)
    require(active and q["text_av_cos"]<0 and parity(t+a+v,vs)==0.,"Conflict/parity")
    require(np.dot(d["protected_step"],t)>0 and np.dot(d["joint_step"],t)<0,"Projection direction")
    require(all(np.isclose(np.linalg.norm(z)/np.sqrt(z.size),RMS) for z in d.values()),"Norm matching")
    d,_=normalized_directions([t,-a,-v])
    require(np.array_equal(d["joint_step"],d["protected_step"]),"Nonconflict identity")
    d,active=normalized_directions([t,-t,np.zeros(3)])
    require(not active and all(not z.any() for z in d.values()),"Degenerate direction")
    ids=np.array(["id"+str(i) for i in range(400)])
    rng=np.random.default_rng(41); p=rng.permutation(len(ids))
    require(np.array_equal(ids[fit_indices(ids)],ids[p][fit_indices(ids[p])]),"Fit plan order")
    print("V41A_CPU_SELF_TEST_PASS",flush=True)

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
        require(not bad,"STOP_SAFE_V41A_PHASE_FAILED "+stage)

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
    self_test(); torch,_=prev.dependencies()
    require(torch.cuda.is_available() and len(gpus)>0 and len(set(gpus))==len(gpus)
            and all(0<=i<torch.cuda.device_count() for i in gpus),"GPU list")
    require(not any(p.exists() for p in (OUT,LOG,ARCHIVE,Path(str(ARCHIVE)+".tmp"))),"Existing output; preserve it")
    prev.preserve_check(); l=manifest_record()
    OUT.mkdir(parents=True); LOG.mkdir(parents=True)
    for j in JOBS: (OUT/"jobs"/j).mkdir(parents=True)
    try:
        atomic(OUT/"locked_manifest.json",l)
        phase("selection",gpus); atomic(OUT/"selection_lock.json",selection_record())
        print("V41A_SELECTION_LOCK_COMPLETE",flush=True)
        phase("outer",gpus); merge(); prev.preserve_check()
        pack(ARCHIVE); print("V41A_ARCHIVE_CHECK_PASS",ARCHIVE,flush=True)
    except Exception:
        p=ROOT/("TEXT_v41a_failed_"+time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid())+".tar.gz")
        try: pack(p); print("Failure archive",p,flush=True)
        except Exception as e: print("Failure archive error",e,flush=True)
        raise

def main():
    os.chdir(ROOT)
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test"); sub.add_parser("preflight")
    q=sub.add_parser("run"); q.add_argument("--gpus",default="1,2,3")
    for stage in ("selection","outer"):
        q=sub.add_parser(stage); q.add_argument("--job",choices=JOBS,required=True); q.add_argument("--device",type=int,required=True)
    a=p.parse_args()
    if a.mode=="self-test": self_test()
    elif a.mode=="preflight":
        self_test(); prev.preserve_check(); l=manifest_record()
        print("V41A_PREFLIGHT_PASS",{j:dict(epoch=v["choice"]["epoch"],cv_counts=v["fit_cv_counts"]) for j,v in l["refs"].items()},flush=True)
    elif a.mode=="run": run([int(x) for x in a.gpus.split(",")])
    else: worker(a.job,a.device,a.mode)
if __name__=="__main__": main()

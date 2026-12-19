"""V40A: frozen explanation K/V validity-mask audit of v3.4a Shared+PBR.
Six fixed V27 checkpoints, Train-derived D/E only. No gradient or optimizer
steps, no formal Valid/Test, no candidate or hyperparameter search.
Run from the unchanged V28 runtime HEAD.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
for _k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[_k]="1"
import argparse,csv,hashlib,gc,sys,subprocess,tarfile,time
from pathlib import Path
import numpy as np
import TEXT_probe_v38a as prev
from TEXT_probe_v38a import require,sha256,read,atomic,load_npz,save_npz

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"audit_outputs/v40a_valid_token_evidence"
LOG=ROOT/"audit_logs/v40a"
ARCHIVE=ROOT/"TEXT_v40a_valid_token_evidence_results.tar.gz"
V39=ROOT/"audit_outputs/v39_routing_capacity"
HEAD=prev.HEAD
FOLDS=prev.FOLDS
SEEDS=prev.SEEDS
JOBS=prev.JOBS
MODS=("audio","visual")
CASES=("native","valid_token","random_token")
METRICS=("MAE_exact","Corr","Mult_acc_7","Mult_acc_5","Has0_acc_2","Has0_F1_score","Non0_acc_2","Non0_F1_score")
HIST_MODES=("base","shared","base_pbr","shared_pbr","v39")
PREV_PIN="ed7944511f670178f5f8b5642dc4a48bbc3478797ee20afcc2ab6f69a05a0d96"
HISTORY_PINS={
    "v381_audio_evidence_identifiability/report.json":"13917042301ea2070e52232c3b90c90d7956a043c0d27a54d7fd31d9a1296cb1",
    "v39_routing_capacity/report.json":"feb3d4c3c429cfb885960aa2bdc5a526627e0838c1e8edf51b373008bc86ff1b",
    "v39_routing_capacity/locked_manifest.json":"dc21607a7fc572ac4717a560a1f5213bf507fb15247556ec8bb36f22ca7f162c",
    "v30b_explanation_compression/report.json":"89715599d6acef0da77c0f58e2282422fbfb6f059fc30041c791ce3c2695bc5c",
}
SPEC=dict(protocol="V40A frozen true-validity explanation source K/V attention mask",
    baseline="V27 native Shared+PBR earliest min Selection MAE checkpoint, three seeds per fold",
    modes=list(CASES),scope="only cross-fusion audio/visual EACA explanation source softmax logits, after Q/K projection, before softmax",
    mask="prepend always-valid learned summary; then use original BERT input attention_mask (binary) across 50 positions; no padding inferred from feature magnitude",
    random="keep summary and all input-valid CLS/SEP; choose remaining positions without replacement with same count from 50 tail slots excluding protected positions. Fixed SHA256 sample ID/modality seed, independent of labels, model seed, split and batch.",
    fixed_order="native, valid_token, random_token, per batch, eval with historical deterministic no-drop routing",
    selection_lock="all three modes locked in all six jobs; one diagnostic Outer pass regardless of Selection gain; no tuning or mode choice",
    gate=dict(selection_gain_vs_native_min=0.,selection_gain_vs_random_strict=True,
        outer_gain_vs_native_min=.003,outer_gain_vs_random_min=.002,outer_each_fold_gain_vs_native_strict=True,
        outer_each_fold_gain_vs_random_strict=True,min_positive_pooled_seeds=2,other_seven_mean_nondecrease=True,
        acc5_or_acc7_strict=True,each_outer_fold_at_least_one_modality_native_pad_mass_min=.05),
    original_valid_access=False,original_test_access=False,neural_optimizer_steps=0)
LIMITS=[
    "Frozen interventions are not retrained candidate results; failure does not prove training with masks cannot work.",
    "Only explicit BERT explanation mask at EACA K/V softmax is applied. Earlier clue Transformer still mixes valid and padded representations. This is not complete padding removal or proof of lexical semantics.",
    "Padded BERT positions can contain contextual representations; attention mass is not causal feature attribution.",
    "Equal-count random control retains valid CLS/SEP and the learned summary, may retain padding, and can by chance equal the real mask. This assesses position identity relative to one fixed random control, not token importance or causal proof.",
    "Selection and Outer are previously inspected Train-derived development data. Outer is disjoint across folds, Fit/Selection can overlap; shared samples across seeds are not independent replicates.",
    "Three-seed mean is an arithmetic mean of individual scores, not an ensemble. Outer D/E pooled per seed; Selection D/E fold-average.",
    "All new modes fixed before scoring. A pass permits V40B design only; no automatic training or Test release. A failure stops this frozen route, not all possible padding-aware models."
]

def context():
    require(sha256(ROOT/"TEXT_probe_v38a.py")==PREV_PIN,"V38A script changed")
    h=prev.context()
    for n,v in HISTORY_PINS.items(): require(sha256(ROOT/"audit_outputs"/n)==v,"Historical report changed "+n)
    r=read(V39/"report.json")
    require(r["decision"]=="STOP_SAFE_V39_SCREEN_FAILED" and r["audit"]["passed"] is True
        and r["screen"]["passed"] is False and r["original_test_release"] is False,"V39 history mismatch")
    for n,v in r["comparison_sha256"].items(): require(sha256(V39/n)==v,"V39 comparison changed "+n)
    return h

def manifest_record():
    h=context(); refs={j:prev.reference(j,h)[3] for j in JOBS}
    require(not set(refs["D_s18a"]["fold"]["groups"]["outer"])&set(refs["E_s18a"]["fold"]["groups"]["outer"]),"Outer overlap")
    return dict(spec=SPEC,limitations=LIMITS,head=HEAD,script_sha256=sha256(__file__),dependency_sha256=PREV_PIN,
                history_pins=HISTORY_PINS,refs=refs,v28_weights=prev.V28_WEIGHTS)

def lock():
    m=read(OUT/"locked_manifest.json")
    require(m["spec"]==SPEC and m["head"]==HEAD and m["script_sha256"]==sha256(__file__)
        and m["dependency_sha256"]==PREV_PIN and m["history_pins"]==HISTORY_PINS and set(m["refs"])==set(JOBS),"Manifest changed")
    return m

def mask_plan(tokens,ids,mod,cls_id,sep_id):
    # No labels or network outputs enter the mask rule. Input mask is authoritative.
    x=np.asarray(tokens); ids=np.asarray(ids,dtype=str)
    require(x.ndim==3 and x.shape==(len(ids),3,50) and len(set(ids))==len(ids),"Explanation tokens/IDs shape")
    require(np.isfinite(x).all() and np.all(np.isin(x[:,1,:],[0,1])),"Nonbinary BERT attention mask")
    require(np.all(x[:,0,:]==np.round(x[:,0,:])) and np.all(x[:,0,:]>=0),"Noninteger token IDs")
    valid=x[:,1,:].astype(bool)
    protected=valid&np.isin(x[:,0,:],[cls_id,sep_id])
    random=protected.copy()
    for i,sample in enumerate(ids):
        pool=np.flatnonzero(~protected[i])
        need=int(valid[i].sum()-protected[i].sum())
        require(0<=need<=len(pool),"Impossible random mask")
        seed=int.from_bytes(hashlib.sha256(("V40A|"+mod+"|"+sample).encode("utf-8")).digest()[:16],"little")
        rng=np.random.default_rng(seed)
        random[i,rng.choice(pool,size=need,replace=False)]=True
    require(np.array_equal(valid.sum(1),random.sum(1)) and np.all(random[protected]),"Equal-count mask invalid")
    summary=np.ones((len(ids),1),dtype=bool)
    return np.concatenate([summary,valid],1),np.concatenate([summary,random],1),np.concatenate([summary,protected],1)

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

def evaluate(torch,old,model,x,y,ids,ma):
    tokenizer=model.bertmodel.get_tokenizer()
    special=(tokenizer.cls_token_id,tokenizer.sep_token_id)
    require(all(isinstance(k,int) and k>=0 for k in special) and special[0]!=special[1],"BERT CLS/SEP unknown")
    plans={m:mask_plan(x[m+"_clue"].detach().cpu().numpy(),ids,m,*special) for m in MODS}
    audit={}
    for m,(v,r,p) in plans.items():
        audit[m+"_valid_mask"]=v; audit[m+"_random_mask"]=r; audit[m+"_protected_mask"]=p
    modules={m:getattr(model,"corss_fusion_"+m).CrossTransformerEncoder.layers for m in MODS}
    require(all(len(l)==1 for l in modules.values()),"EACA depth changed")
    attend={m:l[0][0].fn.attend for m,l in modules.items()}
    require(all(isinstance(q,torch.nn.Softmax) and q.dim==-1 for q in attend.values())
        and len(set(id(q) for q in attend.values()))==2,"EACA softmax changed")
    chunks={k:[] for k in CASES}; obs={m:{k:[] for k in CASES} for m in MODS}
    data={}; seen={}; handles=[]
    def pre(m):
        def call(mod,args):
            require(len(args)==1 and tuple(args[0].shape)==(data["n"],8,51,51),"Unexpected cross-attention logits "+m)
            require(seen[m]==0,"Repeated cross-attention "+m)
            mode=data["mode"]
            if mode=="native": return None
            mask=data[m][0 if mode=="valid_token" else 1]
            require(mask.dtype==torch.bool and mask.shape==(data["n"],51),"Broadcast mask shape")
            return (args[0].masked_fill(~mask[:,None,None,:],float("-inf")),)
        return call
    def post(m):
        def call(mod,args,out):
            require(tuple(out.shape)==(data["n"],8,51,51) and bool(torch.isfinite(out).all()),"Bad attention output")
            require(seen[m]==0 and bool(torch.allclose(out.sum(-1),torch.ones_like(out.sum(-1)),atol=1e-5,rtol=1e-5)),"Attention normalization")
            seen[m]+=1
            v,r=data[m]
            # Per sample, sum removed-key mass and average over heads and queries.
            pad=(out*(~v[:,None,None,:]).to(out.dtype)).sum(-1).mean((1,2))
            rnd=(out*(~r[:,None,None,:]).to(out.dtype)).sum(-1).mean((1,2))
            mode=data["mode"]
            if mode!="native":
                chosen=v if mode=="valid_token" else r
                excluded=out.masked_select(~chosen[:,None,None,:].expand_as(out))
                require(excluded.numel()==0 or bool((excluded==0).all()),"Excluded attention not zero")
            obs[m][mode].append(torch.stack([pad,rnd],1).detach().cpu().numpy())
        return call
    model.eval()
    try:
        for m in MODS:
            handles.append(attend[m].register_forward_pre_hook(pre(m)))
            handles.append(attend[m].register_forward_hook(post(m)))
        with old.patch(model,"shared_pbr"),old.tr.validation_routing(model),torch.no_grad():
            for start in range(0,len(y),ma.batch_size):
                ii=np.arange(start,min(start+ma.batch_size,len(y)))
                b,_=old.tr.make_batch(x,y,ii,ma.device_obj)
                data["n"]=len(ii)
                for m,(v,r,_) in plans.items():
                    data[m]=(torch.as_tensor(v[ii],device=ma.device_obj),torch.as_tensor(r[ii],device=ma.device_obj))
                for mode in CASES:
                    data["mode"]=mode; seen.update({m:0 for m in MODS})
                    p=model(**b).reshape(-1)
                    require(p.shape==(len(ii),) and bool(torch.isfinite(p).all()) and all(seen[m]==1 for m in MODS),"Prediction or hook count")
                    chunks[mode].append(p.detach().cpu().numpy().copy())
    finally:
        for handle in handles: handle.remove()
    result={k:np.concatenate(v) for k,v in chunks.items()}
    for m in MODS:
        for mode in CASES:
            v=np.concatenate(obs[m][mode]); require(v.shape==(len(y),2) and np.isfinite(v).all(),"Attention audit matrix")
            audit[m+"_"+mode+"_mass"]=v
    require(all(v.shape==(len(y),) and np.isfinite(v).all() for v in result.values()),"Prediction count")
    # If no masks exclude any keys for either modality, all three should be exactly identical.
    all_valid=plans["audio"][0].all(1)&plans["visual"][0].all(1)
    for mode in CASES[1:]:
        require(np.array_equal(result["native"][all_valid],result[mode][all_valid]),"All-valid identity failed")
    return result,audit

def metrics(old,y,preds):
    return {k:old.v15.both_metrics(v,y) for k,v in preds.items()}

def audit_stats(ar):
    ans={}
    for m in MODS:
        v=ar[m+"_valid_mask"]; r=ar[m+"_random_mask"]; p=ar[m+"_protected_mask"]
        require(v.dtype==r.dtype==p.dtype==np.dtype(bool) and v.shape==r.shape==p.shape==(len(ar["labels"]),51)
            and v[:,0].all() and r[:,0].all() and p[:,0].all() and (v|~p).all() and (r|~p).all()
            and np.array_equal(v.sum(1),r.sum(1)),"Audit mask mismatch")
        a={}
        for mode in CASES:
            mass=ar[m+"_"+mode+"_mass"]
            require(mass.shape==(len(v),2) and np.isfinite(mass).all() and (mass>=-1e-7).all() and (mass<=1.00001).all(),"Audit mass range")
            a[mode]=dict(real_padding_mass=float(mass[:,0].mean()),random_excluded_mass=float(mass[:,1].mean()))
        require(np.all(ar[m+"_valid_token_mass"][:,0]==0) and np.all(ar[m+"_random_token_mass"][:,1]==0),"Masked attention mass nonzero")
        ans[m]=dict(n=len(v),mean_valid_bert_tokens=float(v[:,1:].sum(1).mean()),
            mean_padding_bert_tokens=float((~v[:,1:]).sum(1).mean()),fraction_with_padding=float((~v[:,1:]).any(1).mean()),
            fraction_random_equals_true=float((v==r).all(1).mean()),mean_valid_dropped_random=float((v&~r).sum(1).mean()),mass=a)
    return ans

def worker(job,gpu,stage):
    djob=OUT/"jobs"/job; require(not (djob/(stage+".json")).exists() and not (djob/(stage+".npz")).exists(),"Preserve existing job")
    if stage=="outer": selection_lock()
    torch,old,l,d,b,ma,full,ix,model,state,z=load_model(job,gpu)
    x,y,ids,g=prev.source_part(old,full,ix,l,"selection")
    old.dual.paired(dict(ids=ids,groups=g,labels=y.numpy()),z)
    expected=z["pred"][b["epoch"]-1]
    if stage=="outer":
        # Reconstruct historical Selection checkpoint before exposing Outer.
        with old.patch(model,"shared_pbr"):
            mm,p,_=old.tr.evaluate(model,x,y,ma,old.MetricsTop().getMetics("mosi"))
        require(mm==b["metrics"] and np.array_equal(p,expected),"Selection replay before Outer")
        x,y,ids,g=prev.source_part(old,full,ix,l,"outer")
        hist=old.dual.load_npz(d/"single_outer.npz")
        old.dual.paired(dict(ids=ids,groups=g,labels=y.numpy()),hist)
        expected=hist["pred"]
    preds,audit=evaluate(torch,old,model,x,y,ids,ma)
    require(np.array_equal(preds["native"],expected),"Native historical replay failed "+job+" "+stage)
    require(old.det.full_state(model)==state,"Frozen state changed")
    values=dict(labels=y.numpy(),ids=ids,groups=g,**preds,**audit)
    stats=audit_stats(values); path=djob/(stage+".npz"); save_npz(path,**values)
    q=dict(stage=stage,job=job,checkpoint=b,manifest_sha256=sha256(OUT/"locked_manifest.json"),
           arrays_sha256=sha256(path),metrics=metrics(old,y.numpy(),preds),audit=stats,
           native_replay_max_abs=0.,state_unchanged=True,neural_optimizer_steps=0)
    if stage=="outer": q["selection_lock_sha256"]=sha256(OUT/"selection_lock.json")
    atomic(djob/(stage+".json"),q)
    print("V40A_JOB_COMPLETE",stage,job,{k:round(v["MAE_exact"],6) for k,v in q["metrics"].items()},
          {m:stats[m]["mass"]["native"]["real_padding_mass"] for m in MODS},flush=True)

def arrays(stage):
    _,old=prev.dependencies(); m=lock(); out={}
    for j in JOBS:
        d=OUT/"jobs"/j; q=read(d/(stage+".json")); p=d/(stage+".npz"); z=load_npz(p)
        require(q["stage"]==stage and q["job"]==j and q["checkpoint"]==m["refs"][j]["choice"]
            and q["manifest_sha256"]==sha256(OUT/"locked_manifest.json") and q["arrays_sha256"]==sha256(p)
            and q["state_unchanged"] is True and q["native_replay_max_abs"]==0. and q["neural_optimizer_steps"]==0,"Job binding")
        if stage=="outer": require(q["selection_lock_sha256"]==sha256(OUT/"selection_lock.json"),"Outer lock binding")
        l=dict(fold=m["refs"][j]["fold"])
        for k in CASES: old.dual.check_array(dict(z,pred=z[k]),l,stage)
        require(metrics(old,z["labels"],{k:z[k] for k in CASES})==q["metrics"] and audit_stats(z)==q["audit"],"Metric or audit replay")
        out[j]=z
    for f in FOLDS:
        a=out[f+"_s18a"]
        for s in SEEDS:
            b=out[f+"_"+s]; old.dual.paired(a,b)
            for mod in MODS:
                for suffix in ("valid_mask","random_mask","protected_mask"):
                    k=mod+"_"+suffix
                    require(np.array_equal(a[k],b[k]),"Seed changed input mask")
    if stage=="outer": require(not set(out["D_s18a"]["groups"])&set(out["E_s18a"]["groups"]),"Outer group overlap")
    return out

def selection_record():
    arrays("selection")
    return dict(manifest_sha256=sha256(OUT/"locked_manifest.json"),reports={j:sha256(OUT/"jobs"/j/"selection.json") for j in JOBS},
        arrays={j:sha256(OUT/"jobs"/j/"selection.npz") for j in JOBS},policy=SPEC["selection_lock"])

def selection_lock():
    q=read(OUT/"selection_lock.json")
    require(q["manifest_sha256"]==sha256(OUT/"locked_manifest.json") and q["policy"]==SPEC["selection_lock"]
        and set(q["reports"])==set(q["arrays"])==set(JOBS),"Selection lock invalid")
    for j in JOBS:
        d=OUT/"jobs"/j
        require(q["reports"][j]==sha256(d/"selection.json") and q["arrays"][j]==sha256(d/"selection.npz"),"Selection changed "+j)
    return q

def mean(rows): return {k:float(np.mean([r[k] for r in rows])) for k in METRICS}
def gain(a,b): return {k:float(a[k]-b[k] if k=="MAE_exact" else b[k]-a[k]) for k in METRICS}
def metric8(old,p,y):
    m=old.v15.both_metrics(p,y); return {k:m[k] for k in METRICS}
def write_csv(path,rows):
    require(rows and not path.exists(),"CSV exists or empty")
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def history_rows():
    context()
    with (V39/"comparison_per_seed.csv").open(newline="") as f: rows=list(csv.DictReader(f))
    require(len(rows)==90 and {r["variant"] for r in rows}==set(HIST_MODES),"Unexpected V39 rows")
    return rows

def group_report(y,p,q):
    a=np.abs(y); delta=np.abs(p.astype(float)-y)-np.abs(q.astype(float)-y)
    masks=dict(all=np.ones(len(y),dtype=bool),neutral=a==0,weak=(a>0)&(a<=1),
        medium=(a>1)&(a<=2),strong=a>2,negative=y<0,positive=y>0,strong_negative=y<-2)
    return {k:dict(n=int(x.sum()),mae_gain=float(delta[x].mean()) if x.any() else None) for k,x in masks.items()}

def merge():
    require(selection_lock()==selection_record(),"Selection lock replay")
    _,old=prev.dependencies(); a={stage:arrays(stage) for stage in ("selection","outer")}
    hr=history_rows(); mr={}; rows=[]; groups={}; attn={}
    for row in hr:
        split,fold,seed,mode=row["split"],row["fold"],int(row["seed"]),row["variant"]
        f=fold if fold in FOLDS else "DE"
        require((split,f,seed,mode) not in mr,"Duplicate historical row")
        mm={k:float(row[k]) for k in METRICS}; mr[split,f,seed,mode]=mm
        rows.append(dict(split=split,fold=fold,seed=seed,variant=mode,epoch=row["epoch"],**mm))
    for stage,zs in a.items():
        attn[stage]={j:audit_stats(z) for j,z in zs.items()}
        for ref,seed in SEEDS.items():
            for f in FOLDS:
                z=zs[f+"_"+ref]; y=z["labels"]
                for mode in CASES:
                    mm=metric8(old,z[mode],y)
                    if mode=="native":
                        require(all(abs(mm[k]-mr[stage,f,seed,"shared_pbr"][k])<1e-12 for k in METRICS),"V39 reference metric mismatch")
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
                    require(all(abs(mm[k]-mr[stage,"DE",seed,"shared_pbr"][k])<1e-12 for k in METRICS),"V39 pooled native metric mismatch")
                    continue
                mr[stage,"DE",seed,mode]=mm
                rows.append(dict(split=stage,fold="DE_pooled" if stage=="outer" else "DE_fold_mean",seed=seed,variant=mode,epoch="",**mm))
            if stage=="outer":
                groups[str(seed)]={}
                for base in ("native","random_token"):
                    groups[str(seed)][base+"_vs_valid"]=group_report(y,np.concatenate([zs[f+"_"+ref][base] for f in FOLDS]),
                              np.concatenate([zs[f+"_"+ref]["valid_token"] for f in FOLDS]))
    means=[]; gains=[]; all_modes=HIST_MODES+CASES[1:]
    for stage in ("selection","outer"):
        for f in (*FOLDS,"DE"):
            for mode in all_modes:
                mm=mean([mr[stage,f,s,mode] for s in SEEDS.values()])
                means.append(dict(split=stage,fold=f,variant=mode,**mm))
                if mode=="valid_token": continue
                for s in SEEDS.values():
                    gains.append(dict(split=stage,fold=f,seed=s,reference=mode,**gain(mr[stage,f,s,mode],mr[stage,f,s,"valid_token"])))
                gains.append(dict(split=stage,fold=f,seed="mean",reference=mode,**gain(mm,mean([mr[stage,f,s,"valid_token"] for s in SEEDS.values()]))))
    def delta(stage,f,s,base): return gain(mr[stage,f,s,base],mr[stage,f,s,"valid_token"])
    def avg(stage,f,base): return mean([delta(stage,f,s,base) for s in SEEDS.values()])
    sel=avg("selection","DE","shared_pbr"); sel_r=avg("selection","DE","random_token")
    out=avg("outer","DE","shared_pbr"); out_r=avg("outer","DE","random_token")
    mass={f:{m:float(np.mean([attn["outer"][f+"_"+s][m]["mass"]["native"]["real_padding_mass"] for s in SEEDS])) for m in MODS} for f in FOLDS}
    g=SPEC["gate"]
    checks=dict(selection_native=sel["MAE_exact"]>=g["selection_gain_vs_native_min"],
        selection_random=sel_r["MAE_exact"]>0,
        outer_native=out["MAE_exact"]>=g["outer_gain_vs_native_min"],
        outer_random=out_r["MAE_exact"]>=g["outer_gain_vs_random_min"],
        outer_both_folds_native=all(avg("outer",f,"shared_pbr")["MAE_exact"]>0 for f in FOLDS),
        outer_both_folds_random=all(avg("outer",f,"random_token")["MAE_exact"]>0 for f in FOLDS),
        positive_seeds=sum(delta("outer","DE",s,"shared_pbr")["MAE_exact"]>0 for s in SEEDS.values())>=g["min_positive_pooled_seeds"],
        other_seven_nondecrease=all(out[k]>=-1e-12 for k in METRICS if k!="MAE_exact"),
        acc5_or_acc7_strict=max(out["Mult_acc_5"],out["Mult_acc_7"])>1e-12,
        padding_mass=all(max(mass[f].values())>=g["each_outer_fold_at_least_one_modality_native_pad_mass_min"] for f in FOLDS))
    write_csv(OUT/"comparison_per_seed.csv",rows); write_csv(OUT/"comparison_mean.csv",means); write_csv(OUT/"metric_gain.csv",gains)
    decision="V40A_MASK_EVIDENCE_PASS_FOLLOWUP_V40B_ONLY" if all(checks.values()) else "STOP_SAFE_V40A_MASK_SCREEN_FAILED"
    atomic(OUT/"report.json",dict(status="complete",decision=decision,spec=SPEC,limitations=LIMITS,
        manifest_sha256=sha256(OUT/"locked_manifest.json"),selection_lock_sha256=sha256(OUT/"selection_lock.json"),
        screen=dict(passed=all(checks.values()),checks=checks,selection_vs_native=sel,selection_vs_random=sel_r,
          outer_vs_native=out,outer_vs_random=out_r,outer_native_padding_mass=mass),
        attention_audit=attn,outer_subgroups=groups,
        comparison_sha256={n:sha256(OUT/n) for n in ("comparison_per_seed.csv","comparison_mean.csv","metric_gain.csv")},
        outer_reports={j:sha256(OUT/"jobs"/j/"outer.json") for j in JOBS},
        original_valid_access=False,original_test_release=False,neural_optimizer_steps=0))
    print(decision,checks,"Outer vs native",out,"Outer vs random",out_r,flush=True)

def self_test():
    rng=np.random.default_rng(40); n=128
    tokens=np.zeros((n,3,50)); ids=np.asarray(["video$_$"+str(i) for i in range(n)])
    for i in range(n):
        k=i%51; tokens[i,1,:k]=1; tokens[i,0,:k]=rng.integers(200,300,size=k)
        if k: tokens[i,0,0]=101
        if k>1: tokens[i,0,k-1]=102
    v,r,p=mask_plan(tokens,ids,"audio",101,102)
    order=rng.permutation(n); v2,r2,p2=mask_plan(tokens[order],ids[order],"audio",101,102)
    require(np.array_equal(v[order],v2) and np.array_equal(r[order],r2) and np.array_equal(p[order],p2),"Batch/order instability")
    require(np.array_equal(v.sum(1),r.sum(1)) and v[:,0].all() and r[:,0].all() and (r|~p).all(),"Random count/protected")
    require(np.any(v!=r) and np.array_equal(v[50],r[50]) and np.array_equal(v[0],r[0]),"Real/random or edge-case identity")
    # NumPy softmax reference: no removed-key mass, unchanged all-valid row.
    logits=rng.normal(size=(n,2,4,51))
    def softmax(z):
        e=np.exp(z-z.max(-1,keepdims=True)); return e/e.sum(-1,keepdims=True)
    base=softmax(logits); masked=softmax(np.where(v[:,None,None,:],logits,-np.inf))
    require(np.all(masked*np.logical_not(v[:,None,None,:])==0) and np.allclose(masked.sum(-1),1)
        and np.array_equal(base[50],masked[50]),"Softmax masking reference")
    bad=tokens.copy(); bad[1,1,1]=.5
    try: mask_plan(bad,ids,"audio",101,102)
    except RuntimeError: pass
    else: raise RuntimeError("Nonbinary mask accepted")
    print("V40A_CPU_SELF_TEST_PASS",flush=True)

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
        require(not bad,"STOP_SAFE_V40A_PHASE_FAILED "+stage)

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
        print("V40A_SELECTION_LOCK_COMPLETE",flush=True)
        phase("outer",gpus); merge(); prev.preserve_check()
        pack(ARCHIVE); print("V40A_ARCHIVE_CHECK_PASS",ARCHIVE,flush=True)
    except Exception:
        p=ROOT/("TEXT_v40a_failed_"+time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid())+".tar.gz")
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
        print("V40A_PREFLIGHT_PASS",{j:dict(epoch=v["choice"]["epoch"],cv_counts=v["fit_cv_counts"]) for j,v in l["refs"].items()},flush=True)
    elif a.mode=="run": run([int(x) for x in a.gpus.split(",")])
    else: worker(a.job,a.device,a.mode)
if __name__=="__main__": main()

"""V19 fixed-weight mechanism audit of original TEXT and V3.4a.
Only original Valid (229); no training, no Test predictions/labels read.
Frozen MAE-selected weights from V18/V172, three seeds. No new parameters.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse, csv, gc
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import TEXT_train_v18 as old
import TEXT_train_v15 as v15
import TEXT_train_v3 as tr
import TEXT_determinism_audit_v162 as det
import TEXT_train_v163 as strict
import TEXT_train_v161 as dual
import TEXT_utility_audit_v7 as v7
from TEXT_valid_audit import seed_all, sha256

PROTOCOL="V19 fixed-weight EACA mechanism audit; original Valid only"
SEEDS=(18,1111,1112)
JOBS={p+str(s):dict(model=m,seed=s) for p,m in (("orig","original"),("base","reverse")) for s in SEEDS}
PINS={
 "v18":{"locked_manifest.json":"48d8931fa6f6212b7a55716f71ddba9372dd11234e3007b2689b5552cc89c6c6",
        "training_lock.json":"12f5e10f61c32d9664fe56d17e91dcbd3ba17fedad6cfe004b22001ed86e703c"},
 "v172":{"locked_manifest.json":"89b50f6a6f9917a0d9e70d3f00580b6df8a28d1f2114cd578eeabd62246a038f",
         "training_lock.json":"d8b016cb1757f7658201a7d7462e0cf770f5c49b05685e837f75427f447135e2"}}
require,read,atomic=v15.require,v15.read,v15.atomic
REPEATS=3
RNG_SEED=190018
# Fixed conditions: p,p / q,q vs p,q / q,p share identical modality-wise permutation marginals.
COMMON=("clean","temporal_sync","temporal_independent","clue_mismatch","clue_blank","clue_shuffle","self_mask")
FULL=COMMON+("cross_mask","both_mask","cross_sham")
GATE=dict(mean_mae_gain=.005,min_positive_seeds=2,max_non0_drop=.01,max_corr_drop=.01,require_better_than_sham=True)
LIMITS=[
 "Valid has been used for checkpoint selection and earlier development; all results diagnostic.",
 "Post-cross-attention permutations preserve the extra summary token, not necessarily physical frame validity; raw frame masks/timestamps unavailable in this loader.",
 "Original model's target sequence is explanation-indexed; its temporal perturbation is not physical video time.",
 "Mismatch is an out-of-distribution donor intervention, not proof of naturally erroneous explanations.",
 "Blank is a valid BERT CLS/SEP-only input, not removal of every learned explanation-path signal.",
 "Masked keys include only positions marked invalid by stored BERT masks; extra summary and valid special tokens retained.",
 "Cross-only mask cannot remove padding information already mixed in the clue Transformer.",
 "Random sham preserves valid special tokens and masks the same number of positions, possibly removing real content.",
 "Inference-only masking cannot establish the effect of retraining with masks.",
 "Video bootstrap conditional on fixed seeds and interventions; no seed-population inference, no multiple-comparison correction.",
 "No original Test arrays read, no test-based optimization, no MOSEI. Trusted pickle loader deserializes whole container."
]

def history(roots,prior):
    b=old.prior(prior,roots["v172"])
    o=read(Path(roots["v18"])/"locked_manifest.json")
    for tag,files in PINS.items():
        for n,h in files.items(): require(sha256(Path(roots[tag])/n)==h,"Historical fingerprint changed "+tag+"/"+n)
    require(o["protocol"]==old.PROTOCOL and o["jobs"]==old.JOBS and o["splits"]==b["splits"] and o["bert_hashes"]==b["bert_hashes"] and o["selection"]==b["selection"],"Historical protocol mismatch")
    return {"v18":dict(o,prior=prior),"v172":dict(b,prior=prior)}

def root_tag(j): return "v18" if j.startswith("orig") else "v172"

def bind_history(roots,prior,j,manifests):
    tag=root_tag(j); root=Path(roots[tag]); m=manifests[tag]; d=root/"jobs"/j
    lock=read(root/"training_lock.json")
    require(lock["manifest_sha256"]==PINS[tag]["locked_manifest.json"] and sha256(d/"training_report.json")==lock["reports"][j],"Historical training lock mismatch "+j)
    r,h,z=old.verify(root,m,j,archived=True)
    chosen=r["best"]["mae"]; ck=d/"mae.pth"
    require(ck.is_file(),"Missing actual MAE checkpoint: "+str(ck))
    require(sha256(ck)==chosen["checkpoint_sha256"],"Historical checkpoint changed "+j)
    require(r["config"]["seed"]==JOBS[j]["seed"],"Historical seed mismatch")
    return dict(epoch=chosen["epoch"],checkpoint_sha256=chosen["checkpoint_sha256"],training_report_sha256=lock["reports"][j],valid_sha256=sha256(d/"valid_epochs.npz"),state=h[chosen["epoch"]-1]["full_state"])

def prepare(a):
    roots={"v18":str(Path(a.v18_prior).resolve()),"v172":str(Path(a.v172_prior).resolve())}
    prior=str(Path(a.prior).resolve()); data=str(Path(a.data).resolve()); bert=str(Path(a.bert_path).resolve())
    hist=history(roots,prior); b=hist["v172"]
    require(sha256(data)==b["data_sha256"]==v15.DATA_SHA and det.fingerprint_bert(bert)==b["bert_hashes"],"Data/BERT changed")
    ma=v15.args_for(data,bert,-1); x,y,i,g=tr.load_split(ma,"valid"); info=old.partition_info(y,i,g)
    require(info==b["splits"]["valid"] and len(y)==229,"Valid binding changed")
    jobs={j:bind_history(roots,prior,j,hist) for j in JOBS}
    out=Path(a.out); out.mkdir(parents=True,exist_ok=False); (out/"jobs").mkdir()
    atomic(out/"manifest.json",dict(protocol=PROTOCOL,git_commit=v15.head(),roots=roots,prior=prior,data=data,bert=bert,data_sha256=b["data_sha256"],bert_hashes=b["bert_hashes"],valid=info,jobs=jobs,pins=PINS,conditions={"original":COMMON,"reverse":FULL},repeats=REPEATS,rng_seed=RNG_SEED,mask_gate=GATE,limitations=LIMITS))
    print("V19_PREPARE_COMPLETE",flush=True)

def manifest(out):
    l=read(out/"manifest.json")
    require(l["protocol"]==PROTOCOL and l["git_commit"]==v15.head() and l["pins"]==PINS and l["repeats"]==REPEATS and l["rng_seed"]==RNG_SEED and l["mask_gate"]==GATE and set(l["jobs"])==set(JOBS) and l["conditions"]=={"original":list(COMMON),"reverse":list(FULL)},"Manifest mismatch")
    require(sha256(l["data"])==l["data_sha256"]==v15.DATA_SHA,"Data changed")
    return l

def load_model(l,j,device):
    require(device>=0 and os.environ.get("PYTHONHASHSEED")=="18" and os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8","GPU/launch environment mismatch")
    require(det.fingerprint_bert(l["bert"])==l["bert_hashes"],"BERT changed")
    root=Path(l["roots"][root_tag(j)]); d=root/"jobs"/j; b=l["jobs"][j]; r=read(d/"training_report.json")
    require(sha256(d/"training_report.json")==b["training_report_sha256"] and sha256(d/"valid_epochs.npz")==b["valid_sha256"] and sha256(d/"mae.pth")==b["checkpoint_sha256"],"Historical files changed")
    torch.use_deterministic_algorithms(True,warn_only=False)
    s=JOBS[j]["seed"]; seed_all(s); ma=v15.args_for(l["data"],l["bert"],device); ma.seed=s
    torch.cuda.set_device(ma.device_obj)
    env=det.environment(ma.device_obj,True); ref=read(d/"environment.json")
    require(sha256(d/"environment.json")==r["files"]["environment.json"] and all(env[k]==ref[k] for k in strict.ENV_KEYS),"Environment mismatch")
    model=tr.TEXTV3(ma,JOBS[j]["model"]).to(ma.device_obj)
    ck=torch.load(d/"mae.pth",map_location="cpu")
    require(ck["config"]==r["config"] and ck["epoch"]==b["epoch"] and ck["metrics"]==r["best"]["mae"]["metrics"] and ck["epoch_semantics"]=="actual completed epoch","Checkpoint metadata mismatch")
    model.load_state_dict(ck["state_dict"],strict=True); del ck
    require(det.full_state(model)==b["state"],"State mismatch")
    model.eval().requires_grad_(False)
    x,y,i,g=tr.load_split(ma,"valid")
    require(old.partition_info(y,i,g)==l["valid"],"Valid sample mismatch")
    z=dual.load_npz(d/"valid_epochs.npz"); dual.paired(dict(labels=y.numpy(),ids=i,groups=g),z)
    saved=z["pred"][b["epoch"]-1].copy()
    return model,ma,env,x,y,i,g,saved

def check_clues(x,tok):
    result={}; masks={}
    for k in ("audio_clue","visual_clue"):
        a=x[k].numpy(); ids=a[:,0].astype(np.int64); m=a[:,1].astype(bool); seg=a[:,2]
        require(a.shape[1:]==(3,50) and np.isfinite(a).all() and np.array_equal(ids,a[:,0]) and ((a[:,1]==0)|(a[:,1]==1)).all() and ((seg==0)|(seg==1)).all(),"Invalid clue channels "+k)
        require((ids>=0).all() and (ids<len(tok)).all() and (m.sum(1)>=1).all(),"Invalid token IDs/masks "+k)
        require(np.all(ids[~m]==tok.pad_token_id) and np.all(ids[m]!=tok.pad_token_id),"Padding/token mask mismatch "+k)
        require(np.all(np.diff(m.astype(int),axis=1)<=0),"Non-prefix attention mask "+k)
        require(np.all(ids[:,0]==tok.cls_token_id),"Missing initial BERT CLS "+k)
        special=m & np.isin(ids,tok.all_special_ids)
        masks[k]=dict(valid=m,special=special)
        result[k]=dict(mean_valid=float(m.sum(1).mean()),min_valid=int(m.sum(1).min()),max_valid=int(m.sum(1).max()),mean_pad_fraction=float((~m).mean()),samples_with_padding=int((~m).any(1).sum()),samples_with_sep=int(((ids==tok.sep_token_id)&m).any(1).sum()),samples_shufflable=int(((m&~special).sum(1)>=2).sum()))
    return masks,result

def donor_indices(groups,rng):
    g=np.asarray(groups); unique=np.unique(g)
    order=np.concatenate([rng.permutation(np.flatnonzero(g==q)) for q in rng.permutation(unique)])
    mx=max(int((g==q).sum()) for q in unique)
    require(2*mx<=len(g),"Cannot construct cross-video bijection")
    d=np.empty(len(g),dtype=np.int64); d[order]=np.roll(order,mx)
    require(np.array_equal(np.sort(d),np.arange(len(g))) and np.all(g!=g[d]),"Donor mismatch")
    return d

def permutations(n,rng):
    # Preserve prepended learned summary at index 0; permute the full 50-position tail.
    return np.stack([np.r_[0,rng.permutation(50)+1] for _ in range(n)])

def augmented_mask(m):
    return np.concatenate([np.ones((len(m),1),dtype=bool),m],axis=1)

def sham_mask(valid,special,rng):
    out=np.ones_like(valid)
    for i in range(len(valid)):
        n=int((~valid[i]).sum()); candidates=np.flatnonzero(~special[i])
        if n: out[i,rng.choice(candidates,n,replace=False)]=False
    require(np.array_equal(out.sum(1),valid.sum(1)) and np.all(out[special]),"Sham size/special mismatch")
    return out

def clue_blank(x,tok):
    res=dict(x)
    for k in ("audio_clue","visual_clue"):
        a=torch.zeros_like(x[k]); a[:,0,:]=tok.pad_token_id; a[:,0,0]=tok.cls_token_id; a[:,0,1]=tok.sep_token_id; a[:,1,:2]=1
        res[k]=a
    return res

def clue_shuffle(x,masks,rng):
    res=dict(x)
    for k in ("audio_clue","visual_clue"):
        a=x[k].clone()
        for i in range(len(a)):
            ix=np.flatnonzero(masks[k]["valid"][i]&~masks[k]["special"][i])
            a[i,0,ix]=x[k][i,0,rng.permutation(ix)]
        res[k]=a
    return res

def softmax_modules(model):
    selfmods={}; crossmods={}
    for k,clue,cross in (("audio_clue",model.proj_a_clue,model.corss_fusion_audio),("visual_clue",model.proj_v_clue,model.corss_fusion_visual)):
        selfmods[k]=[attn.fn.attend for attn,_ in clue.encoder.layers]
        crossmods[k]=[attn.fn.attend for attn,_ in cross.CrossTransformerEncoder.layers]
        require(len(selfmods[k])==len(crossmods[k])==1,"Unexpected attention depth")
    return selfmods,crossmods

@contextmanager
def intervention(model,state,kind,perm=None,observe=False):
    handles=[]; selfmods,crossmods=softmax_modules(model)
    def mask_hook(k,sham):
        def hook(mod,args):
            z=args[0]; keep=state["sham" if sham else "mask"][k]
            require(z.ndim==4 and z.shape[-1]==keep.shape[-1] and z.shape[0]==len(keep) and keep.any(1).all(),"Attention mask shape")
            return (z.masked_fill(~keep[:,None,None,:],float("-inf")),)
        return hook
    def observe_hook(k,where):
        def hook(mod,args,p):
            pad=~state["mask"][k]
            require(p.ndim==4 and p.shape[-1]==pad.shape[-1] and p.shape[0]==len(pad),"Attention observation shape")
            mass=(p*pad[:,None,None,:]).sum(-1)
            if where=="self":
                keep=state["mask"][k].to(mass.dtype); avg=(mass*keep[:,None,:]).sum((1,2))/(keep.sum(1)*mass.shape[1])
            else: avg=mass.mean((1,2))
            state["observed"].setdefault(k+"_"+where,[]).append(torch.stack([avg,mass[:,:,0].mean(1)],1).detach().cpu().numpy())
        return hook
    def perm_hook(mod,args):
        require(len(args)==2,"Unexpected temporal arguments")
        a,v=args; inds=state["perm"]
        require(a.shape[1]==v.shape[1]==51,"Unexpected temporal length")
        return tuple(z.gather(1,ix[:,:,None].expand(-1,-1,z.shape[-1])) for z,ix in zip((a,v),inds))
    try:
        if perm is not None: handles.append(model.cross_align_a_v.register_forward_pre_hook(perm_hook))
        for k in selfmods:
            for m in selfmods[k]:
                if kind in ("self_mask","both_mask"): handles.append(m.register_forward_pre_hook(mask_hook(k,False)))
                if observe: handles.append(m.register_forward_hook(observe_hook(k,"self")))
            # In original TEXT cross-attention keys are raw features, NOT explanation tokens.
            if model.alignment=="reverse":
                for m in crossmods[k]:
                    if kind in ("cross_mask","both_mask","cross_sham"): handles.append(m.register_forward_pre_hook(mask_hook(k,kind=="cross_sham")))
                    if observe: handles.append(m.register_forward_hook(observe_hook(k,"cross")))
        yield
    finally:
        for h in handles: h.remove()

def infer(model,ma,x,y,masks,kind="clean",perm=None,sham=None,observe=False):
    state={"observed":{}}; pred=[]; n=len(y); dev=ma.device_obj
    masks={k:augmented_mask(v["valid"]) for k,v in masks.items()}
    if sham is not None: sham={k:augmented_mask(v) for k,v in sham.items()}
    with tr.validation_routing(model),torch.no_grad(),intervention(model,state,kind,perm,observe):
        for start in range(0,n,ma.batch_size):
            ix=np.arange(start,min(start+ma.batch_size,n))
            state["mask"]={k:torch.as_tensor(v[ix],device=dev) for k,v in masks.items()}
            if sham is not None: state["sham"]={k:torch.as_tensor(v[ix],device=dev) for k,v in sham.items()}
            if perm is not None: state["perm"]=[torch.as_tensor(p[ix],device=dev) for p in perm]
            b,_=tr.make_batch(x,y,ix,dev); p=model(**b).reshape(-1).cpu().numpy(); pred.append(p)
    p=np.concatenate(pred); require(p.shape==(n,) and np.isfinite(p).all(),"Bad intervention prediction")
    obs={k:np.concatenate(v,axis=0) for k,v in state["observed"].items()}
    for k,v in obs.items(): require(v.shape==(n,2) and np.isfinite(v).all() and np.all((v>=-1e-6)&(v<=1+1e-6)),"Bad attention observations "+k)
    return p,obs

def planned_counts(model):
    counts=dict(clean=1,temporal_sync=2*REPEATS,temporal_independent=2*REPEATS,clue_mismatch=REPEATS,clue_blank=1,clue_shuffle=REPEATS,self_mask=1)
    if model=="reverse": counts.update(cross_mask=1,both_mask=1,cross_sham=REPEATS)
    return counts

def run(a):
    out=Path(a.out); l=manifest(out); j=a.job; d=out/"jobs"/j
    require(not d.exists(),"Job directory already exists; back up failed job before retry")
    model,ma,env,x,y,i,g,saved=load_model(l,j,a.device); tok=model.bertmodel.get_tokenizer()
    masks,maskstats=check_clues(x,tok); d.mkdir()
    atomic(d/"mask_stats.json",maskstats); atomic(d/"environment.json",env)
    preds={}; plans={}
    def add(name,data=x,mask=masks,perm=None,sham=None,observe=False):
        p,o=infer(model,ma,data,y,mask,name,perm,sham,observe)
        preds.setdefault(name,[]).append(p)
        print("V19_CONDITION",j,name,len(preds[name]),float(np.abs(p.astype(float)-y.numpy()).mean()),flush=True)
        return p,o
    p,obs=add("clean",observe=True)
    require(np.array_equal(p,saved),"Clean fixed-weight replay failed")
    require(set(obs)==({"audio_clue_self","visual_clue_self","audio_clue_cross","visual_clue_cross"} if JOBS[j]["model"]=="reverse" else {"audio_clue_self","visual_clue_self"}),"Attention observations incomplete")
    print("V19_CLEAN_REPLAY_PASS",j,flush=True)
    rng=np.random.default_rng(RNG_SEED)
    for r in range(REPEATS):
        p,q=permutations(len(y),rng),permutations(len(y),rng)
        plans["temporal_p_"+str(r)]=p; plans["temporal_q_"+str(r)]=q
        for pair in ((p,p),(q,q)): add("temporal_sync",perm=pair)
        for pair in ((p,q),(q,p)): add("temporal_independent",perm=pair)
        ix=donor_indices(g,rng); plans["donor_"+str(r)]=ix
        swapped=dict(x,**{k:x[k][ix] for k in masks})
        sm,_=check_clues(swapped,tok); add("clue_mismatch",data=swapped,mask=sm)
        shuffled=clue_shuffle(x,masks,rng); plans["shuffled_audio_ids_"+str(r)]=shuffled["audio_clue"][:,0].numpy(); plans["shuffled_visual_ids_"+str(r)]=shuffled["visual_clue"][:,0].numpy()
        add("clue_shuffle",data=shuffled)
    blank=clue_blank(x,tok); bm,_=check_clues(blank,tok); add("clue_blank",data=blank,mask=bm)
    add("self_mask")
    if JOBS[j]["model"]=="reverse":
        add("cross_mask"); add("both_mask")
        srng=np.random.default_rng(RNG_SEED+1)
        for r in range(REPEATS):
            sham={k:sham_mask(v["valid"],v["special"],srng) for k,v in masks.items()}
            for k,v in sham.items(): plans["sham_"+k+"_"+str(r)]=v
            add("cross_sham",sham=sham)
    require({k:len(v) for k,v in preds.items()}==planned_counts(JOBS[j]["model"]),"Condition counts mismatch")
    require(det.full_state(model)==l["jobs"][j]["state"],"Frozen model changed")
    np.savez_compressed(d/"predictions.npz",ids=i,groups=g,labels=y.numpy(),**{k:np.stack(v) for k,v in preds.items()})
    np.savez_compressed(d/"attention.npz",**obs,**{k+"_valid":v["valid"] for k,v in masks.items()})
    np.savez_compressed(d/"interventions.npz",**plans)
    files={n:sha256(d/n) for n in ("predictions.npz","attention.npz","interventions.npz","mask_stats.json","environment.json")}
    atomic(d/"report.json",dict(status="complete",job=j,manifest_sha256=sha256(out/"manifest.json"),checkpoint=l["jobs"][j],clean_replay_max_abs=0.,state_unchanged=True,counts=planned_counts(JOBS[j]["model"]),files=files))
    print("V19_JOB_COMPLETE",j,flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()

def errs(z,k): return np.abs(z[k].astype(float)-z["labels"][None,:]).mean(0)

def effect(ds,g):
    per={str(s):float(d.mean()) for s,d in zip(SEEDS,ds)}; d=np.stack(ds).mean(0)
    return dict(mean=float(d.mean()),per_seed=per,positive_seeds=sum(v>0 for v in per.values()),conditional_video_ci=v7.interval(d,g))

def summarize(arrays,obs):
    ref=arrays["orig18"]; y,g=ref["labels"],ref["groups"]; summary={}; rows=[]; penalties={}; attention={}
    for prefix in ("orig","base"):
        names=COMMON if prefix=="orig" else FULL; summary[prefix]={}; penalties[prefix]={}; attention[prefix]={}
        for k in names:
            ms=[]; ds=[]
            for s in SEEDS:
                z=arrays[prefix+str(s)]; mm=[v15.both_metrics(p,y) for p in z[k]]
                ms.append({metric:float(np.mean([m[metric] for m in mm])) for metric in mm[0]})
                ds.append(errs(z,k)-errs(z,"clean"))
                rows.append(dict(model=prefix,seed=s,condition=k,repeats=len(z[k]),**ms[-1]))
            summary[prefix][k]={m:float(np.mean([a[m] for a in ms])) for m in ms[0]}
            penalties[prefix][k]=effect(ds,g)
        for k in obs[prefix+"18"]:
            if k.endswith("_valid"): continue
            modality=k.rsplit("_",1)[0]; valid=obs[prefix+"18"][modality+"_valid"]
            fraction=(~valid).sum(1)/51
            a=np.stack([obs[prefix+str(s)][k] for s in SEEDS]).mean(0)
            attention[prefix][k]=dict(mean_pad_mass=float(a[:,0].mean()),summary_query_pad_mass=float(a[:,1].mean()),uniform_pad_fraction=float(fraction.mean()),mean_excess_over_uniform=float((a[:,0]-fraction).mean()))
    contrasts={}
    for prefix in ("orig","base"):
        contrasts[prefix+"_independent_minus_sync"]=effect([errs(arrays[prefix+str(s)],"temporal_independent")-errs(arrays[prefix+str(s)],"temporal_sync") for s in SEEDS],g)
    contrasts["relative_temporal_sensitivity_full_minus_original"]=effect([(errs(arrays["base"+str(s)],"temporal_independent")-errs(arrays["base"+str(s)],"temporal_sync"))-(errs(arrays["orig"+str(s)],"temporal_independent")-errs(arrays["orig"+str(s)],"temporal_sync")) for s in SEEDS],g)
    for k in ("clue_mismatch","clue_blank","clue_shuffle"):
        contrasts[k+"_full_minus_original_penalty"]=effect([(errs(arrays["base"+str(s)],k)-errs(arrays["base"+str(s)],"clean"))-(errs(arrays["orig"+str(s)],k)-errs(arrays["orig"+str(s)],"clean")) for s in SEEDS],g)
    for k in ("self_mask","cross_mask","both_mask"):
        contrasts[k+"_full_gain"]=effect([errs(arrays["base"+str(s)],"clean")-errs(arrays["base"+str(s)],k) for s in SEEDS],g)
    contrasts["cross_mask_vs_sham_gain"]=effect([errs(arrays["base"+str(s)],"cross_sham")-errs(arrays["base"+str(s)],"cross_mask") for s in SEEDS],g)
    gain=contrasts["cross_mask_full_gain"]; clean=summary["base"]["clean"]; mask=summary["base"]["cross_mask"]
    checks=dict(mae=gain["mean"]>=GATE["mean_mae_gain"],seeds=gain["positive_seeds"]>=GATE["min_positive_seeds"],non0=mask["Non0_acc_2"]-clean["Non0_acc_2"]>=-GATE["max_non0_drop"],corr=mask["Corr"]-clean["Corr"]>=-GATE["max_corr_drop"],sham=contrasts["cross_mask_vs_sham_gain"]["mean"]>0)
    return rows,dict(metrics=summary,condition_penalties=penalties,contrasts=contrasts,attention=attention,mask_screen=dict(passed=all(checks.values()),checks=checks,thresholds=GATE,interpretation="Inference diagnostic only. Passing supports a fixed training ablation, not a proven Test improvement; failing does not rule out training-time masking."))

def merge(a):
    out=Path(a.out); l=manifest(out); require(not (out/"report.json").exists(),"Already merged")
    arr={}; obs={}; ref=None; plan=None; masks=None; sham_plan=None
    for j in JOBS:
        d=out/"jobs"/j; r=read(d/"report.json")
        require(r["status"]=="complete" and r["job"]==j and r["manifest_sha256"]==sha256(out/"manifest.json") and r["checkpoint"]==l["jobs"][j] and r["clean_replay_max_abs"]==0. and r["state_unchanged"] is True and r["counts"]==planned_counts(JOBS[j]["model"]),"Job binding mismatch")
        require(set(r["files"])=={"predictions.npz","attention.npz","interventions.npz","mask_stats.json","environment.json"},"Missing artifact")
        for n,h in r["files"].items(): require(sha256(d/n)==h,"Artifact changed "+j+"/"+n)
        z=dual.load_npz(d/"predictions.npz"); old.bind(dict(z,pred=z["clean"][0]),l["valid"])
        counts=planned_counts(JOBS[j]["model"]); require(set(z)==set(counts)|{"ids","groups","labels"},"Unexpected conditions")
        for k,n in counts.items(): require(z[k].shape==(n,229) and np.isfinite(z[k]).all(),"Bad predictions "+k)
        source=Path(l["roots"][root_tag(j)])/"jobs"/j/"valid_epochs.npz"; require(sha256(source)==l["jobs"][j]["valid_sha256"],"Saved clean predictions changed")
        saved=dual.load_npz(source); dual.paired(z,saved); require(np.array_equal(z["clean"][0],saved["pred"][l["jobs"][j]["epoch"]-1]),"Independent clean replay mismatch")
        if ref is None: ref=z
        else: dual.paired(ref,z)
        aobs=dual.load_npz(d/"attention.npz"); expected={"audio_clue_self","visual_clue_self","audio_clue_valid","visual_clue_valid"}
        if JOBS[j]["model"]=="reverse": expected|={"audio_clue_cross","visual_clue_cross"}
        require(set(aobs)==expected,"Unexpected attention arrays")
        current={k:v for k,v in aobs.items() if k.endswith("_valid")}
        for k,v in aobs.items():
            if k.endswith("_valid"): require(v.shape==(229,50) and v.dtype==np.bool_,"Mask shape/type mismatch")
            else: require(v.shape==(229,2) and np.isfinite(v).all() and np.all((v>=-1e-6)&(v<=1+1e-6)),"Attention shape/range mismatch")
        if masks is None: masks=current
        else: require(all(np.array_equal(v,masks[k]) for k,v in current.items()),"Clue masks differ")
        plans=dual.load_npz(d/"interventions.npz"); common={k:v for k,v in plans.items() if not k.startswith("sham_")}
        shams={k:v for k,v in plans.items() if k.startswith("sham_")}
        if JOBS[j]["model"]=="reverse":
            require(set(shams)=={"sham_"+k+"_"+str(r) for k in ("audio_clue","visual_clue") for r in range(REPEATS)},"Sham plans incomplete")
            for k in ("audio_clue","visual_clue"):
                for r in range(REPEATS):
                    v=shams["sham_"+k+"_"+str(r)]; require(v.shape==(229,50) and v.dtype==np.bool_ and np.array_equal(v.sum(1),current[k+"_valid"].sum(1)),"Sham count mismatch")
            if sham_plan is None: sham_plan=shams
            else: require(all(np.array_equal(v,sham_plan[k]) for k,v in shams.items()),"Sham plans differ across seeds")
        else: require(not shams,"Unexpected original sham plans")
        if plan is None: plan=common
        else: require(set(plan)==set(common) and all(np.array_equal(v,plan[k]) for k,v in common.items()),"Interventions differ between models/seeds")
        for r in range(REPEATS):
            for k in ("temporal_p_","temporal_q_"):
                p=common[k+str(r)]; require(p.shape==(229,51) and np.all(p[:,0]==0) and np.all(np.sort(p,axis=1)==np.arange(51)),"Invalid permutation")
            ix=common["donor_"+str(r)]; require(np.array_equal(np.sort(ix),np.arange(229)) and np.all(z["groups"]!=z["groups"][ix]),"Invalid donor")
        arr[j]=z; obs[j]=aobs
    rows,report=summarize(arr,obs)
    with (out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    atomic(out/"report.json",dict(status="complete",protocol=PROTOCOL,manifest_sha256=sha256(out/"manifest.json"),n_valid=229,n_videos=len(np.unique(ref["groups"])),limitations=LIMITS,**report))
    print("V19_MASK_SCREEN",report["mask_screen"],flush=True); print("V19_COMPLETE",flush=True)

def self_test():
    rng=np.random.default_rng(RNG_SEED)
    g=np.array(["a","a","b","c","c","d"]); d=donor_indices(g,rng); require(np.all(g[d]!=g),"Donor test")
    p=permutations(6,rng); require(np.all(p[:,0]==0) and np.all(np.sort(p,axis=1)==np.arange(51)),"Permutation test")
    valid=np.array([[1,1,0,0],[1,1,1,1]],dtype=bool); special=np.array([[1,0,0,0],[1,0,0,1]],dtype=bool)
    m=sham_mask(valid,special,rng); require(np.all(m[special]) and np.all(m.sum(1)==valid.sum(1)),"Sham test")
    require(augmented_mask(valid).shape==(2,5) and augmented_mask(valid)[:,0].all(),"Extra token mask test")
    # Exercise the actual pre/post-hook implementation on CPU before GPU use.
    def holder(cross=False):
        sm=torch.nn.Softmax(dim=-1)
        layers=[(SimpleNamespace(fn=SimpleNamespace(attend=sm)),None)]
        enc=SimpleNamespace(layers=layers)
        return SimpleNamespace(**{"CrossTransformerEncoder" if cross else "encoder":enc}),sm
    ac,sa=holder(); vc,sv=holder(); ca,xa=holder(True); cv,xv=holder(True)
    dummy=SimpleNamespace(alignment="reverse",proj_a_clue=ac,proj_v_clue=vc,corss_fusion_audio=ca,corss_fusion_visual=cv)
    keep=torch.as_tensor(augmented_mask(valid)); state={"mask":{"audio_clue":keep,"visual_clue":keep},"observed":{}}
    logits=torch.randn(2,2,5,5,generator=torch.Generator().manual_seed(123))
    before=xa(logits)
    with intervention(dummy,state,"both_mask",observe=True):
        for module in (sa,sv,xa,xv):
            result=module(logits); blocked=(~keep[:,None,None,:]).expand_as(result)
            require(torch.all(result[blocked]==0).item() and torch.allclose(result.sum(-1),torch.ones_like(result.sum(-1))),"Mask hook failed")
    require(torch.equal(xa(logits),before) and all(np.max(v[0])==0. for v in state["observed"].values()) and len(state["observed"])==4,"Hook observation/restoration failed")
    print("V19_SELF_TEST_PASS",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True); sub.add_parser("self-test")
    q=sub.add_parser("prepare")
    for k in ("data","bert-path","prior","v172-prior","v18-prior","out"): q.add_argument("--"+k,required=True)
    q=sub.add_parser("run"); q.add_argument("--out",required=True); q.add_argument("--job",choices=JOBS,required=True); q.add_argument("--device",type=int,required=True)
    q=sub.add_parser("merge"); q.add_argument("--out",required=True)
    a=p.parse_args(); {"self-test":lambda _:self_test(),"prepare":prepare,"run":run,"merge":merge}[a.mode](a)
if __name__=="__main__": main()

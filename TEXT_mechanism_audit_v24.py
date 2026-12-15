"""V24: frozen EACA query/residual mechanism decomposition, original MOSI Valid.
Diagnostic only: no training, no Test scoring, no automatic candidate selection.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse, csv, gc
from contextlib import contextmanager
from pathlib import Path
from types import MethodType, SimpleNamespace
import numpy as np
import torch
import TEXT_mechanism_audit_v19 as old
import TEXT_mechanism_audit_v23 as av
import TEXT_train_v18 as fair
import TEXT_train_v15 as v15
import TEXT_train_v3 as tr
import TEXT_train_v161 as dual
import TEXT_determinism_audit_v162 as det
from TEXT_valid_audit import sha256
from model.module_layer import CrossTransformerEncoder, PreNormAttention

require,read,atomic=v15.require,v15.read,v15.atomic
PROTOCOL="V24 frozen EACA query/residual decomposition; original MOSI Valid only"
SEEDS=av.SEEDS
JOBS=av.JOBS
MODS=("audio","visual")
MODES=("base","shared","shuffled","donor","no_residual","shared_no_residual","no_update")
RNG_SEED=240018
COLUMNS=("query_rms","attention_update_rms","residual_rms","output_rms",
         "summary_update_rms","tail_update_dispersion_rms","attention_input_rms")
SPEC=dict(modes=list(MODES),modalities=list(MODS),columns=list(COLUMNS),rng_seed=RNG_SEED,
    shared="mean of layer-normalized tail queries; preserve learned summary query",
    shuffled="within-sample tail permutation; preserve summary query",
    donor="cross-video bijection of complete normalized query sequence, including summary; K,V,residual unchanged",
    no_residual="remove first attention skip only; FFN residual remains",
    no_update="zero entire attention update including projection bias; retain first skip and FFN",
    checkpoint="V172 primary MAE-selected, frozen",
    decision="diagnostic only; no frozen-performance gate or Test release")
LIMITS=[
 "Original Valid reused for checkpoint selection and development; exploratory, not an independent holdout.",
 "Ablations intervene on already trained weights. A performance loss is not a causal attribution of the original-vs-EACA training gain.",
 "Shared and shuffled preserve summary query; donor also replaces summary query. Thus donor differs on both content and summary.",
 "Shared means normalized encoded positions, including possible padding and learned position embeddings; no physical timing or valid-frame claim.",
 "Shared queries reduce query dispersion and may change norms; shuffled preserves the within-sample query multiset but changes position assignment.",
 "No-residual changes activation scale/distribution. It cannot establish the benefit of removing the residual in a retrained model.",
 "No-update removes projection bias too; FFN and its residual remain.",
 "All modifications apply to both audio and visual; downstream AV and MoE unchanged.",
 "Donor intervention operates at normalized query level only, not a natural missing modality or erroneous explanation.",
 "Conditional video bootstrap fixes seeds and perturbation plans; 10 development videos, no seed-population inference or multiplicity correction.",
 "No Test labels or predictions accessed. Trusted pickle deserializes full container. No MOSEI."
]

def plans_for(groups,length=51):
    rng=np.random.default_rng(RNG_SEED); out={}
    for k in MODS:
        out[k+"_perm"]=np.stack([np.r_[0,rng.permutation(length-1)+1] for _ in groups])
        out[k+"_donor"]=old.donor_indices(groups,rng)
    return out

def query_variant(q,mode,perm=None,donor=None):
    if mode in ("shared","shared_no_residual"):
        tail=q[:,1:,:].mean(1,keepdim=True).expand(-1,q.shape[1]-1,-1)
        return torch.cat([q[:,:1,:],tail],dim=1)
    if mode=="shuffled":
        require(perm is not None and perm.shape==q.shape[:2],"Query permutation shape")
        return q.gather(1,perm[:,:,None].expand_as(q))
    if mode=="donor":
        require(donor is not None and donor.shape==q.shape,"Donor query shape")
        return donor
    return q

def operate(enc,source,target,mode,perm=None,donor=None):
    require(len(enc.layers)==1,"Expected one cross attention layer")
    attn,ff=enc.layers[0]
    require(isinstance(attn,PreNormAttention),"Unexpected prenorm")
    q=attn.norm_q(target)
    qq=query_variant(q,mode,perm,donor)
    # Preserve original attention operator and pre-normalized K,V.
    update=torch.zeros_like(target) if mode=="no_update" else attn.fn(qq,attn.norm_k(source),attn.norm_v(source))
    residual=torch.zeros_like(target) if mode in ("no_residual","shared_no_residual") else target
    z=update+residual
    out=ff(z)+z
    return out,q,qq,update,residual,z

def diag_values(q,update,residual,z,out):
    def rms(t): return t.double().square().mean((1,2)).sqrt()
    tail=update[:,1:,:]
    return torch.stack([rms(q),rms(update),rms(residual),rms(out),rms(update[:,:1,:]),
        rms(tail-tail.mean(1,keepdim=True)),rms(z)],dim=1)

@contextmanager
def patch(model,mode,state):
    saved=[]
    def attach(key,enc):
        require(isinstance(enc,CrossTransformerEncoder),"Unexpected encoder")
        original=enc.forward; had="forward" in enc.__dict__
        def forward(self,source_x,target_x):
            out,q,qq,u,r,z=operate(self,source_x,target_x,mode,
                state["perm"].get(key),state["donor"].get(key))
            if mode=="base":
                require(torch.equal(out,original(source_x,target_x)),"STOP_SAFE_V24_OPERATOR_PARITY")
                state["queries"][key].append(q.detach().cpu())
            state["diag"][key].append(diag_values(qq,u,r,z,out).detach().cpu().numpy())
            return out
        saved.append((enc,original,had)); enc.forward=MethodType(forward,enc)
    try:
        for k,b in zip(MODS,(model.corss_fusion_audio,model.corss_fusion_visual)):
            attach(k,b.CrossTransformerEncoder)
        yield
    finally:
        for enc,original,had in saved:
            if had: enc.forward=original
            else: del enc.forward

def infer(model,ma,x,y,mode,plans,cache):
    state=dict(perm={},donor={},queries={k:[] for k in MODS},diag={k:[] for k in MODS})
    preds=[]
    with tr.validation_routing(model),torch.no_grad(),patch(model,mode,state):
        for start in range(0,len(y),ma.batch_size):
            ix=np.arange(start,min(start+ma.batch_size,len(y)))
            if mode=="shuffled":
                state["perm"]={k:torch.as_tensor(plans[k+"_perm"][ix],device=ma.device_obj) for k in MODS}
            if mode=="donor":
                state["donor"]={k:cache[k][plans[k+"_donor"][ix]].to(ma.device_obj) for k in MODS}
            b,_=tr.make_batch(x,y,ix,ma.device_obj)
            preds.append(model(**b).reshape(-1).cpu().numpy())
    p=np.concatenate(preds)
    require(p.shape==(len(y),) and np.isfinite(p).all(),"Bad prediction")
    if mode=="base":
        for k in MODS:
            cache[k]=torch.cat(state["queries"][k],0)
            require(cache[k].shape==(len(y),51,128) and torch.isfinite(cache[k]).all(),"Query cache")
    diag=np.stack([np.concatenate(state["diag"][k],0) for k in MODS],axis=1)
    check_diag(diag,mode,len(y))
    return p,diag

def check_diag(d,mode,n):
    require(d.shape==(n,2,len(COLUMNS)) and np.isfinite(d).all() and (d>=0).all(),"Bad diagnostic")
    if mode in ("no_residual","shared_no_residual"): require(np.max(d[:,:,2])==0.,"Residual not zero")
    if mode=="no_update": require(np.max(d[:,:,[1,4,5]])==0.,"Update not zero")
    if mode in ("shared","shared_no_residual"): require(np.max(d[:,:,5])<=1e-5,"Shared tail updates not identical")

def prepare(a):
    root=str(Path(a.v172_prior).resolve()); prior=str(Path(a.prior).resolve())
    data=str(Path(a.data).resolve()); bert=str(Path(a.bert_path).resolve())
    b=fair.prior(prior,root)
    require(sha256(data)==b["data_sha256"]==v15.DATA_SHA and det.fingerprint_bert(bert)==b["bert_hashes"],"Data/BERT changed")
    ma=v15.args_for(data,bert,-1); _,y,i,g=tr.load_split(ma,"valid")
    info=fair.partition_info(y,i,g)
    require(info==b["splits"]["valid"] and len(y)==229 and len(np.unique(g))==10,"Valid changed")
    roots={"v172":root}; hist={"v172":dict(b,prior=prior)}
    jobs={j:old.bind_history(roots,prior,j,hist) for j in JOBS}
    out=Path(a.out); out.mkdir(parents=True,exist_ok=False); (out/"jobs").mkdir()
    atomic(out/"manifest.json",dict(protocol=PROTOCOL,git_commit=v15.head(),roots=roots,prior=prior,
        data=data,bert=bert,data_sha256=b["data_sha256"],bert_hashes=b["bert_hashes"],valid=info,
        jobs=jobs,spec=SPEC,limitations=LIMITS))
    print("V24_PREPARE_COMPLETE",flush=True)

def manifest(out):
    l=read(out/"manifest.json")
    require(l["protocol"]==PROTOCOL and l["git_commit"]==v15.head() and l["spec"]==SPEC
        and set(l["jobs"])==set(JOBS),"Manifest mismatch")
    require(sha256(l["data"])==l["data_sha256"]==v15.DATA_SHA,"Data changed")
    return l

def run(a):
    out=Path(a.out); l=manifest(out); j=a.job; d=out/"jobs"/j
    require(not d.exists(),"Job exists; preserve previous artifacts")
    model,ma,env,x,y,i,g,saved=old.load_model(l,j,a.device)
    d.mkdir(); atomic(d/"environment.json",env)
    plans=plans_for(g); pred={}; diag={}; cache={}
    for mode in MODES:
        p,dx=infer(model,ma,x,y,mode,plans,cache)
        if mode=="base":
            require(np.array_equal(p,saved),"STOP_SAFE_V24_CLEAN_REPLAY_FAILED")
            print("V24_CLEAN_REPLAY_PASS",j,flush=True)
        pred[mode]=p; diag[mode]=dx
        print("V24_CONDITION",j,mode,float(np.abs(p.astype(float)-y.numpy()).mean()),flush=True)
    restored=[]
    with tr.validation_routing(model),torch.no_grad():
        for start in range(0,len(y),ma.batch_size):
            ix=np.arange(start,min(start+ma.batch_size,len(y)))
            b,_=tr.make_batch(x,y,ix,ma.device_obj)
            restored.append(model(**b).reshape(-1).cpu().numpy())
    require(np.array_equal(np.concatenate(restored),saved),"STOP_SAFE_V24_RESTORE_FAILED")
    require(det.full_state(model)==l["jobs"][j]["state"],"Frozen state changed")
    np.savez_compressed(d/"predictions.npz",ids=i,groups=g,labels=y.numpy(),**pred)
    np.savez_compressed(d/"diagnostics.npz",**diag)
    np.savez_compressed(d/"plans.npz",**plans)
    files={k:sha256(d/k) for k in ("predictions.npz","diagnostics.npz","plans.npz","environment.json")}
    atomic(d/"report.json",dict(status="complete",job=j,manifest_sha256=sha256(out/"manifest.json"),
        checkpoint=l["jobs"][j],clean_replay_max_abs=0.,operator_parity=True,restored_replay=True,
        state_unchanged=True,files=files))
    print("V24_JOB_COMPLETE",j,flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()

def err(z,m): return np.abs(z[m].astype(float)-z["labels"].astype(float))

def summarize(arr,diag):
    ref=arr["base18"]; y,g=ref["labels"],ref["groups"]
    metrics={}; rows=[]; stats={}; changes={}
    def effect(f): return old.effect([f(arr[j]) for j in JOBS],g)
    for m in MODES:
        ms=[]
        for s,j in zip(SEEDS,JOBS):
            mm=v15.both_metrics(arr[j][m],y); ms.append(mm); rows.append(dict(seed=s,mode=m,**mm))
        metrics[m]={k:dict(mean=float(np.mean([r[k] for r in ms])),sd=float(np.std([r[k] for r in ms],ddof=1))) for k in ms[0]}
        stats[m]={k:{name:float(np.mean([diag[j][m][:,ki,ci].mean() for j in JOBS]))
            for ci,name in enumerate(COLUMNS)} for ki,k in enumerate(MODS)}
        changes[m]={str(s):dict(mean_abs_prediction_change=float(np.abs(arr[j][m].astype(float)-arr[j]["base"]).mean()),
             sign_changes_nonzero=int(((arr[j][m]>0)!=(arr[j]["base"]>0))[y!=0].sum()),
             sign_changes_has0=int(((arr[j][m]>=0)!=(arr[j]["base"]>=0)).sum()))
             for s,j in zip(SEEDS,JOBS)}
    # Positive means degradation caused by the ablation, not a new-model gain.
    contrasts={m+"_penalty":effect(lambda z:err(z,m)-err(z,"base")) for m in MODES if m!="base"}
    contrasts["shared_penalty_without_residual"]=effect(lambda z:err(z,"shared_no_residual")-err(z,"no_residual"))
    contrasts["residual_removal_penalty_with_shared"]=effect(lambda z:err(z,"shared_no_residual")-err(z,"shared"))
    contrasts["query_residual_interaction"]=effect(lambda z:err(z,"shared_no_residual")-err(z,"shared")-err(z,"no_residual")+err(z,"base"))
    contrasts["donor_minus_shuffled"]=effect(lambda z:err(z,"donor")-err(z,"shuffled"))
    contrasts["shuffled_minus_shared"]=effect(lambda z:err(z,"shuffled")-err(z,"shared"))
    return rows,dict(metrics=metrics,contrasts=contrasts,module_diagnostics=stats,prediction_changes=changes,
        decision=dict(status="diagnostic_only",automatic_training_selection=False,test_release=False,
            interpretation="Positive penalty indicates degradation under frozen intervention. Review joint evidence before preregistering any paired training."))

def merge(a):
    out=Path(a.out); l=manifest(out); require(not (out/"report.json").exists(),"Already merged")
    arr={}; diag={}; ref=None
    for j in JOBS:
        d=out/"jobs"/j; r=read(d/"report.json")
        require(r["status"]=="complete" and r["job"]==j and r["manifest_sha256"]==sha256(out/"manifest.json")
            and r["checkpoint"]==l["jobs"][j] and r["clean_replay_max_abs"]==0.
            and all(r[k] is True for k in ("operator_parity","restored_replay","state_unchanged")),"Job binding")
        require(set(r["files"])=={"predictions.npz","diagnostics.npz","plans.npz","environment.json"},"File set")
        for k,h in r["files"].items(): require(sha256(d/k)==h,"Artifact changed "+j+"/"+k)
        z=dual.load_npz(d/"predictions.npz"); dz=dual.load_npz(d/"diagnostics.npz"); plans=dual.load_npz(d/"plans.npz")
        require(set(z)==set(MODES)|{"ids","groups","labels"} and set(dz)==set(MODES),"Artifact keys")
        for m in MODES:
            fair.bind(dict(z,pred=z[m]),l["valid"]); check_diag(dz[m],m,229)
        expected=plans_for(z["groups"])
        require(set(plans)==set(expected) and all(np.array_equal(plans[k],v) for k,v in expected.items()),"Intervention plan mismatch")
        source=Path(l["roots"]["v172"])/"jobs"/j/"valid_epochs.npz"
        require(sha256(source)==l["jobs"][j]["valid_sha256"],"Historical predictions changed")
        saved=dual.load_npz(source); dual.paired(z,saved)
        require(np.array_equal(z["base"],saved["pred"][l["jobs"][j]["epoch"]-1]),"Clean replay mismatch")
        if ref is None: ref=z
        else: dual.paired(ref,z)
        arr[j]=z; diag[j]=dz
    rows,result=summarize(arr,diag)
    with (out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    atomic(out/"report.json",dict(status="complete",protocol=PROTOCOL,manifest_sha256=sha256(out/"manifest.json"),
        job_reports={j:sha256(out/"jobs"/j/"report.json") for j in JOBS},n_valid=229,n_videos=10,
        limitations=LIMITS,**result))
    print("V24_MECHANISM_DIAGNOSTIC_COMPLETE",flush=True)
    for k,v in result["contrasts"].items(): print("V24_CONTRAST",k,v,flush=True)
    print("V24_COMPLETE",flush=True)

def self_test():
    torch.manual_seed(RNG_SEED)
    enc=CrossTransformerEncoder(dim=8,depth=1,heads=2,dim_head=4,mlp_dim=8,dropout=0.).eval()
    s=torch.randn(3,7,8); x=torch.randn(3,7,8)
    perm=torch.tensor([[0,2,1,3,4,6,5]]).expand(3,-1)
    with torch.no_grad():
        base=enc(s,x)
        out,q,qq,u,r,z=operate(enc,s,x,"base")
        require(torch.equal(base,out) and torch.equal(q,qq) and torch.equal(r,x),"Base parity")
        o,_,qs,us,rs,zs=operate(enc,s,x,"shared")
        require(torch.equal(qs[:,:1],q[:,:1]) and torch.equal(rs,x),"Shared anchor")
        require(torch.allclose(qs[:,1:],q[:,1:].mean(1,keepdim=True).expand_as(qs[:,1:])),"Shared mean")
        require(torch.allclose(us[:,1:],us[:,1:2].expand_as(us[:,1:]),atol=1e-6,rtol=1e-5),"Shared update")
        _,_,qp,up,rp,_=operate(enc,s,x,"shuffled",perm=perm)
        require(torch.equal(qp,q.gather(1,perm[:,:,None].expand_as(q))) and torch.equal(rp,x),"Permutation")
        require(torch.allclose(up,u.gather(1,perm[:,:,None].expand_as(u)),atol=1e-6,rtol=1e-5),"Permutation update equivariance")
        _,_,qd,_,rd,_=operate(enc,s,x,"donor",donor=q.roll(1,0))
        require(torch.equal(qd,q.roll(1,0)) and torch.equal(rd,x),"Donor")
        _,_,_,un,rn,zn=operate(enc,s,x,"no_residual")
        require(torch.equal(un,u) and torch.count_nonzero(rn)==0 and torch.equal(zn,u),"Residual switch")
        _,_,_,usn,rsn,zsn=operate(enc,s,x,"shared_no_residual")
        require(torch.equal(usn,us) and torch.count_nonzero(rsn)==0 and torch.equal(zsn,us),"Factorial switch")
        ob,_,_,ub,rb,zb=operate(enc,s,x,"no_update")
        ff=enc.layers[0][1]
        require(torch.count_nonzero(ub)==0 and torch.equal(rb,x) and torch.equal(zb,x) and torch.equal(ob,ff(x)+x),"No-update control")
        model=SimpleNamespace(corss_fusion_audio=SimpleNamespace(CrossTransformerEncoder=enc),
            corss_fusion_visual=SimpleNamespace(CrossTransformerEncoder=CrossTransformerEncoder(8,1,2,4,8).eval()))
        state=dict(perm={},donor={},queries={k:[] for k in MODS},diag={k:[] for k in MODS})
        with patch(model,"shared",state): require(torch.equal(enc(s,x),o),"Patch parity")
        require(torch.equal(enc(s,x),base) and "forward" not in enc.__dict__,"Patch restore")
    print("V24_CPU_SELF_TEST_PASS",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test")
    q=sub.add_parser("prepare")
    for k in ("data","bert-path","prior","v172-prior","out"): q.add_argument("--"+k,required=True)
    q=sub.add_parser("run"); q.add_argument("--out",required=True); q.add_argument("--job",choices=JOBS,required=True); q.add_argument("--device",type=int,required=True)
    q=sub.add_parser("merge"); q.add_argument("--out",required=True)
    a=p.parse_args(); {"self-test":lambda _:self_test(),"prepare":prepare,"run":run,"merge":merge}[a.mode](a)
if __name__=="__main__": main()

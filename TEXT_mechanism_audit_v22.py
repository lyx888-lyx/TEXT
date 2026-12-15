"""V22 evidence-competitive attention, frozen V3.4a, original MOSI Valid only.

Use the existing target-query and source-key projections to score a raw
evidence self-key. Compete with explanation logits using one zero-value
alternative with logit r+log(L). Multiply existing attention weights by
the total non-null mass. Preserve the original output projection (including
its bias), residuals, FFN, and all parameters. No training or Test access.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse, csv, gc, math
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
import TEXT_mechanism_audit_v19 as prev
import TEXT_train_v18 as fair
import TEXT_train_v15 as v15
import TEXT_train_v3 as tr
import TEXT_determinism_audit_v162 as det
import TEXT_train_v161 as dual
from TEXT_valid_audit import sha256
from model.module_layer import Attention, PreNormAttention

require,read,atomic=v15.require,v15.read,v15.atomic
PROTOCOL="V22 frozen EACA evidence-competitive attention; original MOSI Valid only"
SEEDS=prev.SEEDS
JOBS=tuple("base"+str(s) for s in SEEDS)
MODES=("base","fixed","competitive","mass_matched","shuffled")
CONDS=("clean","mismatch0","mismatch1","mismatch2","blank")
MODALITIES=("audio","visual")
RNG_SEED=220018
SPEC=dict(null_logit="raw self query-key diagonal plus log(number of clue keys)",
          gate="sigmoid(logsumexp(clue logits)-null_logit)",
          fixed_mass=.5, matched="per-head global mean within condition; repeated over sample/query",
          shuffle="cross-video bijection within condition; whole sample head/query gate tensor",
          raw_key="norm_k(target with target positional embedding), existing to_k",
          output="scale attention probabilities before value sum and unchanged output projection",
          clue_length=51,conditions=list(CONDS),modes=list(MODES),rng_seed=RNG_SEED)
GATE=dict(mean_mae_gain=.005,min_positive_seeds=2,min_has0_acc_gain=0.,min_non0_acc_gain=0.,
          max_f1_drop=.005,max_corr_drop=.005,max_acc5_drop=.01,max_acc7_drop=.01,
          min_clean_control_gain=.001,min_robustness_penalty_gain=.001)
LIMITS=[
 "Frozen MAE-selected V172 weights; no retraining, no checkpoint or hyperparameter search.",
 "Only original Valid; reused development data, not an independent holdout.",
 "One fixed competition formula; existing projections were not trained for raw self-key comparison.",
 "Raw self-key uses target positional embedding and source key normalization; not a calibrated reliability probability.",
 "Null branch has zero value before the existing output projection; its learned bias and FFN remain.",
 "Length factor is total 51 positions, including padding and learned summary; no padding intervention.",
 "Mass-matched control uses condition-level unlabeled mean on this development cohort; diagnostic control only, not a deployment method.",
 "Shuffled control preserves full gate tensor distribution and query/head coordinates, but changes sample association.",
 "Mismatch uses shared cross-video donors; not proof of naturally false explanations. Blank is CLS/SEP-only.",
 "Conditional video bootstrap fixes seeds and interventions. No seed-population inference.",
 "Passing permits consideration of training, not Test release. Failure is not proof retrained competition cannot work.",
 "No original Test predictions or labels read; trusted pickle deserializes container. No MOSEI."
]

def split_heads(t,h):
    b,n,c=t.shape
    require(c%h==0,"Attention projection dimension")
    return t.reshape(b,n,h,c//h).permute(0,2,1,3)

def null_gate(logits,self_score):
    require(logits.ndim==4 and self_score.shape==logits.shape[:-1],"Null gate shape")
    return torch.sigmoid(torch.logsumexp(logits,dim=-1)-self_score-math.log(logits.shape[-1]))

@contextmanager
def patch(model,mode,state):
    handles=[]
    def attach(key,pre):
        fn=pre.fn
        require(isinstance(pre,PreNormAttention) and isinstance(fn,Attention),"Unexpected attention class")
        def before(module,args):
            if mode!="competitive": return
            target=args[0]
            q=split_heads(fn.to_q(pre.norm_q(target)),fn.heads)
            k=split_heads(fn.to_k(pre.norm_k(target)),fn.heads)
            state["self"][key]=(q*k).sum(-1)*fn.scale
        def after(module,args,prob):
            logits=args[0]
            require(logits.shape==prob.shape and logits.ndim==4,"Unexpected Softmax")
            if mode=="competitive":
                gate=null_gate(logits,state["self"].pop(key))
                state["observed"][key].append(gate.detach().cpu().numpy())
            elif mode=="fixed":
                gate=torch.full_like(prob[...,0],SPEC["fixed_mass"])
            else:
                gate=state["external"][key]
                require(gate.shape==prob.shape[:-1],"External gate shape")
            return prob*gate[...,None]
        handles.append(pre.register_forward_pre_hook(before))
        handles.append(fn.attend.register_forward_hook(after))
    try:
        if mode!="base":
            for key,block in zip(MODALITIES,(model.corss_fusion_audio,model.corss_fusion_visual)):
                layers=block.CrossTransformerEncoder.layers
                require(len(layers)==1,"Unexpected cross depth")
                attach(key,layers[0][0])
        yield
    finally:
        for h in handles: h.remove()

def infer(model,ma,x,y,mode,external=None):
    state=dict(self={},observed={k:[] for k in MODALITIES},external={})
    pred=[]; n=len(y)
    with tr.validation_routing(model),torch.no_grad(),patch(model,mode,state):
        for start in range(0,n,ma.batch_size):
            ix=np.arange(start,min(start+ma.batch_size,n))
            if external is not None:
                state["external"]={k:torch.as_tensor(v[ix],device=ma.device_obj) for k,v in external.items()}
            b,_=tr.make_batch(x,y,ix,ma.device_obj)
            pred.append(model(**b).reshape(-1).cpu().numpy())
    p=np.concatenate(pred)
    require(p.shape==(n,) and np.isfinite(p).all() and not state["self"],"Invalid prediction/hook")
    obs={k:np.concatenate(v,axis=0) for k,v in state["observed"].items() if v}
    if mode=="competitive":
        require(set(obs)==set(MODALITIES),"Missing competition observation")
        for v in obs.values():
            require(v.shape==(n,8,51) and np.isfinite(v).all() and ((v>=0)&(v<=1)).all(),"Bad gate tensor")
    else: require(not obs,"Unexpected observation")
    return p,obs

def plan(groups):
    rng=np.random.default_rng(RNG_SEED)
    donors={k:prev.donor_indices(groups,rng) for k in CONDS if k.startswith("mismatch")}
    shuffles={k:prev.donor_indices(groups,rng) for k in CONDS}
    return dict(**donors,**{"shuffle_"+k:v for k,v in shuffles.items()})

def prepare(a):
    root=str(Path(a.v172_prior).resolve()); prior=str(Path(a.prior).resolve())
    data=str(Path(a.data).resolve()); bert=str(Path(a.bert_path).resolve())
    b=fair.prior(prior,root)
    require(sha256(data)==b["data_sha256"]==v15.DATA_SHA and det.fingerprint_bert(bert)==b["bert_hashes"],"Data/BERT changed")
    ma=v15.args_for(data,bert,-1); _,y,i,g=tr.load_split(ma,"valid")
    info=fair.partition_info(y,i,g)
    require(info==b["splits"]["valid"] and len(y)==229 and len(np.unique(g))==10,"Valid changed")
    roots={"v172":root}; hist={"v172":dict(b,prior=prior)}
    jobs={j:prev.bind_history(roots,prior,j,hist) for j in JOBS}
    out=Path(a.out); out.mkdir(parents=True,exist_ok=False); (out/"jobs").mkdir()
    atomic(out/"manifest.json",dict(protocol=PROTOCOL,git_commit=v15.head(),roots=roots,prior=prior,
        data=data,bert=bert,data_sha256=b["data_sha256"],bert_hashes=b["bert_hashes"],valid=info,jobs=jobs,
        spec=SPEC,gate=GATE,limitations=LIMITS))
    print("V22_PREPARE_COMPLETE",flush=True)

def manifest(out):
    l=read(out/"manifest.json")
    require(l["protocol"]==PROTOCOL and l["git_commit"]==v15.head() and l["spec"]==SPEC
            and l["gate"]==GATE and set(l["jobs"])==set(JOBS),"Manifest changed")
    require(sha256(l["data"])==l["data_sha256"]==v15.DATA_SHA,"Data changed")
    return l

def run(a):
    out=Path(a.out); l=manifest(out); j=a.job; d=out/"jobs"/j
    require(not d.exists(),"Job exists; preserve previous artifacts")
    model,ma,env,x,y,i,g,saved=prev.load_model(l,j,a.device)
    tok=model.bertmodel.get_tokenizer(); prev.check_clues(x,tok)
    plans=plan(g); d.mkdir(); atomic(d/"environment.json",env)
    preds={}; gates={}
    for cond in CONDS:
        if cond=="clean": data=x
        elif cond=="blank": data=prev.clue_blank(x,tok)
        else: data=dict(x,**{k:x[k][plans[cond]] for k in ("audio_clue","visual_clue")})
        prev.check_clues(data,tok)
        def record(mode,external=None):
            p,obs=infer(model,ma,data,y,mode,external)
            preds[cond+"_"+mode]=p
            print("V22_CONDITION",j,cond,mode,float(np.abs(p.astype(float)-y.numpy()).mean()),flush=True)
            return p,obs
        p,_=record("base")
        if cond=="clean":
            require(np.array_equal(p,saved),"STOP_SAFE_V22_CLEAN_REPLAY_FAILED")
            print("V22_CLEAN_REPLAY_PASS",j,flush=True)
        record("fixed")
        _,obs=record("competitive")
        matched={k:np.broadcast_to(v.astype(np.float64).mean((0,2),keepdims=True).astype(v.dtype),v.shape).copy() for k,v in obs.items()}
        shuffled={k:v[plans["shuffle_"+cond]] for k,v in obs.items()}
        for k,v in obs.items():
            require(np.allclose(matched[k].mean((0,2)),v.mean((0,2)),atol=2e-6,rtol=0),"Matched mass")
            require(np.allclose(shuffled[k].mean((0,2)),v.mean((0,2)),atol=2e-6,rtol=0),"Shuffle mass")
            gates[cond+"_"+k]=v
        record("mass_matched",matched)
        record("shuffled",shuffled)
    require(det.full_state(model)==l["jobs"][j]["state"],"Frozen state changed")
    np.savez_compressed(d/"predictions.npz",ids=i,groups=g,labels=y.numpy(),**preds)
    np.savez_compressed(d/"gates.npz",**gates)
    np.savez_compressed(d/"plans.npz",**plans)
    files={k:sha256(d/k) for k in ("predictions.npz","gates.npz","plans.npz","environment.json")}
    atomic(d/"report.json",dict(status="complete",job=j,manifest_sha256=sha256(out/"manifest.json"),
        checkpoint=l["jobs"][j],clean_replay_max_abs=0.,state_unchanged=True,files=files))
    print("V22_JOB_COMPLETE",j,flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()

def error(z,c,m):
    if c=="mismatch":
        return np.stack([error(z,k,m) for k in CONDS if k.startswith("mismatch")]).mean(0)
    return np.abs(z[c+"_"+m].astype(float)-z["labels"])

def summarize(arrays,gates):
    ref=arrays["base18"]; y,g=ref["labels"],ref["groups"]; rows=[]; means={}
    for c in ("clean","mismatch","blank"):
        means[c]={}
        cs=[k for k in CONDS if k.startswith("mismatch")] if c=="mismatch" else [c]
        for m in MODES:
            seed_metrics=[]
            for s in SEEDS:
                z=arrays["base"+str(s)]
                mm=[v15.both_metrics(z[k+"_"+m],y) for k in cs]
                metrics={key:float(np.mean([a[key] for a in mm])) for key in mm[0]}
                seed_metrics.append(metrics); rows.append(dict(seed=s,condition=c,mode=m,**metrics))
            means[c][m]={key:dict(mean=float(np.mean([v[key] for v in seed_metrics])),
                                   sd=float(np.std([v[key] for v in seed_metrics],ddof=1))) for key in seed_metrics[0]}
    def effect(f):
        return prev.effect([f(arrays["base"+str(s)]) for s in SEEDS],g)
    contrasts={}
    for c in ("clean","mismatch","blank"):
        for m in ("base","fixed","mass_matched","shuffled"):
            contrasts[c+"_competitive_vs_"+m]=effect(lambda z:error(z,c,m)-error(z,c,"competitive"))
    for c in ("mismatch","blank"):
        for m in ("base","fixed","mass_matched","shuffled"):
            contrasts[c+"_penalty_reduction_vs_"+m]=effect(lambda z:(error(z,c,m)-error(z,"clean",m))-(error(z,c,"competitive")-error(z,"clean","competitive")))
    diagnostics={}
    for k in MODALITIES:
        diagnostics[k]={}
        for c in CONDS:
            v=np.stack([gates[j][c+"_"+k] for j in JOBS])
            diagnostics[k][c]=dict(mean_mass=float(v.mean()),sample_mean_sd=float(v.mean((0,2,3)).std()),
                summary_query_mean=float(v[:,:,:,0].mean()),head_mean=v.mean((0,1,3)).tolist(),
                per_seed_mean=v.mean((1,2,3)).tolist())
        for c in ("mismatch","blank"):
            delta=[]
            for j in JOBS:
                z=gates[j]; v=z["clean_"+k]
                u=np.stack([z[t+"_"+k] for t in CONDS if t.startswith("mismatch")]).mean(0) if c=="mismatch" else z["blank_"+k]
                delta.append((v.astype(float)-u).mean((1,2)))
            diagnostics[k][c+"_mass_reduction"]=prev.effect(delta,g)
    clean=means["clean"]
    gain=contrasts["clean_competitive_vs_base"]; gm={k:clean["competitive"][k]["mean"]-clean["base"][k]["mean"] for k in clean["base"]}
    checks=dict(mae=gain["mean"]>=GATE["mean_mae_gain"],seeds=gain["positive_seeds"]>=GATE["min_positive_seeds"],
        has0=gm["Has0_acc_2"]>=GATE["min_has0_acc_gain"],non0=gm["Non0_acc_2"]>=GATE["min_non0_acc_gain"],
        has0_f1=gm["Has0_F1_score"]>=-GATE["max_f1_drop"],non0_f1=gm["Non0_F1_score"]>=-GATE["max_f1_drop"],
        corr=gm["Corr"]>=-GATE["max_corr_drop"],acc5=gm["Mult_acc_5"]>=-GATE["max_acc5_drop"],acc7=gm["Mult_acc_7"]>=-GATE["max_acc7_drop"])
    for m in ("fixed","mass_matched","shuffled"):
        checks["clean_vs_"+m]=contrasts["clean_competitive_vs_"+m]["mean"]>=GATE["min_clean_control_gain"]
    penalties=[contrasts[c+"_penalty_reduction_vs_base"]["mean"] for c in ("mismatch","blank")]
    checks["robustness"]=min(penalties)>=0 and max(penalties)>=GATE["min_robustness_penalty_gain"]
    checks["perturbed_absolute"]=all(contrasts[c+"_competitive_vs_base"]["mean"]>=0 for c in ("mismatch","blank"))
    return rows,dict(metrics=means,contrasts=contrasts,attention=diagnostics,
        screen=dict(passed=all(checks.values()),checks=checks,gate=GATE,
                    clean_mean_mae_gain=gain["mean"],clean_positive_seeds=gain["positive_seeds"],clean_metric_deltas=gm))

def merge(a):
    out=Path(a.out); l=manifest(out); require(not (out/"report.json").exists(),"Already merged")
    arr={}; gates={}; ref=None
    for j in JOBS:
        d=out/"jobs"/j; r=read(d/"report.json")
        require(r["status"]=="complete" and r["job"]==j and r["manifest_sha256"]==sha256(out/"manifest.json")
                and r["checkpoint"]==l["jobs"][j] and r["clean_replay_max_abs"]==0.
                and r["state_unchanged"] is True,"Job binding")
        require(set(r["files"])=={"predictions.npz","gates.npz","plans.npz","environment.json"},"Artifact set")
        for k,h in r["files"].items(): require(sha256(d/k)==h,"Artifact changed "+j+"/"+k)
        z=dual.load_npz(d/"predictions.npz"); aobs=dual.load_npz(d/"gates.npz"); plans=dual.load_npz(d/"plans.npz")
        keys={c+"_"+m for c in CONDS for m in MODES}
        require(set(z)==keys|{"ids","groups","labels"},"Prediction key mismatch")
        for k in keys: fair.bind(dict(z,pred=z[k]),l["valid"])
        require(set(aobs)=={c+"_"+k for c in CONDS for k in MODALITIES},"Gate key mismatch")
        for v in aobs.values(): require(v.shape==(229,8,51) and np.isfinite(v).all() and ((v>=0)&(v<=1)).all(),"Invalid gates")
        expected=plan(z["groups"])
        require(set(plans)==set(expected) and all(np.array_equal(plans[k],v) for k,v in expected.items()),"Plan mismatch")
        source=Path(l["roots"]["v172"])/"jobs"/j/"valid_epochs.npz"
        require(sha256(source)==l["jobs"][j]["valid_sha256"],"Historical predictions changed")
        saved=dual.load_npz(source); dual.paired(z,saved)
        require(np.array_equal(z["clean_base"],saved["pred"][l["jobs"][j]["epoch"]-1]),"Clean replay mismatch")
        if ref is None: ref=z
        else: dual.paired(ref,z)
        arr[j]=z; gates[j]=aobs
    rows,result=summarize(arr,gates)
    with (out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    atomic(out/"report.json",dict(status="complete",protocol=PROTOCOL,manifest_sha256=sha256(out/"manifest.json"),
        job_reports={j:sha256(out/"jobs"/j/"report.json") for j in JOBS},n_valid=229,n_videos=10,
        limitations=LIMITS,**result))
    print("V22_MECHANISM_SCREEN_PASS" if result["screen"]["passed"] else "STOP_SAFE_V22_MECHANISM_SCREEN_FAILED",
          result["screen"],flush=True)
    print("V22_COMPLETE",flush=True)

def self_test():
    prev.self_test()
    torch.manual_seed(220018)
    logits=torch.randn(2,3,4,5); self_score=torch.randn(2,3,4)
    m=null_gate(logits,self_score)
    full=torch.softmax(torch.cat([logits,self_score[...,None]+math.log(5)],dim=-1),dim=-1)
    require(torch.allclose(torch.softmax(logits,-1)*m[...,None],full[...,:-1],atol=1e-7,rtol=1e-5),"Null softmax equivalence")
    require(torch.allclose(null_gate(torch.zeros_like(logits),torch.zeros_like(self_score)),torch.full_like(m,.5)),"Length correction")
    require(torch.all(null_gate(logits,self_score+2)<m),"Competition monotonicity")
    from types import SimpleNamespace
    pre=PreNormAttention(8,Attention(8,heads=2,dim_head=4,dropout=0.)).eval()
    block=SimpleNamespace(CrossTransformerEncoder=SimpleNamespace(layers=[(pre,None)]))
    model=SimpleNamespace(corss_fusion_audio=block,corss_fusion_visual=SimpleNamespace(
        CrossTransformerEncoder=SimpleNamespace(layers=[(PreNormAttention(8,Attention(8,heads=2,dim_head=4)),None)])))
    x=torch.randn(2,4,8); e=torch.randn(2,5,8)
    base=pre(x,e,e)
    state=dict(self={},observed={k:[] for k in MODALITIES},external={})
    with patch(model,"competitive",state): result=pre(x,e,e)
    gate=torch.from_numpy(state["observed"]["audio"][0])
    fn=pre.fn; q=split_heads(fn.to_q(pre.norm_q(x)),2); k=split_heads(fn.to_k(pre.norm_k(e)),2)
    v=split_heads(fn.to_v(pre.norm_v(e)),2); raw=split_heads(fn.to_k(pre.norm_k(x)),2)
    score=torch.einsum("bhid,bhjd->bhij",q,k)*fn.scale
    own=(q*raw).sum(-1)*fn.scale
    p=torch.softmax(torch.cat([score,own[...,None]+math.log(5)],-1),-1)[...,:-1]
    expected=fn.to_out(torch.einsum("bhij,bhjd->bhid",p,v).permute(0,2,1,3).reshape(2,4,8))
    require(torch.allclose(result,expected,atol=1e-6,rtol=1e-5) and torch.equal(pre(x,e,e),base),"Actual hook math/restoration")
    state["external"]={"audio":gate}
    with patch(model,"shuffled",state): same=pre(x,e,e)
    require(torch.equal(same,result),"External mass replay")
    with patch(model,"fixed",state): half=pre(x,e,e)
    require(torch.allclose(half,fn.to_out(torch.einsum("bhij,bhjd->bhid",torch.softmax(score,-1)*.5,v).permute(0,2,1,3).reshape(2,4,8)),atol=1e-6,rtol=1e-5),"Fixed control")
    print("V22_CPU_SELF_TEST_PASS",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test")
    q=sub.add_parser("prepare")
    for k in ("data","bert-path","prior","v172-prior","out"): q.add_argument("--"+k,required=True)
    q=sub.add_parser("run"); q.add_argument("--out",required=True); q.add_argument("--job",choices=JOBS,required=True); q.add_argument("--device",type=int,required=True)
    q=sub.add_parser("merge"); q.add_argument("--out",required=True)
    a=p.parse_args(); {"self-test":lambda _:self_test(),"prepare":prepare,"run":run,"merge":merge}[a.mode](a)
if __name__=="__main__": main()

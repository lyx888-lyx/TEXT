"""V23: frozen EACA AV temporal gate role audit, original MOSI Valid only.
No training, no Test scoring, no architecture parameter changes.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse, csv, gc
from contextlib import contextmanager
from pathlib import Path
from types import MethodType
import numpy as np
import torch
import torch.nn.functional as F
import TEXT_mechanism_audit_v19 as prev
import TEXT_mechanism_audit_v22 as v22
import TEXT_train_v18 as fair
import TEXT_train_v15 as v15
import TEXT_train_v3 as tr
import TEXT_train_v161 as dual
import TEXT_determinism_audit_v162 as det
from TEXT_valid_audit import sha256
from model.module_layer import AV_Temporal_Attn

require,read,atomic=v15.require,v15.read,v15.atomic
PROTOCOL="V23 frozen EACA AV temporal gate role audit; original MOSI Valid only"
SEEDS=prev.SEEDS
JOBS=v22.JOBS
CANDIDATES=("self","audio_self","visual_self","blend")
MODES=("base",)+CANDIDATES+("bypass",)
RNG_SEED=230018
# Pair entries: fraction of OWN gate used for audio and visual updates.
OWN={"base":(0.,0.),"self":(1.,1.),"audio_self":(1.,0.),
     "visual_self":(0.,1.),"blend":(.5,.5)}
COLUMNS=("audio_update_rms","visual_update_rms","audio_change_from_visual_donor_rms","visual_change_from_audio_donor_rms")
SPEC=dict(modes=list(MODES),own_fractions={k:list(v) for k,v in OWN.items()},
    rng_seed=RNG_SEED,diagnostic_columns=list(COLUMNS),
    interventions="fixed cross-video donor at AV module input, only one modality replaced at a time",
    checkpoint="V172 MAE-selected, original Valid, all weights frozen")
GATE=dict(mean_mae_gain=.005,min_positive_seeds=2,min_has0_acc_gain=0.,
    min_non0_acc_gain=0.,max_f1_drop=.005,max_acc5_drop=.01,max_acc7_drop=.01,
    max_corr_drop=.005,min_gain_vs_bypass=.001)
LIMITS=[
 "Frozen checkpoints; no retraining or checkpoint reselection, no original Test arrays read.",
 "Original Valid is previously inspected and used for checkpoint selection, not an independent holdout.",
 "Four alternatives are an exploratory factorial-style screening family; no multiplicity adjustment.",
 "Gate substitutions reuse projections trained for opposite roles; a negative frozen result does not rule out training.",
 "Self mode removes explicit cross-modal modulation in this module only; downstream MoE still mixes modalities.",
 "Blend is a fixed equal mixture of existing SiLU gate outputs, not a learned confidence mechanism.",
 "AV features contain learned summary and positional information; equal indices do not establish physical time alignment.",
 "Donor replaces an entire encoded modality at AV input, and only module outputs are analyzed; no sentiment correctness claim.",
 "Zero donor sensitivity in a self-gated branch is a structural property, not evidence of improved prediction.",
 "Conditional video bootstrap fixes seeds, with 10 Valid videos; no seed-population inference.",
 "Passing selects a candidate for prospective training checks on Train-derived partitions, not permission to release Test.",
 "Trusted pickle reader deserializes full container. No MOSEI."
]

def temporal(m,a,v,mode):
    require(a.shape==v.shape and a.ndim==3,"Unexpected AV shape")
    if mode=="bypass": return torch.cat([a,v],dim=1)
    wa,wv=OWN[mode]
    _,L,_=a.shape
    ax,ag=m.audio_in_proj(m.audio_RMSNorm(a)).chunk(2,dim=-1)
    vx,vg=m.visual_in_proj(m.visual_RMSNorm(v)).chunk(2,dim=-1)
    ax=m.audio_conv1d(ax.transpose(1,2))[:,:,:L].transpose(1,2)
    vx=m.visual_conv1d(vx.transpose(1,2))[:,:,:L].transpose(1,2)
    ag=F.silu(ag); vg=F.silu(vg)
    def choose(own,other,w):
        if w==0.: return other
        if w==1.: return own
        return .5*own+.5*other
    ax=ax*choose(ag,vg,wa); vx=vx*choose(vg,ag,wv)
    ax=m.audio_out_proj(ax); vx=m.visual_out_proj(vx)
    return torch.cat([a+ax,v+vx],dim=1)

@contextmanager
def patch(model,mode,cache):
    m=model.cross_align_a_v
    require(isinstance(m,AV_Temporal_Attn),"Unexpected AV module")
    old=m.forward; h=None
    had_instance="forward" in m.__dict__
    try:
        if mode=="base":
            def capture(mod,args,out):
                a,v=args
                require(a.shape[1:]==v.shape[1:]==(51,128),"AV feature shape")
                # Independent implementation must reproduce the actual base operator.
                require(torch.equal(out,temporal(mod,a,v,"base")),"STOP_SAFE_V23_OPERATOR_PARITY")
                cache["audio"].append(a.detach().cpu())
                cache["visual"].append(v.detach().cpu())
            h=m.register_forward_hook(capture)
        else:
            def forward(self,audio,visual): return temporal(self,audio,visual,mode)
            m.forward=MethodType(forward,m)
        yield
    finally:
        if h is not None: h.remove()
        if mode!="base":
            if had_instance: m.forward=old
            else: del m.forward

def infer(model,ma,x,y,mode,cache):
    pred=[]
    with tr.validation_routing(model),torch.no_grad(),patch(model,mode,cache):
        for start in range(0,len(y),ma.batch_size):
            ix=np.arange(start,min(start+ma.batch_size,len(y)))
            b,_=tr.make_batch(x,y,ix,ma.device_obj)
            pred.append(model(**b).reshape(-1).cpu().numpy())
    p=np.concatenate(pred)
    require(p.shape==(len(y),) and np.isfinite(p).all(),"Invalid prediction")
    return p

def donor_plan(groups):
    rng=np.random.default_rng(RNG_SEED)
    return {"audio":prev.donor_indices(groups,rng),"visual":prev.donor_indices(groups,rng)}

def diagnostics(model,ma,cache,plans):
    a=torch.cat(cache["audio"],dim=0); v=torch.cat(cache["visual"],dim=0)
    require(a.shape==v.shape==(229,51,128),"Captured AV shape")
    m=model.cross_align_a_v
    result={}
    def rms(z): return z.double().square().mean((1,2)).sqrt()
    with torch.no_grad():
        for mode in MODES:
            pieces=[]
            for start in range(0,len(a),ma.batch_size):
                ix=np.arange(start,min(start+ma.batch_size,len(a)))
                aa=a[ix].to(ma.device_obj); vv=v[ix].to(ma.device_obj)
                ad=a[plans["audio"][ix]].to(ma.device_obj)
                vd=v[plans["visual"][ix]].to(ma.device_obj)
                ca,cv=temporal(m,aa,vv,mode).chunk(2,dim=1)
                pa,_=temporal(m,aa,vd,mode).chunk(2,dim=1)
                _,pv=temporal(m,ad,vv,mode).chunk(2,dim=1)
                pieces.append(torch.stack([rms(ca-aa),rms(cv-vv),rms(pa-ca),rms(pv-cv)],dim=1).cpu().numpy())
            z=np.concatenate(pieces)
            require(z.shape==(229,len(COLUMNS)) and np.isfinite(z).all() and (z>=0).all(),"Invalid AV diagnostic")
            if mode in ("self","audio_self","bypass"): require(np.max(z[:,2])<=1e-6,"Audio isolation failed")
            if mode in ("self","visual_self","bypass"): require(np.max(z[:,3])<=1e-6,"Visual isolation failed")
            if mode=="bypass": require(np.max(z)==0.,"Bypass not identity")
            result[mode]=z
    return result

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
    print("V23_PREPARE_COMPLETE",flush=True)

def manifest(out):
    l=read(out/"manifest.json")
    require(l["protocol"]==PROTOCOL and l["git_commit"]==v15.head() and l["spec"]==SPEC
        and l["gate"]==GATE and set(l["jobs"])==set(JOBS),"Manifest mismatch")
    require(sha256(l["data"])==l["data_sha256"]==v15.DATA_SHA,"Data changed")
    return l

def run(a):
    out=Path(a.out); l=manifest(out); j=a.job; d=out/"jobs"/j
    require(not d.exists(),"Job exists; preserve previous artifacts")
    model,ma,env,x,y,i,g,saved=prev.load_model(l,j,a.device)
    d.mkdir(); atomic(d/"environment.json",env)
    cache={"audio":[],"visual":[]}; pred={}
    for mode in MODES:
        p=infer(model,ma,x,y,mode,cache)
        if mode=="base":
            require(np.array_equal(p,saved),"STOP_SAFE_V23_CLEAN_REPLAY_FAILED")
            print("V23_CLEAN_REPLAY_PASS",j,flush=True)
        pred[mode]=p
        print("V23_CONDITION",j,mode,float(np.abs(p.astype(float)-y.numpy()).mean()),flush=True)
    # Check hook restoration and original predictions once more without capture.
    with tr.validation_routing(model),torch.no_grad():
        replay=[]
        for start in range(0,len(y),ma.batch_size):
            ix=np.arange(start,min(start+ma.batch_size,len(y)))
            b,_=tr.make_batch(x,y,ix,ma.device_obj)
            replay.append(model(**b).reshape(-1).cpu().numpy())
    require(np.array_equal(np.concatenate(replay),saved),"STOP_SAFE_V23_RESTORE_FAILED")
    plans=donor_plan(g); diag=diagnostics(model,ma,cache,plans)
    require(det.full_state(model)==l["jobs"][j]["state"],"Frozen model changed")
    np.savez_compressed(d/"predictions.npz",ids=i,groups=g,labels=y.numpy(),**pred)
    np.savez_compressed(d/"diagnostics.npz",**diag)
    np.savez_compressed(d/"plans.npz",**plans)
    files={k:sha256(d/k) for k in ("predictions.npz","diagnostics.npz","plans.npz","environment.json")}
    atomic(d/"report.json",dict(status="complete",job=j,manifest_sha256=sha256(out/"manifest.json"),
        checkpoint=l["jobs"][j],clean_replay_max_abs=0.,operator_parity=True,restored_replay=True,
        state_unchanged=True,files=files))
    print("V23_JOB_COMPLETE",j,flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()

def err(z,mode): return np.abs(z[mode].astype(float)-z["labels"].astype(float))

def summarize(arr,diag):
    ref=arr["base18"]; y,g=ref["labels"],ref["groups"]
    means={}; rows=[]; diagnostics_report={}
    def effect(f): return prev.effect([f(arr[j]) for j in JOBS],g)
    for m in MODES:
        ms=[]
        for s,j in zip(SEEDS,JOBS):
            r=v15.both_metrics(arr[j][m],y); ms.append(r); rows.append(dict(seed=s,mode=m,**r))
        means[m]={k:dict(mean=float(np.mean([r[k] for r in ms])),sd=float(np.std([r[k] for r in ms],ddof=1))) for k in ms[0]}
        diagnostics_report[m]={name:dict(mean=float(np.mean([diag[j][m][:,i].mean() for j in JOBS])),
            per_seed={str(s):float(diag[j][m][:,i].mean()) for s,j in zip(SEEDS,JOBS)}) for i,name in enumerate(COLUMNS)}
    contrasts={m+"_vs_base":effect(lambda z:err(z,"base")-err(z,m)) for m in MODES if m!="base"}
    contrasts.update({m+"_vs_bypass":effect(lambda z:err(z,"bypass")-err(z,m)) for m in CANDIDATES})
    contrasts["factorial_audio_self_given_cross_visual"]=contrasts["audio_self_vs_base"]
    contrasts["factorial_visual_self_given_cross_audio"]=contrasts["visual_self_vs_base"]
    contrasts["factorial_audio_self_given_self_visual"]=effect(lambda z:err(z,"visual_self")-err(z,"self"))
    contrasts["factorial_visual_self_given_self_audio"]=effect(lambda z:err(z,"audio_self")-err(z,"self"))
    contrasts["factorial_interaction_gain"]=effect(lambda z:err(z,"audio_self")+err(z,"visual_self")-err(z,"base")-err(z,"self"))
    screens={}
    for m in CANDIDATES:
        gain=contrasts[m+"_vs_base"]
        gm={k:means[m][k]["mean"]-means["base"][k]["mean"] for k in means["base"]}
        checks=dict(mae=gain["mean"]>=GATE["mean_mae_gain"],seeds=gain["positive_seeds"]>=GATE["min_positive_seeds"],
            has0=gm["Has0_acc_2"]>=GATE["min_has0_acc_gain"],non0=gm["Non0_acc_2"]>=GATE["min_non0_acc_gain"],
            has0_f1=gm["Has0_F1_score"]>=-GATE["max_f1_drop"],non0_f1=gm["Non0_F1_score"]>=-GATE["max_f1_drop"],
            corr=gm["Corr"]>=-GATE["max_corr_drop"],acc5=gm["Mult_acc_5"]>=-GATE["max_acc5_drop"],
            acc7=gm["Mult_acc_7"]>=-GATE["max_acc7_drop"],bypass=contrasts[m+"_vs_bypass"]["mean"]>=GATE["min_gain_vs_bypass"])
        screens[m]=dict(passed=all(checks.values()),checks=checks,mean_mae_gain=gain["mean"],
                        positive_seeds=gain["positive_seeds"],metric_deltas=gm)
    passing=[m for m in CANDIDATES if screens[m]["passed"]]
    chosen=max(passing,key=lambda m:screens[m]["mean_mae_gain"]) if passing else None
    return rows,dict(metrics=means,contrasts=contrasts,module_diagnostics=diagnostics_report,
        screen=dict(passed=bool(passing),selected=chosen,candidates=screens,gate=GATE,
            selection="maximum mean MAE gain among all passing candidates; tie in prespecified mode order"))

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
            fair.bind(dict(z,pred=z[m]),l["valid"])
            v=dz[m]
            require(v.shape==(229,len(COLUMNS)) and np.isfinite(v).all() and (v>=0).all(),"Invalid diagnostics")
            if m in ("self","audio_self","bypass"): require(np.max(v[:,2])<=1e-6,"Audio isolation")
            if m in ("self","visual_self","bypass"): require(np.max(v[:,3])<=1e-6,"Visual isolation")
            if m=="bypass": require(np.max(v)==0.,"Bypass diagnostic")
        expected=donor_plan(z["groups"])
        require(set(plans)==set(expected) and all(np.array_equal(plans[k],v) for k,v in expected.items()),"Donor plans differ")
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
        job_reports={j:sha256(out/"jobs"/j/"report.json") for j in JOBS},n_valid=229,n_videos=10,limitations=LIMITS,**result))
    print("V23_MECHANISM_SCREEN_PASS" if result["screen"]["passed"] else "STOP_SAFE_V23_MECHANISM_SCREEN_FAILED",result["screen"],flush=True)
    print("V23_COMPLETE",flush=True)

def self_test():
    from types import SimpleNamespace
    torch.manual_seed(RNG_SEED)
    m=AV_Temporal_Attn(dim=8,inner_dim=16,d_conv=4).eval()
    a=torch.randn(3,7,8); v=torch.randn_like(a)
    with torch.no_grad():
        baseline=m(a,v)
        zs={k:temporal(m,a,v,k) for k in MODES}
        require(torch.equal(baseline,zs["base"]),"CPU operator parity")
        require(torch.equal(zs["bypass"],torch.cat([a,v],dim=1)),"Bypass identity")
        require(torch.equal(zs["audio_self"][:,:7],zs["self"][:,:7]) and torch.equal(zs["audio_self"][:,7:],baseline[:,7:]),"Audio factor")
        require(torch.equal(zs["visual_self"][:,:7],baseline[:,:7]) and torch.equal(zs["visual_self"][:,7:],zs["self"][:,7:]),"Visual factor")
        require(torch.allclose(zs["blend"],.5*(baseline+zs["self"]),atol=1e-6,rtol=1e-5),"Blend identity")
        require(torch.equal(temporal(m,a,v.roll(1,0),"self")[:,:7],zs["self"][:,:7]),"Audio self independence")
        require(torch.equal(temporal(m,a.roll(1,0),v,"self")[:,7:],zs["self"][:,7:]),"Visual self independence")
        model=SimpleNamespace(cross_align_a_v=m)
        with patch(model,"self",{}): require(torch.equal(m(a,v),zs["self"]),"Patched forward")
        require(torch.equal(m(a,v),baseline) and "forward" not in m.__dict__,"Forward restoration")
    print("V23_CPU_SELF_TEST_PASS",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test")
    q=sub.add_parser("prepare")
    for k in ("data","bert-path","prior","v172-prior","out"): q.add_argument("--"+k,required=True)
    q=sub.add_parser("run"); q.add_argument("--out",required=True); q.add_argument("--job",choices=JOBS,required=True); q.add_argument("--device",type=int,required=True)
    q=sub.add_parser("merge"); q.add_argument("--out",required=True)
    a=p.parse_args(); {"self-test":lambda _:self_test(),"prepare":prepare,"run":run,"merge":merge}[a.mode](a)
if __name__=="__main__": main()

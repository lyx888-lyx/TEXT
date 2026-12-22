"""V62A: incremental final-sequence intensity information; no neural training.

Frozen V27 Shared+PBR seed18, D/E only. Selection group-OOF probe, then
locked Outer if Selection passes. Original Valid/Test never scored.
"""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"
import argparse, gc, hashlib, importlib.util, subprocess, sys, time
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupKFold

ROOT=Path(__file__).resolve().parent
HELPER_SHA="1e3a5b98ac7a95d5e0db55fe1a2ff3bfcc986948c4a2625e52a0dd0f107e6efc"
FOLDS=("D","E")
ARMS=("summary","summary_nonlinear","summary_tail")
CONTROLS=("native","summary","summary_nonlinear")
PRIMARY="summary_tail"
DIM=384
ALPHA=1.0
CLIP=5.
GATE=dict(min_pooled_magnitude_gain=.005,each_fold_positive=True,
          outer_signed_mae_nondecrease_vs_native=True,
          outer_strong_magnitude_nondecrease_vs_native=True,
          outer_ordinal_strict=True)
SPEC=dict(protocol="V62A final sequence incremental intensity probe",
    implementation="fix1: restore original V27 parameter requires_grad flags, eval/no_grad; exact unhooked and hooked replay",
    seed=18,gpu=3,neural_optimizer_steps=0,external_data=False,
    representation="final joint MoE output [B,153,128], summaries at 0/51/102; 50 remaining contextualized positions per block; all positions included, no inferred validity mask",
    common="abs(native prediction) and three concatenated summary embeddings",
    arms={"summary":"common (385 columns)","summary_nonlinear":"common plus elementwise summary square and adjacent-summary products (1153 columns)",
          "summary_tail":"common plus per-channel mean and centered RMS of all 50 non-summary positions per block (1153 columns)"},
    model="direct abs(y) ridge; train-only per-column standardize and clip +/-5; each block divided by sqrt(width); centered design, unpenalized intercept; fixed alpha=1; clip magnitude [0,3]",
    fit="4-fold Selection GroupKFold by video; separately per D/E; no fitting on original Fit where historical checkpoint was trained. Lock full Selection models before any Outer extraction.",
    reporting="magnitude MAE primary; signed scores use native sign only, with exact native zero preserved, diagnostic not deployable",
    gate=GATE,original_valid_access=False,original_test_access=False,test_release=False,
    limitations=["Repeatedly inspected Train-derived D/E: exploratory, not independent test.",
       "Selection group-OOF excludes videos from probe fitting and scaling, not historical checkpoint selection.",
       "Features from joint attention are not unimodal; all tail positions can include contextualized padding.",
       "Nonlinear summary control matches number of columns and ridge rule, not exact effective degrees of freedom.",
       "Failure only rules out these pooled features and linear probe at this fixed regularization; no claim of information absence.",
       "Any pass permits design of a seed18 structural experiment only; no automatic Test or seeds."])

def req(ok,msg):
    if not ok: raise RuntimeError(msg)

def helper():
    p=Path(os.environ["V62_HELPER"]).resolve()
    req(p.parent==ROOT and hashlib.sha256(p.read_bytes()).hexdigest()==HELPER_SHA,"History helper hash")
    s=importlib.util.spec_from_file_location("_v62_history",p)
    b=importlib.util.module_from_spec(s);s.loader.exec_module(b)
    return b

def info(b):
    b.check_runtime()
    folds={};refs={}
    for f in FOLDS:
        l,r=b.history(f);folds[f]=l;refs[f]=r
        b.cached(l,r,"selection")
        w=b.HIST/f/"jobs/shared_pbr_s18a"
        t=b.read(w/"training_report.json")
        b.binding(w/"single.pth",t["best"]["single"]["checkpoint_sha256"])
        b.verify_inputs(l)
    req(not set(folds["D"]["fold"]["groups"]["outer"]) & set(folds["E"]["fold"]["groups"]["outer"]),"Outer overlap")
    return dict(spec=SPEC,script_sha=b.sha(__file__),helper_sha=HELPER_SHA,refs=refs,
                history_sha=b.REPORT_SHA,folds={f:folds[f]["fold"] for f in FOLDS})

def manifest(b,out):
    m=b.read(out/"locked_manifest.json")
    req(m["spec"]==SPEC and m["script_sha"]==b.sha(__file__) and m["helper_sha"]==HELPER_SHA,"Manifest changed")
    return m

def lock_record(b,out):
    return dict(manifest_sha=b.sha(out/"locked_manifest.json"),files={f:{n:b.sha(out/f/n) for n in
        ("selection_features.npz","selection_oof.npz","fit.json")} for f in FOLDS},
        selection_report_sha=b.sha(out/"selection_report.json"))

def check_lock(b,out):
    req(b.read(out/"fit_lock.json")==lock_record(b,out),"Selection fit lock changed")
    req(b.read(out/"selection_report.json")["passed"] is True,"Selection gate did not pass")

def extract(b,out,f,part):
    import torch
    import TEXT_train_v27 as old
    b.check_runtime();m=manifest(b,out)
    if part=="outer":check_lock(b,out)
    l,refs=b.history(f);req(refs==m["refs"][f] and l["fold"]==m["folds"][f],"Historical binding changed")
    old.configure(f)
    # Do not initialize TF32 flags via V58B gpu_setup; historical setup checks exact environment.
    ma,full,ix,_=old.setup(l,"s18a",3)
    req(ma.seed==18 and ma.batch_size==64 and ma.device_obj.index==3,"Historical execution config")
    x,y,ids,g=old.v15.subset(*full,ix[part])
    hist=b.cached(l,refs,part)["shared_pbr"];b.pair(hist,dict(labels=y.numpy(),ids=ids,groups=g))
    w=b.HIST/f/"jobs/shared_pbr_s18a";r=b.read(w/"training_report.json")
    h=old.det.lines(w/"epoch_trace.jsonl");best=r["best"]["single"]
    # V25 load_weights returns requires_grad_(False), while V27's strict
    # replay explicitly restores requires_grad_(True). Match the saved
    # runtime flags, but keep eval/no_grad and never run an optimizer.
    model=old.v25.load_weights(l,"s18a",ma,w,r,h,"single").requires_grad_(True)
    req(sum(p.numel() for p in model.parameters() if p.requires_grad)==old.v15.PARAMS,"Historical trainability flags")
    state=old.det.full_state(model)
    req(state==h[best["epoch"]-1]["full_state"],"Checkpoint tensor hash")
    metric=old.MetricsTop().getMetics("mosi")
    replay={}
    def compare(stage,pred):
        ref=hist["pred"]
        req(pred.shape==ref.shape and np.isfinite(pred).all(),"Replay shape/finiteness")
        diff=np.abs(pred.astype(np.float64)-ref.astype(np.float64))
        rec=dict(n=len(pred),max_abs=float(diff.max()),mean_abs=float(diff.mean()),
                 unequal=int(np.count_nonzero(pred!=ref)),dtype=str(pred.dtype),expected_dtype=str(ref.dtype),
                 exact=bool(np.array_equal(pred,ref)))
        replay[stage]=rec
        b.atomic(out/f/(part+"_replay_check.json"),replay)
        print("V62A_REPLAY",f,part,stage,rec,flush=True)
        req(rec["exact"],"Native prediction replay failed ("+stage+") "+str(rec))
    # First verify the uninstrumented execution path; if it fails, diagnose
    # historical runtime replay, not feature-hook side effects.
    with old.patch(model,"shared_pbr"):
        _,native,_=old.tr.evaluate(model,x,y,ma,metric)
    compare("unhooked",native)
    rows={k:[] for k in ("summary","tail_mean","tail_rms")};pending=[]
    def collect(mod,args,z):
        req(not pending and isinstance(z,torch.Tensor) and z.ndim==3 and tuple(z.shape[1:])==(153,128),"Final sequence layout")
        req(not torch.is_grad_enabled(),"Frozen evaluation must use no_grad")
        zz=z.detach().reshape(len(z),3,51,128)
        summary=zz[:,:,0,:]
        tail=zz[:,:,1:,:];mean=tail.mean(dim=2);rms=(tail-mean[:,:,None,:]).square().mean(dim=2).sqrt()
        for k,a in zip(rows,(summary,mean,rms)):
            rows[k].append(a.reshape(len(z),DIM).cpu().numpy().copy())
        pending.append(summary)
    def verify_head(mod,args):
        req(len(pending)==1 and len(args)==3,"Summary readout call")
        z=pending.pop()
        req(all(torch.equal(args[i],z[:,i,:]) for i in range(3)),"Summary positions used by native head differ")
    hooks=[model.text_router_moe_trans.register_forward_hook(collect),model.cls_head.register_forward_pre_hook(verify_head)]
    try:
        with old.patch(model,"shared_pbr"):
            _,p,_=old.tr.evaluate(model,x,y,ma,metric)
    finally:
        for hook in hooks:hook.remove()
    req(not pending and all(len(v)==int(np.ceil(len(y)/64)) for v in rows.values()),"Extraction coverage")
    compare("hooked",p)
    req(np.array_equal(native,p),"Hook changed predictions")
    req(old.det.full_state(model)==state,"Frozen model changed")
    arrays={k:np.concatenate(v,axis=0) for k,v in rows.items()}
    req(all(a.shape==(len(y),DIM) and np.isfinite(a).all() for a in arrays.values()),"Bad features")
    dest=out/f/(part+"_features.npz")
    req(not dest.exists(),"Existing features")
    b.save_npz(dest,ids=ids,groups=g,labels=y.numpy(),pred=p,**arrays)
    b.atomic(dest.with_suffix(".json"),dict(file_sha=b.sha(dest),epoch=best["epoch"],
        checkpoint_sha=best["checkpoint_sha256"],replay_max_abs=0.,unhooked_replay_max_abs=0.,head_positions_verified=True,
        state_unchanged=True,n=len(y),peak_reserved_MiB=float(torch.cuda.max_memory_reserved(3)/1024**2)))
    print("V62A_EXTRACT_PASS",f,part,len(y),"epoch",best["epoch"],"replay",0.0,flush=True)
    del model,x,y,full;gc.collect();torch.cuda.empty_cache()

def load_features(b,out,f,part):
    p=out/f/(part+"_features.npz");r=b.read(p.with_suffix(".json"));b.binding(p,r["file_sha"])
    req(r["replay_max_abs"]==0. and r["unhooked_replay_max_abs"]==0. and r["state_unchanged"] and r["head_positions_verified"],"Extraction verification")
    z=b.npz(p);l,refs=b.history(f);hist=b.cached(l,refs,part)["shared_pbr"];b.pair(z,hist)
    req(np.array_equal(z["pred"],hist["pred"]) and all(z[k].shape==(len(z["labels"]),DIM) and np.isfinite(z[k]).all()
        for k in ("summary","tail_mean","tail_rms")),"Cached feature identity")
    return z

def blocks(z,ix,arm):
    s=np.asarray(z["summary"][ix],np.float64)
    p=np.abs(np.asarray(z["pred"][ix],np.float64)).reshape(-1,1)
    if arm=="summary":return [p,s]
    if arm=="summary_nonlinear":return [p,s,s*s,s*np.roll(s,1,axis=1)]
    req(arm==PRIMARY,"Unknown arm")
    return [p,s,np.asarray(z["tail_mean"][ix],np.float64),np.asarray(z["tail_rms"][ix],np.float64)]

def transform(z,ix,fit):
    ans=[]
    for x,m,d in zip(blocks(z,ix,fit["arm"]),fit["means"],fit["scales"]):
        ans.append(np.clip((x-np.asarray(m))/np.asarray(d),-CLIP,CLIP)/np.sqrt(x.shape[1]))
    return np.concatenate(ans,axis=1)

def fit(z,ix,arm):
    x=blocks(z,ix,arm)
    m=[a.mean(0).tolist() for a in x]
    d=[np.maximum(a.std(0),1e-8).tolist() for a in x]
    result=dict(arm=arm,means=m,scales=d)
    X=transform(z,ix,result);center=X.mean(0);X=X-center
    y=np.abs(np.asarray(z["labels"][ix],np.float64));mu=float(y.mean())
    # Dual solve; ridge coefficient is fixed, not selected using Outer.
    u=np.linalg.solve(X@X.T+ALPHA*np.eye(len(X)),y-mu)
    coef=X.T@u
    req(np.isfinite(coef).all(),"Nonfinite probe")
    # Verify primal normal-equation residual without a second large solve.
    residual=X.T@(X@coef-y+mu)+ALPHA*coef
    req(np.max(np.abs(residual))<1e-7,"Ridge normal equations")
    result.update(center=center.tolist(),coef=coef.tolist(),intercept=mu,dimension=X.shape[1])
    return result

def apply(z,ix,model):
    x=transform(z,ix,model)-np.asarray(model["center"])
    req(x.shape[1]==model["dimension"],"Feature dimensions")
    a=np.clip(x@np.asarray(model["coef"])+model["intercept"],0.,3.)
    req(np.isfinite(a).all(),"Nonfinite magnitude")
    return a

def signed(p,m):
    # Native zero stays exactly zero; preserve both >0 and >=0 polarity conventions.
    return np.where(p==0,0.,np.sign(p)*np.maximum(m,1e-6))

def oof(z):
    n=len(z["labels"]);g=z["groups"];y=z["labels"]
    req(len(set(g))>=4,"Too few Selection video groups")
    a={arm:np.full(n,np.nan) for arm in ARMS};visits=np.zeros(n,int)
    partitions=[]
    for t,v in GroupKFold(4).split(y,groups=g):
        req(not set(g[t])&set(g[v]),"Probe group overlap")
        visits[v]+=1
        partitions.append(dict(fit_groups=sorted(set(g[t])),holdout_groups=sorted(set(g[v]))))
        for arm in ARMS:a[arm][v]=apply(z,v,fit(z,t,arm))
    req(np.all(visits==1) and all(np.isfinite(v).all() for v in a.values()),"OOF coverage")
    models={arm:fit(z,np.arange(n),arm) for arm in ARMS}
    return a,models,partitions

def magnitude_score(y,m):
    e=np.abs(np.abs(y)-m);out=dict(n=len(y),mag_mae=float(e.mean()))
    for k,mask in (("neutral",y==0),("weak",(np.abs(y)>0)&(np.abs(y)<=1)),
            ("mid",(np.abs(y)>1)&(np.abs(y)<=2)),("strong",np.abs(y)>2)):
        out[k]=float(e[mask].mean()) if mask.any() else None
        out[k+"_n"]=int(mask.sum())
    return out

def metrics(b,z,a):
    from TEXT_train_v15 import both_metrics
    y=z["labels"].astype(np.float64);p=z["pred"].astype(np.float64)
    ans={}
    for k,m in dict(native=np.abs(p),**a).items():
        q=p if k=="native" else signed(p,m)
        req(np.array_equal(q>0,p>0) and np.array_equal(q>=0,p>=0),"Unexpected polarity change")
        # Rank/range diagnostic on sign-fixed predictions, NOT a new neural model.
        ans[k]=dict(magnitude=magnitude_score(y,np.abs(q)),metrics=both_metrics(q,y))
    return ans

def checks(r,part):
    c=r["pooled"][PRIMARY];cmp=CONTROLS
    gains=lambda f,k:r[f][k]["magnitude"]["mag_mae"]-r[f][PRIMARY]["magnitude"]["mag_mae"]
    d=dict(pooled_magnitude_gain=all(gains("pooled",k)>=GATE["min_pooled_magnitude_gain"] for k in cmp),
           both_folds_positive=all(gains(f,k)>0 for f in FOLDS for k in cmp))
    if part=="outer":
        base=r["pooled"]["native"]
        d.update(signed_mae_nondecrease=c["metrics"]["MAE_exact"]<=base["metrics"]["MAE_exact"],
            strong_nondecrease=all(r[f][PRIMARY]["magnitude"]["strong"]<=r[f]["native"]["magnitude"]["strong"] for f in FOLDS),
            ordinal_strict=all(c["metrics"][k]>=base["metrics"][k] for k in ("Mult_acc_5","Mult_acc_7"))
                 and any(c["metrics"][k]>base["metrics"][k] for k in ("Mult_acc_5","Mult_acc_7")))
    return d

def score_part(b,out,part):
    result={};all_z=[];all_a=[]
    for f in FOLDS:
        z=load_features(b,out,f,part)
        if part=="selection":
            a,models,parts=oof(z)
            b.atomic(out/f/"fit.json",dict(models=models,partitions=parts,source_sha=b.sha(out/f/"selection_features.npz"),spec=SPEC))
            file="selection_oof.npz"
        else:
            check_lock(b,out);record=b.read(out/f/"fit.json")
            req(record["spec"]==SPEC and record["source_sha"]==b.sha(out/f/"selection_features.npz"),"Probe fit binding")
            a={arm:apply(z,np.arange(len(z["labels"])),record["models"][arm]) for arm in ARMS};file="outer_scores.npz"
        b.save_npz(out/f/file,ids=z["ids"],groups=z["groups"],labels=z["labels"],**a)
        result[f]=metrics(b,z,a);all_z.append(z);all_a.append(a)
    # Historical Selection groups are not assumed disjoint; pooled here is sample-weighted
    # fold occurrences, not distinct people or independent trials. Outer IDs must be disjoint.
    z={k:np.concatenate([a[k] for a in all_z]) for k in ("ids","groups","labels","pred")}
    if part=="outer":req(len(set(z["ids"]))==len(z["ids"]),"Outer ID overlap")
    a={k:np.concatenate([d[k] for d in all_a]) for k in ARMS}
    result["pooled"]=metrics(b,z,a)
    audit=checks(result,part)
    return dict(scores=result,checks=audit,passed=all(audit.values()))

def summary(b,out,result):
    lines=["=== V62A_RESULT_BEGIN ===",f"RUN {out} SEED18 DIAGNOSTIC_ONLY NEURAL_TRAIN_STEPS=0 TEST_RELEASE=False",
        "DECISION "+result["decision"],
        "METRICS MAE Corr Acc7 Acc5 Has0Acc Has0F1 Non0Acc Non0F1 (classification %)"]
    for part in ("selection","outer"):
        if part not in result:continue
        rr=result[part];lines.append(f"CHECKS {part} {rr['checks']}")
        for f,r in rr["scores"].items():
            lines.append(f"SPLIT {part} {f}")
            for k,a in r.items():
                m=a["metrics"];q=a["magnitude"]
                vals=" ".join(f"{m[v]:.6f}" if i==0 else f"{m[v]:.5f}" if i==1 else f"{100*m[v]:.2f}" for i,v in enumerate(b.METRICS))
                lines.append(f"ARM {k} MAG_MAE {q['mag_mae']:.6f} STRONG {q['strong']} METRICS {vals}")
            lines.append("TAIL_MAG_GAIN_VS "+str({k:round(r[k]["magnitude"]["mag_mae"]-r[PRIMARY]["magnitude"]["mag_mae"],6) for k in CONTROLS}))
            lines.append("REGION_TAIL_GAIN_VS_NATIVE "+str({k:None if r["native"]["magnitude"][k] is None else round(r["native"]["magnitude"][k]-r[PRIMARY]["magnitude"][k],6) for k in ("neutral","weak","mid","strong")}))
    lines.append("=== V62A_RESULT_END ===")
    text="\n".join(lines)+"\n";(out/"terminal_result.txt").write_text(text);print(text,flush=True)

def self_test():
    rng=np.random.default_rng(18);n=120;t=rng.uniform(.2,2.8,n);s=rng.normal(size=(n,DIM));m=np.tile(t[:,None],(1,DIM))
    z=dict(summary=s,tail_mean=m,tail_rms=np.zeros_like(s),pred=np.ones(n),labels=t,groups=np.repeat(np.arange(12),10))
    a,models,_=oof(z)
    req(np.mean(abs(a[PRIMARY]-t))<.1 and np.mean(abs(a["summary"]-t))>.4,"Synthetic incremental signal test")
    req(models[PRIMARY]["dimension"]==models["summary_nonlinear"]["dimension"]==1153 and models["summary"]["dimension"]==385,"Feature count")
    p=np.array([-1.,0.,1.]);q=signed(p,np.array([0.,2.,0.]))
    req(np.array_equal(p>0,q>0) and np.array_equal(p>=0,q>=0),"Zero sign test")
    # Prove no candidate transformation uses evaluation labels: change labels only after fit.
    ix=np.arange(n);v=apply(z,ix,models[PRIMARY]);z["labels"]=t[::-1]
    req(np.array_equal(v,apply(z,ix,models[PRIMARY])),"Labels used for inference")
    print("V62A_NUMPY_SELF_TEST_PASS",flush=True)

def run(b):
    m=info(b);tag=time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid());out=ROOT/"audit_outputs"/("v62a_fix1_"+tag)
    out.mkdir(parents=True,exist_ok=False)
    for f in FOLDS:(out/f).mkdir()
    b.atomic(out/"locked_manifest.json",m)
    print("V62A_RUN",out,flush=True)
    def phase(part):
        for f in FOLDS:
            subprocess.run([sys.executable,"-u",__file__,"extract","--out",str(out),"--fold",f,"--part",part],check=True)
    try:
        phase("selection")
        r=score_part(b,out,"selection");b.atomic(out/"selection_report.json",r)
        b.atomic(out/"fit_lock.json",lock_record(b,out))
        result=dict(selection=r,test_release=False,status="complete")
        if not r["passed"]:result["decision"]="STOP_SAFE_V62A_SELECTION_INCREMENT_FAILED"
        else:
            check_lock(b,out);phase("outer");o=score_part(b,out,"outer")
            result.update(outer=o,decision="PASS_V62A_DESIGN_ONLY" if o["passed"] else "STOP_SAFE_V62A_OUTER_INCREMENT_FAILED")
        b.atomic(out/"report.json",result);summary(b,out,result)
    except BaseException as e:
        # Retain all partial extraction files; no history writes and no reuse.
        b.atomic(out/"failure.json",dict(error=repr(e),test_release=False));print("V62A_FAILURE",out,flush=True);raise

def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("self-test","preflight","run","extract"))
    p.add_argument("--out",type=Path);p.add_argument("--fold",choices=FOLDS);p.add_argument("--part",choices=("selection","outer"))
    a=p.parse_args()
    if a.mode=="self-test":self_test();return
    b=helper()
    if a.mode=="preflight":self_test();info(b);print("V62A_PREFLIGHT_PASS",flush=True)
    elif a.mode=="run":self_test();run(b)
    else:
        req(a.out is not None and a.fold and a.part,"Extraction args")
        out=a.out.resolve()
        req(out.parent==ROOT/"audit_outputs" and out.name.startswith("v62a_"),"Unexpected output directory")
        extract(b,out,a.fold,a.part)
if __name__=="__main__":main()

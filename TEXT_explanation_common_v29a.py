"""V29A: frozen audio/visual explanation representation audit; original Train/Valid only.
No model training, no Test access, no new checkpoint selection.
Run at original V28 HEAD with the pinned V28.1 helper (only check/prepare_model used).
"""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ.setdefault(k,"4")
import argparse, gc, json, subprocess, sys, tarfile, hashlib
from pathlib import Path
import numpy as np
import torch
import TEXT_eval_v281 as lock
import TEXT_train_v28 as v

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"audit_outputs/v29a_explanation_common"
LOG=ROOT/"audit_logs/v29a"
ARCHIVE=ROOT/"TEXT_v29a_explanation_common_results.tar.gz"
SEEDS=(18,1111,1112)
JOBS=tuple("shared_pbr"+str(s) for s in SEEDS)
HELPER_BLOB="59754731d53ee650336284f83cb1beb5912c0647"
SPEC=dict(protocol="V29A frozen paired explanation representation audit",fit="original Train only",assessment="original Valid only",
          models=list(JOBS),pca_pre_dim=64,primary_common_dim=16,diagnostic_dims=[4,8,16,32],
          cca_ridge=.1,probe_ridge=.1,text_control_dim=32,bootstrap_samples=20000,
          candidate_pool="cross-video distractors plus exact matched clip",seed=290018,
          original_test_access=False)
LIMITS=[
 "V28.1 is preserved; no training, Test inference, calibration or checkpoint selection.",
 "Frozen encoders were trained on Train and selected using Valid. This is exploratory, not independent confirmation.",
 "Both explanations are generated text; shared encoder, generator style, topic and label may induce correlation.",
 "Same-polarity and same-rounded-label comparisons condition on assessment labels for diagnosis only; not deployment inputs.",
 "Text residualization is train-fitted linear adjustment, not causal identification or removal of all confounding.",
 "CCA identifies correlated linear directions, not necessarily causal or emotion-specific shared factors.",
 "The difference of canonical coordinates is disagreement, not a proven private latent representation.",
 "Probes are fitted only on Train; no parameter search. Low-dimensional controls have matched dimensionality.",
 "Projected representations have separate learned coordinates; raw cosine is meaningful mainly for same BERT space.",
 "No frame-level alignment or ground-truth explanation correctness is established.",
 "No claim of computational speedup from lower latent dimension; actual attention token compression requires a new controlled experiment."
]

def require(ok,msg):
    if not bool(ok): raise RuntimeError(msg)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def atomic(p,d): v.atomic(p,d)

def check():
    require(subprocess.check_output(["git","hash-object",str(ROOT/"TEXT_eval_v281.py")],text=True).strip()==HELPER_BLOB,
            "V28.1 helper changed; restore pinned script")
    return lock.check()

def standard(a,b):
    a=np.asarray(a,dtype=np.float64); b=np.asarray(b,dtype=np.float64)
    require(a.ndim==b.ndim==2 and a.shape[1]==b.shape[1] and np.isfinite(a).all() and np.isfinite(b).all(),"Feature shape/finite")
    mu=a.mean(0); sd=a.std(0); sd=np.where(sd>1e-8,sd,1.)
    return (a-mu)/sd,(b-mu)/sd

def pca(a,b,k):
    a,b=standard(a,b)
    eig,w=np.linalg.eigh(a.T@a/max(1,len(a)-1))
    p=w[:,np.argsort(eig)[::-1][:k]]
    return a@p,b@p

def ridge_fit(a,y,b,reg=.1):
    a,b=standard(a,b); y=np.asarray(y,dtype=float)
    mu=y.mean(0)
    w=np.linalg.solve(a.T@a/len(a)+reg*np.eye(a.shape[1]),a.T@(y-mu)/len(a))
    return a@w+mu,b@w+mu

def invsqrt(c):
    d,u=np.linalg.eigh(c)
    return (u/np.sqrt(np.maximum(d,1e-12)))@u.T

def crossperm(groups):
    ix=np.argsort(groups,kind="stable")
    perm=np.empty(len(groups),dtype=int); perm[ix]=np.roll(ix,len(ix)//2)
    require(np.array_equal(np.sort(perm),np.arange(len(groups))) and np.all(groups[perm]!=groups),"Cannot construct cross-video bijection")
    return perm

def canonical(a,av,b,bv,perm=None):
    a,av=pca(a,av,SPEC["pca_pre_dim"]); b,bv=pca(b,bv,SPEC["pca_pre_dim"])
    a,av=standard(a,av); b,bv=standard(b,bv)
    bb=b if perm is None else b[perm]
    n=len(a); r=SPEC["cca_ridge"]
    wa=invsqrt(a.T@a/n+r*np.eye(a.shape[1]))
    wb=invsqrt(bb.T@bb/n+r*np.eye(bb.shape[1]))
    u,s,vt=np.linalg.svd(wa@(a.T@bb/n)@wb,full_matrices=False)
    d=max(SPEC["diagnostic_dims"]); pa=wa@u[:,:d]; pb=wb@vt.T[:,:d]
    return a@pa,av@pa,b@pb,bv@pb,s[:d]

def corr(a,b):
    a=np.asarray(a,dtype=float); b=np.asarray(b,dtype=float)
    x=a-a.mean(0); y=b-b.mean(0)
    den=np.sqrt(np.sum(x*x,axis=0)*np.sum(y*y,axis=0))
    return np.divide(np.sum(x*y,axis=0),den,out=np.zeros_like(den,dtype=float),where=den>1e-12)

def cosine(a,b):
    a=np.asarray(a,dtype=float); b=np.asarray(b,dtype=float)
    a=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
    b=b/np.maximum(np.linalg.norm(b,axis=1,keepdims=True),1e-12)
    return a@b.T

def pair_direction(sim,y,g):
    n=len(y); match=np.diag(sim)
    other=g[:,None]!=g[None,:]
    masks={"all_cross_video":other,"same_polarity":other&(np.sign(y[:,None])==np.sign(y[None,:])),
           "same_rounded_label":other&(np.rint(y[:,None])==np.rint(y[None,:]))}
    result={}
    for name,mask in masks.items():
        count=mask.sum(1); use=count>0
        require(use.any(),"No distractors")
        neg=np.divide((sim*mask).sum(1),count,out=np.zeros(n),where=count>0)
        gap=match-neg
        ranks=1+((sim>=match[:,None])&mask).sum(1)
        result[name]=dict(n=int(use.sum()),paired_cosine=float(match[use].mean()),
            distractor_cosine=float(neg[use].mean()),gap=float(gap[use].mean()),
            recall_at_1=float((ranks[use]==1).mean()),chance_recall_at_1=float((1/(count[use]+1)).mean()),
            mrr=float((1/ranks[use]).mean()),mean_distractors=float(count[use].mean()),
            per_sample_gap=[float(x) if ok else None for x,ok in zip(gap,use)])
    return result

def retrieval(a,b,y,g):
    sim=cosine(a,b)
    return dict(audio_to_visual=pair_direction(sim,y,g),visual_to_audio=pair_direction(sim.T,y,g))

def probe(a,b,ty,vy):
    _,p=ridge_fit(a,ty,b,SPEC["probe_ridge"])
    nz=vy!=0
    return dict(mae=float(np.abs(p-vy).mean()),corr=float(corr(p,vy)),
        has0_acc=float(((p>=0)==(vy>=0)).mean()),non0_acc=float(((p[nz]>0)==(vy[nz]>0)).mean()))

def analyze(a,av,b,bv,t,tv,ty,vy,tg,vg):
    ta,tv=pca(t,tv,SPEC["text_control_dim"])
    # Regression on text is fitted exclusively on Train; subtract its prediction from both splits.
    af,afv=ridge_fit(ta,a,tv); bf,bfv=ridge_fit(ta,b,tv)
    result={}
    for name,aa,aav,bb,bbv in (("original",a,av,b,bv),("text_residual",a-af,av-afv,b-bf,bv-bfv)):
        za,zav,zb,zbv,s=canonical(aa,aav,bb,bbv)
        _,na,_,nb,_=canonical(aa,aav,bb,bbv,crossperm(tg))
        d=SPEC["primary_common_dim"]
        ca,cv=(za[:,:d]+zb[:,:d])*.5,(zav[:,:d]+zbv[:,:d])*.5
        da,dv=(za[:,:d]-zb[:,:d])*.5,(zav[:,:d]-zbv[:,:d])*.5
        ap,apv=pca(aa,aav,d); bp,bpv=pca(bb,bbv,d)
        # Balanced concatenation baseline: per-view Train standardization before PCA.
        aa0,aav0=standard(aa,aav); bb0,bbv0=standard(bb,bbv)
        cp,cpv=pca(np.concatenate([aa0,bb0],1),np.concatenate([aav0,bbv0],1),d)
        ac,acv=standard(ca,cv); cc,ccv=standard(cp,cpv)
        controls={"audio_pca16":(ap,apv),"visual_pca16":(bp,bpv),"concat_pca16":(cp,cpv),
                  "common16":(ca,cv),"disagreement16":(da,dv),"text32":(ta,tv),
                  "text_plus_common16":(np.c_[ta,ac],np.c_[tv,acv]),
                  "text_plus_concat16":(np.c_[ta,cc],np.c_[tv,ccv])}
        result[name]=dict(regularized_train_singular_values=s.tolist(),train_canonical_corr=corr(za,zb).tolist(),
            valid_canonical_corr=corr(zav,zbv).tolist(),retrieval_by_dim={str(k):retrieval(zav[:,:k],zbv[:,:k],vy,vg) for k in SPEC["diagnostic_dims"]},
            shuffled_fit_control=retrieval(na[:,:d],nb[:,:d],vy,vg),
            probes={key:probe(x,z,ty,vy) for key,(x,z) in controls.items()},
            mean_label_mae=float(np.abs(ty.mean()-vy).mean()))
    result["direct_cosine"]=retrieval(av,bv,vy,vg)
    return result

def extract(model,ma,data,y):
    features={}
    def add(key,x):
        features.setdefault(key,[]).append(x.detach().float().cpu().numpy())
    model.eval()
    with torch.no_grad():
        for start in range(0,len(y),ma.batch_size):
            ix=np.arange(start,min(start+ma.batch_size,len(y)))
            b,_=v.tr.make_batch(data,y,ix,ma.device_obj)
            et=model.bertmodel(b["text"]); ea=model.bertmodel(b["audio_clue"]); ev=model.bertmodel(b["visual_clue"])
            for name,h,key in (("text",et,"text"),("audio",ea,"audio_clue"),("visual",ev,"visual_clue")):
                mask=b[key][:,1,:].to(h.dtype).unsqueeze(-1)
                require(bool((mask.sum(1)>0).all()),"Empty BERT input")
                add("bert_"+name,(h*mask).sum(1)/mask.sum(1))
            for name,h in (("text",model.proj_t(model.proj_t0(et))),
                          ("audio",model.proj_a_clue(model.proj_a_clue0(ea))),
                          ("visual",model.proj_v_clue(model.proj_v_clue0(ev)))):
                require(tuple(h.shape[1:])==(51,128),"Projected shape changed")
                add("summary_"+name,h[:,0,:]); add("tail_"+name,h[:,1:,:].mean(1))
    result={k:np.concatenate(z,0) for k,z in features.items()}
    require(all(len(z)==len(y) and np.isfinite(z).all() for z in result.values()),"Feature extraction incomplete")
    return result

def worker(j,gpu):
    l=check(); d=OUT/"jobs"/j
    require(d.is_dir() and not (d/"report.json").exists(),"Job path invalid")
    ma,model,state,replay=lock.prepare_model(l,j,gpu)
    tr,ty,va,vy,vi,vg,info=v.load_train_valid(ma)
    require(info==l["splits"],"Train/Valid binding")
    ti=np.asarray(info["train"]["ids"]); tg=np.asarray(info["train"]["groups"])
    train=extract(model,ma,tr,ty); valid=extract(model,ma,va,vy)
    require(v.det.full_state(model)==state,"Feature extraction changed model state")
    del model,tr,va; gc.collect(); torch.cuda.empty_cache()
    yp=ty.numpy(); yq=vy.numpy()
    for key,ar,yy,ids,g in (("train",train,yp,ti,tg),("valid",valid,yq,vi,vg)):
        np.savez_compressed(d/(key+"_features.npz"),labels=yy,ids=ids,groups=g,**ar)
    report={}
    for stage in ("bert","summary","tail"):
        print("V29A_ANALYZE",j,stage,flush=True)
        report[stage]=analyze(train[stage+"_audio"],valid[stage+"_audio"],train[stage+"_visual"],valid[stage+"_visual"],
            train[stage+"_text"],valid[stage+"_text"],yp,yq,tg,vg)
    atomic(d/"report.json",dict(job=j,checkpoint=lock.CHOICES[j],fresh_replay=replay,
        script_sha256=sha(Path(__file__)),spec=SPEC,files={p.name:sha(p) for p in d.glob("*_features.npz")},analysis=report))
    print("V29A_JOB_COMPLETE",j,flush=True)

def video_ci(values,g):
    z=np.asarray(values,dtype=float); require(z.ndim==2 and z.shape[1]==len(g),"Bootstrap shape")
    valid=np.isfinite(z).all(0)
    unique=np.unique(g[valid]); rng=np.random.default_rng(SPEC["seed"])
    require(len(unique)>1,"Too few valid videos")
    a=z[:,valid].mean(0); gr=g[valid]
    sums=np.array([a[gr==u].sum() for u in unique]); counts=np.array([(gr==u).sum() for u in unique])
    ix=rng.integers(0,len(unique),size=(SPEC["bootstrap_samples"],len(unique)))
    b=sums[ix].sum(1)/counts[ix].sum(1)
    return dict(mean=float(a.mean()),ci95=np.quantile(b,[.025,.975]).tolist(),n=int(valid.sum()),groups=len(unique))

def merge():
    l=check(); reports={}; g=None
    for j in JOBS:
        d=OUT/"jobs"/j; r=v.read(d/"report.json")
        require(r["job"]==j and r["checkpoint"]==lock.CHOICES[j] and r["spec"]==SPEC
             and r["script_sha256"]==sha(Path(__file__)),"Job report binding")
        require(set(r["files"])=={"train_features.npz","valid_features.npz"},"Missing feature arrays")
        for f,h in r["files"].items(): require(sha(d/f)==h,"Feature file changed")
        for part in ("train","valid"):
            with np.load(d/(part+"_features.npz"),allow_pickle=False) as z:
                require(z["ids"].tolist()==l["splits"][part]["ids"] and z["groups"].tolist()==l["splits"][part]["groups"]
                    and v.det.array_hash(z["labels"])==l["splits"][part]["labels_sha256"],"Saved partition changed")
                if part=="valid": g=z["groups"].copy()
        reports[j]=r["analysis"]
    summary={}
    for stage in ("bert","summary","tail"):
        summary[stage]={}
        for mode in ("original","text_residual"):
            rows=[reports[j][stage][mode] for j in JOBS]; r={}
            for direction in ("audio_to_visual","visual_to_audio"):
                r[direction]={}
                for mask in ("all_cross_video","same_polarity","same_rounded_label"):
                    stats=[x["retrieval_by_dim"]["16"][direction][mask] for x in rows]
                    null=[x["shuffled_fit_control"][direction][mask] for x in rows]
                    r[direction][mask]=dict(per_seed_gap=[s["gap"] for s in stats],matched_gap=video_ci([s["per_sample_gap"] for s in stats],g),
                        mean_recall_at_1=float(np.mean([s["recall_at_1"] for s in stats])),
                        chance_recall_at_1=float(np.mean([s["chance_recall_at_1"] for s in stats])),
                        shuffled_fit_gap=float(np.mean([s["gap"] for s in null])))
            r["probe_mean"]={k:{m:float(np.mean([x["probes"][k][m] for x in rows])) for m in rows[0]["probes"][k]} for k in rows[0]["probes"]}
            r["mean_valid_canonical_corr16"]=float(np.mean([x["valid_canonical_corr"][:16] for x in rows]))
            r["text_plus_common_mae_gain"]=r["probe_mean"]["text32"]["mae"]-r["probe_mean"]["text_plus_common16"]["mae"]
            r["common_vs_concat_mae_gain"]=r["probe_mean"]["concat_pca16"]["mae"]-r["probe_mean"]["common16"]["mae"]
            summary[stage][mode]=r
    atomic(OUT/"report.json",dict(status="complete",spec=SPEC,limitations=LIMITS,summary=summary,
        job_reports={j:sha(OUT/"jobs"/j/"report.json") for j in JOBS},v28_pins=lock.PINS,original_test_release=False))
    print("V29A_COMPLETE",flush=True)

def self_test():
    rng=np.random.default_rng(290018); n=256; m=96
    latent=rng.normal(size=(n+m,4)); a=latent@rng.normal(size=(4,24))+.05*rng.normal(size=(n+m,24))
    b=latent@rng.normal(size=(4,20))+.05*rng.normal(size=(n+m,20))
    za,zav,zb,zbv,s=canonical(a[:n],a[n:],b[:n],b[n:])
    require(float(corr(zav,zbv)[:4].mean())>.8,"CCA synthetic common signal")
    g=np.repeat(np.arange(m//4),4).astype(str); y=np.sign(latent[n:,0])
    q=retrieval(zav[:,:4],zbv[:,:4],y,g)
    require(q["audio_to_visual"]["same_polarity"]["gap"]>.3,"Retrieval synthetic signal")
    crossperm(g)
    print("V29A_CPU_SELF_TEST_PASS",flush=True)

def pack(p):
    tmp=Path(str(p)+".tmp")
    require(not p.exists() and not tmp.exists(),"Archive path exists")
    with tarfile.open(tmp,"w:gz") as t:
        for d in (OUT,LOG):
            if d.exists(): t.add(d,arcname=str(d.relative_to(ROOT)),filter=lambda i:None if i.name.endswith((".pth",".tmp")) else i)
    with tarfile.open(tmp,"r:gz") as t:
        if p==ARCHIVE: require(str((OUT/"report.json").relative_to(ROOT)) in t.getnames(),"Archive missing report")
    tmp.rename(p)

def run():
    check(); self_test()
    require(torch.cuda.is_available() and torch.cuda.device_count()==4,"Expected four visible GPUs")
    require(not any(p.exists() for p in (OUT,LOG,ARCHIVE)),"Existing V29A output; preserve it")
    OUT.mkdir(parents=True); LOG.mkdir(parents=True)
    try:
        atomic(OUT/"protocol.json",dict(spec=SPEC,limitations=LIMITS,script_sha256=sha(Path(__file__)),v28_pins=lock.PINS))
        ps=[]
        for gpu,j in enumerate(JOBS,1):
            (OUT/"jobs"/j).mkdir(parents=True)
            p=LOG/(j+".log")
            with p.open("w") as f:
                proc=subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),"worker","--job",j,"--device",str(gpu)],
                    stdout=f,stderr=subprocess.STDOUT)
            ps.append((proc,p)); print("START V29A",j,"GPU",gpu,flush=True)
        bad=[]
        for proc,p in ps:
            if proc.wait()!=0: bad.append(p)
        for p in bad: print("FAILED",p,"\n"+"\n".join(p.read_text(errors="replace").splitlines()[-40:]),flush=True)
        require(not bad,"STOP_SAFE_V29A_WORKER_FAILED")
        merge(); pack(ARCHIVE); print("V29A_ARCHIVE_CHECK_PASS",ARCHIVE,flush=True)
    except Exception:
        import time
        p=ROOT/("TEXT_v29a_failed_"+time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid())+".tar.gz")
        try: pack(p); print("Failure archive:",p,flush=True)
        except Exception as e: print("Failure archive error",e,flush=True)
        raise

def main():
    os.chdir(ROOT)
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True); sub.add_parser("self-test"); sub.add_parser("run")
    q=sub.add_parser("worker"); q.add_argument("--job",choices=JOBS,required=True); q.add_argument("--device",type=int,required=True)
    a=p.parse_args()
    if a.mode=="self-test": self_test()
    elif a.mode=="run": run()
    else: worker(a.job,a.device)
if __name__=="__main__": main()

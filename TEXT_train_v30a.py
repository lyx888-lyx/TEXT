"""V30A: complete missing full-Train EACA+PBR factorial cell.
Original MOSI Valid only. Keep V28 HEAD; no Test, no search, no new loss.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse,csv,gc,sys,subprocess,tarfile,tempfile
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import TEXT_eval_v281 as anchor
import TEXT_train_v28 as prev
from TEXT_train_v28 import (v15,det,strict,tr,dual,pbr,aggregate,source,
    seed_all,sha256,MetricsTop,get_scheduler,require,read,atomic,bind,criteria,choices,load_train_valid)
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"audit_outputs/v30a_mosi_eaca_pbr_factorial"
LOG=ROOT/"audit_logs/v30a"
ARCHIVE=ROOT/"TEXT_v30a_mosi_eaca_pbr_factorial_results.tar.gz"
PROTOCOL="V30A original MOSI Train/Valid; missing EACA+PBR factorial cell; no Test"
SEEDS=prev.SEEDS
JOBS={"base_pbr"+str(s):dict(model="base_pbr",seed=s,ref="s18a" if s==18 else "s"+str(s)) for s in SEEDS}
RULES=prev.RULES
EPOCHS=prev.EPOCHS
SPEC=dict(query="independent EACA; original PreNormAttention",loss=pbr.LOSS,pbr_lambda=1.,pbr_cap=.25,
          neutral_penalty=0.,aggregation="full batch mean",parameters=v15.PARAMS,
          selection=prev.SELECTION,replay="eval/no_grad, keep trainable flags",
          factorial=["base","shared","base_pbr","shared_pbr"],primary="mae")
LIMITS=[
 "Missing control, not candidate search. Preserve V28.1 checkpoint choice and Test result.",
 "Original Valid and Test were repeatedly inspected; not pristine independent confirmation.",
 "Reuse pinned V28 predictions for three historical cells; train only missing EACA+PBR cell from same V172 initialization.",
 "Fixed loss/configuration; no hyperparameter search or new loss.",
 "Primary minimum exact Valid MAE, earliest tie; Has0 secondary descriptive only.",
 "Positive interaction means PBR improves MAE more with Shared than without Shared.",
 "Conditional video bootstrap fixes seeds; only ten Valid videos. Exploratory effects, no multiplicity correction.",
 "No original Test evaluation or automatic promotion. Trusted pickle deserializes container.",
 "Output-space derivative diagnostic is not a parameter-gradient or causal training analysis."
]
HELPER_BLOB="59754731d53ee650336284f83cb1beb5912c0647"

def historical():
    require(subprocess.check_output(["git","hash-object",str(ROOT/"TEXT_eval_v281.py")],text=True).strip()==HELPER_BLOB,"Helper changed")
    require(pbr.CAP==SPEC["pbr_cap"] and pbr.LAMBDA==SPEC["pbr_lambda"],"PBR changed")
    return anchor.check()

def expected_manifest():
    old=historical()
    return dict(old,protocol=PROTOCOL,jobs=JOBS,spec=SPEC,limitations=LIMITS,
        v28_pins=anchor.PINS,script_sha256=sha256(Path(__file__)))

def prepare(a):
    l=expected_manifest(); out=Path(a.out); out.mkdir(parents=True,exist_ok=False); (out/"jobs").mkdir()
    atomic(out/"locked_manifest.json",l); get_lock(out)
    print("V30A_PREPARE_COMPLETE",flush=True)

def get_lock(out):
    l=read(Path(out)/"locked_manifest.json")
    require(l==expected_manifest(),"Manifest mismatch")
    return l

def loss_name(j): return SPEC["loss"]

def build(l,j,ma):
    s=JOBS[j]["seed"]
    seed_all(s); model=v15.model_for(ma,"v34a"); initial=det.full_state(model); model=model.to(ma.device_obj)
    seed_all(s+300000); opt,gp=v15.make_optimizer(model,"v34a")
    init=dict(baseline_full_state=initial,full_state=initial,rng=det.rng_state(ma.device_obj),group_params=gp)
    ref=read(Path(l["v172_prior"])/"jobs"/("base"+str(s))/"initial.json")
    require(init==ref,"Paired V172 initialization changed")
    require(sum(p.numel() for p in model.parameters() if p.requires_grad)==v15.PARAMS,"Parameter count changed")
    return model,opt,init

def evaluate(model,x,y,ma):
    _,p,_=tr.evaluate(model,x,y,ma,MetricsTop().getMetics("mosi"))
    return v15.both_metrics(p,y.numpy()),p

def setup(l,j,device,load=True):
    require(os.environ.get("PYTHONHASHSEED")=="18" and os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8","Launch environment mismatch")
    require(det.fingerprint_bert(l["bert_path"])==l["bert_hashes"],"BERT files changed")
    torch.use_deterministic_algorithms(True,warn_only=False)
    s=JOBS[j]["seed"]; seed_all(s); ma=v15.args_for(l["data"],l["bert_path"],device); ma.seed=s
    torch.cuda.set_device(ma.device_obj)
    env=det.environment(ma.device_obj,True); ref=read(Path(l["prior"])/"jobs"/JOBS[j]["ref"]/"environment.json")
    require(all(env[k]==ref[k] for k in strict.ENV_KEYS),"Environment changed: "+str([k for k in strict.ENV_KEYS if env[k]!=ref[k]]))
    data=load_train_valid(ma) if load else None
    if load: require(data[-1]==l["splits"],"Original Train/Valid binding changed")
    return ma,env,data

def verify(out,l,j):
    d=out/"jobs"/j; r=read(d/"training_report.json"); cfg=read(d/"config.json")
    require(r["status"]=="complete" and cfg==r["config"] and cfg["protocol"]==PROTOCOL and cfg["job"]==j
        and all(cfg[k]==v for k,v in JOBS[j].items()) and cfg["epochs"]==EPOCHS and cfg["batch_size"]==v15.BATCH
        and cfg["manifest_sha256"]==sha256(out/"locked_manifest.json") and cfg["strict"] is True
        and cfg["loss"]==loss_name(j) and cfg["spec"]==SPEC,"Training binding mismatch")
    require(set(r["files"])=={"config.json","initial.json","environment.json","history.jsonl","valid_epochs.npz","progress.json"},"File set")
    for n,h in r["files"].items(): require(sha256(d/n)==h,"Artifact changed "+j+"/"+n)
    ref=Path(l["v172_prior"])/"jobs"/("base"+str(JOBS[j]["seed"]))
    require(read(d/"initial.json")==read(ref/"initial.json") and cfg["group_params"]==read(ref/"initial.json")["group_params"],"Initialization mismatch")
    env=read(d/"environment.json"); oldenv=read(ref/"environment.json")
    require(all(env[k]==oldenv[k] for k in strict.ENV_KEYS),"Environment mismatch")
    require(sha256(ref/"history.jsonl")==read(ref/"training_report.json")["files"]["history.jsonl"],"Baseline history changed")
    oldh=det.lines(ref/"history.jsonl"); h=det.lines(d/"history.jsonl"); z=dual.load_npz(d/"valid_epochs.npz")
    require([r["epoch"] for r in h]==list(range(1,EPOCHS+1)) and len(oldh)==EPOCHS and z["pred"].shape==(EPOCHS,229),"Incomplete training")
    for row,old,p in zip(h,oldh,z["pred"]):
        require(all(row[k]==old[k] for k in ("epoch","bert_lr","other_lr"))
            and all(np.isfinite(row[k]) and row[k]>=0 for k in ("train_loss","train_mse","train_pbr"))
            and abs(row["train_loss"]-row["train_mse"]-row["train_pbr"])<1e-5,"Schedule/loss mismatch")
        if JOBS[j]["model"]=="shared": require(row["train_pbr"]==0.,"Unexpected penalty")
        bind(dict(z,pred=p),l["splits"]["valid"])
        require(det.array_hash(p)==row["valid_sha256"] and v15.both_metrics(p,z["labels"])==row["metrics"],"Valid prediction/metric mismatch")
    ch=choices(h); pr=read(d/"progress.json")
    require(pr["completed_epochs"]==EPOCHS and set(r["best"])==set(RULES),"Incomplete choices")
    for k,b in r["best"].items():
        row=h[b["epoch"]-1]
        require(ch[k]==b["epoch"] and criteria(row["metrics"])[k]==b["criterion"] and row["metrics"]==b["metrics"]
            and pr["best"][k]=={n:b[n] for n in ("epoch","criterion","metrics")}
            and sha256(d/(k+".pth"))==b["checkpoint_sha256"],"Checkpoint/selection mismatch")
    return r,h,z

def lock_training(a):
    out=Path(a.out); l=get_lock(out); require(not (out/"training_lock.json").exists(),"Already locked")
    for j in JOBS: verify(out,l,j)
    atomic(out/"training_lock.json",dict(protocol=PROTOCOL,manifest_sha256=sha256(out/"locked_manifest.json"),
        reports={j:sha256(out/"jobs"/j/"training_report.json") for j in JOBS}))
    print("V30A_TRAINING_LOCK_COMPLETE",flush=True)

def locked(out):
    t=read(out/"training_lock.json"); require(t["protocol"]==PROTOCOL and t["manifest_sha256"]==sha256(out/"locked_manifest.json") and set(t["reports"])==set(JOBS),"Training lock mismatch")
    for j,h in t["reports"].items(): require(sha256(out/"jobs"/j/"training_report.json")==h,"Training report changed")

def replay_hashes(out):
    result={}
    for j in JOBS:
        d=out/"jobs"/j; r=read(d/"replay.json"); b=read(d/"training_report.json")["best"]
        require(r["job"]==j and r["lock_sha256"]==sha256(out/"training_lock.json") and set(r["rules"])==set(RULES),"Replay binding")
        for k,q in r["rules"].items():
            require(q["epoch"]==b[k]["epoch"] and q["checkpoint_sha256"]==b[k]["checkpoint_sha256"] and q["max_abs"]==q["mean_abs"]==0.
                and q["state_equal"] is True,"Strict replay failed")
        result[j]=sha256(d/"replay.json")
    return result

def replay(a):
    out=Path(a.out); l=get_lock(out); locked(out); j=a.job; d=out/"jobs"/j
    require(not (d/"replay.json").exists(),"Already replayed")
    r,h,z=verify(out,l,j); ma,env,data=setup(l,j,a.device); _,_,v,vy,vi,vg,_=data
    dual.paired(dict(ids=vi,groups=vg,labels=vy.numpy()),z); result={}
    for k,b in r["best"].items():
        model,opt,_=build(l,j,ma); del opt
        ck=torch.load(d/(k+".pth"),map_location="cpu")
        require(ck["config"]==r["config"] and ck["epoch"]==b["epoch"] and ck["metrics"]==b["metrics"]
            and ck["epoch_semantics"]=="actual completed epoch","Checkpoint metadata")
        model.load_state_dict(ck["state_dict"],strict=True); del ck
        require(det.full_state(model)==h[b["epoch"]-1]["full_state"],"Checkpoint state mismatch")
        model.eval()
        require(sum(p.numel() for p in model.parameters() if p.requires_grad)==v15.PARAMS,"Trainability changed")
        with nullcontext():
            _,p=evaluate(model,v,vy,ma)
        diff=np.abs(p.astype(float)-z["pred"][b["epoch"]-1].astype(float))
        state_equal=det.full_state(model)==h[b["epoch"]-1]["full_state"]
        q=dict(epoch=b["epoch"],checkpoint_sha256=b["checkpoint_sha256"],max_abs=float(diff.max()),
            mean_abs=float(diff.mean()),state_equal=state_equal)
        print("V30A_REPLAY_DIAGNOSTIC",j,k,q,flush=True)
        require(q["max_abs"]==q["mean_abs"]==0. and state_equal,"Strict Valid replay failed")
        result[k]=q; del model; gc.collect(); torch.cuda.empty_cache()
    atomic(d/"replay.json",dict(job=j,lock_sha256=sha256(out/"training_lock.json"),rules=result))
    print("V30A_REPLAY_PASS",j,flush=True)

def train(a):
    out=Path(a.out); l=get_lock(out); j=a.job; d=out/"jobs"/j
    sm=read(out/"smoke.json"); require(sm["status"]=="pass" and sm["manifest_sha256"]==sha256(out/"locked_manifest.json") and set(sm["results"])=={"base_pbr18"},"Smoke missing")
    ma,env,data=setup(l,j,a.device); x,y,v,vy,vi,vg,_=data
    model,opt,init=build(l,j,ma); sch=get_scheduler(opt,SimpleNamespace(n_epochs=EPOCHS)); d.mkdir(exist_ok=False)
    cfg=dict(protocol=PROTOCOL,job=j,**JOBS[j],manifest_sha256=sha256(out/"locked_manifest.json"),
        epochs=EPOCHS,batch_size=v15.BATCH,loss=loss_name(j),strict=True,group_params=init["group_params"],spec=SPEC)
    atomic(d/"config.json",cfg); atomic(d/"initial.json",init); atomic(d/"environment.json",env)
    best={}; preds=[]
    with nullcontext():
        for e in range(1,EPOCHS+1):
            bl,ol=v15.check_lr(opt,"v34a")
            loss,mse,pen=pbr.train_epoch(model,opt,x,y,ma,e)
            m,p=evaluate(model,v,vy,ma); preds.append(p.copy())
            det.append(d/"history.jsonl",dict(epoch=e,bert_lr=bl,other_lr=ol,train_loss=loss,train_mse=mse,train_pbr=pen,
                metrics=m,valid_sha256=det.array_hash(p),full_state=det.full_state(model),rng=det.rng_state(ma.device_obj)))
            for k,c in criteria(m).items():
                if k not in best or c<best[k]["criterion"] or (k=="has0" and c==best[k]["criterion"]):
                    best[k]=dict(epoch=e,criterion=c,metrics=m); tr.atomic_checkpoint(d/(k+".pth"),model,e,m,cfg)
            sch.step(); atomic(d/"progress.json",dict(completed_epochs=e,best=best))
            print("V30A_EPOCH",j,e,m["MAE_exact"],m["Has0_acc_2"],m["Non0_acc_2"],loss,mse,pen,{k:b["epoch"] for k,b in best.items()},flush=True)
    np.savez_compressed(d/"valid_epochs.npz",pred=np.stack(preds),labels=vy.numpy(),ids=vi,groups=vg)
    for k,b in best.items(): b["checkpoint_sha256"]=sha256(d/(k+".pth"))
    files={n:sha256(d/n) for n in ("config.json","initial.json","environment.json","history.jsonl","valid_epochs.npz","progress.json")}
    atomic(d/"training_report.json",dict(status="complete",config=cfg,best=best,files=files))
    print("V30A_TRAIN_COMPLETE",j,flush=True)

def smoke(a):
    out=Path(a.out); l=get_lock(out); require(not (out/"smoke.json").exists(),"Smoke exists")
    j="base_pbr18"; ma,env,data=setup(l,j,a.device); x,y,v,vy,*_=data
    model,opt,init=build(l,j,ma); model.train()
    order=np.random.default_rng(ma.seed+100001).permutation(len(y))
    b,target=tr.make_batch(x,y,order[:ma.batch_size],ma.device_obj)
    opt.zero_grad(set_to_none=True); p=model(**b).reshape(-1); loss,mse,pen=pbr.objective(p,target)
    require(torch.isfinite(loss),"Smoke loss"); loss.backward()
    for block in (model.corss_fusion_audio,model.corss_fusion_visual):
        fn=block.CrossTransformerEncoder.layers[0][0].fn
        for layer in (fn.to_q,fn.to_k,fn.to_v):
            g=layer.weight.grad
            require(g is not None and torch.isfinite(g).all() and g.abs().sum()>0,"Projection gradient absent")
    opt.step(); m,z=evaluate(model,v,vy,ma); state=det.full_state(model)
    q=dict(initial=init,loss=float(loss.detach()),mse=float(mse.detach()),pbr=float(pen.detach()),metrics=m)
    del g,layer,fn,block
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        path=Path(tmp)/"smoke.pth"; torch.save(model.state_dict(),path)
        del model,opt,b,p,loss,mse,pen; gc.collect(); torch.cuda.empty_cache()
        model,opt,_=build(l,j,ma); del opt
        ck=torch.load(path,map_location="cpu"); model.load_state_dict(ck,strict=True); del ck
        m2,z2=evaluate(model,v,vy,ma)
        require(det.full_state(model)==state and np.array_equal(z,z2) and m==m2,"Smoke fresh checkpoint replay failed")
    q["fresh_replay_max_abs"]=0.
    atomic(out/"smoke.json",dict(status="pass",manifest_sha256=sha256(out/"locked_manifest.json"),results={j:q}))
    print("V30A_GPU_SMOKE_PASS",flush=True)

def gradient_summary(p,y):
    p=np.asarray(p,dtype=float); y=np.asarray(y,dtype=float)
    d=np.minimum(np.abs(y),SPEC["pbr_cap"]); s=np.sign(y)
    gm=2*(p-y); gp=-2*s*np.maximum(0,d-s*p)*(y!=0)
    require(np.all(gm*gp>=-1e-12),"Scalar gradients oppose")
    masks=dict(all=np.ones(len(y),dtype=bool),negative=y<0,positive=y>0,neutral=y==0,
        weak_nonzero=(np.abs(y)<=.5)&(y!=0),medium=(np.abs(y)>.5)&(np.abs(y)<2),strong=np.abs(y)>=2)
    out={}
    for k,mask in masks.items():
        if not mask.any(): continue
        out[k]=dict(n=int(mask.sum()),pbr_active_rate=float((np.abs(gp[mask])>0).mean()),
            mse_abs_gradient_mass_fraction=float(np.abs(gm[mask]).sum()/max(np.abs(gm).sum(),1e-12)),
            pbr_abs_gradient_mass_fraction=float(np.abs(gp[mask]).sum()/max(np.abs(gp).sum(),1e-12)),
            pbr_to_mse_abs_gradient_ratio=float(np.abs(gp[mask]).sum()/max(np.abs(gm[mask]).sum(),1e-12)))
    return out

def train_holdout_diagnostic(l):
    root=Path(l["v27_prior"]); result={}
    require(read(root/"report.json")["original_test_release"] is False,"V27 split mismatch")
    for fold in ("D","E"):
        result[fold]={}
        for m in ("base","shared","base_pbr","shared_pbr"):
            pp=[]; yy=[]; files={}
            for s in ("s18a","s1111","s1112"):
                p=root/fold/"controls"/(m+"_"+s+"_single_outer.npz") if m in ("base","shared") else root/fold/"jobs"/(m+"_"+s)/"single_outer.npz"
                with np.load(p,allow_pickle=False) as z:
                    pp.append(z["pred"]); yy.append(z["labels"])
                files[str(p.relative_to(root))]=sha256(p)
            result[fold][m]=dict(summary=gradient_summary(np.concatenate(pp),np.concatenate(yy)),files=files)
    return result

def merge(a):
    out=Path(a.out); l=get_lock(out); locked(out); replays=replay_hashes(out)
    require(not (out/"report.json").exists(),"Already merged")
    old=read(anchor.TRAIN/"report.json")
    with np.load(anchor.TRAIN/"valid_predictions.npz",allow_pickle=False) as f: z={k:f[k] for k in f.files}
    ref={k:z[k] for k in ("ids","groups","labels")}
    y=ref["labels"]; g=ref["groups"]; arrays={}; rows=[]
    for m in ("base","shared","shared_pbr"):
        for s in SEEDS:
            for k in RULES:
                p=z[m+"_"+str(s)+"_"+k]; ar=dict(ref,pred=p); bind(ar,l["splits"]["valid"])
                mm=v15.both_metrics(p,y)
                rr=[q for q in old["rows"] if q["model"]==m and q["seed"]==s and q["rule"]==k]
                require(len(rr)==1 and all(rr[0][n]==x for n,x in mm.items()),"Historical metrics mismatch")
                arrays[m,s,k]=ar; rows.append(rr[0])
    for j,c in JOBS.items():
        r,h,a0=verify(out,l,j)
        for k,b in r["best"].items():
            ar=dict(a0,pred=a0["pred"][b["epoch"]-1]); dual.paired(ref,ar); bind(ar,l["splits"]["valid"])
            arrays["base_pbr",c["seed"],k]=ar
            rows.append(dict(model="base_pbr",seed=c["seed"],rule=k,epoch=b["epoch"],**v15.both_metrics(ar["pred"],y)))
    names=("base","shared","base_pbr","shared_pbr"); stats={}; errors={}; contrasts={}; interactions={}
    for m in names:
        stats[m]={}; errors[m]={}
        for k in RULES:
            rr=[q for q in rows if q["model"]==m and q["rule"]==k]
            stats[m][k]={n:dict(mean=float(np.mean([q[n] for q in rr])),sd=float(np.std([q[n] for q in rr],ddof=1))) for n in v15.both_metrics(arrays[m,SEEDS[0],k]["pred"],y)}
            ps=np.stack([arrays[m,s,k]["pred"].astype(float) for s in SEEDS])
            mag=np.abs(np.abs(ps)-np.abs(y)); extra=np.abs(ps-y)-mag
            errors[m][k]=dict(magnitude=float(mag.mean()),extra_polarity=float(extra.mean()))
    def contrast(a,b,k):
        pairs=[(arrays[a,s,k],arrays[b,s,k]) for s in SEEDS]
        cc=[dual.contrast(x,z) for x,z in pairs]
        ds=[np.abs(x["pred"].astype(float)-y)-np.abs(z["pred"].astype(float)-y) for x,z in pairs]
        q=aggregate.aggregate(ds,cc,g); q["by_seed"]={str(s):c for s,c in zip(SEEDS,cc)}
        for n in ("magnitude","extra_polarity"): q[n+"_gain"]=errors[a][k][n]-errors[b][k][n]
        return q
    for a,b in (("base","shared"),("base","base_pbr"),("shared","shared_pbr"),("base_pbr","shared_pbr"),("base","shared_pbr")):
        contrasts[b+"_vs_"+a]={k:contrast(a,b,k) for k in RULES}
    for k in RULES:
        delta=[]
        for s in SEEDS:
            e={m:np.abs(arrays[m,s,k]["pred"].astype(float)-y) for m in names}
            delta.append((e["shared"]-e["shared_pbr"])-(e["base"]-e["base_pbr"]))
        d=np.stack(delta).mean(0)
        interactions[k]=dict(mae_gain_interaction=float(d.mean()),conditional_video_ci=v15.v7.interval(d,g),
            per_seed=[float(x.mean()) for x in delta])
    with (out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    np.savez_compressed(out/"valid_predictions.npz",**ref,**{m+"_"+str(s)+"_"+k:ar["pred"] for (m,s,k),ar in arrays.items()})
    atomic(out/"report.json",dict(status="complete",protocol=PROTOCOL,manifest_sha256=sha256(out/"locked_manifest.json"),
        training_lock_sha256=sha256(out/"training_lock.json"),v28_pins=anchor.PINS,replays=replays,
        primary_rule="mae",secondary_rule="has0",rows=rows,three_seed_stats=stats,contrasts=contrasts,
        error_decomposition=errors,interactions=interactions,train_outer_output_gradient_diagnostic=train_holdout_diagnostic(l),
        valid_predictions_sha256=sha256(out/"valid_predictions.npz"),n_train=1284,n_valid=229,
        original_test_release=False,decision="factorial control only; no automatic promotion",limitations=LIMITS))
    print("V30A_FACTORIAL", {m:stats[m]["mae"]["MAE_exact"]["mean"] for m in names},flush=True)
    print("V30A_INTERACTION",interactions["mae"],flush=True)
    print("V30A_COMPLETE",flush=True)

def self_test():
    prev.self_test()
    y=np.array([-.6,.6,0.,-.1,.1,2.,-2.]); p=np.array([.1,-.1,1.,-.05,.05,3.,-3.])
    q=gradient_summary(p,y); require(q["all"]["pbr_active_rate"]==4/7 and q["neutral"]["pbr_abs_gradient_mass_fraction"]==0.,"Gradient self test")
    print("V30A_CPU_SELF_TEST_PASS",flush=True)

def phase(stage):
    ps=[]
    for gpu,j in enumerate(JOBS,1):
        path=LOG/(stage+"_"+j+".log")
        with path.open("w") as f:
            p=subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),stage,"--out",str(OUT),"--job",j,"--device",str(gpu)],stdout=f,stderr=subprocess.STDOUT)
        ps.append((p,path)); print("START",stage,j,"GPU",gpu,flush=True)
    bad=[]
    for p,path in ps:
        if p.wait()!=0: bad.append(path)
    for path in bad: print("FAILED",path,"\n"+"\n".join(path.read_text(errors="replace").splitlines()[-50:]),flush=True)
    require(not bad,"STOP_SAFE_V30A_PHASE_FAILED "+stage)

def pack(path):
    tmp=Path(str(path)+".tmp"); require(not path.exists() and not tmp.exists(),"Archive exists")
    with tarfile.open(tmp,"w:gz") as t:
        for d in (OUT,LOG):
            if d.exists(): t.add(d,arcname=str(d.relative_to(ROOT)),filter=lambda i:None if i.name.endswith((".pth",".tmp")) else i)
    with tarfile.open(tmp,"r:gz") as t:
        if path==ARCHIVE: require(str((OUT/"report.json").relative_to(ROOT)) in t.getnames(),"Archive missing report")
    tmp.rename(path)

def run():
    historical(); self_test()
    require(torch.cuda.is_available() and torch.cuda.device_count()==4,"Expected four GPUs")
    require(not any(p.exists() for p in (OUT,LOG,ARCHIVE,Path(str(ARCHIVE)+".tmp"))),"Existing output; preserve it")
    LOG.mkdir(parents=True)
    try:
        prepare(SimpleNamespace(out=OUT))
        smoke(SimpleNamespace(out=OUT,device=1))
        phase("train"); lock_training(SimpleNamespace(out=OUT)); phase("replay"); merge(SimpleNamespace(out=OUT))
        pack(ARCHIVE); print("V30A_ARCHIVE_CHECK_PASS",ARCHIVE,flush=True)
    except Exception:
        import time
        p=ROOT/("TEXT_v30a_failed_"+time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid())+".tar.gz")
        try: pack(p); print("Failure archive",p,flush=True)
        except Exception as e: print("Failure archive error",e,flush=True)
        raise

def main():
    os.chdir(ROOT)
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test"); sub.add_parser("run")
    for mode in ("train","replay"):
        q=sub.add_parser(mode); q.add_argument("--out",required=True); q.add_argument("--job",choices=JOBS,required=True); q.add_argument("--device",type=int,required=True)
    a=p.parse_args()
    if a.mode=="self-test": self_test()
    elif a.mode=="run": run()
    elif a.mode=="train": train(a)
    else: replay(a)
if __name__=="__main__": main()

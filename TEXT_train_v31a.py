"""V31A: train GER+PBR from paired initialization; original MOSI Train/Valid only.
Replace the two EACA attention updates with normalized global explanation pooling.
No Q/K parameters, no new trainable parameters, no Test access.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse,csv,gc,sys,subprocess,tarfile,tempfile,time
from pathlib import Path
from types import SimpleNamespace
from contextlib import nullcontext
import numpy as np
import torch
from torch import nn
from model.module_layer import Attention,PreNormAttention
import TEXT_eval_v281 as anchor
import TEXT_train_v28 as prev
from TEXT_train_v28 import (v15,det,strict,tr,dual,pbr,aggregate,source,
    seed_all,sha256,MetricsTop,get_scheduler,require,read,atomic,bind,criteria,choices,load_train_valid)

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"audit_outputs/v31a_mosi_global_residual"
LOG=ROOT/"audit_logs/v31a"
ARCHIVE=ROOT/"TEXT_v31a_mosi_global_residual_results.tar.gz"
PROTOCOL="V31A original MOSI Train/Valid; GER+PBR vs locked Shared+PBR; no Test"
SEEDS=prev.SEEDS
JOBS={"ger_pbr"+str(s):dict(model="ger_pbr",seed=s,ref="s18a" if s==18 else "s"+str(s)) for s in SEEDS}
RULES=prev.RULES
EPOCHS=prev.EPOCHS
REMOVED=263168
PARAMS=v15.PARAMS-REMOVED
SPEC=dict(pool="mean of all 51 normalized explanation V positions including summary and padding",
    location="only two EACA blocks; before first residual; FFN unchanged",
    dropout="linear on one pooled vector; broadcast then original output dropout on 51 positions",
    removed="norm_q,norm_k,fn.to_q,fn.to_k in each EACA block",
    parameters=PARAMS,removed_parameters=REMOVED,loss=pbr.LOSS,pbr_lambda=1.,pbr_cap=.25,
    neutral_penalty=0.,aggregation="full batch mean",selection=prev.SELECTION,
    primary="mae",replay="eval/no_grad, keep trainable flags",
    benchmark="same GPU, full Valid pass including transfer and metrics; one warmup, three timed passes; sequential, not interleaved",
    donor="group-sorted cyclic shift floor(n/2); both explanations same donor",
    gate=dict(min_mae_gain=.005,min_positive_seeds=2,all_other_seven_nondecrease=True,
        simplification_max_mae_loss=.002,matched_gain_fraction=.8,auto_test_release=False))
PINS={
 "audit_outputs/v30a_mosi_eaca_pbr_factorial/report.json":"b6c1ec605f5439bf4ed87fd0b50cabf95670b32093eaa2f8612d228bde40ed05",
 "audit_outputs/v30b_explanation_compression/report.json":"89715599d6acef0da77c0f58e2282422fbfb6f059fc30041c791ce3c2695bc5c",
 "audit_outputs/v30c_gradient_audit/report.json":"07eb46950d09c9f30dbbc3c20dd5ebb8a2abcb1d0162f7ca17182ede5befb81d"}
HELPER_BLOB="59754731d53ee650336284f83cb1beb5912c0647"
LIMITS=[
 "Single prespecified structural candidate, not a search over pooling or loss settings.",
 "Original Valid and Test have been repeatedly inspected; later evaluation would be retrospective.",
 "Historical Shared+PBR is the paired comparator; retained tensors start from exact V172 initialization.",
 "The native output dropout still operates on 51 positions; no claim of identical training dynamics.",
 "All 51 normalized encoded positions included; no explicit padding removal or frame-level alignment.",
 "Mean pooling is an approximation to near-uniform attention, not a general equivalence to attention.",
 "Only two cross attention blocks lose Q/K; BERT, real residual, FFN, TA, MoE and head retained.",
 "Benchmark is full Valid inference including data transfer and metrics; three sequential repeats, not isolated FLOPs or training speed comparison. GPU contention and thermal state can affect timing.",
 "Matched/donor performance gap is a diagnostic, not direct information retention or semantic correctness.",
 "Conditional video bootstrap fixes seeds; only ten Valid videos. No statistical equivalence guarantee.",
 "No Test scoring, no automatic promotion, no MOSEI. Trusted pickle deserializes container."
]

class GlobalExplanationUpdate(nn.Module):
    def __init__(self,pre):
        super().__init__()
        require(isinstance(pre,PreNormAttention) and isinstance(pre.fn,Attention),"Unexpected attention type")
        require(isinstance(pre.fn.to_out,nn.Sequential) and len(pre.fn.to_out)==2
                and isinstance(pre.fn.to_out[0],nn.Linear) and isinstance(pre.fn.to_out[1],nn.Dropout),"Unexpected output projection")
        # Reuse exactly the original retained modules and parameter names.
        self.norm_v=pre.norm_v
        self.fn=nn.Module()
        self.fn.to_v=pre.fn.to_v
        self.fn.to_out=pre.fn.to_out
    def forward(self,q,k,v,**kwargs):
        require(q.ndim==3 and q.shape[1:]==(51,128) and k.shape==v.shape==q.shape,"GER shape mismatch")
        u=self.fn.to_out[0](self.fn.to_v(self.norm_v(v).mean(1,keepdim=True)))
        # Materialize before dropout to retain original independent per-position masks.
        return self.fn.to_out[1](u.expand(-1,q.shape[1],-1).contiguous())

def replace_attention(model):
    old={n:p for n,p in model.named_parameters()}
    old_state=model.state_dict(keep_vars=True)
    expected=set()
    for name in ("corss_fusion_audio","corss_fusion_visual"):
        layers=getattr(model,name).CrossTransformerEncoder.layers
        require(len(layers)==1,"Unexpected EACA depth")
        pre=layers[0][0]
        prefix=name+".CrossTransformerEncoder.layers.0.0."
        expected.update(n for n in old if n.startswith(tuple(prefix+x for x in ("norm_q.","norm_k.","fn.to_q.","fn.to_k."))))
        layers[0][0]=GlobalExplanationUpdate(pre)
    new=dict(model.named_parameters()); now=model.state_dict(keep_vars=True)
    removed={n:old[n].numel() for n in sorted(set(old)-set(new))}
    require(set(removed)==expected and len(removed)==12 and sum(removed.values())==REMOVED,"Removed parameter set")
    require(set(old_state)-set(now)==expected and set(now)<=set(old_state),"State removal mismatch")
    require(all(old[n] is p for n,p in new.items()) and all(old_state[n] is x for n,x in now.items()),"Retained tensor identity changed")
    require(sum(p.numel() for p in model.parameters() if p.requires_grad)==PARAMS,"GER parameter count")
    return removed

def historical():
    require(subprocess.check_output(["git","hash-object",str(ROOT/"TEXT_eval_v281.py")],text=True).strip()==HELPER_BLOB,"Helper changed")
    for name,h in PINS.items():
        path=ROOT/name; require(sha256(path)==h,"Historical report changed "+name)
        r=read(path); require(r["status"]=="complete" and r["original_test_release"] is False and r["v28_pins"]==anchor.PINS,"Historical binding")
    require(pbr.CAP==SPEC["pbr_cap"] and pbr.LAMBDA==SPEC["pbr_lambda"],"PBR changed")
    return anchor.check()

def expected_manifest():
    old=historical()
    return dict(old,protocol=PROTOCOL,jobs=JOBS,spec=SPEC,limitations=LIMITS,
        v28_pins=anchor.PINS,mechanism_pins=PINS,script_sha256=sha256(Path(__file__)))

def build(l,j,ma):
    s=JOBS[j]["seed"]
    model,opt,base_init=prev.build(l,"shared_pbr"+str(s),ma)
    del opt
    removed=replace_attention(model)
    opt,gp=v15.make_optimizer(model,"v34a")
    require(gp==dict(bert=base_init["group_params"]["bert"],other=base_init["group_params"]["other"]-REMOVED),"Optimizer count")
    rng=det.rng_state(ma.device_obj)
    require(rng==base_init["rng"],"Replacement consumed RNG")
    init=dict(baseline=base_init,full_state=det.full_state(model),rng=rng,group_params=gp,removed=removed)
    require(init["full_state"]["bert"]==base_init["full_state"]["bert"],"BERT initialization changed")
    return model,opt,init

def validate_init(init,ref):
    require(init["baseline"]==ref and init["rng"]==ref["rng"]
        and init["full_state"]["bert"]==ref["full_state"]["bert"]
        and len(init["removed"])==12 and sum(init["removed"].values())==REMOVED
        and init["group_params"]==dict(bert=ref["group_params"]["bert"],other=ref["group_params"]["other"]-REMOVED),"Initialization mismatch")

def prepare(a):
    l=expected_manifest(); out=Path(a.out); out.mkdir(parents=True,exist_ok=False); (out/"jobs").mkdir()
    atomic(out/"locked_manifest.json",l); get_lock(out)
    print("V31A_PREPARE_COMPLETE",flush=True)

def get_lock(out):
    l=read(Path(out)/"locked_manifest.json")
    require(l==expected_manifest(),"Manifest mismatch")
    return l

def loss_name(j): return SPEC["loss"]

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
    init=read(d/"initial.json"); validate_init(init,read(ref/"initial.json"))
    require(cfg["group_params"]==init["group_params"],"Optimizer groups changed")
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
    print("V31A_TRAINING_LOCK_COMPLETE",flush=True)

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

def train(a):
    out=Path(a.out); l=get_lock(out); j=a.job; d=out/"jobs"/j
    sm=read(out/"smoke.json"); require(sm["status"]=="pass" and sm["manifest_sha256"]==sha256(out/"locked_manifest.json") and set(sm["results"])=={"ger_pbr18"},"Smoke missing")
    ma,env,data=setup(l,j,a.device); x,y,v,vy,vi,vg,_=data
    model,opt,init=build(l,j,ma); sch=get_scheduler(opt,SimpleNamespace(n_epochs=EPOCHS)); d.mkdir(exist_ok=False)
    cfg=dict(protocol=PROTOCOL,job=j,**JOBS[j],manifest_sha256=sha256(out/"locked_manifest.json"),
        epochs=EPOCHS,batch_size=v15.BATCH,loss=loss_name(j),strict=True,group_params=init["group_params"],spec=SPEC)
    atomic(d/"config.json",cfg); atomic(d/"initial.json",init); atomic(d/"environment.json",env)
    best={}; preds=[]
    with nullcontext():
        for e in range(1,EPOCHS+1):
            torch.cuda.synchronize(ma.device_obj); start=time.perf_counter()
            bl,ol=v15.check_lr(opt,"v34a")
            loss,mse,pen=pbr.train_epoch(model,opt,x,y,ma,e)
            torch.cuda.synchronize(ma.device_obj); train_seconds=time.perf_counter()-start
            m,p=evaluate(model,v,vy,ma); preds.append(p.copy())
            det.append(d/"history.jsonl",dict(epoch=e,bert_lr=bl,other_lr=ol,train_loss=loss,train_mse=mse,train_pbr=pen,
                train_seconds=train_seconds,metrics=m,valid_sha256=det.array_hash(p),full_state=det.full_state(model),rng=det.rng_state(ma.device_obj)))
            for k,c in criteria(m).items():
                if k not in best or c<best[k]["criterion"] or (k=="has0" and c==best[k]["criterion"]):
                    best[k]=dict(epoch=e,criterion=c,metrics=m); tr.atomic_checkpoint(d/(k+".pth"),model,e,m,cfg)
            sch.step(); atomic(d/"progress.json",dict(completed_epochs=e,best=best))
            print("V31A_EPOCH",j,e,m["MAE_exact"],m["Has0_acc_2"],m["Non0_acc_2"],loss,mse,pen,{k:b["epoch"] for k,b in best.items()},flush=True)
    np.savez_compressed(d/"valid_epochs.npz",pred=np.stack(preds),labels=vy.numpy(),ids=vi,groups=vg)
    for k,b in best.items(): b["checkpoint_sha256"]=sha256(d/(k+".pth"))
    files={n:sha256(d/n) for n in ("config.json","initial.json","environment.json","history.jsonl","valid_epochs.npz","progress.json")}
    atomic(d/"training_report.json",dict(status="complete",config=cfg,best=best,files=files))
    print("V31A_TRAIN_COMPLETE",j,flush=True)

def smoke(a):
    out=Path(a.out); l=get_lock(out); require(not (out/"smoke.json").exists(),"Smoke exists")
    j="ger_pbr18"; ma,env,data=setup(l,j,a.device); x,y,v,vy,*_=data
    model,opt,init=build(l,j,ma); model.train()
    order=np.random.default_rng(ma.seed+100001).permutation(len(y))
    b,target=tr.make_batch(x,y,order[:ma.batch_size],ma.device_obj)
    opt.zero_grad(set_to_none=True); p=model(**b).reshape(-1); loss,mse,pen=pbr.objective(p,target)
    require(torch.isfinite(loss),"Smoke loss"); loss.backward()
    for block in (model.corss_fusion_audio,model.corss_fusion_visual):
        fn=block.CrossTransformerEncoder.layers[0][0].fn
        for layer in (fn.to_v,fn.to_out[0]):
            g=layer.weight.grad
            require(g is not None and torch.isfinite(g).all() and g.abs().sum()>0,"Projection gradient absent")
    opt.step(); m,z=evaluate(model,v,vy,ma); state=det.full_state(model)
    q=dict(initial=init,loss=float(loss.detach()),mse=float(mse.detach()),pbr=float(pen.detach()),metrics=m)
    del g,layer,fn,block
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        path=Path(tmp)/"smoke.pth"; torch.save(model.state_dict(),path)
        del model,opt,b,p,loss,mse,pen; gc.collect(); torch.cuda.empty_cache()
        model,opt,init2=build(l,j,ma); del opt
        require(init2==init,"Fresh initialization differs")
        ck=torch.load(path,map_location="cpu"); model.load_state_dict(ck,strict=True); del ck
        m2,z2=evaluate(model,v,vy,ma)
        require(det.full_state(model)==state and np.array_equal(z,z2) and m==m2,"Smoke fresh checkpoint replay failed")
    q["fresh_replay_max_abs"]=0.
    atomic(out/"smoke.json",dict(status="pass",manifest_sha256=sha256(out/"locked_manifest.json"),results={j:q}))
    print("V31A_GPU_SMOKE_PASS",flush=True)

def replay(a):
    out=Path(a.out); l=get_lock(out); locked(out); j=a.job; d=out/"jobs"/j
    require(not (d/"replay.json").exists(),"Already replayed")
    r,h,z=verify(out,l,j); ma,env,data=setup(l,j,a.device); _,_,v,vy,vi,vg,_=data
    dual.paired(dict(ids=vi,groups=vg,labels=vy.numpy()),z); result={}
    for k,b in r["best"].items():
        model,opt,init=build(l,j,ma); del opt
        require(init==read(d/"initial.json"),"Replay initial mismatch")
        ck=torch.load(d/(k+".pth"),map_location="cpu")
        require(ck["config"]==r["config"] and ck["epoch"]==b["epoch"] and ck["metrics"]==b["metrics"]
            and ck["epoch_semantics"]=="actual completed epoch","Checkpoint metadata")
        model.load_state_dict(ck["state_dict"],strict=True); del ck
        require(det.full_state(model)==h[b["epoch"]-1]["full_state"],"Checkpoint state mismatch")
        model.eval()
        require(sum(p.numel() for p in model.parameters() if p.requires_grad)==PARAMS,"Trainability changed")
        with nullcontext():
            _,p=evaluate(model,v,vy,ma)
        diff=np.abs(p.astype(float)-z["pred"][b["epoch"]-1].astype(float))
        state_equal=det.full_state(model)==h[b["epoch"]-1]["full_state"]
        q=dict(epoch=b["epoch"],checkpoint_sha256=b["checkpoint_sha256"],max_abs=float(diff.max()),
            mean_abs=float(diff.mean()),state_equal=state_equal)
        print("V31A_REPLAY_DIAGNOSTIC",j,k,q,flush=True)
        require(q["max_abs"]==q["mean_abs"]==0. and state_equal,"Strict Valid replay failed")
        result[k]=q
        if k=="mae":
            audit_candidate(d,model,ma,v,vy,vi,vg,p,h[b["epoch"]-1]["full_state"])
        del model; gc.collect(); torch.cuda.empty_cache()
    audit_reference(d,JOBS[j]["seed"],a.device)
    atomic(d/"replay.json",dict(job=j,lock_sha256=sha256(out/"training_lock.json"),rules=result,
        diagnostic_sha256=sha256(d/"diagnostic.json"),diagnostic_array_sha256=sha256(d/"diagnostic.npz"),reference_sha256=sha256(d/"reference.json"),reference_array_sha256=sha256(d/"reference.npz")))
    print("V31A_REPLAY_PASS",j,flush=True)

def donor_data(x,g):
    ix=np.argsort(g,kind="stable"); p=np.empty(len(g),dtype=np.int64)
    p[ix]=np.roll(ix,len(ix)//2)
    require(np.array_equal(np.sort(p),np.arange(len(g))) and np.all(g[p]!=g),"Donor permutation")
    out=dict(x)
    for k in ("audio_clue","visual_clue"): out[k]=x[k][p]
    return out,p

def benchmark(model,x,y,ma):
    device=ma.device_obj
    _,p=evaluate(model,x,y,ma)
    times=[]; peaks=[]; increases=[]
    for _ in range(3):
        torch.cuda.synchronize(device)
        base=torch.cuda.memory_allocated(device); torch.cuda.reset_peak_memory_stats(device)
        start=time.perf_counter(); _,q=evaluate(model,x,y,ma); torch.cuda.synchronize(device)
        times.append(time.perf_counter()-start); peak=torch.cuda.max_memory_allocated(device)
        peaks.append(int(peak)); increases.append(int(peak-base))
        require(np.array_equal(p,q),"Benchmark replay differs")
    return dict(seconds=times,median_seconds=float(np.median(times)),peak_allocated_bytes=peaks,
        peak_increment_bytes=increases,device=str(torch.cuda.get_device_name(device)))

def audit_candidate(d,model,ma,x,y,ids,g,p,state):
    donor,perm=donor_data(x,g); m,q=evaluate(model,donor,y,ma)
    perf=benchmark(model,x,y,ma)
    require(det.full_state(model)==state,"Diagnostic changed state")
    np.savez_compressed(d/"diagnostic.npz",labels=y.numpy(),ids=ids,groups=g,donor_perm=perm,clean=p,donor=q)
    atomic(d/"diagnostic.json",dict(metrics=m,benchmark=perf,state_unchanged=True))

def audit_reference(d,s,gpu):
    l=anchor.check(); j="shared_pbr"+str(s)
    ma,model,state,replay=anchor.prepare_model(l,j,gpu)
    _,_,x,y,ids,g,info=load_train_valid(ma); require(info==l["splits"],"Reference split")
    donor,perm=donor_data(x,g)
    with prev.v25.patch(model,"shared"):
        m,p=evaluate(model,x,y,ma); dm,q=evaluate(model,donor,y,ma)
        perf=benchmark(model,x,y,ma)
    require(m==replay["metrics"] and det.full_state(model)==state,"Reference state/replay")
    np.savez_compressed(d/"reference.npz",labels=y.numpy(),ids=ids,groups=g,donor_perm=perm,clean=p,donor=q)
    atomic(d/"reference.json",dict(metrics=dm,benchmark=perf,fresh_replay=replay,state_unchanged=True))
    del model,x,donor; gc.collect(); torch.cuda.empty_cache()

def merge(a):
    out=Path(a.out); l=get_lock(out); locked(out); replays=replay_hashes(out)
    require(not (out/"report.json").exists(),"Already merged")
    with np.load(anchor.TRAIN/"valid_predictions.npz",allow_pickle=False) as f: hist={k:f[k] for k in f.files}
    ref={k:hist[k] for k in ("ids","groups","labels")}; y=ref["labels"]; g=ref["groups"]
    arrays={}; rows=[]; diag={}; pairs={}; timings={}
    for j,c in JOBS.items():
        s=c["seed"]; d=out/"jobs"/j
        r,h,z=verify(out,l,j); q=read(d/"replay.json")
        for file,key in (("diagnostic.json","diagnostic_sha256"),("diagnostic.npz","diagnostic_array_sha256"),("reference.json","reference_sha256"),("reference.npz","reference_array_sha256")):
            require(sha256(d/file)==q[key],"Diagnostic binding")
        for mode,file in (("ger_pbr","diagnostic"),("shared_pbr","reference")):
            with np.load(d/(file+".npz"),allow_pickle=False) as f: ar={k:f[k] for k in f.files}
            dual.paired(ref,ar)
            report=read(d/(file+".json")); require(report["state_unchanged"] is True and v15.both_metrics(ar["donor"],y)==report["metrics"],"Donor metric binding")
            expected=z["pred"][r["best"]["mae"]["epoch"]-1] if mode=="ger_pbr" else hist["shared_pbr_"+str(s)+"_mae"]
            require(np.array_equal(ar["clean"],expected),"Clean prediction binding")
            if mode=="shared_pbr": require(report["fresh_replay"]["choice"]==anchor.CHOICES["shared_pbr"+str(s)],"Reference choice")
            diag[mode,s]=ar
            timings[mode,s]=report["benchmark"]
        require(np.array_equal(diag["ger_pbr",s]["donor_perm"],diag["shared_pbr",s]["donor_perm"]),"Donor mismatch")
        for k,b in r["best"].items():
            ar=dict(ref,pred=z["pred"][b["epoch"]-1]); bind(ar,l["splits"]["valid"])
            arrays["ger_pbr",s,k]=ar
            rows.append(dict(model="ger_pbr",seed=s,rule=k,epoch=b["epoch"],**v15.both_metrics(ar["pred"],y)))
            b0=read(anchor.TRAIN/"jobs"/("shared_pbr"+str(s))/"training_report.json")["best"][k]
            ar0=dict(ref,pred=hist["shared_pbr_"+str(s)+"_"+k]); bind(ar0,l["splits"]["valid"])
            require(v15.both_metrics(ar0["pred"],y)==b0["metrics"],"Historical metrics changed")
            arrays["shared_pbr",s,k]=ar0
            rows.append(dict(model="shared_pbr",seed=s,rule=k,epoch=b0["epoch"],**b0["metrics"]))
    names=("shared_pbr","ger_pbr"); stats={}; contrasts={}; errors={}
    for m in names:
        stats[m]={}; errors[m]={}
        for k in RULES:
            rr=[q for q in rows if q["model"]==m and q["rule"]==k]
            stats[m][k]={n:dict(mean=float(np.mean([q[n] for q in rr])),sd=float(np.std([q[n] for q in rr],ddof=1))) for n in v15.both_metrics(arrays[m,SEEDS[0],k]["pred"],y)}
            ps=np.stack([arrays[m,s,k]["pred"].astype(float) for s in SEEDS]); mag=np.abs(np.abs(ps)-np.abs(y)); extra=np.abs(ps-y)-mag
            masks=dict(weak=(np.abs(y)<=.5)&(y!=0),negative=y<0,positive=y>0,neutral=y==0,
                       medium=(np.abs(y)>.5)&(np.abs(y)<2),strong=np.abs(y)>=2)
            errors[m][k]=dict(magnitude=float(mag.mean()),extra_polarity=float(extra.mean()),groups={
                n:dict(n=int(mask.sum()),mae=float(np.abs(ps[:,mask]-y[mask]).mean()),
                    has0_acc=float(((ps[:,mask]>=0)==(y[mask]>=0)).mean())) for n,mask in masks.items() if mask.any()})
    for k in RULES:
        pp=[(arrays["shared_pbr",s,k],arrays["ger_pbr",s,k]) for s in SEEDS]
        ds=[np.abs(a["pred"].astype(float)-y)-np.abs(b["pred"].astype(float)-y) for a,b in pp]
        cc=[dual.contrast(a,b) for a,b in pp]
        contrasts[k]=aggregate.aggregate(ds,cc,g)
        contrasts[k]["by_seed"]={str(s):float(d.mean()) for s,d in zip(SEEDS,ds)}
    match={}
    for m in names:
        ds=[np.abs(diag[m,s]["donor"].astype(float)-y)-np.abs(diag[m,s]["clean"].astype(float)-y) for s in SEEDS]
        match[m]=dict(mean=float(np.mean(ds)),per_seed=[float(d.mean()) for d in ds],conditional_video_ci=v15.v7.interval(np.stack(ds).mean(0),g))
    gain=stats["shared_pbr"]["mae"]["MAE_exact"]["mean"]-stats["ger_pbr"]["mae"]["MAE_exact"]["mean"]
    wins=sum(d>0 for d in contrasts["mae"]["by_seed"].values())
    metric_gains={k:stats["ger_pbr"]["mae"][k]["mean"]-stats["shared_pbr"]["mae"][k]["mean"] for k in prev.METRICS}
    checks=dict(mae=bool(gain>=.005),seeds=bool(wins>=2),**{k:bool(x>=0.) for k,x in metric_gains.items()},
        matched_explanation=bool(match["shared_pbr"]["mean"]>0 and match["ger_pbr"]["mean"]>=.8*match["shared_pbr"]["mean"]))
    speed={str(s):dict(shared=timings["shared_pbr",s],ger=timings["ger_pbr",s],
        speed_ratio=timings["shared_pbr",s]["median_seconds"]/timings["ger_pbr",s]["median_seconds"]) for s in SEEDS}
    simplified=bool(gain>=-.002 and all(metric_gains[k]>=0 for k in prev.METRICS[:4]) and checks["matched_explanation"])
    with (out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    np.savez_compressed(out/"valid_predictions.npz",**ref,**{m+"_"+str(s)+"_"+k:a["pred"] for (m,s,k),a in arrays.items()},
        **{m+"_"+str(s)+"_donor":diag[m,s]["donor"] for m in names for s in SEEDS})
    atomic(out/"report.json",dict(status="complete",protocol=PROTOCOL,spec=SPEC,limitations=LIMITS,
        v28_pins=anchor.PINS,mechanism_pins=PINS,manifest_sha256=sha256(out/"locked_manifest.json"),
        training_lock_sha256=sha256(out/"training_lock.json"),replays=replays,primary_rule="mae",secondary_rule="has0",
        rows=rows,three_seed_stats=stats,contrasts=contrasts,error_decomposition=errors,matched_explanation=match,
        benchmark=speed,parameters=dict(shared=v15.PARAMS,ger=PARAMS,removed=REMOVED),
        screen=dict(passed=all(checks.values()),checks=checks,mae_gain=gain,positive_seeds=wins,
            other_metric_gains=metric_gains,simplification_eligible=simplified,auto_test_release=False),
        valid_predictions_sha256=sha256(out/"valid_predictions.npz"),original_test_release=False))
    print("V31A_SCREEN",checks,"gain",gain,"simplification_eligible",simplified,flush=True)
    print("V31A_COMPLETE",flush=True)

def self_test():
    prev.self_test(); torch.manual_seed(310018)
    pre=PreNormAttention(128,Attention(128,heads=8,dim_head=64,dropout=.1))
    ger=GlobalExplanationUpdate(pre)
    q=torch.randn(2,51,128); k=torch.randn_like(q); v=torch.randn_like(q)
    for training in (False,True):
        pre.train(training); ger.train(training)
        with torch.no_grad():
            state=torch.get_rng_state()
            ref=pre.fn(pre.norm_q(q),pre.norm_k(k),pre.norm_v(v).mean(1,keepdim=True).expand_as(v))
            after=torch.get_rng_state()
            torch.set_rng_state(state); out=ger(q,k,v)
            require(torch.allclose(out,ref,atol=1e-5,rtol=1e-5) and torch.equal(torch.get_rng_state(),after),"Uniform value / dropout parity")
    ger.train(); out=ger(q,k,v); out.square().mean().backward()
    require(all(p.grad is not None and torch.isfinite(p.grad).all() for p in ger.parameters()),"GER gradient missing")
    require(not any("to_q" in n or "to_k" in n or "norm_q" in n or "norm_k" in n for n,_ in ger.named_parameters()),"Q/K retained")
    print("V31A_CPU_SELF_TEST_PASS",flush=True)

def phase(stage,gpus):
    jobs=list(JOBS)
    for start in range(0,len(jobs),len(gpus)):
        ps=[]
        for j,gpu in zip(jobs[start:start+len(gpus)],gpus):
            path=LOG/(stage+"_"+j+".log")
            with path.open("w") as f:
                p=subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),stage,"--out",str(OUT),"--job",j,"--device",str(gpu)],stdout=f,stderr=subprocess.STDOUT)
            ps.append((p,path)); print("START",stage,j,"GPU",gpu,flush=True)
        bad=[]
        for p,path in ps:
            if p.wait()!=0: bad.append(path)
        for path in bad: print("FAILED",path,"\n"+"\n".join(path.read_text(errors="replace").splitlines()[-60:]),flush=True)
        require(not bad,"STOP_SAFE_V31A_PHASE_FAILED "+stage)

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
    historical(); self_test()
    require(torch.cuda.is_available() and len(gpus)>0 and len(set(gpus))==len(gpus) and all(0<=i<torch.cuda.device_count() for i in gpus),"Invalid GPU list")
    require(not any(p.exists() for p in (OUT,LOG,ARCHIVE,Path(str(ARCHIVE)+".tmp"))),"Existing output; preserve it")
    LOG.mkdir(parents=True)
    try:
        prepare(SimpleNamespace(out=OUT))
        smoke(SimpleNamespace(out=OUT,device=gpus[0])); gc.collect(); torch.cuda.empty_cache()
        phase("train",gpus); lock_training(SimpleNamespace(out=OUT)); phase("replay",gpus); merge(SimpleNamespace(out=OUT))
        pack(ARCHIVE); print("V31A_ARCHIVE_CHECK_PASS",ARCHIVE,flush=True)
    except Exception:
        p=ROOT/("TEXT_v31a_failed_"+time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid())+".tar.gz")
        try: pack(p); print("Failure archive",p,flush=True)
        except Exception as e: print("Failure archive error",e,flush=True)
        raise

def main():
    os.chdir(ROOT)
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test")
    q=sub.add_parser("run"); q.add_argument("--gpus",default="1,2,3")
    for mode in ("train","replay"):
        q=sub.add_parser(mode); q.add_argument("--out",required=True); q.add_argument("--job",choices=JOBS,required=True); q.add_argument("--device",type=int,required=True)
    a=p.parse_args()
    if a.mode=="self-test": self_test()
    elif a.mode=="run": run([int(x) for x in a.gpus.split(",")])
    elif a.mode=="train": train(a)
    else: replay(a)
if __name__=="__main__": main()

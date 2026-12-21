"""V55: progressive text-anchored MoE routing.
First layer uses native pre-fusion text. Layers 2/3 route from original
text plus accumulated updates in the joint text slots before that layer.
Full native joint attention; paired Shared+PBR D/E seed18, no original Valid/Test.
"""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"
import argparse,csv,gc,sys,subprocess,tarfile,time,tempfile
from contextlib import contextmanager
from types import MethodType
from pathlib import Path
import numpy as np
import torch
import TEXT_probe_v38a as prev
import TEXT_train_v27 as old
from TEXT_train_v27 import (v25,v15,dual,tr,det,strict,seed_all,sha256,
    metric_dict,MetricsTop,require,read,atomic)

ROOT=Path(__file__).resolve().parent
def locations(tag):
    global OUT,LOG,ARCHIVE,TAG
    require(tag.isascii() and tag.replace("_","").isalnum(),"Invalid run name")
    TAG=tag; OUT=ROOT/"audit_outputs"/("v55_"+tag)
    LOG=ROOT/"audit_logs"/("v55_"+tag)
    ARCHIVE=ROOT/("TEXT_v55_"+tag+"_results.tar.gz")
PRIOR=prev.PRIOR
HEAD=prev.HEAD
FOLDS=prev.FOLDS
SEEDS={"s18a":18}
JOBS={j:dict(fold=f,ref=s,seed=SEEDS[s]) for j,(f,s) in prev.JOBS.items() if s in SEEDS}
EPOCHS=old.EPOCHS
NATIVE_CAP=1.
PREV_SHA="ed7944511f670178f5f8b5642dc4a48bbc3478797ee20afcc2ab6f69a05a0d96"
N_TEXT=51
N_TOKENS=153

METRICS=("MAE_exact","Corr","Mult_acc_7","Mult_acc_5")+old.BINARY+("Has0_F1_standard_weighted","Non0_F1_standard_weighted")
MODES=("base","shared","base_pbr","shared_pbr","v55")
SPEC=dict(protocol="V55 progressive text-anchored MoE routing; Seed18 only",
    query="exact V25 shared tail in both EACA branches",
    route="layer0 native text; layer1/2 original text + (current joint text slots - joint input text slots), before current attention; native router mean pooling, no detach; train AND eval",
    joint_attention="all three native full attention layers; no V54 mask",
    layer_depth=3, token_layout=[51,51,51],
    loss=old.LOSS,lambda_pbr=1.,pbr_cap=.25,capacity=1.,top_k=3,num_experts=5,
    epochs=EPOCHS,batch_size=64,parameters=v15.PARAMS,jobs=JOBS,
    audit="native exact replay; compare frozen routing and scores; first route/weights identical, later routes reproducible; no performance gate on frozen weights",
    selection="earliest exact minimum Selection MAE; lock two jobs then exact replay before Outer",
    gate=dict(selection_futility_both_fold_loss=.01,outer_mae_gain=.003,each_fold_mae_gain_strict=True,selection_mean_mae_gain_min=0.,
       better_base_shared_base_pbr_mae=True,other_seven_and_standard_f1_nondecrease=True,
       binary_strict=True),
    original_valid_access=False,original_test_access=False)
LIMITS=[
    "V12 used static pre-fusion equal-modal/text-anchor/discrepancy router inputs; V39 changed training capacity, not router inputs. V55 changes the later routers to use previous joint layer updates, not just another static blend.",
    "Anchor removes the initial joint positional embedding contribution from the route input; the learned updates are NOT guaranteed noise-free or independent new evidence. Native first routing input is bit-identical. Full later joint attention and original expert dispatch unchanged.",
    "No additional parameters, route coefficients, detach, new objectives, or capacity sweeps. All historical initialization/training protocol and inference routing retained.",
    "V54 tested directional fusion and is not included. Both shared EACA branches and PBR retained.",
    "D/E are repeatedly inspected Train-derived folds, with overlapping fit sets. No original Valid or Test scoring or automatic promotion.",
    "Frozen replay diagnoses mechanism and potential distribution shift, not retrained performance."
]

def context():
    require(sha256(ROOT/"TEXT_probe_v38a.py")==PREV_SHA,"V38A dependency changed")
    return prev.context()

def preserve_check():
    prev.preserve_check()

def reference(job):
    return prev.reference(job,context())

def manifest_record():
    h=context()
    refs={j:prev.reference(j,h)[3] for j in JOBS}
    require(not set(refs["D_s18a"]["fold"]["groups"]["outer"])&set(refs["E_s18a"]["fold"]["groups"]["outer"]),"Outer overlap")
    return dict(spec=SPEC,limitations=LIMITS,refs=refs,head=HEAD,script_sha256=sha256(__file__),
        previous_script_sha256=PREV_SHA,v28_weights=prev.V28_WEIGHTS)

def get_lock():
    l=read(OUT/"locked_manifest.json")
    require(l["head"]==HEAD and l["spec"]==SPEC and l["script_sha256"]==sha256(__file__) and l["previous_script_sha256"]==PREV_SHA,"Manifest changed")
    return l

def setup(job,gpu):
    l,d,r,meta=reference(job)
    require(meta==get_lock()["refs"][job],"Reference changed")
    c=JOBS[job]
    ma,full,ix,env=old.setup(l,c["ref"],gpu)
    require(ma.seed==c["seed"] and ma.batch_size==64 and old.FOLD==c["fold"],"Setup protocol")
    return l,ma,full,ix,env

def layers(model):
    found={n:m for n,m in model.named_modules() if isinstance(m,tr.Sample_SparseMoE)}
    require(found and all(m.num_experts==5 and m.top_k==3 for m in found.values()),"Unexpected MoE architecture")
    return found

def progressive_input(anchor, current, initial, layer):
    # Anchor in native route coordinate system, adding only previous layers' updates.
    return anchor if layer==0 else anchor+(current-initial)

def joint_encoder(model):
    enc=model.text_router_moe_trans.encoder
    require(len(enc.layers)==3 and all(len(l)==2 and hasattr(l[1].fn,"router") for l in enc.layers),"Joint MoE structure changed")
    return enc

@contextmanager
def progressive_routing(model,stats=None,inspect=False):
    if stats is None:stats={}
    stats.update(calls=0,rows=0,checked=0,delta_sum=[0.,0.,0.])
    enc=joint_encoder(model);saved=enc.forward
    # Match native forward exactly except the input to later expert routers.
    def forward(self,router_input,x):
        require(router_input.ndim==3 and tuple(router_input.shape[1:])==(N_TEXT,128)
                and tuple(x.shape)==(len(router_input),N_TOKENS,128),"Joint/router input shape")
        initial=x[:,:N_TEXT,:]
        stats["calls"]+=1;stats["rows"]+=len(x)
        for i,(attn,ff) in enumerate(self.layers):
            route=progressive_input(router_input,x[:,:N_TEXT,:],initial,i)
            if inspect:
                require(torch.isfinite(route).all().item(),"Nonfinite progressive router input")
                if i==0:require(route is router_input,"First layer route changed")
                stats["delta_sum"][i]+=float((route-router_input).detach().abs().mean((1,2)).sum().cpu())
            x=attn(x,x,x)+x
            x=ff(route,x)+x
        if inspect:stats["checked"]+=1
        return x
    enc.forward=MethodType(forward,enc)
    try:
        yield
    finally:
        enc.forward=saved

def verify_coverage(stats,n,batch,inspect=False):
    calls=int(np.ceil(n/batch))
    require(stats["calls"]==calls and stats["rows"]==n and (not inspect or stats["checked"]==calls),"Progressive routing coverage")

@contextmanager
def collect_router(model,observed):
    observed.update({i:[] for i in range(3)});handles=[]
    for i,layer in enumerate(joint_encoder(model).layers):
        def hook(mod,args,output,key=i):
            weights,idx=output
            require(weights.ndim==2 and weights.shape[1]==5 and tuple(idx.shape)==(len(weights),3),"Router output shape")
            observed[key].append((weights.detach().cpu().numpy().copy(),idx.detach().cpu().numpy().copy()))
        handles.append(layer[1].fn.router.register_forward_hook(hook))
    try:
        yield
    finally:
        for h in handles:h.remove()

def router_difference(native,candidate,n):
    rows=[]
    for i in range(3):
        a,b=native[i],candidate[i]
        require(len(a)==len(b) and len(a)>0,"Routing observation coverage")
        w,ix=[np.concatenate([t[j] for t in a]) for j in range(2)]
        q,iy=[np.concatenate([t[j] for t in b]) for j in range(2)]
        require(w.shape==q.shape==(n,5) and ix.shape==iy.shape==(n,3),"Routing comparison shape")
        require(np.isfinite(w).all() and np.isfinite(q).all(),"Nonfinite router weights")
        if i==0:require(np.array_equal(w,q) and np.array_equal(ix,iy),"First-layer native routing mismatch")
        rows.append(dict(layer=i+1,changed_topk_set_fraction=float(np.mean(np.any(np.sort(ix,axis=1)!=np.sort(iy,axis=1),axis=1))),
                         changed_order_fraction=float(np.mean(np.any(ix!=iy,axis=1))),mean_abs_weight_change=float(abs(w-q).mean())))
    return rows

def train_epoch(model,opt,data,y,ma,e):
    model.train();order=np.random.default_rng(ma.seed+100000+e).permutation(len(y))
    total=np.zeros(3,dtype=np.float64);stats={}
    with progressive_routing(model,stats):
        for start in range(0,len(order),ma.batch_size):
            ix=order[start:start+ma.batch_size];b,target=tr.make_batch(data,y,ix,ma.device_obj)
            opt.zero_grad(set_to_none=True);p=model(**b).reshape(-1)
            loss,mse,pen=old.objective(p,target)
            require(all(bool(torch.isfinite(x)) for x in (loss,mse,pen)),"Nonfinite objective")
            loss.backward();opt.step()
            total+=np.array([float(x.detach()) for x in (loss,mse,pen)])*len(ix)
    verify_coverage(stats,len(y),ma.batch_size)
    return (*(total/len(y)).tolist(),stats["calls"])

def candidate_eval(model,x,y,ma,metric,inspect=False):
    stats={}
    with progressive_routing(model,stats,inspect=inspect):
        mm,p,g=tr.evaluate(model,x,y,ma,metric)
    verify_coverage(stats,len(y),ma.batch_size,inspect)
    return mm,p,g

@contextmanager
def verify_queries(model):
    # Validate the exact inputs to both Q projections against their LayerNorm outputs.
    hs=[]; observed=set(); saved={}
    for name,block in (("audio",model.corss_fusion_audio),("visual",model.corss_fusion_visual)):
        pre=block.CrossTransformerEncoder.layers[0][0]
        def capture(mod,args,out,key=name):
            saved[key]=out.detach()
        def check(mod,args,key=name):
            raw=saved[key]; actual=args[0].detach()
            require(raw.ndim==3 and raw.shape[1]==51,"Query shape")
            expected=torch.cat((raw[:,:1],raw[:,1:].mean(1,keepdim=True).expand(-1,50,-1)),dim=1)
            require(torch.equal(actual,expected),"Incorrect "+key+" query path")
            observed.add(key)
        hs += [pre.norm_q.register_forward_hook(capture),pre.fn.to_q.register_forward_pre_hook(check)]
    try:
        yield
        require(observed=={"audio","visual"},"Query paths not both exercised")
    finally:
        for h in hs: h.remove()

def audit(job,gpu):
    l,ma,full,ix,_=setup(job,gpu); _,d,r,_=reference(job); ref=JOBS[job]["ref"]
    b=r["best"]["single"]; h=det.lines(d/"epoch_trace.jsonl")
    model=v25.load_weights(l,ref,ma,d,r,h,"single").requires_grad_(True)
    require(sum(p.numel() for p in model.parameters() if p.requires_grad)==v15.PARAMS,"Trainability")
    x,y,i,g=v15.subset(*full,ix["selection"]); z=dual.load_npz(d/"selection_epochs.npz")
    dual.paired(z,dict(ids=i,labels=y.numpy(),groups=g))
    metric=MetricsTop().getMetics("mosi")
    expected=z["pred"][b["epoch"]-1]
    native_routes={}
    with old.patch(model,"shared_pbr"),collect_router(model,native_routes):
        _,p,_=tr.evaluate(model,x,y,ma,metric)
    max_abs=float(np.abs(p.astype(float)-expected).max())
    print("V55_NATIVE_REPLAY",job,"epoch",b["epoch"],"max_abs",max_abs,flush=True)
    require(np.array_equal(p,expected),"Historical native replay failed")
    stats={};updated_routes={}
    with old.patch(model,"shared_pbr"),verify_queries(model):
        with progressive_routing(model,stats,inspect=True),collect_router(model,updated_routes):
            _,cand,_=tr.evaluate(model,x,y,ma,metric)
        verify_coverage(stats,len(y),ma.batch_size,True)
        route_diff=router_difference(native_routes,updated_routes,len(y))
        route_delta=[float(v/len(y)) for v in stats["delta_sum"]]
        require(route_delta[0]==0. and all(np.isfinite(route_delta)),"Route delta check")
        _,repeat,_=candidate_eval(model,x,y,ma,metric)
        _,again,_=tr.evaluate(model,x,y,ma,metric)

    require(np.array_equal(cand,repeat) and np.array_equal(again,expected) and det.full_state(model)==h[b["epoch"]-1]["full_state"],
        "Progressive routing repeat/removal or native replay mismatch")

    path=OUT/"audit"/(job+".npz"); require(not path.exists(),"Existing audit"); np.savez_compressed(path,ids=i,groups=g,labels=y.numpy(),native=p,v55=cand)
    require(np.isfinite(cand).all(),"Nonfinite candidate")
    atomic(path.with_suffix(".json"),dict(job=job,manifest_sha256=sha256(OUT/"locked_manifest.json"),state_unchanged=True,
        native_max_abs=0.,candidate_sha256=sha256(path),native_mae=float(np.abs(y.numpy()-p.astype(float)).mean()),
        candidate_frozen_mae=float(np.abs(y.numpy()-cand.astype(float)).mean()),query_paths_verified=True,progressive_route_verified=True,route_change=route_diff,mean_abs_route_delta=route_delta,candidate_repeat_max_abs=0.))
    print("V55_AUDIT_COMPLETE",job,"candidate frozen MAE",float(np.abs(y.numpy()-cand.astype(float)).mean()),flush=True)

def audit_record():
    get_lock(); records={}
    for j in JOBS:
        path=OUT/"audit"/(j+".json"); q=read(path)
        require(q["job"]==j and q["manifest_sha256"]==sha256(OUT/"locked_manifest.json") and q["state_unchanged"]
            and q["native_max_abs"]==0. and q["query_paths_verified"] and q["progressive_route_verified"] and q["candidate_repeat_max_abs"]==0. and q["candidate_sha256"]==sha256(path.with_suffix(".npz")),"Audit binding")
        records[j]=sha256(path)
    # This gate validates execution only. A frozen candidate may need re-training.
    return dict(passed=True,jobs=records,manifest_sha256=sha256(OUT/"locked_manifest.json"))

def gate_audit():
    require(read(OUT/"audit_lock.json")==audit_record(),"Audit binding changed")

def smoke(job,gpu):
    gate_audit(); l,ma,full,ix,_=setup(job,gpu); ref=JOBS[job]["ref"]
    fit,fy,_,_=v15.subset(*full,ix["fit"]); sel,sy,_,_=v15.subset(*full,ix["selection"])
    model,opt,sch,init=v25.build(l,ref,ma); model.train()
    order=np.random.default_rng(ma.seed+100001).permutation(len(fy))[:ma.batch_size]
    b,y=tr.make_batch(fit,fy,order,ma.device_obj)
    stats={}
    with old.patch(model,"shared_pbr"),verify_queries(model):
        with progressive_routing(model,stats,inspect=True):
            opt.zero_grad(set_to_none=True); pred=model(**b).reshape(-1)
            loss,mse,pen=old.objective(pred,y)
            require(torch.isfinite(loss),"Smoke loss")
            loss.backward()
            joint=model.text_router_moe_trans.encoder.layers[0][0].fn
            checks=[joint]+[block.CrossTransformerEncoder.layers[0][0].fn for block in (model.corss_fusion_audio,model.corss_fusion_visual)]
            for fn in checks:
                for lin in (fn.to_q,fn.to_k,fn.to_v):
                    require(lin.weight.grad is not None and torch.isfinite(lin.weight.grad).all() and lin.weight.grad.abs().sum()>0,"Missing Q/K/V gradient")
            for layer in joint_encoder(model).layers:
                lin=layer[1].fn.router.topkroute_linear
                require(lin.weight.grad is not None and torch.isfinite(lin.weight.grad).all() and lin.weight.grad.abs().sum()>0,"Missing router gradient")
            opt.step()
        mm,p,_=candidate_eval(model,sel,sy,ma,MetricsTop().getMetics("mosi"),inspect=True)
    verify_coverage(stats,len(y),ma.batch_size,True)
    del joint,checks,fn,lin,layer

    value=float(loss.detach()); state=det.full_state(model)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        path=Path(tmp)/"smoke.pth"; torch.save(model.state_dict(),path)
        del model,opt,sch,b,y,loss,mse,pen,pred; gc.collect(); torch.cuda.empty_cache()
        model,opt,sch,init2=v25.build(l,ref,ma); require(init2==init,"Smoke init mismatch")
        ck=torch.load(path,map_location="cpu"); model.load_state_dict(ck,strict=True); del ck
        with old.patch(model,"shared_pbr"):
            mm2,p2,_=candidate_eval(model,sel,sy,ma,MetricsTop().getMetics("mosi"),inspect=True)
        require(mm==mm2 and np.array_equal(p,p2) and det.full_state(model)==state,"Smoke replay")
    atomic(OUT/"smoke"/(job+".json"),dict(status="pass",job=job,manifest_sha256=sha256(OUT/"locked_manifest.json"),
        audit_sha256=sha256(OUT/"audit_lock.json"),init=init,loss=value,max_abs=0.))
    print("V55_GPU_SMOKE_PASS",job,flush=True)

def train(job,gpu):
    gate_audit(); c=JOBS[job]; ref=c["ref"]; d=OUT/"jobs"/job
    sm=read(OUT/"smoke"/(job+".json")); require(sm["status"]=="pass" and sm["job"]==job and sm["manifest_sha256"]==sha256(OUT/"locked_manifest.json") and sm["audit_sha256"]==sha256(OUT/"audit_lock.json"),"Smoke binding")
    l,ma,full,ix,env=setup(job,gpu)
    fit,fy,_,fg=v15.subset(*full,ix["fit"]); sel,sy,si,sg=v15.subset(*full,ix["selection"]); del full
    model,opt,sch,init=v25.build(l,ref,ma); require(init==sm["init"],"Train init mismatch")
    d.mkdir(exist_ok=False)
    cfg=dict(job=job,**c,spec=SPEC,parameters=v15.PARAMS,manifest_sha256=sha256(OUT/"locked_manifest.json"),group_params=init["group_params"])
    for name,obj in (("config",cfg),("initial",init),("environment",env)): atomic(d/(name+".json"),obj)
    best=None; preds=[]; metric=MetricsTop().getMetics("mosi")
    with old.patch(model,"shared_pbr"):
        for e in range(1,EPOCHS+1):
            bl,ol=v15.check_lr(opt,"v34a")
            require(all(m.capacity_factor==NATIVE_CAP for m in layers(model).values()),"Training capacity changed")
            loss,mse,pen,route_calls=train_epoch(model,opt,fit,fy,ma,e)
            mm,p,_=candidate_eval(model,sel,sy,ma,metric); preds.append(p.copy())
            val=mm["MAE_exact"]
            det.append(d/"epoch_trace.jsonl",dict(epoch=e,bert_lr=bl,other_lr=ol,
                train_loss=loss,train_mse=mse,train_pbr=pen,route_calls=route_calls,capacity_factor=NATIVE_CAP,metrics=mm,
                selection_sha256=det.array_hash(p),full_state=det.full_state(model),rng=det.rng_state(ma.device_obj)))
            if best is None or val<best["criterion"]:
                best=dict(epoch=e,criterion=val,metrics=mm); tr.atomic_checkpoint(d/"single.pth",model,e,mm,cfg)
            sch.step(); atomic(d/"progress.json",dict(completed_epochs=e,best=best))
            print("V55_EPOCH",job,e,val,"route_calls",route_calls,"best",best["epoch"],flush=True)
    np.savez_compressed(d/"selection_epochs.npz",pred=np.stack(preds),labels=sy.numpy(),ids=si,groups=sg)
    best["checkpoint_sha256"]=sha256(d/"single.pth")
    files={n:sha256(d/n) for n in ("config.json","initial.json","environment.json","epoch_trace.jsonl","selection_epochs.npz","progress.json")}
    atomic(d/"training_report.json",dict(status="complete",config=cfg,best={"single":best},files=files))
    print("V55_TRAIN_COMPLETE",job,flush=True)

def verify(job):
    c=JOBS[job]; l,ref,rr,meta=reference(job); require(meta==get_lock()["refs"][job],"Reference metadata changed"); d=OUT/"jobs"/job
    r=read(d/"training_report.json"); cfg=read(d/"config.json")
    require(r["status"]=="complete" and cfg==r["config"] and cfg==dict(job=job,**c,spec=SPEC,parameters=v15.PARAMS,
        manifest_sha256=sha256(OUT/"locked_manifest.json"),group_params=read(d/"initial.json")["group_params"]),"Training config")
    require(set(r["files"])=={"config.json","initial.json","environment.json","epoch_trace.jsonl","selection_epochs.npz","progress.json"},"File set")
    for n,v in r["files"].items(): require(sha256(d/n)==v,"Artifact changed")
    require(read(d/"initial.json")==read(ref/"initial.json"),"Init mismatch")
    en,be=read(d/"environment.json"),read(ref/"environment.json")
    require(all(en[k]==be[k] for k in strict.ENV_KEYS),"Environment mismatch")
    h=det.lines(d/"epoch_trace.jsonl"); bh=det.lines(ref/"epoch_trace.jsonl")
    z=dual.load_npz(d/"selection_epochs.npz")
    require(len(h)==len(bh)==EPOCHS and [x["epoch"] for x in h]==list(range(1,EPOCHS+1)) and z["pred"].shape==(EPOCHS,l["fold"]["counts"]["selection"]),"Incomplete trajectory")
    metric=MetricsTop().getMetics("mosi")
    for row,base,p in zip(h,bh,z["pred"]):
        require(all(row[k]==base[k] for k in ("epoch","bert_lr","other_lr")) and all(np.isfinite(row[k]) and row[k]>=0 for k in ("train_loss","train_mse","train_pbr"))
            and abs(row["train_loss"]-row["train_mse"]-row["train_pbr"])<1e-5,"LR/loss mismatch")
        require(row["capacity_factor"]==NATIVE_CAP and row["route_calls"]==int(np.ceil(l["fold"]["counts"]["fit"]/64)),"Training capacity or route coverage invalid")

        dual.check_array(dict(z,pred=p),l,"selection")
        require(det.array_hash(p)==row["selection_sha256"] and metric_dict(metric,p,z["labels"])==row["metrics"],"Selection metric")
    b=r["best"]["single"]; e=int(np.argmin([x["metrics"]["MAE_exact"] for x in h]))+1
    require(b["epoch"]==e and b["criterion"]==h[e-1]["metrics"]["MAE_exact"] and b["metrics"]==h[e-1]["metrics"],"Selection")
    require(read(d/"progress.json")==dict(completed_epochs=EPOCHS,best={k:b[k] for k in ("epoch","criterion","metrics")})
        and sha256(d/"single.pth")==b["checkpoint_sha256"],"Checkpoint binding")
    return r,h,z

def lock_training():
    gate_audit(); histories={}
    for j in JOBS:
        r,h,z=verify(j); histories[j]=h
    # Both fixed jobs must verify before releasing any new Outer predictions.

    atomic(OUT/"training_lock.json",dict(manifest_sha256=sha256(OUT/"locked_manifest.json"),
        reports={j:sha256(OUT/"jobs"/j/"training_report.json") for j in JOBS}))
    print("V55_TRAINING_LOCK_COMPLETE",flush=True)

def locked():
    t=read(OUT/"training_lock.json")
    require(t["manifest_sha256"]==sha256(OUT/"locked_manifest.json") and set(t["reports"])==set(JOBS),"Training lock")
    for j,h in t["reports"].items(): require(sha256(OUT/"jobs"/j/"training_report.json")==h,"Report changed")

def release_record():
    locked(); hashes={}
    for j in JOBS:
        d=OUT/"jobs"/j; q=read(d/"replay.json"); b=read(d/"training_report.json")["best"]["single"]
        require(q["job"]==j and q["choice"]==b and q["max_abs"]==0. and q["state_unchanged"] is True and q["lock_sha256"]==sha256(OUT/"training_lock.json"),"Replay binding")
        hashes[j]=sha256(d/"replay.json")
    return dict(lock_sha256=sha256(OUT/"training_lock.json"),replays=hashes)

def score(job,gpu,outer):
    gate_audit(); locked()
    if outer: require(read(OUT/"release.json")==release_record(),"Outer release mismatch")
    d=OUT/"jobs"/job; filename="outer_report.json" if outer else "replay.json"
    require(not (d/filename).exists(),"Already scored")
    r,h,z=verify(job); l,ma,full,ix,env=setup(job,gpu)
    sel,sy,si,sg=v15.subset(*full,ix["selection"]); dual.paired(dict(ids=si,groups=sg,labels=sy.numpy()),z)
    b=r["best"]["single"]; model=v25.load_weights(l,JOBS[job]["ref"],ma,d,r,h,"single").requires_grad_(True)
    require(sum(p.numel() for p in model.parameters() if p.requires_grad)==v15.PARAMS,"Trainability")
    metric=MetricsTop().getMetics("mosi")
    with old.patch(model,"shared_pbr"):
        mm,p,_=candidate_eval(model,sel,sy,ma,metric,inspect=True)
        require(np.array_equal(p,z["pred"][b["epoch"]-1]) and mm==b["metrics"],"Strict replay")
        q=dict(job=job,choice=b,max_abs=0.,lock_sha256=sha256(OUT/"training_lock.json"),state_unchanged=True)
        if outer:
            x,y,i,g=v15.subset(*full,ix["outer"]); _,p,_=candidate_eval(model,x,y,ma,metric,inspect=True)
            ar=dict(pred=p,labels=y.numpy(),ids=i,groups=g); dual.check_array(ar,l,"outer")
            path=d/"single_outer.npz"; np.savez_compressed(path,**ar)
            q.update(metrics=v15.both_metrics(p,y.numpy()),predictions_sha256=sha256(path),release_sha256=sha256(OUT/"release.json"))
            fit,fy,fi,fg=v15.subset(*full,ix["fit"])
            _,fp,_=candidate_eval(model,fit,fy,ma,metric)
            yy=fy.numpy();nz=yy!=0
            q.update(fit_metrics=v15.both_metrics(fp,yy),fit_nonzero=int(nz.sum()),
                fit_wrong=int((nz&((fp>0)!=(yy>0))).sum()),
                selected_train_mse=h[b["epoch"]-1]["train_mse"],
                selected_train_pbr=h[b["epoch"]-1]["train_pbr"],
                selected_route_calls=h[b["epoch"]-1]["route_calls"])
    require(det.full_state(model)==h[b["epoch"]-1]["full_state"],"State changed")
    atomic(d/filename,q)
    print("V55_OUTER_COMPLETE" if outer else "V55_REPLAY_PASS",job,flush=True)


def gain(a,b):
    return {k:float(a[k]-b[k] if k=="MAE_exact" else b[k]-a[k]) for k in METRICS}

def mean(rows):
    return {k:float(np.mean([r[k] for r in rows])) for k in METRICS}

def write_csv(path,rows):
    require(rows and not path.exists(),"CSV exists or empty")
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def merge():
    gate_audit(); require(read(OUT/"release.json")==release_record(),"Release binding")
    arr={}; epochs={}
    for job,c in JOBS.items():
        f,ref,seed=c["fold"],c["ref"],c["seed"]
        l,d,r,meta=reference(job)
        require(meta==get_lock()["refs"][job],"Reference changed")
        root=PRIOR/f; cand=OUT/"jobs"/job
        nr,_,zs=verify(job); q=read(cand/"outer_report.json")
        require(q["job"]==job and q["choice"]==nr["best"]["single"] and q["release_sha256"]==sha256(OUT/"release.json")
            and q["state_unchanged"] is True and q["max_abs"]==0. and q["predictions_sha256"]==sha256(cand/"single_outer.npz"),"Outer binding")
        za=dual.load_npz(cand/"single_outer.npz"); dual.check_array(za,l,"outer")
        require(v15.both_metrics(za["pred"],za["labels"])==q["metrics"],"Outer metrics")
        epochs[f,seed,"v55"]=nr["best"]["single"]["epoch"]
        arr["outer",f,seed,"v55"]=za
        arr["selection",f,seed,"v55"]=dict(zs,pred=zs["pred"][epochs[f,seed,"v55"]-1])
        # Retrieve validated historical controls using native V27 functions.
        for m in ("base","shared"):
            aa,ss,e=old.control(l,ref,m)["single"]
            for split,z in (("outer",aa),("selection",ss)):
                dual.check_array(z,l,split); dual.paired(arr[split,f,seed,"v55"],z)
                arr[split,f,seed,m]=z
            epochs[f,seed,m]=e
        bind=context()["bindings"][f]
        t=read(root/"training_lock.json"); rel=read(root/"release.json")
        for m in ("base_pbr","shared_pbr"):
            j=m+"_"+ref; dd=root/"jobs"/j
            rr=read(dd/"training_report.json"); oo=read(dd/"outer_report.json")["rules"]["single"]
            require(sha256(dd/"training_report.json")==t["reports"][j] and sha256(dd/"replay.json")==rel["replays"][j]
                and sha256(dd/"outer_report.json")==bind["outer_reports"][j],"Historical PBR binding")
            require(rr["config"]["variant"]==m and rr["config"]["seed"]==seed and rr["status"]=="complete","PBR config")
            for name,h in rr["files"].items(): require(sha256(dd/name)==h,"PBR artifact changed")
            bb=rr["best"]["single"]; zz=dual.load_npz(dd/"selection_epochs.npz")
            require(bb["epoch"]==oo["epoch"] and bb["checkpoint_sha256"]==oo["checkpoint_sha256"] and oo["max_abs"]==0.
                and sha256(dd/"single_outer.npz")==oo["predictions_sha256"],"Historical PBR choice")
            aa=dual.load_npz(dd/"single_outer.npz"); ss=dict(zz,pred=zz["pred"][bb["epoch"]-1])
            require(v15.both_metrics(aa["pred"],aa["labels"])==oo["metrics"],"Historical PBR metrics")
            for split,z in (("outer",aa),("selection",ss)):
                dual.check_array(z,l,split); dual.paired(arr[split,f,seed,"v55"],z)
                arr[split,f,seed,m]=z
            epochs[f,seed,m]=bb["epoch"]
    # Both folds are disjoint in Outer only; Selection is reported per fold and mean of fold metrics.
    rows=[]; mr={}; means=[]; gains=[]
    for split in ("selection","outer"):
        for seed in SEEDS.values():
            for m in MODES:
                for f in FOLDS:
                    z=arr[split,f,seed,m]; mm=v15.both_metrics(z["pred"],z["labels"]); mm={k:mm[k] for k in METRICS}
                    mr[split,f,seed,m]=mm
                    rows.append(dict(split=split,fold=f,seed=seed,variant=m,epoch=epochs[f,seed,m],**mm))
                if split=="outer":
                    require(not set(arr[split,"D",seed,m]["groups"])&set(arr[split,"E",seed,m]["groups"]),"Outer overlap")
                    a={k:np.concatenate([arr[split,f,seed,m][k] for f in FOLDS]) for k in ("pred","labels","ids","groups")}
                    raw=v15.both_metrics(a["pred"],a["labels"]); mm={k:raw[k] for k in METRICS}
                else:
                    mm=mean([mr[split,f,seed,m] for f in FOLDS])
                mr[split,"DE",seed,m]=mm
                rows.append(dict(split=split,fold="DE_pooled" if split=="outer" else "DE_fold_mean",seed=seed,variant=m,epoch="",**mm))
        for f in (*FOLDS,"DE"):
            for m in MODES:
                v=mean([mr[split,f,s,m] for s in SEEDS.values()])
                means.append(dict(split=split,fold=f,variant=m,**v))
                if m!="v55":
                    for s in SEEDS.values():
                        gains.append(dict(split=split,fold=f,seed=s,reference=m,**gain(mr[split,f,s,m],mr[split,f,s,"v55"])))
                    gains.append(dict(split=split,fold=f,seed="mean",reference=m,**gain(v,mean([mr[split,f,s,"v55"] for s in SEEDS.values()]))))
    def g(split,f,s):
        return gain(mr[split,f,s,"shared_pbr"],mr[split,f,s,"v55"])
    def avg(split,f):
        return mean([g(split,f,s) for s in SEEDS.values()])
    outer=avg("outer","DE"); selection=avg("selection","DE")
    checks=dict(outer_mean_mae=outer["MAE_exact"]>=.003,each_fold_mae=all(avg("outer",f)["MAE_exact"]>0 for f in FOLDS),
        
        selection_mean_mae=selection["MAE_exact"]>=0.,
        better_base_shared_base_pbr_mae=all(mean([gain(mr["outer","DE",seed,ref],mr["outer","DE",seed,"v55"]) for seed in SEEDS.values()])["MAE_exact"]>0 for ref in ("base","shared","base_pbr")),
        other_seven_and_standard_f1_nondecrease=all(outer[k]>=-1e-12 for k in METRICS if k!="MAE_exact"),
        binary_strict=any(outer[k]>1e-12 for k in old.BINARY))
    # Paired error decomposition on pooled Outer, separate per-seed and mean.
    diagnostic={}
    for seed in SEEDS.values():
        y=np.concatenate([arr["outer",f,seed,"shared_pbr"]["labels"] for f in FOLDS]).astype(float)
        p=np.concatenate([arr["outer",f,seed,"shared_pbr"]["pred"] for f in FOLDS]).astype(float)
        q=np.concatenate([arr["outer",f,seed,"v55"]["pred"] for f in FOLDS]).astype(float)
        err=abs(p-y)-abs(q-y); mag=abs(abs(p)-abs(y))-abs(abs(q)-abs(y)); nz=y!=0
        w=((p>0)!=(y>0))&nz; w2=((q>0)!=(y>0))&nz
        four=np.stack([np.concatenate([arr["outer",f,seed,m]["pred"] for f in FOLDS]) for m in ("base","shared","base_pbr","shared_pbr")])
        common=nz&np.all((four>0)!=(y[None,:]>0),axis=0)
        diagnostic[str(seed)]=dict(magnitude_gain=float(mag.mean()),extra_polarity_gain=float((err-mag).mean()),
            strength_gain={k:float(err[m].mean()) for k,m in (("neutral",y==0),("weak",nz&(abs(y)<=1)),("mid",(abs(y)>1)&(abs(y)<=2)),("strong",abs(y)>2))},
            fixed=int((w&~w2).sum()),introduced=int((~w&w2).sum()),historical_common_wrong=int(common.sum()),common_wrong_fixed=int((common&~w2).sum()),common_wrong_remain=int((common&w2).sum()),mean_abs_p=[float(abs(p).mean()),float(abs(q).mean())])
    write_csv(OUT/"comparison_per_seed.csv",rows); write_csv(OUT/"comparison_mean.csv",means); write_csv(OUT/"metric_gain.csv",gains)
    result="V55_DE_SCREEN_PASS" if all(checks.values()) else "STOP_SAFE_V55_SCREEN_FAILED"
    atomic(OUT/"report.json",dict(status="complete",decision=result,spec=SPEC,limitations=LIMITS,audit=read(OUT/"audit_lock.json"),
        screen=dict(passed=all(checks.values()),checks=checks,outer_mean_gain=outer,selection_mean_gain=selection),diagnostic=diagnostic,
        comparison_sha256={n:sha256(OUT/n) for n in ("comparison_per_seed.csv","comparison_mean.csv","metric_gain.csv")},
        original_valid_access=False,original_test_release=False))
    print(result,checks,"Outer mean gains",outer,"Selection mean gains",selection,flush=True)
    print("=== V55_RESULT_BEGIN ===")
    print("RUN",OUT,"DECISION",result,"TEST_RELEASE=False")
    print("CHECKS",checks)
    for job in JOBS:
        qq=read(OUT/"audit"/(job+".json"))
        print("FROZEN",job,"native",round(qq["native_mae"],6),"progressive",round(qq["candidate_frozen_mae"],6),"route_verified",qq["progressive_route_verified"],"repeat",qq["candidate_repeat_max_abs"],"route_delta",qq["mean_abs_route_delta"],"route_change",qq["route_change"])
    print("METRICS MAE Corr Acc7 Acc5 Has0Acc Has0F1 Non0Acc Non0F1 (classification %)")
    def fmt(m):return " ".join([f"{m[METRICS[0]]:.6f}",f"{m[METRICS[1]]:.5f}"]+[f"{100*m[k]:.2f}" for k in METRICS[2:8]])
    for seed in SEEDS.values():
        for variant in ("base","shared_pbr","v55"):print("SEED",seed,variant,fmt(mr["outer","DE",seed,variant]))
        print("GAIN",seed,fmt(g("outer","DE",seed)))
    for variant in MODES:print("SEED18_POOLED",variant,fmt(mr["outer","DE",18,variant]))
    print("GAIN seed18_pooled",fmt(outer),"STD_F1_GAIN",*[round(100*outer[k],4) for k in METRICS[8:]])
    for fold in FOLDS:
        for variant in ("base","shared_pbr","v55"):print("FOLD_OUTER",fold,variant,fmt(mr["outer",fold,18,variant]))
    for split in ("selection","outer"):
        for fold in FOLDS:print("FOLD_MAE_GAIN",split,fold,[round(g(split,fold,seed)["MAE_exact"],6) for seed in SEEDS.values()])
    for job in JOBS:
        d=OUT/"jobs"/job;rr=read(d/"outer_report.json")
        print("JOB",job,"best",read(d/"training_report.json")["best"]["single"]["epoch"],"replay_max_abs",read(d/"replay.json")["max_abs"],
              "FIT_MAE",rr["fit_metrics"]["MAE_exact"],"FIT_WRONG",rr["fit_wrong"],"/",rr["fit_nonzero"],
              "train_mse",rr["selected_train_mse"],"train_pbr",rr["selected_train_pbr"],"route_calls",rr["selected_route_calls"])
    print("DIAGNOSTIC",diagnostic)
    print("=== V55_RESULT_END ===",flush=True)

def numpy_self_test():
    rng=np.random.default_rng(18);a=rng.normal(size=(2,51,128));offset=rng.normal(size=a.shape);x=a+offset
    d=rng.normal(size=a.shape)
    require(progressive_input(a,x,x,0) is a,"First route identity")
    require(np.array_equal(progressive_input(a,x,x,1),a),"No update parity")
    require(np.allclose(progressive_input(a,x+d,x,1),a+d,atol=1e-12,rtol=0),"Anchor delta formula")
    print("V55_NUMPY_SELF_TEST_PASS",flush=True)

def self_test():
    numpy_self_test();old.self_test()
    from model.module_layer import LanguageRouterMoeTransformerEncoder
    from TEXT_valid_audit import deterministic_router
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(18);model=torch.nn.Module();model.text_router_moe_trans=torch.nn.Module()
        enc=model.text_router_moe_trans.encoder=LanguageRouterMoeTransformerEncoder(128,3,8,8,128,5,3,6.,0.)
        model.eval()
        # Determinism only on this toy: native real router logic, no random noise.
        for layer in enc.layers:
            router=layer[1].fn.router;router.forward=MethodType(deterministic_router,router)
        t=torch.randn(2,51,128,requires_grad=True)
        x=torch.cat((t+torch.randn_like(t),torch.randn(2,102,128)),dim=1)
        na={};ca={}
        with torch.no_grad(),collect_router(model,na):
            native=enc(t,x)
        stats={}
        with progressive_routing(model,stats,inspect=True),collect_router(model,ca):
            out=enc(t,x)
            require(torch.isfinite(out).all() and out.shape==x.shape,"Progressive output")
            rd=router_difference(na,ca,len(t))
            require(stats["delta_sum"][0]==0 and all(v>0 for v in stats["delta_sum"][1:]),"Router update missing")
            out.square().mean().backward()
            require(t.grad is not None and torch.isfinite(t.grad).all() and t.grad.abs().sum()>0,"Progressive gradient")
            for layer in enc.layers:
                g=layer[1].fn.router.topkroute_linear.weight.grad
                require(g is not None and torch.isfinite(g).all() and g.abs().sum()>0,"Router gradient")
        verify_coverage(stats,2,2,True)
        with torch.no_grad():
            require(torch.equal(enc(t,x),native),"Patch persisted")
    print("V55_CPU_SELF_TEST_PASS",flush=True)

def phase(stage,gpus):
    jobs=list(JOBS)
    for start in range(0,len(jobs),len(gpus)):
        ps=[]
        for j,gpu in zip(jobs[start:start+len(gpus)],gpus):
            path=LOG/(stage+"_"+j+".log")
            with path.open("w") as f:
                p=subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),stage,"--tag",TAG,"--job",j,"--device",str(gpu)],stdout=f,stderr=subprocess.STDOUT)
            ps.append((p,path)); print("START",stage,j,"GPU",gpu,flush=True)
        bad=[]
        for p,path in ps:
            if p.wait()!=0: bad.append(path)
        for path in bad: print("FAILED",path,"\n"+"\n".join(path.read_text(errors="replace").splitlines()[-60:]),flush=True)
        require(not bad,"STOP_SAFE_V55_PHASE_FAILED "+stage)

def pack(path):
    tmp=Path(str(path)+".tmp"); require(not path.exists() and not tmp.exists(),"Archive exists")
    with tarfile.open(tmp,"w:gz") as t:
        for d in (OUT,LOG):
            if d.exists(): t.add(d,arcname=str(d.relative_to(ROOT)),filter=lambda i:None if i.name.endswith((".pth",".tmp")) else i)
        t.add(Path(__file__),arcname=Path(__file__).name)
    with tarfile.open(tmp,"r:gz") as t:
        if path==ARCHIVE: require(str((OUT/"report.json").relative_to(ROOT)) in t.getnames(),"Archive missing report")
    tmp.rename(path)

def selection_futility():
    # Predeclared: stop before Outer only if BOTH folds lose >= .01 exact MAE.
    rows=[]
    for job in JOBS:
        _,rd,rr,_=reference(job); r=read(OUT/"jobs"/job/"training_report.json")
        a=rr["best"]["single"]["metrics"];b=r["best"]["single"]["metrics"]
        rows.append(dict(job=job,native_epoch=rr["best"]["single"]["epoch"],candidate_epoch=r["best"]["single"]["epoch"],native=a,candidate=b,mae_gain=a["MAE_exact"]-b["MAE_exact"]))
    if not all(r["mae_gain"]<=-.01 for r in rows):return False
    decision="STOP_SAFE_V55_SELECTION_FUTILITY"
    atomic(OUT/"report.json",dict(status="complete",decision=decision,spec=SPEC,selection=rows,original_valid_access=False,original_test_release=False))
    print("=== V55_RESULT_BEGIN ==="); print("RUN",OUT,"DECISION",decision,"TEST_RELEASE=False OUTER_SCORED=False")
    print("SELECTION",rows);print("=== V55_RESULT_END ===",flush=True)
    return True

def run(gpus):
    context(); self_test(); preserve_check()
    require(torch.cuda.is_available() and 1<=len(gpus)<=2 and len(set(gpus))==len(gpus) and all(0<=i<torch.cuda.device_count() for i in gpus),"GPU list")
    require(not any(p.exists() for p in (OUT,LOG,ARCHIVE,Path(str(ARCHIVE)+".tmp"))),"Existing output; preserve it")
    print("V55_RUN",OUT,"LOG",LOG,"RESULT",ARCHIVE,flush=True)
    l=manifest_record(); OUT.mkdir(parents=True); (OUT/"jobs").mkdir(); (OUT/"smoke").mkdir(); (OUT/"audit").mkdir(); LOG.mkdir(parents=True)
    try:
        atomic(OUT/"locked_manifest.json",l)
        phase("audit",gpus); a=audit_record(); atomic(OUT/"audit_lock.json",a)
        if not a["passed"]:
            atomic(OUT/"report.json",dict(status="complete",decision="STOP_SAFE_V55_AUDIT_FAILED",audit=a,spec=SPEC,limitations=LIMITS,original_valid_access=False,original_test_release=False))
            pack(ARCHIVE); print("STOP_SAFE_V55_AUDIT_FAILED",a,flush=True); return
        phase("smoke",gpus); phase("train",gpus); lock_training(); phase("replay",gpus)
        atomic(OUT/"release.json",release_record())
        if selection_futility():
            preserve_check();pack(ARCHIVE);print("V55_ARCHIVE_CHECK_PASS",ARCHIVE,flush=True);return
        phase("score",gpus); merge()
        preserve_check(); require(get_lock()==manifest_record(),"Historical references changed"); pack(ARCHIVE); print("V55_ARCHIVE_CHECK_PASS",ARCHIVE,flush=True)
    except Exception:
        p=ARCHIVE.with_name(ARCHIVE.name[:-7]+"_failed.tar.gz")
        try: pack(p); print("Failure archive",p,flush=True)
        except Exception as e: print("Failure archive error",e,flush=True)
        raise

def main():
    os.chdir(ROOT); p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test"); sub.add_parser("preflight")
    q=sub.add_parser("run"); q.add_argument("--gpus",default="1,2"); q.add_argument("--tag",default=time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid()))
    for mode in ("audit","smoke","train","replay","score"):
        q=sub.add_parser(mode); q.add_argument("--tag",required=True); q.add_argument("--job",choices=JOBS,required=True); q.add_argument("--device",type=int,required=True)
    a=p.parse_args()
    if hasattr(a,"tag"): locations(a.tag)
    if a.mode=="self-test": self_test()
    elif a.mode=="preflight":
        preserve_check(); l=manifest_record()
        print("V55_PREFLIGHT_PASS", {f:dict(manifest_sha256=r["manifest_sha256"],counts=r["fold"]["counts"],choice=r["choice"]["epoch"]) for f,r in l["refs"].items()},flush=True)
    elif a.mode=="run": run([int(x) for x in a.gpus.split(",")])
    elif a.mode=="audit": audit(a.job,a.device)
    elif a.mode=="smoke": smoke(a.job,a.device)
    elif a.mode=="train": train(a.job,a.device)
    else: score(a.job,a.device,a.mode=="score")
if __name__=="__main__": main()


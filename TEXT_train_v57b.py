"""V57B: dual-order jointly supervised fusion, shared parameters and dropout.
Fixed equal loss average, fixed equal prediction average. Seed18 D/E only.
No official Valid/Test. Historical V56 retained as a separate control.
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
    TAG=tag; OUT=ROOT/"audit_outputs"/("v57b_"+tag)
    LOG=ROOT/"audit_logs"/("v57b_"+tag)
    ARCHIVE=ROOT/("TEXT_v57b_"+tag+"_results.tar.gz")
PRIOR=prev.PRIOR
HEAD=prev.HEAD
FOLDS=prev.FOLDS
SEEDS={"s18a":18}
JOBS={j:dict(fold=f,ref=s,seed=SEEDS[s]) for j,(f,s) in prev.JOBS.items() if s in SEEDS}
EPOCHS=old.EPOCHS
NATIVE_CAP=1.
PREV_SHA="ed7944511f670178f5f8b5642dc4a48bbc3478797ee20afcc2ab6f69a05a0d96"
DIM=128
HIDDEN=64

METRICS=("MAE_exact","Corr","Mult_acc_7","Mult_acc_5")+old.BINARY+("Has0_F1_standard_weighted","Non0_F1_standard_weighted")
MODES=("base","shared","base_pbr","shared_pbr","v56_ref","v57b")
SPEC=dict(protocol="V57B jointly supervised dual-order fusion; Seed18 only",
    query="exact V25 shared tail in both EACA branches",
    fusion="Native pool-before-GELU and V56 GELU-before-pool use identical shared gate, affine, GELU, dropout mask and scalar readout. Equal arithmetic mean of branch predictions at train and eval; no new params.",
    contrast="V57A native path in V56-trained checkpoints was not directly supervised and did not restore polarity. Jointly supervise both orders; one shared model, no fitted gate or sign substitution.",
    loss="equal_mean_of_two_branch_"+old.LOSS,lambda_pbr=1.,pbr_cap=.25,capacity=1.,top_k=3,num_experts=5,
    epochs=EPOCHS,batch_size=64,parameters=v15.PARAMS,jobs=JOBS,
    audit="exact historical native replay; frozen candidate repeat and removal; gate and nonlinear hidden difference diagnostics; no performance gate on frozen intervention",
    selection="earliest exact minimum Selection MAE; lock two jobs then exact replay before Outer",
    gate=dict(selection_futility_both_fold_loss=.01,outer_mae_gain=.003,each_fold_mae_gain_strict=True,selection_mean_mae_gain_min=0.,
       better_base_shared_base_pbr_mae=True,other_seven_and_standard_f1_nondecrease=True,
       binary_strict=True),
    original_valid_access=False,original_test_access=False)
LIMITS=[
    "V57A restored native order in V56-trained weights and got worse polarity. Historical two-checkpoint sign hybrid improved mean MAE only 0.003342 vs Shared+PBR, lost Corr and did not improve binary. Neither is promoted.",
    "V57B is a new hypothesis, not a verified rescue: jointly supervise the two fusion orders with equal average of existing MSE+PBR, infer their equal mean. No sign substitution, new head, gate or tunable coefficient.",
    "The mean branch MSE equals MSE of the mean plus one quarter of squared branch disagreement. PBR is averaged per branch. Agreement regularization may also attenuate useful nonlinear differences.",
    "Single backbone, two very small shared fusion computations, one shared dropout mask with the native shape. No new learnable parameters. Original Q sharing, expert routing and initialization retained.",
    "D/E repeatedly inspected Train-derived folds; this is exploratory Seed18 screening, not independent generalization or official Valid/Test.",
    "Archived V56 pilot is a separate locked prediction reference, not initialization or a training target. Same strict gate vs historical Shared+PBR and other controls; V56 comparison descriptive."
]

def pilot_binding():
    root=ROOT/"audit_outputs"/"v56_20261221_040451_1755381"
    confirm=ROOT/"audit_outputs"/"v56c_20261221_065905_1758612"
    cr=read(confirm/"report.json")
    record=cr["seed18"]
    require(cr["status"]=="complete" and cr["decision"]=="STOP_SAFE_V56C_THREE_SEED_SCREEN_FAILED"
       and cr["original_test_release"] is False and record==read(confirm/"locked_manifest.json")["seed18"]
       and record["path"]==str(root),"V56C pilot record")
    for name,k in (("report.json","report_sha256"),("locked_manifest.json","manifest_sha256"),
                   ("training_lock.json","training_lock_sha256"),("release.json","release_sha256")):
        require(sha256(root/name)==record[k],"V56 pilot changed: "+name)
    rr=read(root/"report.json")
    require(rr["status"]=="complete" and rr["decision"]=="STOP_SAFE_V56_SCREEN_FAILED"
        and rr["original_test_release"] is False,"V56 historical result")
    for job in JOBS:
        d=root/"jobs"/job;b=record["jobs"][job]
        for n,k in (("outer_report.json","outer_report"),("single_outer.npz","outer_predictions"),
                    ("selection_epochs.npz","selection_predictions")):
            require(sha256(d/n)==b[k],"V56 pilot changed "+job+"/"+n)
        trr=read(d/"training_report.json")
        require(sha256(d/"training_report.json")==read(root/"training_lock.json")["reports"][job]
           and trr["best"]["single"]["checkpoint_sha256"]==b["checkpoint"]
           and (d/"single.pth").is_file(),"V56 pilot weights or report")
    return record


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
        previous_script_sha256=PREV_SHA,v28_weights=prev.V28_WEIGHTS,v56_pilot=pilot_binding())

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

def weighted_sum(g,t,a,v):
    return g[:,0:1]*t+g[:,1:2]*a+g[:,2:3]*v

def fusion_head(model):
    head=model.cls_head
    nn=torch.nn
    require(isinstance(head.gate,nn.Sequential) and len(head.gate)==2
            and isinstance(head.gate[0],nn.Linear) and head.gate[0].in_features==384 and head.gate[0].out_features==3
            and isinstance(head.gate[1],nn.Softmax) and head.gate[1].dim==1,"Original gate architecture")
    h=head.cls_head
    require(isinstance(h,nn.Sequential) and len(h)==4 and isinstance(h[0],nn.Linear)
            and h[0].in_features==DIM and h[0].out_features==HIDDEN
            and isinstance(h[1],nn.GELU) and isinstance(h[2],nn.Dropout) and h[2].p==.1
            and isinstance(h[3],nn.Linear) and h[3].in_features==HIDDEN and h[3].out_features==1,
            "Original scalar head architecture")
    return head

@contextmanager
def nonlinear_fusion(model,stats=None,inspect=False):
    if stats is None:stats={}
    stats.update(calls=0,rows=0,checked=0,hidden_shift_sum=0.,gate_sum=[0.,0.,0.],
        summary_dispersion_sum=0.,score_gap_sum=0.,sign_disagree=0,branch_native=[],branch_nonlinear=[])
    head=fusion_head(model);saved=head.forward
    def forward(self,text,audio,visual):
        require(text.ndim==2 and text.shape==audio.shape==visual.shape and text.shape[1]==DIM,"Fusion summary shape")
        g=self.gate(torch.cat([text,audio,visual],dim=1))
        linear,act,drop,out=self.cls_head
        f=weighted_sum(g,text,audio,visual)
        native=act(linear(f))
        t,a,v=(act(linear(x)) for x in (text,audio,visual))
        mixed=weighted_sum(g,t,a,v)
        # One mask, identical shape and RNG consumption as native dropout.
        mask=drop(torch.ones_like(native))
        pn=out(native*mask); pv=out(mixed*mask)
        result=(pn+pv)*.5
        if self.training and torch.is_grad_enabled():
            require("branches" not in stats,"Previous branch graph not consumed")
            stats["branches"]=(pn.reshape(-1),pv.reshape(-1))
        stats["calls"]+=1;stats["rows"]+=len(text)
        if inspect:
            require(torch.isfinite(result).all().item() and torch.isfinite(g).all().item(),"Nonfinite fusion")
            require(torch.allclose(g.sum(1),torch.ones_like(g[:,0]),atol=2e-6,rtol=0),"Gate normalization")
            with torch.no_grad():
                ds=(g[:,0]*(text-f).square().mean(1)+g[:,1]*(audio-f).square().mean(1)+g[:,2]*(visual-f).square().mean(1))
                stats["hidden_shift_sum"]+=float((mixed-native).abs().mean(1).sum().cpu())
                stats["summary_dispersion_sum"]+=float(ds.sum().cpu())
                stats["gate_sum"]=[a+float(b) for a,b in zip(stats["gate_sum"],g.sum(0).cpu().tolist())]
                stats["score_gap_sum"]+=float((pn-pv).abs().sum().cpu())
                stats["sign_disagree"]+=int(((pn>0)!=(pv>0)).sum().cpu())
                stats["branch_native"].append(pn.detach().reshape(-1).cpu().numpy().copy())
                stats["branch_nonlinear"].append(pv.detach().reshape(-1).cpu().numpy().copy())
            stats["checked"]+=1
        return result
    head.forward=MethodType(forward,head)
    try:
        yield
    finally:
        head.forward=saved
        stats.pop("branches",None)

def joint_objective(stats,p,y):
    require("branches" in stats,"Joint fusion branch scores absent")
    pn,pv=stats.pop("branches")
    require(p.shape==pn.shape==pv.shape and torch.equal(p,(pn+pv)*.5),"Mean output binding")
    a=old.objective(pn,y);b=old.objective(pv,y)
    return tuple((u+v)*.5 for u,v in zip(a,b))

def verify_coverage(stats,n,batch,inspect=False):
    calls=int(np.ceil(n/batch))
    require(stats["calls"]==calls and stats["rows"]==n and (not inspect or stats["checked"]==calls),"Nonlinear fusion coverage")

def train_epoch(model,opt,data,y,ma,e):
    model.train();order=np.random.default_rng(ma.seed+100000+e).permutation(len(y))
    total=np.zeros(3,dtype=np.float64);stats={}
    with nonlinear_fusion(model,stats):
        for start in range(0,len(order),ma.batch_size):
            ix=order[start:start+ma.batch_size];b,target=tr.make_batch(data,y,ix,ma.device_obj)
            opt.zero_grad(set_to_none=True);p=model(**b).reshape(-1)
            loss,mse,pen=joint_objective(stats,p,target)
            require(all(bool(torch.isfinite(x)) for x in (loss,mse,pen)),"Nonfinite objective")
            loss.backward();opt.step()
            total+=np.array([float(x.detach()) for x in (loss,mse,pen)])*len(ix)
    verify_coverage(stats,len(y),ma.batch_size)
    return (*(total/len(y)).tolist(),stats["calls"])

def candidate_eval(model,x,y,ma,metric,inspect=False):
    stats={}
    with nonlinear_fusion(model,stats,inspect=inspect):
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
    with old.patch(model,"shared_pbr"):
        _,p,_=tr.evaluate(model,x,y,ma,metric)
    max_abs=float(np.abs(p.astype(float)-expected).max())
    print("V57B_NATIVE_REPLAY",job,"epoch",b["epoch"],"max_abs",max_abs,flush=True)
    require(np.array_equal(p,expected),"Historical native replay failed")
    stats={}
    with old.patch(model,"shared_pbr"),verify_queries(model):
        with nonlinear_fusion(model,stats,inspect=True):
            _,cand,_=tr.evaluate(model,x,y,ma,metric)
        verify_coverage(stats,len(y),ma.batch_size,True)
        fusion_shift=dict(mean_abs_hidden_change=stats["hidden_shift_sum"]/len(y),
                          mean_summary_dispersion=stats["summary_dispersion_sum"]/len(y),
                          mean_gate=[v/len(y) for v in stats["gate_sum"]],mean_branch_score_gap=stats["score_gap_sum"]/len(y),branch_sign_disagreement=stats["sign_disagree"]/len(y))
        require(all(np.isfinite([fusion_shift["mean_abs_hidden_change"],fusion_shift["mean_summary_dispersion"],*fusion_shift["mean_gate"]])),"Fusion diagnostic")
        _,repeat,_=candidate_eval(model,x,y,ma,metric)
        _,again,_=tr.evaluate(model,x,y,ma,metric)

    require(np.array_equal(cand,repeat) and np.array_equal(again,expected) and det.full_state(model)==h[b["epoch"]-1]["full_state"],
        "Fusion repeat/removal or native replay mismatch")

    path=OUT/"audit"/(job+".npz"); require(not path.exists(),"Existing audit"); np.savez_compressed(path,ids=i,groups=g,labels=y.numpy(),native=p,v57b=cand)
    require(np.isfinite(cand).all(),"Nonfinite candidate")
    atomic(path.with_suffix(".json"),dict(job=job,manifest_sha256=sha256(OUT/"locked_manifest.json"),state_unchanged=True,
        native_max_abs=0.,candidate_sha256=sha256(path),native_mae=float(np.abs(y.numpy()-p.astype(float)).mean()),
        candidate_frozen_mae=float(np.abs(y.numpy()-cand.astype(float)).mean()),query_paths_verified=True,nonlinear_fusion_verified=True,fusion_shift=fusion_shift,candidate_repeat_max_abs=0.))
    print("V57B_AUDIT_COMPLETE",job,"candidate frozen MAE",float(np.abs(y.numpy()-cand.astype(float)).mean()),flush=True)

def audit_record():
    get_lock(); records={}
    for j in JOBS:
        path=OUT/"audit"/(j+".json"); q=read(path)
        require(q["job"]==j and q["manifest_sha256"]==sha256(OUT/"locked_manifest.json") and q["state_unchanged"]
            and q["native_max_abs"]==0. and q["query_paths_verified"] and q["nonlinear_fusion_verified"] and q["candidate_repeat_max_abs"]==0. and q["candidate_sha256"]==sha256(path.with_suffix(".npz")),"Audit binding")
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
        with nonlinear_fusion(model,stats,inspect=True):
            opt.zero_grad(set_to_none=True); pred=model(**b).reshape(-1)
            loss,mse,pen=joint_objective(stats,pred,y)
            require(torch.isfinite(loss),"Smoke loss")
            loss.backward()
            joint=model.text_router_moe_trans.encoder.layers[0][0].fn
            checks=[joint]+[block.CrossTransformerEncoder.layers[0][0].fn for block in (model.corss_fusion_audio,model.corss_fusion_visual)]
            for fn in checks:
                for lin in (fn.to_q,fn.to_k,fn.to_v):
                    require(lin.weight.grad is not None and torch.isfinite(lin.weight.grad).all() and lin.weight.grad.abs().sum()>0,"Missing Q/K/V gradient")
            hd=fusion_head(model)
            for lin in (hd.gate[0],hd.cls_head[0],hd.cls_head[3]):
                require(lin.weight.grad is not None and torch.isfinite(lin.weight.grad).all() and lin.weight.grad.abs().sum()>0,"Missing fusion gradient")
            opt.step()
        mm,p,_=candidate_eval(model,sel,sy,ma,MetricsTop().getMetics("mosi"),inspect=True)
    verify_coverage(stats,len(y),ma.batch_size,True)
    del joint,checks,fn,lin,hd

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
    print("V57B_GPU_SMOKE_PASS",job,flush=True)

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
            loss,mse,pen,fusion_calls=train_epoch(model,opt,fit,fy,ma,e)
            mm,p,_=candidate_eval(model,sel,sy,ma,metric); preds.append(p.copy())
            val=mm["MAE_exact"]
            det.append(d/"epoch_trace.jsonl",dict(epoch=e,bert_lr=bl,other_lr=ol,
                train_loss=loss,train_mse=mse,train_pbr=pen,fusion_calls=fusion_calls,capacity_factor=NATIVE_CAP,metrics=mm,
                selection_sha256=det.array_hash(p),full_state=det.full_state(model),rng=det.rng_state(ma.device_obj)))
            if best is None or val<best["criterion"]:
                best=dict(epoch=e,criterion=val,metrics=mm); tr.atomic_checkpoint(d/"single.pth",model,e,mm,cfg)
            sch.step(); atomic(d/"progress.json",dict(completed_epochs=e,best=best))
            print("V57B_EPOCH",job,e,val,"fusion_calls",fusion_calls,"best",best["epoch"],flush=True)
    np.savez_compressed(d/"selection_epochs.npz",pred=np.stack(preds),labels=sy.numpy(),ids=si,groups=sg)
    best["checkpoint_sha256"]=sha256(d/"single.pth")
    files={n:sha256(d/n) for n in ("config.json","initial.json","environment.json","epoch_trace.jsonl","selection_epochs.npz","progress.json")}
    atomic(d/"training_report.json",dict(status="complete",config=cfg,best={"single":best},files=files))
    print("V57B_TRAIN_COMPLETE",job,flush=True)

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
        require(row["capacity_factor"]==NATIVE_CAP and row["fusion_calls"]==int(np.ceil(l["fold"]["counts"]["fit"]/64)),"Training capacity or fusion coverage invalid")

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
    print("V57B_TRAINING_LOCK_COMPLETE",flush=True)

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
            x,y,i,g=v15.subset(*full,ix["outer"]); stats={}
            with nonlinear_fusion(model,stats,inspect=True):
                _,p,_=tr.evaluate(model,x,y,ma,metric)
            verify_coverage(stats,len(y),ma.batch_size,True)
            pn=np.concatenate(stats["branch_native"]);pv=np.concatenate(stats["branch_nonlinear"])
            require(np.array_equal(p,(pn+pv)*np.float32(.5)),"Outer branch mean")
            ar=dict(pred=p,labels=y.numpy(),ids=i,groups=g,branch_native=pn,branch_nonlinear=pv); dual.check_array(ar,l,"outer")
            q["branch_metrics"]=dict(native=v15.both_metrics(pn,y.numpy()),nonlinear=v15.both_metrics(pv,y.numpy()),
                score_gap=float(np.abs(pn.astype(float)-pv).mean()),sign_disagreement=float(((pn>0)!=(pv>0)).mean()))
            path=d/"single_outer.npz"; np.savez_compressed(path,**ar)
            q.update(metrics=v15.both_metrics(p,y.numpy()),predictions_sha256=sha256(path),release_sha256=sha256(OUT/"release.json"))
            fit,fy,fi,fg=v15.subset(*full,ix["fit"])
            _,fp,_=candidate_eval(model,fit,fy,ma,metric)
            yy=fy.numpy();nz=yy!=0
            q.update(fit_metrics=v15.both_metrics(fp,yy),fit_nonzero=int(nz.sum()),
                fit_wrong=int((nz&((fp>0)!=(yy>0))).sum()),
                selected_train_mse=h[b["epoch"]-1]["train_mse"],
                selected_train_pbr=h[b["epoch"]-1]["train_pbr"],
                selected_fusion_calls=h[b["epoch"]-1]["fusion_calls"])
    require(det.full_state(model)==h[b["epoch"]-1]["full_state"],"State changed")
    atomic(d/filename,q)
    print("V57B_OUTER_COMPLETE" if outer else "V57B_REPLAY_PASS",job,flush=True)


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
    arr={}; epochs={}; pilot=pilot_binding(); require(pilot==get_lock()["v56_pilot"],"V56 binding changed"); pilot_root=Path(pilot["path"])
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
        epochs[f,seed,"v57b"]=nr["best"]["single"]["epoch"]
        arr["outer",f,seed,"v57b"]=za
        arr["selection",f,seed,"v57b"]=dict(zs,pred=zs["pred"][epochs[f,seed,"v57b"]-1])
        pd=pilot_root/"jobs"/job
        pb=read(pd/"training_report.json")["best"]["single"]
        po=read(pd/"outer_report.json"); ps=dual.load_npz(pd/"selection_epochs.npz")
        require(po["choice"]==pb and po["predictions_sha256"]==pilot["jobs"][job]["outer_predictions"],"V56 choice")
        aa=dual.load_npz(pd/"single_outer.npz"); ss=dict(ps,pred=ps["pred"][pb["epoch"]-1])
        require(v15.both_metrics(aa["pred"],aa["labels"])==po["metrics"],"V56 pilot metrics")
        for split,z in (("outer",aa),("selection",ss)):
            dual.check_array(z,l,split);dual.paired(arr[split,f,seed,"v57b"],z)
            arr[split,f,seed,"v56_ref"]=z
        epochs[f,seed,"v56_ref"]=pb["epoch"]
        # Retrieve validated historical controls using native V27 functions.
        for m in ("base","shared"):
            aa,ss,e=old.control(l,ref,m)["single"]
            for split,z in (("outer",aa),("selection",ss)):
                dual.check_array(z,l,split); dual.paired(arr[split,f,seed,"v57b"],z)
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
                dual.check_array(z,l,split); dual.paired(arr[split,f,seed,"v57b"],z)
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
                if m!="v57b":
                    for s in SEEDS.values():
                        gains.append(dict(split=split,fold=f,seed=s,reference=m,**gain(mr[split,f,s,m],mr[split,f,s,"v57b"])))
                    gains.append(dict(split=split,fold=f,seed="mean",reference=m,**gain(v,mean([mr[split,f,s,"v57b"] for s in SEEDS.values()]))))
    def g(split,f,s):
        return gain(mr[split,f,s,"shared_pbr"],mr[split,f,s,"v57b"])
    def avg(split,f):
        return mean([g(split,f,s) for s in SEEDS.values()])
    outer=avg("outer","DE"); selection=avg("selection","DE")
    checks=dict(outer_mean_mae=outer["MAE_exact"]>=.003,each_fold_mae=all(avg("outer",f)["MAE_exact"]>0 for f in FOLDS),
        
        selection_mean_mae=selection["MAE_exact"]>=0.,
        better_base_shared_base_pbr_mae=all(mean([gain(mr["outer","DE",seed,ref],mr["outer","DE",seed,"v57b"]) for seed in SEEDS.values()])["MAE_exact"]>0 for ref in ("base","shared","base_pbr")),
        other_seven_and_standard_f1_nondecrease=all(outer[k]>=-1e-12 for k in METRICS if k!="MAE_exact"),
        binary_strict=any(outer[k]>1e-12 for k in old.BINARY))
    # Paired error decomposition on pooled Outer, separate per-seed and mean.
    diagnostic={}
    for seed in SEEDS.values():
        y=np.concatenate([arr["outer",f,seed,"shared_pbr"]["labels"] for f in FOLDS]).astype(float)
        p=np.concatenate([arr["outer",f,seed,"shared_pbr"]["pred"] for f in FOLDS]).astype(float)
        q=np.concatenate([arr["outer",f,seed,"v57b"]["pred"] for f in FOLDS]).astype(float)
        err=abs(p-y)-abs(q-y); mag=abs(abs(p)-abs(y))-abs(abs(q)-abs(y)); nz=y!=0
        w=((p>0)!=(y>0))&nz; w2=((q>0)!=(y>0))&nz
        four=np.stack([np.concatenate([arr["outer",f,seed,m]["pred"] for f in FOLDS]) for m in ("base","shared","base_pbr","shared_pbr")])
        common=nz&np.all((four>0)!=(y[None,:]>0),axis=0)
        diagnostic[str(seed)]=dict(magnitude_gain=float(mag.mean()),extra_polarity_gain=float((err-mag).mean()),
            strength_gain={k:float(err[m].mean()) for k,m in (("neutral",y==0),("weak",nz&(abs(y)<=1)),("mid",(abs(y)>1)&(abs(y)<=2)),("strong",abs(y)>2))},
            fixed=int((w&~w2).sum()),introduced=int((~w&w2).sum()),historical_common_wrong=int(common.sum()),common_wrong_fixed=int((common&~w2).sum()),common_wrong_remain=int((common&w2).sum()),mean_abs_p=[float(abs(p).mean()),float(abs(q).mean())])
    write_csv(OUT/"comparison_per_seed.csv",rows); write_csv(OUT/"comparison_mean.csv",means); write_csv(OUT/"metric_gain.csv",gains)
    result="V57B_DE_SCREEN_PASS" if all(checks.values()) else "STOP_SAFE_V57B_SCREEN_FAILED"
    atomic(OUT/"report.json",dict(status="complete",decision=result,spec=SPEC,limitations=LIMITS,audit=read(OUT/"audit_lock.json"),
        screen=dict(passed=all(checks.values()),checks=checks,outer_mean_gain=outer,selection_mean_gain=selection),diagnostic=diagnostic,v56_pilot=pilot,
        comparison_sha256={n:sha256(OUT/n) for n in ("comparison_per_seed.csv","comparison_mean.csv","metric_gain.csv")},
        original_valid_access=False,original_test_release=False))
    print(result,checks,"Outer mean gains",outer,"Selection mean gains",selection,flush=True)
    print("=== V57B_RESULT_BEGIN ===")
    print("RUN",OUT,"DECISION",result,"TEST_RELEASE=False")
    print("CHECKS",checks)
    for job in JOBS:
        qq=read(OUT/"audit"/(job+".json"))
        print("FROZEN",job,"native",round(qq["native_mae"],6),"dual_order",round(qq["candidate_frozen_mae"],6),"fusion_verified",qq["nonlinear_fusion_verified"],"repeat",qq["candidate_repeat_max_abs"],"fusion_shift",qq["fusion_shift"])
    print("METRICS MAE Corr Acc7 Acc5 Has0Acc Has0F1 Non0Acc Non0F1 (classification %)")
    def fmt(m):return " ".join([f"{m[METRICS[0]]:.6f}",f"{m[METRICS[1]]:.5f}"]+[f"{100*m[k]:.2f}" for k in METRICS[2:8]])
    for seed in SEEDS.values():
        for variant in ("base","shared_pbr","v57b"):print("SEED",seed,variant,fmt(mr["outer","DE",seed,variant]))
        print("GAIN",seed,fmt(g("outer","DE",seed)))
    for variant in MODES:print("SEED18_POOLED",variant,fmt(mr["outer","DE",18,variant]))
    print("GAIN seed18_pooled",fmt(outer),"STD_F1_GAIN",*[round(100*outer[k],4) for k in METRICS[8:]])
    print("GAIN_VS_V56",fmt(gain(mr["outer","DE",18,"v56_ref"],mr["outer","DE",18,"v57b"])))
    for fold in FOLDS:
        for variant in ("base","shared_pbr","v56_ref","v57b"):print("FOLD_OUTER",fold,variant,fmt(mr["outer",fold,18,variant]))
    for split in ("selection","outer"):
        for fold in FOLDS:print("FOLD_MAE_GAIN",split,fold,[round(g(split,fold,seed)["MAE_exact"],6) for seed in SEEDS.values()])
    for job in JOBS:
        d=OUT/"jobs"/job;rr=read(d/"outer_report.json")
        print("JOB",job,"best",read(d/"training_report.json")["best"]["single"]["epoch"],"replay_max_abs",read(d/"replay.json")["max_abs"],
              "FIT_MAE",rr["fit_metrics"]["MAE_exact"],"FIT_WRONG",rr["fit_wrong"],"/",rr["fit_nonzero"],
              "train_mse",rr["selected_train_mse"],"train_pbr",rr["selected_train_pbr"],"fusion_calls",rr["selected_fusion_calls"])
        print("BRANCH",job,"native",fmt(rr["branch_metrics"]["native"]),"nonlinear",fmt(rr["branch_metrics"]["nonlinear"]),
              "score_gap",rr["branch_metrics"]["score_gap"],"sign_disagreement",rr["branch_metrics"]["sign_disagreement"])
    print("DIAGNOSTIC",diagnostic)
    print("=== V57B_RESULT_END ===",flush=True)

def numpy_self_test():
    import math
    act=lambda x:.5*x*(1+np.vectorize(math.erf)(x/np.sqrt(2.)))
    g=np.full((2,3),1/3.);t=np.ones((2,DIM));a=-t;v=np.zeros_like(t)
    f=weighted_sum(g,t,a,v);old_h=act(f);new_h=weighted_sum(g,act(t),act(a),act(v))
    require(np.array_equal(f,v) and np.all(new_h>old_h),"Nonlinear dispersion sensitivity")
    require(np.allclose(weighted_sum(g,act(t),act(t),act(t)),act(weighted_sum(g,t,t,t)),atol=1e-12,rtol=0),"Identical summary parity")
    p1=np.array([-1.,0.,2.,3.]);p2=np.array([1.,-.4,1.,2.]);y=np.array([-1.,.2,2.,1.])
    p=(p1+p2)*.5
    require(abs(.5*((p1-y)**2+(p2-y)**2).mean()-((p-y)**2).mean()-.25*((p1-p2)**2).mean())<1e-12,"Joint MSE identity")
    print("V57B_NUMPY_SELF_TEST_PASS",flush=True)

def self_test():
    numpy_self_test();old.self_test()
    from model.module_layer import GatedFusion_mlp
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(18);model=torch.nn.Module();model.cls_head=GatedFusion_mlp(DIM)
        head=model.cls_head;head.eval()
        # Fixed equal gate for exact same weighted input and different dispersion.
        with torch.no_grad():head.gate[0].weight.zero_();head.gate[0].bias.zero_()
        x=torch.randn(3,DIM,requires_grad=True);z=torch.zeros_like(x)
        native=head(x,-x,z);zero=head(z,z,z);same=head(x,x,x)
        require(torch.equal(native,zero),"Native equal mean check")
        stats={}
        with nonlinear_fusion(model,stats,inspect=True):
            mixed=head(x,-x,z);other=head(z,z,z);same2=head(x,x,x)
            require(torch.allclose(zero,other,atol=2e-6,rtol=0) and torch.allclose(same,same2,atol=2e-6,rtol=0),"Zero dispersion parity")
            require((mixed-other).abs().max()>1e-6,"No dispersion sensitivity")
            mixed.square().mean().backward()
            require(x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum()>0,"Fusion gradient")
            for lin in (head.gate[0],head.cls_head[0],head.cls_head[3]):
                require(lin.weight.grad is not None and torch.isfinite(lin.weight.grad).all() and lin.weight.grad.abs().sum()>0,"Head gradient")
        verify_coverage(stats,9,3,True)
        require(torch.equal(head(x,-x,z),native),"Fusion patch persisted")
        # Native and candidate call dropout exactly once with identical shape.
        head.train();torch.manual_seed(21);_=head(x,-x,z);state=torch.get_rng_state()
        torch.manual_seed(21)
        stats={}
        with nonlinear_fusion(model,stats):
            pp=head(x,-x,z).reshape(-1)
            target=torch.tensor([1.,-1.,0.])
            pn,pv=stats["branches"]
            loss,mse,pen=joint_objective(stats,pp,target)
            require(torch.allclose(mse,(pp-target).square().mean()+.25*(pn-pv).square().mean(),atol=1e-6,rtol=0),"Joint MSE identity")
            require(torch.isfinite(loss) and torch.allclose(loss,mse+pen,atol=1e-6,rtol=0),"Joint objective")
        require(torch.equal(state,torch.get_rng_state()),"Dropout RNG consumption changed")
    print("V57B_CPU_SELF_TEST_PASS",flush=True)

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
        require(not bad,"STOP_SAFE_V57B_PHASE_FAILED "+stage)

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
    decision="STOP_SAFE_V57B_SELECTION_FUTILITY"
    atomic(OUT/"report.json",dict(status="complete",decision=decision,spec=SPEC,selection=rows,original_valid_access=False,original_test_release=False))
    print("=== V57B_RESULT_BEGIN ==="); print("RUN",OUT,"DECISION",decision,"TEST_RELEASE=False OUTER_SCORED=False")
    print("SELECTION",rows);print("=== V57B_RESULT_END ===",flush=True)
    return True

def run(gpus):
    context(); self_test(); preserve_check()
    require(torch.cuda.is_available() and gpus==[3] and torch.cuda.device_count()>3,"GPU list")
    require(not any(p.exists() for p in (OUT,LOG,ARCHIVE,Path(str(ARCHIVE)+".tmp"))),"Existing output; preserve it")
    print("V57B_RUN",OUT,"LOG",LOG,"RESULT",ARCHIVE,flush=True)
    l=manifest_record(); OUT.mkdir(parents=True); (OUT/"jobs").mkdir(); (OUT/"smoke").mkdir(); (OUT/"audit").mkdir(); LOG.mkdir(parents=True)
    try:
        atomic(OUT/"locked_manifest.json",l)
        phase("audit",gpus); a=audit_record(); atomic(OUT/"audit_lock.json",a)
        if not a["passed"]:
            atomic(OUT/"report.json",dict(status="complete",decision="STOP_SAFE_V57B_AUDIT_FAILED",audit=a,spec=SPEC,limitations=LIMITS,original_valid_access=False,original_test_release=False))
            pack(ARCHIVE); print("STOP_SAFE_V57B_AUDIT_FAILED",a,flush=True); return
        phase("smoke",gpus); phase("train",gpus); lock_training(); phase("replay",gpus)
        atomic(OUT/"release.json",release_record())
        if selection_futility():
            preserve_check();pack(ARCHIVE);print("V57B_ARCHIVE_CHECK_PASS",ARCHIVE,flush=True);return
        phase("score",gpus); merge()
        preserve_check(); require(get_lock()==manifest_record(),"Historical references changed"); pack(ARCHIVE); print("V57B_ARCHIVE_CHECK_PASS",ARCHIVE,flush=True)
    except Exception:
        p=ARCHIVE.with_name(ARCHIVE.name[:-7]+"_failed.tar.gz")
        try: pack(p); print("Failure archive",p,flush=True)
        except Exception as e: print("Failure archive error",e,flush=True)
        raise

def main():
    os.chdir(ROOT); p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test"); sub.add_parser("preflight")
    q=sub.add_parser("run"); q.add_argument("--gpus",default="3"); q.add_argument("--tag",default=time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid()))
    for mode in ("audit","smoke","train","replay","score"):
        q=sub.add_parser(mode); q.add_argument("--tag",required=True); q.add_argument("--job",choices=JOBS,required=True); q.add_argument("--device",type=int,required=True)
    a=p.parse_args()
    if hasattr(a,"tag"): locations(a.tag)
    if a.mode=="self-test": self_test()
    elif a.mode=="preflight":
        preserve_check(); l=manifest_record()
        print("V57B_PREFLIGHT_PASS", {f:dict(manifest_sha256=r["manifest_sha256"],counts=r["fold"]["counts"],choice=r["choice"]["epoch"]) for f,r in l["refs"].items()},flush=True)
    elif a.mode=="run": run([int(x) for x in a.gpus.split(",")])
    elif a.mode=="audit": audit(a.job,a.device)
    elif a.mode=="smoke": smoke(a.job,a.device)
    elif a.mode=="train": train(a.job,a.device)
    else: score(a.job,a.device,a.mode=="score")
if __name__=="__main__": main()


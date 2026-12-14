"""V191 matched-evidence training on fixed Full-EACA, three seeds.
MSE + detached counterfactual error comparator on every fourth batch.
Train/Valid first. Release original MOSI Test only if prespecified screen passes.
One fixed candidate, no architecture change, no MOSEI.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, csv, gc
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import TEXT_train_v18 as fair
import TEXT_mechanism_audit_v19 as diag
import TEXT_train_v17 as ordinal
import TEXT_train_v163 as strict
import TEXT_train_v161 as dual
import TEXT_train_v15 as v15
import TEXT_determinism_audit_v162 as det
import TEXT_train_v3 as tr
import TEXT_test_v3 as test
import TEXT_utility_audit_v7 as v7
from TEXT_valid_audit import seed_all, sha256
from core.metric import MetricsTop
from core.scheduler import get_scheduler

PROTOCOL = "V191 EACA matched-evidence loss; strict paired original MOSI; Valid gate"
SEEDS = (18,1111,1112)
MODELS = ("v34a","match")
JOBS = {"match"+str(s):dict(model="match",seed=s,ref="s18a" if s==18 else "s"+str(s)) for s in SEEDS}
OLD_PROTOCOL = "V172 MOSI original splits; strict paired scalar vs EM; locked Test"
RULES = ("mae","has0")
EPOCHS = 200
PAPER = test.PAPER
require,read,atomic = v15.require,v15.read,v15.atomic
PINS=fair.PINS
PINS19={
 "manifest.json":"0d24ac7b952f0ead1e9a8ef2ffe5d5d71854f3d78229f7cffa1f03e159d75698",
 "report.json":"7ee7b808555a99d4255569c4816b48864ea90cd0e518e827c1581eea8da66e9f",
 "jobs/base18/report.json":"a57bbe3906cafddf305a023d80bea1109ef88fdd0c598b3574d51ae26026f408",
 "jobs/base1111/report.json":"7fe07f881b157f9abffdc4f4302850714c9934acc1427187cc5ffd847fad5f9c",
 "jobs/base1112/report.json":"5bec297daf31473ea3a43a00b6f5b7845351f55dfe56211c7794e8f5cb1b31c4"}
OBJECTIVE=dict(name="mse_plus_detached_counterfactual_excess_absolute_error",weight=.2,batch_stride=4,donor_seed_offset=1910000,margin=0.0)
GATE=dict(mean_mae_gain=.005,min_positive_seeds=2,min_non0_gain=0.,max_has0_drop=.005,max_corr_drop=.005,max_acc5_drop=.01,max_acc7_drop=.01,max_mismatch_mae_increase=.005,max_blank_mae_increase=.005,max_penalty_increase=.01)
LIMITS=["One fixed training candidate, no architecture or parameter count change.",
 "Detached comparator cannot directly reward worsening wrong-clue predictions; learned model can still change them indirectly.",
 "Comparator is not a semantic matching classifier or proof of explanation correctness; loss may act as hard-example weighting.",
 "No generic MAE regularizer control in this first efficacy screen; if positive, require matched-compute objective ablation before claiming comparator-specific effect.",
 "Validation used for selection and screen; not a new independent holdout.",
 "Original MOSI Test previously examined; locked release is retrospective, not blind.",
 "Conditional video bootstrap excludes seed-population uncertainty.",
 "Original V172 baseline is same protocol; candidate adds extra forward compute.",
 "Only minimum Valid MAE gates release; Has0 is supplementary, latest tie; no post-Test model/seed choice.",
 "No MOSEI. Trusted pickle deserializes container; only Train/Valid objects accessed before release."]

def prior(root,v172_root):
    return fair.prior(root,v172_root)

def diagnostic(root,base_root,old):
    root=Path(root); base_root=Path(base_root)
    for n,h in PINS19.items(): require(sha256(root/n)==h,"V19 pin mismatch "+n)
    m=read(root/"manifest.json"); r=read(root/"report.json")
    require(m["git_commit"]=="d22a837a16dae90d191f24a762c106a8e461db38" and m["protocol"]==diag.PROTOCOL and m["valid"]==old["splits"]["valid"] and m["data_sha256"]==old["data_sha256"] and m["bert_hashes"]==old["bert_hashes"] and m["repeats"]==diag.REPEATS and r["status"]=="complete" and r["manifest_sha256"]==PINS19["manifest.json"] and r["mask_screen"]["passed"] is False,"V19 diagnostic binding mismatch")
    for s in SEEDS:
        j="base"+str(s); d=root/"jobs"/j; a=read(d/"report.json")
        require(a["status"]=="complete" and a["job"]==j and a["manifest_sha256"]==PINS19["manifest.json"] and a["checkpoint"]==m["jobs"][j] and a["clean_replay_max_abs"]==0. and a["state_unchanged"] is True,"V19 job mismatch")
        for n in ("predictions.npz","interventions.npz"): require(sha256(d/n)==a["files"][n],"V19 artifact changed "+j+"/"+n)
        vd=base_root/"jobs"/j; z=dual.load_npz(d/"predictions.npz"); b=dual.load_npz(vd/"valid_epochs.npz"); ep=read(vd/"training_report.json")["best"]["mae"]["epoch"]
        dual.paired(z,b); bind(dict(z,pred=z["clean"][0]),old["splits"]["valid"])
        require(np.array_equal(z["clean"][0],b["pred"][ep-1]) and z["clue_mismatch"].shape==(diag.REPEATS,229) and z["clue_blank"].shape==(1,229),"V19 clean/condition mismatch")
    return m


def partition_info(y,ids,g):
    require(torch.isfinite(y).all() and (y.abs()<=3).all(),"Invalid labels")
    return dict(n=len(y),ids=ids.tolist(),groups=g.tolist(),labels_sha256=det.array_hash(y.numpy()))

def bind(z,info):
    p,y,i,g=[z[k] for k in ("pred","labels","ids","groups")]
    require(i.tolist()==info["ids"] and g.tolist()==info["groups"] and det.array_hash(y)==info["labels_sha256"] and p.shape==y.shape==i.shape==g.shape==(info["n"],) and np.isfinite(p).all() and np.isfinite(y).all(),"Array binding failed")

def disjoint(a,b):
    require(not set(a["ids"])&set(b["ids"]) and not set(a["groups"])&set(b["groups"]),"Video/ID overlap")

def load_train_valid(ma):
    train,ty,ti,tg=v15.dataset(ma); valid,vy,vi,vg=tr.load_split(ma,"valid")
    require(len(vy)==229,"Unexpected Valid size")
    info={"train":partition_info(ty,ti,tg),"valid":partition_info(vy,vi,vg)}
    disjoint(info["train"],info["valid"])
    return train,ty,valid,vy,vi,vg,info

def get_lock(out):
    l=read(Path(out)/"locked_manifest.json")
    require(l["protocol"]==PROTOCOL and l["git_commit"]==v15.head() and l["jobs"]==JOBS and tuple(l["rules"])==RULES and l["epochs"]==EPOCHS and l["batch_size"]==v15.BATCH and l["prior_pins"]==PINS and l["v19_pins"]==PINS19 and l["objective"]==OBJECTIVE and l["gate"]==GATE and l["paper"]==PAPER and l["selection"]=={"mae":"min exact Valid MAE; earliest tie","has0":"max Valid Has0 Acc2; latest tie"},"Manifest mismatch")
    old=prior(l["prior"],l["v172_prior"])
    require(l["bert_hashes"]==old["bert_hashes"] and l["splits"]==old["splits"] and sha256(l["data"])==l["data_sha256"]==v15.DATA_SHA,"Input changed")
    for n,h in PINS19.items(): require(sha256(Path(l["v19_prior"])/n)==h,"V19 pin mismatch")
    return l


def prepare(a):
    old=prior(a.prior,a.v172_prior)
    diagnostic(a.v19_prior,a.v172_prior,old)
    require(sha256(a.data)==v15.DATA_SHA and det.fingerprint_bert(a.bert_path)==old["bert_hashes"],"Data/BERT changed")
    ma=v15.args_for(a.data,a.bert_path,-1); *_,info=load_train_valid(ma)
    require(info==old["splits"],"Original Train/Valid differs from V172")
    for s in SEEDS:
        fair.verify(Path(a.v172_prior),dict(old,prior=str(Path(a.prior).resolve())),"base"+str(s),archived=True)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=False); (out/"jobs").mkdir()
    atomic(out/"locked_manifest.json",dict(protocol=PROTOCOL,git_commit=v15.head(),jobs=JOBS,rules=RULES,epochs=EPOCHS,batch_size=v15.BATCH,selection=old["selection"],paper=PAPER,prior_pins=PINS,v19_pins=PINS19,v19_prior=str(Path(a.v19_prior).resolve()),objective=OBJECTIVE,gate=GATE,prior=str(Path(a.prior).resolve()),v172_prior=str(Path(a.v172_prior).resolve()),data=str(Path(a.data).resolve()),data_sha256=v15.DATA_SHA,bert_path=str(Path(a.bert_path).resolve()),bert_hashes=old["bert_hashes"],splits=info,limitations=LIMITS))
    get_lock(out); print("V191_PREPARE_COMPLETE", {k:v["n"] for k,v in info.items()},flush=True)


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

def build(l,j,ma):
    ref=JOBS[j]["ref"]; seed=JOBS[j]["seed"]
    seed_all(seed); model=tr.TEXTV3(ma,"reverse"); initial=det.full_state(model); model=model.to(ma.device_obj)
    seed_all(seed+300000); opt,gp=v15.make_optimizer(model,"v34a")
    init=dict(baseline_full_state=initial,full_state=initial,rng=det.rng_state(ma.device_obj),group_params=gp)
    historical=read(Path(l["v172_prior"])/"jobs"/("base"+str(seed))/"initial.json")
    require(init==historical,"Paired V172 initialization changed")
    require(sum(p.numel() for p in model.parameters() if p.requires_grad)==v15.PARAMS,"Parameter count changed")
    return model,opt,init


def evaluate(model,x,y,ma,j):
    _,p,_=tr.evaluate(model,x,y,ma,MetricsTop().getMetics("mosi"))
    return v15.both_metrics(p,y.numpy()),p,None


def counterfactual_loss(p,q,y):
    # No gradient through q. Do not explicitly maximize mismatched error.
    excess=(p.reshape(-1)-y.reshape(-1)).abs()-(q.detach().reshape(-1)-y.reshape(-1)).abs()
    return excess.relu().mean(),excess

def donor_plan(groups,seed,e):
    return diag.donor_indices(np.asarray(groups),np.random.default_rng(seed+OBJECTIVE["donor_seed_offset"]+e))

def epoch_train(model,opt,x,y,ma,j,e,groups,smoke=False):
    model.train()
    order=np.random.default_rng(ma.seed+100000+e).permutation(len(y))
    donor=donor_plan(groups,ma.seed,e)
    total=0.; mse_sum=0.; aux_sum=0.; active=0; ncf=0; cf_batches=0; seen=0; gap=0.
    starts=list(range(0,len(order),ma.batch_size))
    if smoke: starts=[starts[0],starts[-1]]
    for start in starts:
        ix=order[start:start+ma.batch_size]; b,target=tr.make_batch(x,y,ix,ma.device_obj)
        opt.zero_grad(set_to_none=True)
        use_cf=smoke or (start//ma.batch_size)%OBJECTIVE["batch_stride"]==0
        if use_cf:
            # Same full-batch shape/text/audio/visual; one cross-video donor per
            # recipient, both explanation streams swapped together. Restore RNG
            # so the clean branch consumes its original stochastic sequence.
            wrong=dict(b,**{k:x[k][donor[ix]].to(ma.device_obj) for k in ("audio_clue","visual_clue")})
            devices=[] if ma.device_obj.type=="cpu" else [ma.device_obj.index]
            with torch.random.fork_rng(devices=devices),torch.no_grad():
                q=model(**wrong).reshape(-1)
            del wrong
            require(q.shape==target.reshape(-1).shape and torch.isfinite(q).all().item(),"Invalid comparator")
        p=model(**b).reshape(-1); mse=torch.nn.functional.mse_loss(p,target.reshape(-1)); loss=mse
        if use_cf:
            aux,excess=counterfactual_loss(p,q,target)
            loss=mse+OBJECTIVE["weight"]*aux
            ncf+=len(ix); cf_batches+=1; active+=int((excess.detach()>0).sum()); gap+=float(excess.detach().sum()); aux_sum+=float(aux.detach())*len(ix)
        require(torch.isfinite(loss).item(),"Nonfinite train loss")
        loss.backward(); opt.step(); total+=float(loss.detach())*len(ix); mse_sum+=float(mse.detach())*len(ix); seen+=len(ix)
    require(seen>0 and ncf>0,"No comparator examples")
    return total/seen,dict(mse=mse_sum/seen,aux_on_compared=aux_sum/ncf,active_fraction=active/ncf,signed_error_gap=gap/ncf,compared_samples=ncf,compared_batches=cf_batches,seen=seen,donor_sha256=det.array_hash(donor))


def criteria(m):
    return {"mae":float(m["MAE_exact"]),"has0":-float(m["Has0_acc_2"])}

def choices(h):
    return {k:min(h,key=lambda r:(criteria(r["metrics"])[k],r["epoch"] if k=="mae" else -r["epoch"]))["epoch"] for k in RULES}

def smoke(a):
    out=Path(a.out); l=get_lock(out); results={}
    for j in ("match18",):
        ma,env,data=setup(l,j,a.device); x,y,v,vy,*_=data
        model,opt,init=build(l,j,ma); sch=get_scheduler(opt,SimpleNamespace(n_epochs=EPOCHS))
        loss,rps=epoch_train(model,opt,x,y,ma,j,1,l["splits"]["train"]["groups"],True); m,_,_=evaluate(model,v,vy,ma,j)
        results[j]=dict(initial=init,train_loss=loss,contrast_diagnostic=rps,metrics=m)
        del model,opt,sch,data,x,y,v,vy; gc.collect(); torch.cuda.empty_cache()
    atomic(out/"smoke.json",dict(status="pass",manifest_sha256=sha256(out/"locked_manifest.json"),results=results)); print("V191_GPU_SMOKE_PASS",flush=True)

def train(a):
    out=Path(a.out); l=get_lock(out); j=a.job; d=out/"jobs"/j
    sm=read(out/"smoke.json"); require(sm["status"]=="pass" and sm["manifest_sha256"]==sha256(out/"locked_manifest.json"),"Smoke missing")
    ma,env,data=setup(l,j,a.device); x,y,v,vy,vi,vg,_=data
    model,opt,init=build(l,j,ma); sch=get_scheduler(opt,SimpleNamespace(n_epochs=EPOCHS)); d.mkdir(exist_ok=False)
    cfg=dict(protocol=PROTOCOL,job=j,**JOBS[j],manifest_sha256=sha256(out/"locked_manifest.json"),epochs=EPOCHS,batch_size=v15.BATCH,loss=OBJECTIVE["name"],objective=OBJECTIVE,strict=True,group_params=init["group_params"])
    atomic(d/"config.json",cfg); atomic(d/"initial.json",init); atomic(d/"environment.json",env)
    best={}; preds=[]; probs=[]
    for e in range(1,EPOCHS+1):
        bl,ol=v15.check_lr(opt,"v34a"); loss,rps=epoch_train(model,opt,x,y,ma,j,e,l["splits"]["train"]["groups"]); m,p,q=evaluate(model,v,vy,ma,j); preds.append(p.copy())
        if q is not None: probs.append(q.copy())
        det.append(d/"history.jsonl",dict(epoch=e,bert_lr=bl,other_lr=ol,train_loss=loss,contrast_diagnostic=rps,metrics=m,valid_sha256=det.array_hash(p),prob_sha256=None if q is None else det.array_hash(q),full_state=det.full_state(model),rng=det.rng_state(ma.device_obj)))
        for k,c in criteria(m).items():
            if k not in best or c<best[k]["criterion"] or (k=="has0" and c==best[k]["criterion"]):
                best[k]=dict(epoch=e,criterion=c,metrics=m); tr.atomic_checkpoint(d/(k+".pth"),model,e,m,cfg)
        sch.step(); atomic(d/"progress.json",dict(completed_epochs=e,best=best))
        print("V191_EPOCH",j,e,m["MAE_exact"],m["Has0_acc_2"],{k:b["epoch"] for k,b in best.items()},flush=True)
    arr=dict(pred=np.stack(preds),labels=vy.numpy(),ids=vi,groups=vg)
    if probs: arr["prob"]=np.stack(probs)
    np.savez_compressed(d/"valid_epochs.npz",**arr)
    for k,b in best.items(): b["checkpoint_sha256"]=sha256(d/(k+".pth"))
    files={n:sha256(d/n) for n in ("config.json","initial.json","environment.json","history.jsonl","valid_epochs.npz","progress.json")}
    atomic(d/"training_report.json",dict(status="complete",config=cfg,best=best,files=files)); print("V191_TRAIN_COMPLETE",j,flush=True)

def verify(out,l,j,archived=False):
    d=out/"jobs"/j; r=read(d/"training_report.json"); cfg=read(d/"config.json")
    require(r["status"]=="complete" and cfg==r["config"] and cfg["protocol"]==l["protocol"] and cfg["job"]==j and all(cfg[k]==v for k,v in l["jobs"][j].items()) and cfg["epochs"]==EPOCHS and cfg["batch_size"]==v15.BATCH and cfg["manifest_sha256"]==sha256(out/"locked_manifest.json") and cfg["strict"] is True and cfg["loss"]==OBJECTIVE["name"] and cfg["objective"]==OBJECTIVE,"Training binding mismatch")
    for n,h in r["files"].items(): require(sha256(d/n)==h,"Artifact changed "+j+"/"+n)
    init=read(d/"initial.json"); ref=l["jobs"][j]["ref"]; hist_init=read(Path(l["prior"])/"jobs"/ref/"initial.json")
    require(all(init[k]==hist_init[k] for k in ("full_state","rng","group_params")) and init["group_params"]==cfg["group_params"],"Initialization mismatch")
    env=read(d/"environment.json"); refenv=read(Path(l["prior"])/"jobs"/ref/"environment.json"); require(all(env[k]==refenv[k] for k in strict.ENV_KEYS),"Environment mismatch")
    h=det.lines(d/"history.jsonl"); z=dual.load_npz(d/"valid_epochs.npz")
    require([r["epoch"] for r in h]==list(range(1,EPOCHS+1)) and z["pred"].shape==(EPOCHS,229),"Incomplete training")
    refdir=Path(l["prior"])/"jobs"/ref
    require(sha256(refdir/"epoch_trace.jsonl")==read(refdir/"training_report.json")["files"]["epoch_trace.jsonl"],"Historical schedule fingerprint changed")
    oldh=det.lines(refdir/"epoch_trace.jsonl")
    require(len(oldh)==EPOCHS,"Historical schedule incomplete")
    require("prob" not in z,"Unexpected scalar probability")
    for idx,(row,old,p) in enumerate(zip(h,oldh,z["pred"])):
        require(all(row[k]==old[k] for k in ("epoch","bert_lr","other_lr")) and np.isfinite(row["train_loss"]),"Schedule/loss mismatch")
        a=row["contrast_diagnostic"]; donor=donor_plan(l["splits"]["train"]["groups"],cfg["seed"],idx+1)
        n=l["splits"]["train"]["n"]; starts=list(range(0,n,v15.BATCH))[::OBJECTIVE["batch_stride"]]; count=sum(min(v15.BATCH,n-s) for s in starts)
        require(a["donor_sha256"]==det.array_hash(donor) and a["seen"]==n and a["compared_samples"]==count and a["compared_batches"]==len(starts) and 0<=a["active_fraction"]<=1 and a["aux_on_compared"]>=0 and all(np.isfinite(a[k]) for k in ("mse","aux_on_compared","signed_error_gap")) and abs(row["train_loss"]-a["mse"]-OBJECTIVE["weight"]*a["aux_on_compared"]*count/n)<1e-6,"Comparator trace mismatch")
        bind(dict(z,pred=p),l["splits"]["valid"])
        require(det.array_hash(p)==row["valid_sha256"] and v15.both_metrics(p,z["labels"])==row["metrics"],"Valid prediction/metric mismatch")
        if "prob" in z: require(det.array_hash(z["prob"][idx])==row["prob_sha256"],"Probability changed")
    ch=choices(h); pr=read(d/"progress.json")
    require(pr["completed_epochs"]==EPOCHS and set(r["best"])==set(RULES),"Incomplete choices")
    for k,b in r["best"].items():
        row=h[b["epoch"]-1]; require(ch[k]==b["epoch"] and criteria(row["metrics"])[k]==b["criterion"] and row["metrics"]==b["metrics"] and pr["best"][k]=={n:b[n] for n in ("epoch","criterion","metrics")} and (archived or sha256(d/(k+".pth"))==b["checkpoint_sha256"]),"Checkpoint/selection mismatch")
    return r,h,z

def lock_training(a):
    out=Path(a.out); l=get_lock(out); require(not (out/"training_lock.json").exists(),"Already locked")
    for j in JOBS:
        verify(out,l,j)
        b=read(Path(l["v172_prior"])/"jobs"/("base"+str(JOBS[j]["seed"]))/"initial.json")
        e=read(out/"jobs"/j/"initial.json")
        require(b==e,"Paired initialization mismatch")
    atomic(out/"training_lock.json",dict(protocol=PROTOCOL,manifest_sha256=sha256(out/"locked_manifest.json"),reports={j:sha256(out/"jobs"/j/"training_report.json") for j in JOBS})); print("V191_TRAINING_LOCK_COMPLETE",flush=True)


def locked(out):
    t=read(out/"training_lock.json"); require(t["protocol"]==PROTOCOL and t["manifest_sha256"]==sha256(out/"locked_manifest.json") and set(t["reports"])==set(JOBS),"Training lock mismatch")
    for j,h in t["reports"].items(): require(sha256(out/"jobs"/j/"training_report.json")==h,"Training report changed")

def replay_hashes(out):
    result={}
    for j in JOBS:
        d=out/"jobs"/j; r=read(d/"replay.json"); b=read(d/"training_report.json")["best"]
        require(sha256(d/"valid_robustness.npz")==r["robustness_sha256"],"Robustness file changed")
        require(r["job"]==j and r["lock_sha256"]==sha256(out/"training_lock.json") and set(r["rules"])==set(RULES),"Replay binding mismatch")
        for k,q in r["rules"].items(): require(q["epoch"]==b[k]["epoch"] and q["checkpoint_sha256"]==b[k]["checkpoint_sha256"] and q["max_abs"]==0. and q["prob_max_abs"]==(0. if JOBS[j]["model"]=="em" else None),"Replay failed")
        result[j]=sha256(d/"replay.json")
    return result

def check_release(out):
    locked(out); rel=read(out/"release.json"); sc=read(out/"screen.json")
    require(sc["passed"] is True and sc["lock_sha256"]==sha256(out/"training_lock.json") and sc["replays"]==replay_hashes(out) and sc["gate"]==GATE,"Screen gate not passed")
    require(rel["explicit_test_authorization"] is True and rel["lock_sha256"]==sha256(out/"training_lock.json") and rel["replays"]==replay_hashes(out) and rel["screen_sha256"]==sha256(out/"screen.json"),"Test release mismatch")


def release(a):
    out=Path(a.out); l=get_lock(out); locked(out); require(a.release_test,"Explicit --release-test required"); require(not (out/"release.json").exists(),"Already released")
    sc=read(out/"screen.json")
    require(sc==screen_result(out,l) and sc["passed"] is True,"STOP_SAFE_V191_VALID_SCREEN_FAILED")
    atomic(out/"release.json",dict(explicit_test_authorization=True,lock_sha256=sha256(out/"training_lock.json"),replays=replay_hashes(out),screen_sha256=sha256(out/"screen.json"))); print("V191_TEST_RELEASE_COMPLETE",flush=True)


def score(a,is_test=False):
    out=Path(a.out); l=get_lock(out); locked(out); j=a.job; d=out/"jobs"/j
    if is_test: check_release(out)
    filename="test_report.json" if is_test else "replay.json"; require(not (d/filename).exists(),"Already evaluated")
    r,h,z=verify(out,l,j); ma,env,data=setup(l,j,a.device); _,_,v,vy,vi,vg,_=data; dual.paired(dict(ids=vi,groups=vg,labels=vy.numpy()),z)
    if is_test:
        x,y,i,g=test.load_test(ma); info=partition_info(y,i,g)
        for part in l["splits"].values(): disjoint(info,part)
    result={}; robustness_sha=None
    for k,b in r["best"].items():
        model,opt,_=build(l,j,ma); del opt; ck=torch.load(d/(k+".pth"),map_location="cpu")
        require(ck["config"]==r["config"] and ck["epoch"]==b["epoch"] and ck["metrics"]==b["metrics"] and ck["epoch_semantics"]=="actual completed epoch","Checkpoint metadata mismatch")
        model.load_state_dict(ck["state_dict"],strict=True); del ck
        require(det.full_state(model)==h[b["epoch"]-1]["full_state"],"Checkpoint tensor mismatch")
        model.eval().requires_grad_(False); _,p,q=evaluate(model,v,vy,ma,j); idx=b["epoch"]-1
        diff=float(np.max(np.abs(p-z["pred"][idx]))); pdiff=None if q is None else float(np.max(np.abs(q-z["prob"][idx])))
        require(diff==0. and pdiff in (None,0.),"Strict Valid replay failed")
        row=dict(epoch=b["epoch"],checkpoint_sha256=b["checkpoint_sha256"],max_abs=diff,prob_max_abs=pdiff)
        if not is_test and k=="mae":
            robustness_sha=robustness(model,ma,v,vy,vi,vg,p,l,j,d)
        if is_test:
            m,p,q=evaluate(model,x,y,ma,j); arr=dict(pred=p,labels=y.numpy(),ids=i,groups=g)
            if q is not None: arr["prob"]=q
            bind(arr,info); path=d/(k+"_test.npz"); np.savez_compressed(path,**arr)
            row.update(metrics=m,predictions_sha256=sha256(path))
        result[k]=row; del model; gc.collect(); torch.cuda.empty_cache()
    atomic(d/filename,dict(job=j,lock_sha256=sha256(out/"training_lock.json"),release_sha256=sha256(out/"release.json") if is_test else None,test_info=info if is_test else None,rules=result,robustness_sha256=robustness_sha)); print("V191_TEST_SCORE_COMPLETE" if is_test else "V191_REPLAY_PASS",j,flush=True)

def robustness(model,ma,v,vy,vi,vg,p,l,j,d):
    s=JOBS[j]["seed"]; source=Path(l["v19_prior"])/"jobs"/("base"+str(s)); r=read(source/"report.json")
    require(sha256(source/"report.json")==PINS19["jobs/base"+str(s)+"/report.json"] and sha256(source/"interventions.npz")==r["files"]["interventions.npz"],"V19 donor plans changed")
    z=dual.load_npz(source/"interventions.npz"); ps=[]
    for k in range(diag.REPEATS):
        ix=z["donor_"+str(k)]; require(np.array_equal(np.sort(ix),np.arange(len(vy))) and np.all(vg!=vg[ix]),"Invalid Valid donor")
        wrong=dict(v,**{key:v[key][ix] for key in ("audio_clue","visual_clue")})
        _,q,_=evaluate(model,wrong,vy,ma,j); ps.append(q)
    _,blank,_=evaluate(model,diag.clue_blank(v,model.bertmodel.get_tokenizer()),vy,ma,j)
    file=d/"valid_robustness.npz"; np.savez_compressed(file,ids=vi,groups=vg,labels=vy.numpy(),clean=p[None,:],clue_mismatch=np.stack(ps),clue_blank=blank[None,:])
    return sha256(file)

def screen_result(out,l):
    locked(out); rh=replay_hashes(out); oldroot=Path(l["v172_prior"]); prior19=Path(l["v19_prior"])
    diagnostic(prior19,oldroot,prior(l["prior"],oldroot))
    results={}; deltas=[]; groups=None
    for j in JOBS:
        s=JOBS[j]["seed"]; d=out/"jobs"/j; r,_,z=verify(out,l,j); a=dual.load_npz(d/"valid_robustness.npz")
        b=dual.load_npz(prior19/"jobs"/("base"+str(s))/"predictions.npz"); dual.paired(a,b); dual.paired(a,z)
        require(np.array_equal(a["clean"][0],z["pred"][r["best"]["mae"]["epoch"]-1]),"Screen clean binding")
        for k,n in (("clean",1),("clue_mismatch",diag.REPEATS),("clue_blank",1)):
            require(a[k].shape==b[k].shape==(n,229) and np.isfinite(a[k]).all(),"Invalid robustness predictions")
        y=a["labels"]; groups=a["groups"]
        m0=v15.both_metrics(b["clean"][0],y); m1=v15.both_metrics(a["clean"][0],y)
        dlt=np.abs(b["clean"][0].astype(float)-y)-np.abs(a["clean"][0].astype(float)-y); deltas.append(dlt)
        e0={k:float(diag.errs(b,k).mean()) for k in ("clean","clue_mismatch","clue_blank")}
        e1={k:float(diag.errs(a,k).mean()) for k in e0}
        results[str(s)]=dict(base=m0,candidate=m1,gains=test.improvements(m0,m1),mae_gain=float(dlt.mean()),base_conditions=e0,candidate_conditions=e1)
    mean=lambda v:float(np.mean(v))
    gains={k:mean([r["gains"][k] for r in results.values()]) for k in results["18"]["gains"]}
    increases={k:mean([r["candidate_conditions"][k]-r["base_conditions"][k] for r in results.values()]) for k in ("clue_mismatch","clue_blank")}
    penalties={k:mean([(r["candidate_conditions"][k]-r["candidate_conditions"]["clean"])-(r["base_conditions"][k]-r["base_conditions"]["clean"]) for r in results.values()]) for k in increases}
    d=np.stack(deltas).mean(0); positive=sum(r["mae_gain"]>0 for r in results.values())
    checks=dict(mae=float(d.mean())>=GATE["mean_mae_gain"],seeds=positive>=GATE["min_positive_seeds"],non0=gains["Non0_acc_2"]>=GATE["min_non0_gain"],has0=gains["Has0_acc_2"]>=-GATE["max_has0_drop"],corr=gains["Corr"]>=-GATE["max_corr_drop"],acc5=gains["Mult_acc_5"]>=-GATE["max_acc5_drop"],acc7=gains["Mult_acc_7"]>=-GATE["max_acc7_drop"],mismatch=increases["clue_mismatch"]<=GATE["max_mismatch_mae_increase"],blank=increases["clue_blank"]<=GATE["max_blank_mae_increase"],penalty=all(v<=GATE["max_penalty_increase"] for v in penalties.values()))
    return dict(status="complete",passed=all(checks.values()),protocol=PROTOCOL,primary_rule="mae",gate=GATE,checks=checks,by_seed=results,mean_mae_gain=float(d.mean()),positive_seeds=positive,mean_metric_gains=gains,conditional_video_ci=v7.interval(d,groups),corrupted_mae_increases=increases,penalty_increases=penalties,lock_sha256=sha256(out/"training_lock.json"),replays=rh,limitations=LIMITS)

def screen(a):
    out=Path(a.out); l=get_lock(out); require(not (out/"screen.json").exists(),"Already screened")
    s=screen_result(out,l); atomic(out/"screen.json",s)
    print("V191_VALID_SCREEN_PASS" if s["passed"] else "STOP_SAFE_V191_VALID_SCREEN_FAILED",s["checks"],s["mean_mae_gain"],flush=True)

def paper_compare(metrics):
    # Use exact MAE against the paper's rounded reported number. Other metrics
    # retain the original TEXT metric implementation's rounding.
    m=dict(metrics); m["MAE"]=m["MAE_exact"]
    gain=test.improvements(PAPER,m)
    return dict(gains=gain,strictly_better=[k for k,v in gain.items() if v>1e-12],tied=[k for k,v in gain.items() if abs(v)<=1e-12],worse=[k for k,v in gain.items() if v< -1e-12],all_eight_better=all(v>1e-12 for v in gain.values()))

def summarize(rows,arrays):
    stats={}; paired={}; ref=next(iter(arrays.values()))
    for rule in RULES:
        stats[rule]={}
        for model in MODELS:
            rs=[r for r in rows if r["rule"]==rule and r["model"]==model]
            require(len(rs)==3,"Missing independent seeds")
            metrics={k:dict(mean=float(np.mean([r[k] for r in rs])),sd=float(np.std([r[k] for r in rs],ddof=1))) for k in v15.both_metrics(ref["pred"],ref["labels"])}
            stats[rule][model]=dict(metrics=metrics,paper=paper_compare({k:v["mean"] for k,v in metrics.items()}))
        cc={}; ds=[]
        for s in SEEDS:
            b=arrays["base"+str(s),rule]; e=arrays["match"+str(s),rule]; dual.paired(b,e)
            cc[str(s)]=dual.contrast(b,e); ds.append(np.abs(b["pred"].astype(float)-b["labels"])-np.abs(e["pred"].astype(float)-e["labels"]))
        d=np.stack(ds).mean(0); g=ref["groups"]; y=ref["labels"]
        masks={"weak":np.abs(y)<=.5,"medium":(np.abs(y)>.5)&(np.abs(y)<2),"strong_negative":y<=-2,"strong_positive":y>=2}
        paired[rule]=dict(by_seed=cc,mean_mae_gain=float(d.mean()),conditional_video_ci=v7.interval(d,g),positive_seeds=sum(c["mae_gain"]>0 for c in cc.values()),mean_metric_gains={k:float(np.mean([c["metric_gains"][k] for c in cc.values()])) for k in cc["18"]["metric_gains"]},subgroup_gains={k:float(d[m].mean()) for k,m in masks.items() if m.any()})
    return stats,paired

def merge(a):
    out=Path(a.out); l=get_lock(out); check_release(out); require(not (out/"report.json").exists(),"Already merged")
    oldroot=Path(l["v172_prior"]); old=prior(l["prior"],oldroot)
    for name,h in PINS.items(): require(sha256(oldroot/name)==h,"V172 final pin mismatch "+name)
    old=dict(old,prior=l["prior"])
    require(read(oldroot/"report.json")["status"]=="complete","V172 incomplete")
    rows=[]; arrays={}; ref=None; test_info=None
    for s in SEEDS:
        for root,manifest,j,model,archived in ((out,l,"match"+str(s),"match",False),(oldroot,old,"base"+str(s),"v34a",True)):
            d=root/"jobs"/j; r,h,z=(fair.verify(root,manifest,j,archived=True) if archived else verify(root,manifest,j)); q=read(d/"test_report.json")
            require(q["job"]==j and q["lock_sha256"]==sha256(root/"training_lock.json") and q["release_sha256"]==sha256(root/"release.json") and set(q["rules"])==set(RULES),"Test report binding mismatch")
            info=q["test_info"]; require(info["n"]==686,"Test size mismatch")
            for part in l["splits"].values(): disjoint(info,part)
            if test_info is None: test_info=info
            else: require(info==test_info,"Test samples changed")
            for k,b in q["rules"].items():
                p=d/(k+"_test.npz"); chosen=r["best"][k]
                require(b["epoch"]==chosen["epoch"] and b["checkpoint_sha256"]==chosen["checkpoint_sha256"] and b["max_abs"]==0. and b["prob_max_abs"] is None and b["predictions_sha256"]==sha256(p),"Test artifact changed")
                ar=dual.load_npz(p); bind(ar,info)
                if ref is None: ref=ar
                else: dual.paired(ref,ar)
                m=v15.both_metrics(ar["pred"],ar["labels"]); require(m==b["metrics"],"Test metrics mismatch")
                arrays[j,k]=ar; pc=paper_compare(m)
                rows.append(dict(job=j,model=model,seed=s,rule=k,epoch=b["epoch"],valid_mae=chosen["metrics"]["MAE_exact"],valid_has0=chosen["metrics"]["Has0_acc_2"],**m,paper_wins=len(pc["strictly_better"]),paper_all_eight=pc["all_eight_better"]))
    stats,paired=summarize(rows,arrays)
    with (out/"summary.csv").open("w",newline="") as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    combined={j+"_"+k:ar["pred"] for (j,k),ar in arrays.items()}
    np.savez_compressed(out/"test_predictions.npz",labels=ref["labels"],ids=ref["ids"],groups=ref["groups"],**combined)
    atomic(out/"report.json",dict(status="complete",protocol=PROTOCOL,primary_rule="mae",secondary_rule="has0",paper=PAPER,screen_sha256=sha256(out/"screen.json"),rows=rows,three_seed_stats=stats,paired=paired,seed18=[r for r in rows if r["seed"]==18],test_predictions_sha256=sha256(out/"test_predictions.npz"),n_test=686,n_test_groups=len(set(test_info["groups"])),limitations=LIMITS))
    print("V191_PRIMARY",stats["mae"],paired["mae"],flush=True); print("V191_COMPLETE",flush=True)


def self_test():
    fair.self_test(); diag.self_test()
    p=torch.tensor([0.,1.,2.],requires_grad=True); q=torch.tensor([.5,0.,3.],requires_grad=True); y=torch.ones(3)
    loss,excess=counterfactual_loss(p,q,y); loss.backward()
    require(q.grad is None and torch.allclose(p.grad,torch.tensor([-1/3,0.,0.])),"Detached comparator gradient failed")
    rng=torch.random.get_rng_state(); sample=torch.rand(5); torch.random.set_rng_state(rng)
    with torch.random.fork_rng(devices=[]): torch.rand(5)
    require(torch.equal(torch.rand(5),sample),"RNG isolation failed")
    h=[dict(epoch=1,metrics={"MAE_exact":.6,"Has0_acc_2":.85}),dict(epoch=2,metrics={"MAE_exact":.6,"Has0_acc_2":.86}),dict(epoch=3,metrics={"MAE_exact":.7,"Has0_acc_2":.86})]
    require(choices(h)=={"mae":1,"has0":3},"Selection tie rule failed")
    m=dict(PAPER,MAE_exact=PAPER["MAE"]); require(len(paper_compare(m)["tied"])==8,"Paper metric comparison failed")
    print("V191_SELF_TEST_PASS",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test"); q=sub.add_parser("prepare")
    for k in ("data","bert-path","prior","v172-prior","v19-prior","out"): q.add_argument("--"+k,required=True)
    q=sub.add_parser("smoke"); q.add_argument("--out",required=True); q.add_argument("--device",type=int,required=True)
    for mode in ("train","replay","score"):
        q=sub.add_parser(mode); q.add_argument("--out",required=True); q.add_argument("--job",choices=JOBS,required=True); q.add_argument("--device",type=int,required=True)
    for mode in ("lock-training","screen","release","merge"):
        q=sub.add_parser(mode); q.add_argument("--out",required=True)
        if mode=="release": q.add_argument("--release-test",action="store_true")
    a=p.parse_args()
    if a.mode=="self-test": self_test()
    else: {"prepare":prepare,"smoke":smoke,"train":train,"lock-training":lock_training,"replay":lambda a:score(a),"screen":screen,"release":release,"score":lambda a:score(a,True),"merge":merge}[a.mode](a)

if __name__=="__main__": main()

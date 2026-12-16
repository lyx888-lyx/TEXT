"""V28: full original MOSI Train, Shared-EACA and Shared+PBR, three paired seeds.
Original Valid only; no Test command, no Test split loading. V172 scalar reference.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse,csv,gc
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
import TEXT_train_v172 as source
import TEXT_train_v18 as fair
import TEXT_train_v27 as pbr
import TEXT_train_v25 as v25
import TEXT_train_v163 as strict
import TEXT_train_v161 as dual
import TEXT_train_v15 as v15
import TEXT_determinism_audit_v162 as det
import TEXT_train_v3 as tr
import TEXT_train_v171 as aggregate
from TEXT_valid_audit import seed_all,sha256
from core.metric import MetricsTop
from core.scheduler import get_scheduler

require,read,atomic=v15.require,v15.read,v15.atomic
PROTOCOL="V28 original MOSI Train/Valid; Shared and Shared+PBR; six paired runs; no Test"
SEEDS=source.SEEDS
MODELS=("shared","shared_pbr")
JOBS={m+str(s):dict(model=m,seed=s,ref="s18a" if s==18 else "s"+str(s)) for m in MODELS for s in SEEDS}
RULES=source.RULES
EPOCHS=source.EPOCHS
SELECTION={"mae":"min exact Valid MAE; earliest tie","has0":"max Valid Has0 Acc2; latest tie"}
PINS={k:fair.PINS[k] for k in ("locked_manifest.json","training_lock.json","release.json")}
V27_PIN="f45c3c2de0df27d5fa4b2fd4a591ae2c5b605bc0c5be5fba82002641fefe2459"
SPEC=dict(shared="exact V25 shared normalized-tail Query; summary preserved",
    losses={"shared":"mse","shared_pbr":pbr.LOSS},pbr_lambda=1.,pbr_cap=.25,
    neutral_penalty=0.,aggregation="full batch mean",parameters=v15.PARAMS,
    replay="eval/no_grad, keep trainable flags",selection=SELECTION)
METRICS=("Has0_acc_2","Has0_F1_score","Non0_acc_2","Non0_F1_score","Mult_acc_5","Mult_acc_7","Corr")
GATE=dict(min_mae_gain=.005,min_positive_seeds=2,min_gain_other_metrics=0.,
    eligible_rule="mae",candidate_rank="largest mean exact MAE gain among eligible; tie Shared",
    auto_test_release=False)
LIMITS=[
 "V27 did not pass D/E gate; this is explicitly a new exploratory full-Train protocol, not automatic promotion.",
 "Original Valid and Test were inspected in past research; not pristine independent confirmation.",
 "Three unique seeds, same original Train and Valid, batch size, optimizer, learning-rate schedule, initialization and data order as V172 scalar.",
 "Only Shared and fixed PBR are new relative to V172; no parameter search or EAS.",
 "Single minimum exact Valid MAE primary; Has0 secondary is descriptive only and cannot promote a candidate.",
 "V172 reference metrics from pinned historical Valid predictions, not newly retrained.",
 "PBR is a conventional squared margin penalty, not proof of novelty.",
 "Conditional video bootstrap fixes seeds; only ten Valid videos; no population uncertainty.",
 "No original Test labels, predictions or metrics read in this script. Prior release metadata verifies historical binding only.",
 "No original Test evaluation, no MOSEI. Trusted pickle deserialization reads container."
]
bind=source.bind
criteria=source.criteria
choices=source.choices
load_train_valid=source.load_train_valid

def prior(l):
    old=fair.prior(l["prior"],l["v172_prior"])
    path=Path(l["v27_prior"])/"report.json"
    require(sha256(path)==V27_PIN,"V27 report changed")
    r=read(path)
    require(r["status"]=="complete" and r["original_test_release"] is False
        and r["screen"]["passed"] is False and r["pooled"]["contrasts"]["shared_pbr_vs_base"]["single"]["positive_seeds"]==2,
        "V27 motivation mismatch")
    require(pbr.CAP==SPEC["pbr_cap"] and pbr.LAMBDA==SPEC["pbr_lambda"],"PBR changed")
    return old

def prepare(a):
    l=dict(prior=str(Path(a.prior).resolve()),v172_prior=str(Path(a.v172_prior).resolve()),
           v27_prior=str(Path(a.v27_prior).resolve()))
    old=prior(l)
    data=str(Path(a.data).resolve()); bert=str(Path(a.bert_path).resolve())
    require(sha256(data)==v15.DATA_SHA and det.fingerprint_bert(bert)==old["bert_hashes"],"Data/BERT changed")
    ma=v15.args_for(data,bert,-1); *_,info=load_train_valid(ma)
    require(info==old["splits"],"Original Train/Valid differs from V172")
    root=Path(l["v172_prior"])
    for s in SEEDS:
        fair.verify(root,dict(old,prior=l["prior"]),"base"+str(s),archived=True)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=False); (out/"jobs").mkdir()
    l.update(protocol=PROTOCOL,git_commit=v15.head(),jobs=JOBS,rules=list(RULES),epochs=EPOCHS,batch_size=v15.BATCH,
        selection=SELECTION,prior_pins=PINS,v27_pin=V27_PIN,spec=SPEC,gate=GATE,
        data=data,data_sha256=v15.DATA_SHA,bert_path=bert,bert_hashes=old["bert_hashes"],splits=info,limitations=LIMITS)
    atomic(out/"locked_manifest.json",l)
    get_lock(out)
    print("V28_PREPARE_COMPLETE",{k:v["n"] for k,v in info.items()},flush=True)

def get_lock(out):
    l=read(Path(out)/"locked_manifest.json")
    require(l["protocol"]==PROTOCOL and l["git_commit"]==v15.head() and l["jobs"]==JOBS
        and tuple(l["rules"])==RULES and l["epochs"]==EPOCHS and l["batch_size"]==v15.BATCH
        and l["prior_pins"]==PINS and l["v27_pin"]==V27_PIN and l["spec"]==SPEC
        and l["gate"]==GATE and l["selection"]==SELECTION,"Manifest mismatch")
    old=prior(l)
    require(l["splits"]==old["splits"] and l["bert_hashes"]==old["bert_hashes"]
        and sha256(l["data"])==l["data_sha256"]==v15.DATA_SHA,"Input changed")
    return l

def loss_name(j): return SPEC["losses"][JOBS[j]["model"]]

def objective(j,p,y):
    if JOBS[j]["model"]=="shared_pbr": return pbr.objective(p,y)
    mse=F.mse_loss(p.reshape(-1),y.reshape(-1))
    return mse,mse,mse.detach()*0.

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

def smoke(a):
    out=Path(a.out); l=get_lock(out); require(not (out/"smoke.json").exists(),"Smoke exists")
    results={}
    for j in ("shared18","shared_pbr18"):
        ma,env,data=setup(l,j,a.device); x,y,v,vy,*_=data
        model,opt,init=build(l,j,ma); model.train()
        with v25.patch(model,"shared"):
            order=np.random.default_rng(ma.seed+100001).permutation(len(y))
            b,target=tr.make_batch(x,y,order[:ma.batch_size],ma.device_obj)
            opt.zero_grad(set_to_none=True); p=model(**b).reshape(-1); loss,mse,pen=objective(j,p,target)
            require(torch.isfinite(loss),"Smoke loss"); loss.backward()
            for block in (model.corss_fusion_audio,model.corss_fusion_visual):
                fn=block.CrossTransformerEncoder.layers[0][0].fn
                for layer in (fn.to_q,fn.to_k,fn.to_v):
                    g=layer.weight.grad
                    require(g is not None and torch.isfinite(g).all() and g.abs().sum()>0,"Projection gradient absent")
            opt.step(); m,_=evaluate(model,v,vy,ma)
        results[j]=dict(initial=init,loss=float(loss.detach()),mse=float(mse.detach()),pbr=float(pen.detach()),metrics=m)
        del model,opt,data,x,y,v,vy,b,p,loss,mse,pen; gc.collect(); torch.cuda.empty_cache()
    atomic(out/"smoke.json",dict(status="pass",manifest_sha256=sha256(out/"locked_manifest.json"),results=results))
    print("V28_GPU_SMOKE_PASS",flush=True)

def train(a):
    out=Path(a.out); l=get_lock(out); j=a.job; d=out/"jobs"/j
    sm=read(out/"smoke.json"); require(sm["status"]=="pass" and sm["manifest_sha256"]==sha256(out/"locked_manifest.json") and set(sm["results"])=={"shared18","shared_pbr18"},"Smoke missing")
    ma,env,data=setup(l,j,a.device); x,y,v,vy,vi,vg,_=data
    model,opt,init=build(l,j,ma); sch=get_scheduler(opt,SimpleNamespace(n_epochs=EPOCHS)); d.mkdir(exist_ok=False)
    cfg=dict(protocol=PROTOCOL,job=j,**JOBS[j],manifest_sha256=sha256(out/"locked_manifest.json"),
        epochs=EPOCHS,batch_size=v15.BATCH,loss=loss_name(j),strict=True,group_params=init["group_params"],spec=SPEC)
    atomic(d/"config.json",cfg); atomic(d/"initial.json",init); atomic(d/"environment.json",env)
    best={}; preds=[]
    with v25.patch(model,"shared"):
        for e in range(1,EPOCHS+1):
            bl,ol=v15.check_lr(opt,"v34a")
            if JOBS[j]["model"]=="shared":
                mse=tr.train_epoch(model,opt,x,y,ma,"mse",0.,e,None); loss=mse; pen=0.
            else: loss,mse,pen=pbr.train_epoch(model,opt,x,y,ma,e)
            m,p=evaluate(model,v,vy,ma); preds.append(p.copy())
            det.append(d/"history.jsonl",dict(epoch=e,bert_lr=bl,other_lr=ol,train_loss=loss,train_mse=mse,train_pbr=pen,
                metrics=m,valid_sha256=det.array_hash(p),full_state=det.full_state(model),rng=det.rng_state(ma.device_obj)))
            for k,c in criteria(m).items():
                if k not in best or c<best[k]["criterion"] or (k=="has0" and c==best[k]["criterion"]):
                    best[k]=dict(epoch=e,criterion=c,metrics=m); tr.atomic_checkpoint(d/(k+".pth"),model,e,m,cfg)
            sch.step(); atomic(d/"progress.json",dict(completed_epochs=e,best=best))
            print("V28_EPOCH",j,e,m["MAE_exact"],m["Has0_acc_2"],m["Non0_acc_2"],loss,mse,pen,{k:b["epoch"] for k,b in best.items()},flush=True)
    np.savez_compressed(d/"valid_epochs.npz",pred=np.stack(preds),labels=vy.numpy(),ids=vi,groups=vg)
    for k,b in best.items(): b["checkpoint_sha256"]=sha256(d/(k+".pth"))
    files={n:sha256(d/n) for n in ("config.json","initial.json","environment.json","history.jsonl","valid_epochs.npz","progress.json")}
    atomic(d/"training_report.json",dict(status="complete",config=cfg,best=best,files=files))
    print("V28_TRAIN_COMPLETE",j,flush=True)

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
    print("V28_TRAINING_LOCK_COMPLETE",flush=True)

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
        with v25.patch(model,"shared"):
            _,p=evaluate(model,v,vy,ma)
        diff=np.abs(p.astype(float)-z["pred"][b["epoch"]-1].astype(float))
        state_equal=det.full_state(model)==h[b["epoch"]-1]["full_state"]
        q=dict(epoch=b["epoch"],checkpoint_sha256=b["checkpoint_sha256"],max_abs=float(diff.max()),
            mean_abs=float(diff.mean()),state_equal=state_equal)
        print("V28_REPLAY_DIAGNOSTIC",j,k,q,flush=True)
        require(q["max_abs"]==q["mean_abs"]==0. and state_equal,"Strict Valid replay failed")
        result[k]=q; del model; gc.collect(); torch.cuda.empty_cache()
    atomic(d/"replay.json",dict(job=j,lock_sha256=sha256(out/"training_lock.json"),rules=result))
    print("V28_REPLAY_PASS",j,flush=True)

def merge(a):
    out=Path(a.out); l=get_lock(out); locked(out); replays=replay_hashes(out)
    require(not (out/"report.json").exists(),"Already merged")
    old=prior(l); root=Path(l["v172_prior"]); arrays={}; rows=[]; ref=None; historical={}
    for s in SEEDS:
        j="base"+str(s); r,h,z=fair.verify(root,dict(old,prior=l["prior"]),j,archived=True)
        historical[j]=dict(training_report_sha256=sha256(root/"jobs"/j/"training_report.json"),
            valid_epochs_sha256=sha256(root/"jobs"/j/"valid_epochs.npz"))
        for k,b in r["best"].items():
            ar=dict(z,pred=z["pred"][b["epoch"]-1]); bind(ar,l["splits"]["valid"])
            if ref is None: ref=ar
            else: dual.paired(ref,ar)
            arrays["base",s,k]=ar
            rows.append(dict(model="base",seed=s,rule=k,epoch=b["epoch"],**v15.both_metrics(ar["pred"],ar["labels"])))
    for j,c in JOBS.items():
        r,h,z=verify(out,l,j)
        for k,b in r["best"].items():
            ar=dict(z,pred=z["pred"][b["epoch"]-1]); bind(ar,l["splits"]["valid"]); dual.paired(ref,ar)
            arrays[c["model"],c["seed"],k]=ar
            rows.append(dict(model=c["model"],seed=c["seed"],rule=k,epoch=b["epoch"],**v15.both_metrics(ar["pred"],ar["labels"])))
    names=("base",)+MODELS; stats={}; contrasts={}; errors={}; y=ref["labels"]; g=ref["groups"]
    for m in names:
        stats[m]={}; errors[m]={}
        for k in RULES:
            rs=[r for r in rows if r["model"]==m and r["rule"]==k]
            stats[m][k]={n:dict(mean=float(np.mean([r[n] for r in rs])),sd=float(np.std([r[n] for r in rs],ddof=1))) for n in v15.both_metrics(ref["pred"],y)}
            ps=np.stack([arrays[m,s,k]["pred"].astype(float) for s in SEEDS])
            mag=np.abs(np.abs(ps)-np.abs(y)); extra=np.abs(ps-y)-mag
            errors[m][k]=dict(magnitude=float(mag.mean()),extra_polarity=float(extra.mean()))
    for aa,bb in (("base","shared"),("base","shared_pbr"),("shared","shared_pbr")):
        name=bb+"_vs_"+aa; contrasts[name]={}
        for k in RULES:
            pairs=[(arrays[aa,s,k],arrays[bb,s,k]) for s in SEEDS]
            cc=[dual.contrast(x,z) for x,z in pairs]
            ds=[np.abs(x["pred"].astype(float)-y)-np.abs(z["pred"].astype(float)-y) for x,z in pairs]
            q=aggregate.aggregate(ds,cc,g); q["by_seed"]={str(s):c for s,c in zip(SEEDS,cc)}
            q["magnitude_gain"]=errors[aa][k]["magnitude"]-errors[bb][k]["magnitude"]
            q["extra_polarity_gain"]=errors[aa][k]["extra_polarity"]-errors[bb][k]["extra_polarity"]
            contrasts[name][k]=q
    screens={}
    for m in MODELS:
        c=contrasts[m+"_vs_base"]["mae"]; gm=c["metric_gains"]
        checks=dict(mae=c["mae_gain"]>=GATE["min_mae_gain"],seeds=c["positive_seeds"]>=GATE["min_positive_seeds"])
        checks.update({n:gm[n]>=GATE["min_gain_other_metrics"]-1e-12 for n in METRICS})
        screens[m]=dict(passed=all(checks.values()),checks=checks,mae_gain=c["mae_gain"],metric_gains=gm)
    passing=[m for m in MODELS if screens[m]["passed"]]
    candidate=max(passing,key=lambda m:screens[m]["mae_gain"]) if passing else None
    screen=dict(passed=bool(passing),candidate=candidate,candidates=screens,thresholds=GATE,
        rule="mae",decision="Separate explicit review required; no Test evaluation in V28.")
    with (out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    np.savez_compressed(out/"valid_predictions.npz",labels=y,ids=ref["ids"],groups=g,
        **{m+"_"+str(s)+"_"+k:ar["pred"] for (m,s,k),ar in arrays.items()})
    atomic(out/"report.json",dict(status="complete",protocol=PROTOCOL,git_commit=v15.head(),
        manifest_sha256=sha256(out/"locked_manifest.json"),training_lock_sha256=sha256(out/"training_lock.json"),
        replays=replays,historical=historical,primary_rule="mae",secondary_rule="has0",
        rows=rows,three_seed_stats=stats,contrasts=contrasts,error_decomposition=errors,screen=screen,
        valid_predictions_sha256=sha256(out/"valid_predictions.npz"),n_train=1284,n_valid=229,
        original_test_release=False,limitations=LIMITS))
    print("V28_VALID_SCREEN_PASS" if screen["passed"] else "STOP_SAFE_V28_VALID_SCREEN_FAILED",screen,flush=True)
    print("V28_COMPLETE",flush=True)

def self_test():
    pbr.self_test()
    h=[dict(epoch=1,metrics={"MAE_exact":.6,"Has0_acc_2":.85}),
       dict(epoch=2,metrics={"MAE_exact":.6,"Has0_acc_2":.86}),
       dict(epoch=3,metrics={"MAE_exact":.7,"Has0_acc_2":.86})]
    require(choices(h)=={"mae":1,"has0":3},"Selection tie rules")
    print("V28_CPU_SELF_TEST_PASS",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test"); q=sub.add_parser("prepare")
    for k in ("data","bert-path","prior","v172-prior","v27-prior","out"): q.add_argument("--"+k,required=True)
    q=sub.add_parser("smoke"); q.add_argument("--out",required=True); q.add_argument("--device",type=int,required=True)
    for mode in ("train","replay"):
        q=sub.add_parser(mode); q.add_argument("--out",required=True); q.add_argument("--job",choices=JOBS,required=True); q.add_argument("--device",type=int,required=True)
    for mode in ("lock-training","merge"):
        q=sub.add_parser(mode); q.add_argument("--out",required=True)
    a=p.parse_args()
    {"self-test":lambda _:self_test(),"prepare":prepare,"smoke":smoke,"train":train,
        "lock-training":lock_training,"replay":replay,"merge":merge}[a.mode](a)
if __name__=="__main__": main()

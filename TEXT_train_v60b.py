"""V60B: proportional signed-intensity stratified minibatches; no objective or architecture change."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"
import argparse, importlib.util, json, pickle, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
HELPER_SHA="1e3a5b98ac7a95d5e0db55fe1a2ff3bfcc986948c4a2625e52a0dd0f107e6efc"
p=Path(os.environ["V60_HELPER"]).resolve()
spec=importlib.util.spec_from_file_location("v60_history_helper",p)
b=importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
req=b.req
req(b.sha(p)==HELPER_SHA,"V58B helper mismatch")
FOLDS=("D","E")
BATCH=64
EPOCHS=200
SPEC=dict(seed=18,gpu=3,batch_size=BATCH,epochs=EPOCHS,
    main="exact V27 Shared+PBR/EACA; same initialization, objective, optimizer, schedule and inference",
    sampler="Fit-only neutral + signed weak/mid/strong strata; independently shuffle each stratum, random-phase proportional interleaving, then within-batch shuffle; exact one visit per sample per epoch; no oversampling/reweighting",
    checkpoint="earliest minimum Selection exact MAE, same as V27",
    composition_gate="sample-weighted mean total variation of per-batch strata vs Fit proportions at most half of historical random order in both folds; construction check only",
    test_release=False,official_valid_access=False,official_test_access=False,
    gate="historical V59A-style all-metric seed18 screen plus strong MAE nondecrease on both Outer folds",
    limitations=["Repeatedly inspected Train-derived D/E; exploratory, not independent Test.",
                 "Sampler changes stochastic update order and batch-dependent sparse MoE capacity allocation, not just gradient variance.",
                 "No inference change or new parameters; not necessarily a paper-level novelty.",
                 "Fixed strata at 0, +/-1, +/-2, no label count reweighting; may not improve performance."])
KEYS=b.METRICS+("Has0_F1_standard_weighted","Non0_F1_standard_weighted")

def strata(y):
    y=np.asarray(y).reshape(-1)
    req(len(y)>0 and np.isfinite(y).all(),"Finite nonempty labels required")
    a=np.abs(y); k=np.searchsorted([1.,2.],a,side="left")+1
    return np.where(y==0,0,np.where(y<0,k,k+3)).astype(np.int64)

def stratified_order(z,seed):
    z=np.asarray(z,dtype=np.int64).reshape(-1)
    req(len(z)>0 and np.isin(z,np.arange(7)).all(),"Invalid strata")
    rng=np.random.default_rng(seed)
    positions=[];indices=[]
    for k in range(7):
        ix=np.flatnonzero(z==k);rng.shuffle(ix)
        if len(ix):
            positions.append((np.arange(len(ix))+rng.random())/len(ix))
            indices.append(ix)
    ix=np.concatenate(indices)[np.argsort(np.concatenate(positions),kind="stable")]
    for start in range(0,len(ix),BATCH):
        rng.shuffle(ix[start:start+BATCH])
    req(np.array_equal(np.sort(ix),np.arange(len(z))),"Sampler did not preserve all sample identities")
    return ix

def variation(z,order):
    target=np.bincount(z,minlength=7)/len(z)
    vals=[]
    for start in range(0,len(order),BATCH):
        ids=order[start:start+BATCH]
        prop=np.bincount(z[ids],minlength=7)/len(ids)
        vals.append((len(ids),float(.5*np.abs(prop-target).sum())))
    return sum(n*v for n,v in vals)/len(order)

def composition(y):
    z=strata(y);baseline=[];candidate=[]
    for e in range(1,EPOCHS+1):
        seed=18+100000+e
        baseline.append(variation(z,np.random.default_rng(seed).permutation(len(z))))
        candidate.append(variation(z,stratified_order(z,seed)))
    a=float(np.mean(baseline));c=float(np.mean(candidate))
    return dict(counts=np.bincount(z,minlength=7).tolist(),random_TV=a,stratified_TV=c,
                ratio=c/a if a>0 else 1.,pass_gate=bool(a>0 and c<=.5*a))

def fit_catalog(l):
    # Original Train labels and IDs only, no original Valid/Test scoring or inspection.
    b.binding(Path(l["data"]),l["data_sha256"])
    with open(l["data"],"rb") as f: data=pickle.load(f)["train"]
    y=np.asarray(data["regression_labels"],dtype=np.float32).reshape(-1)
    ids=np.asarray([str(i) for i in data["id"]])
    groups=np.asarray([i.split("$_$",1)[0] for i in ids])
    req(len(y)==len(ids)==1284 and len(set(ids))==1284 and len(set(groups))==52
        and np.isfinite(y).all() and np.max(np.abs(y))<=3.,"Train catalog shape")
    return y,ids,groups

def prepare():
    b.check_runtime()
    ls,refs={},{}
    for f in FOLDS:
        l,r=b.history(f);ls[f]=l;refs[f]=r
        for part in ("selection","outer"):b.cached(l,r,part)
    b.verify_inputs(ls["D"]); y,ids,g=fit_catalog(ls["D"])
    req(not set(ls["D"]["fold"]["groups"]["outer"])&set(ls["E"]["fold"]["groups"]["outer"]),"Outer overlap")
    audits={}
    for f in FOLDS:
        for part in ("fit","selection","outer"):
            m=np.isin(g,ls[f]["fold"]["groups"][part])
            req(ids[m].tolist()==ls[f]["fold"]["ids"][part],"Catalog split IDs mismatch")
            if part=="fit":
                audits[f]=composition(y[m])
            else:
                a=b.cached(ls[f],refs[f],part)["shared_pbr"]
                b.pair(a,dict(ids=ids[m],groups=g[m],labels=y[m]))
        print("V60B_COMPOSITION",f,audits[f],flush=True)
    req(all(audits[f]["pass_gate"] for f in FOLDS),"STOP_SAFE_V60B_COMPOSITION_GATE_FAILED; no GPU training")
    return dict(spec=SPEC,script_sha=b.sha(__file__),helper_sha=HELPER_SHA,refs=refs,
                composition=audits,history_sha=b.REPORT_SHA)

def bound(out):
    m=b.read(out/"locked_manifest.json")
    req(m["spec"]==SPEC and m["script_sha"]==b.sha(__file__) and m["helper_sha"]==HELPER_SHA,"Run manifest changed")
    return m

def setup(out,f):
    import torch
    import TEXT_train_v27 as old
    b.check_runtime();m=bound(out)
    l,refs=b.history(f);req(refs==m["refs"][f],"References changed")
    old.configure(f)
    # Unlike V58C, do NOT change TF32 settings before old.setup; verify locked environment.
    ma,full,ix,env=old.setup(l,"s18a",3)
    req(ma.seed==18 and ma.batch_size==64 and old.EPOCHS==200,"Historical training configuration")
    req(composition(full[1][ix["fit"]].numpy())==m["composition"][f],"Fit label composition changed")
    return torch,old,l,refs,ma,full,ix,env

def step(torch,old,model,opt,fit,y,ix,ma,inspect=False):
    model.train()
    batch,target=old.tr.make_batch(fit,y,ix,ma.device_obj)
    opt.zero_grad(set_to_none=True)
    main=model(**batch).reshape(-1)
    loss,mse,pbr=old.objective(main,target)
    req(bool(torch.isfinite(loss)),"Invalid native loss")
    loss.backward()
    if inspect:
        target_params=[p for p in model.bertmodel.parameters() if p.grad is not None]
        req(bool(target_params) and all(bool(torch.isfinite(p.grad).all()) for p in target_params),"Nonfinite BERT gradient")
        req(any(bool((p.grad!=0).any()) for p in target_params),"Missing BERT gradient")
    opt.step()
    return [float(t.detach()) for t in (loss,mse,pbr)]

def native_replay(torch,old,l,refs,ma,full,ix,f):
    d=b.HIST/f/"jobs/shared_pbr_s18a"
    r=b.read(d/"training_report.json");h=old.det.lines(d/"epoch_trace.jsonl")
    model=old.v25.load_weights(l,"s18a",ma,d,r,h,"single").requires_grad_(True)
    x,y,i,g=old.v15.subset(*full,ix["selection"])
    with old.patch(model,"shared_pbr"):
        mm,p,_=old.tr.evaluate(model,x,y,ma,old.MetricsTop().getMetics("mosi"))
    a=b.cached(l,refs,"selection")["shared_pbr"]
    b.pair(a,dict(ids=i,groups=g,labels=y.numpy()))
    req(np.array_equal(p,a["pred"]),"Exact native historical replay failed")
    print("V60B_NATIVE_REPLAY",f,"max_abs",0.,flush=True)
    del model
    torch.cuda.empty_cache()

def worker(out,f,stage):
    torch,old,l,refs,ma,full,ix,env=setup(out,f)
    metric=old.MetricsTop().getMetics("mosi")
    fit,y,fi,fg=old.v15.subset(*full,ix["fit"]);zfit=strata(y.numpy())
    sel,sy,si,sg=old.v15.subset(*full,ix["selection"])
    d=out/f
    if stage=="smoke":
        native_replay(torch,old,l,refs,ma,full,ix,f)
    torch.cuda.reset_peak_memory_stats(3)
    if stage in ("smoke","train"):
        model,opt,sch,init=old.v25.build(l,"s18a",ma)
        if stage=="smoke":
            order=stratified_order(zfit,100019)
            with old.patch(model,"shared_pbr"):
                for j in range(2):vals=step(torch,old,model,opt,fit,y,order[j*64:(j+1)*64],ma,True)
                mm,p,_=old.tr.evaluate(model,sel,sy,ma,metric)
                mm2,p2,_=old.tr.evaluate(model,sel,sy,ma,metric)
                req(mm==mm2 and np.array_equal(p,p2),"Candidate repeat mismatch")
            b.atomic(d/"smoke.json",dict(status="pass",init=init,variation=variation(zfit,order),peak_reserved_mib=torch.cuda.max_memory_reserved(3)//2**20,
                                         peak_allocated_mib=torch.cuda.max_memory_allocated(3)//2**20,repeat=0.,manifest=b.sha(out/"locked_manifest.json")))
            print("V60B_SMOKE_PASS",f,b.read(d/"smoke.json")["peak_reserved_mib"],"MiB",flush=True)
            return
        sm=b.read(d/"smoke.json");req(sm["status"]=="pass" and sm["init"]==init and sm["manifest"]==b.sha(out/"locked_manifest.json"),"Smoke/init binding")
        cfg=dict(spec=SPEC,fold=f,manifest=b.sha(out/"locked_manifest.json"))
        best=None;trace=[];preds=[]
        with old.patch(model,"shared_pbr"):
            for e in range(1,201):
                bl,ol=old.v15.check_lr(opt,"v34a")
                order=stratified_order(zfit,18+100000+e)
                total=np.zeros(3)
                for st in range(0,len(order),64):
                    j=order[st:st+64];vals=step(torch,old,model,opt,fit,y,j,ma)
                    total+=np.array(vals)*len(j)
                mm,p,_=old.tr.evaluate(model,sel,sy,ma,metric);preds.append(p.copy())
                row=dict(epoch=e,bert_lr=bl,other_lr=ol,loss=(total/len(y)).tolist(),metrics=mm,
                         batch_TV=variation(zfit,order),order_sha=old.det.array_hash(order),pred_sha=old.det.array_hash(p))
                trace.append(row)
                if best is None or mm["MAE_exact"]<best["metrics"]["MAE_exact"]:
                    best=dict(epoch=e,metrics=mm,state=old.det.full_state(model))
                    old.tr.atomic_checkpoint(d/"single.pth",model,e,mm,cfg)
                sch.step()
                b.atomic(d/"progress.json",dict(epoch=e,best=best))
                print("V60B_EPOCH",f,e,mm["MAE_exact"],"best",best["epoch"],"loss",row["loss"],"batch_TV",row["batch_TV"],flush=True)
        b.save_npz(d/"selection_epochs.npz",pred=np.stack(preds),ids=si,groups=sg,labels=sy.numpy())
        b.atomic(d/"trace.json",trace);b.atomic(d/"initial.json",init);b.atomic(d/"environment.json",env)
        files={n:b.sha(d/n) for n in ("single.pth","selection_epochs.npz","trace.json","initial.json","environment.json","progress.json")}
        b.atomic(d/"training_report.json",dict(status="complete",config=cfg,best=best,files=files,
                   peak_reserved_mib=torch.cuda.max_memory_reserved(3)//2**20))
        return
    lock=b.read(out/"training_lock.json")
    req(lock["manifest"]==b.sha(out/"locked_manifest.json"),"Training lock mismatch")
    for fold,h in lock["reports"].items():b.binding(out/fold/"training_report.json",h)
    r=b.read(d/"training_report.json")
    for n,h in r["files"].items():b.binding(d/n,h)
    z=b.npz(d/"selection_epochs.npz");trace=b.read(d/"trace.json");best=r["best"]
    req(len(trace)==200 and z["pred"].shape==(200,len(sy)) and best["epoch"]==int(np.argmin([t["metrics"]["MAE_exact"] for t in trace]))+1,"Selection binding")
    b.pair(z,dict(ids=si,groups=sg,labels=sy.numpy()))
    for e,row in enumerate(trace,1):
        order=stratified_order(zfit,18+100000+e)
        req(row["epoch"]==e and row["order_sha"]==old.det.array_hash(order)
            and row["batch_TV"]==variation(zfit,order)
            and row["pred_sha"]==old.det.array_hash(z["pred"][e-1]),"Training trace/order mismatch")
    # Load the exact original inference architecture.
    old.seed_all(18);model=old.v15.model_for(ma,"v34a")
    ck=torch.load(d/"single.pth",map_location="cpu")
    req(ck["config"]==r["config"] and ck["epoch"]==best["epoch"] and ck["metrics"]==best["metrics"],"Checkpoint identity")
    model.load_state_dict(ck["state_dict"],strict=True);del ck
    req(old.det.full_state(model)==best["state"],"Checkpoint state mismatch")
    model=model.to(ma.device_obj).eval().requires_grad_(True)
    real=b.cached(l,refs,"selection")["shared_pbr"]
    b.pair(real,dict(ids=si,groups=sg,labels=sy.numpy()))
    with old.patch(model,"shared_pbr"):
        mm,p,_=old.tr.evaluate(model,sel,sy,ma,metric)
        req(np.array_equal(p,z["pred"][best["epoch"]-1]) and mm==best["metrics"],"Strict replay failed")
        if stage=="replay":
            req(old.det.full_state(model)==best["state"],"State mutated during replay")
            b.atomic(d/"replay.json",dict(max_abs=0.,epoch=best["epoch"],lock=b.sha(out/"training_lock.json")))
            return
        release=b.read(out/"release.json")
        req(release["lock"]==b.sha(out/"training_lock.json"),"Release lock")
        for fold,h in release["replays"].items():b.binding(out/fold/"replay.json",h)
        x,yy,i,g=old.v15.subset(*full,ix["outer"])
        _,p,_=old.tr.evaluate(model,x,yy,ma,metric)
        b.save_npz(d/"outer.npz",pred=p,labels=yy.numpy(),ids=i,groups=g)
        b.atomic(d/"outer_report.json",dict(sha=b.sha(d/"outer.npz"),release=b.sha(out/"release.json")))
    req(old.det.full_state(model)==best["state"],"State mutated")

def report(out):
    import TEXT_train_v27 as old
    r={};arrays={}
    for part in ("selection","outer"):
        r[part]={};arrays[part]={}
        for f in FOLDS:
            l,refs=b.history(f);a=b.cached(l,refs,part)
            d=out/f;tr=b.read(d/"training_report.json")
            if part=="selection":
                z=b.npz(d/"selection_epochs.npz");z["pred"]=z["pred"][tr["best"]["epoch"]-1]
            else:
                b.binding(d/"outer.npz",b.read(d/"outer_report.json")["sha"]);z=b.npz(d/"outer.npz")
            b.pair(a["shared_pbr"],z);a["v60b"]=z
            arrays[part][f]=a
            r[part][f]={k:old.v15.both_metrics(v["pred"],v["labels"]) for k,v in a.items()}
        pooled={k:{field:np.concatenate([arrays[part][f][k][field] for f in FOLDS]) for field in ("labels","pred","ids")} for k in a}
        r[part]["pooled"]={k:old.v15.both_metrics(v["pred"],v["labels"]) for k,v in pooled.items()}
    o=r["outer"]["pooled"];s=r["selection"]["pooled"];anchor=o["shared_pbr"];v=o["v60b"]
    gain=lambda x:x["shared_pbr"]["MAE_exact"]-x["v60b"]["MAE_exact"]
    checks=dict(outer_mae_gain=gain(o)>=.003,both_outer_positive=all(gain(r["outer"][f])>0 for f in FOLDS),
                selection_mae_gain=gain(s)>0,better_all_control_mae=all(v["MAE_exact"]<o[k]["MAE_exact"] for k in b.CONTROLS),
                other_seven_and_standard_f1_nondecrease=all(v[k]>=anchor[k]-1e-12 for k in KEYS[1:]),
                binary_strict=any(v[k]>anchor[k]+1e-12 for k in b.METRICS[4:]))
    diagnostic={}
    for f in FOLDS:
        a=arrays["outer"][f];y=a["v60b"]["labels"];p=a["v60b"]["pred"];q=a["shared_pbr"]["pred"]
        wrong=lambda x:(y!=0)&((x>0)!=(y>0))
        common=np.logical_and.reduce([wrong(a[k]["pred"]) for k in b.CONTROLS])
        ag=np.abs(q-y)-np.abs(p-y)
        diagnostic[f]=dict(fixed=int((wrong(q)&~wrong(p)).sum()),introduced=int((~wrong(q)&wrong(p)).sum()),
               common_wrong=int(common.sum()),common_wrong_fixed=int((common&~wrong(p)).sum()),
               abs_shift=float(np.abs(q-p).mean()),strength={k:float(ag[mask].mean()) if mask.any() else None for k,mask in
               (("neutral",y==0),("weak",(np.abs(y)>0)&(np.abs(y)<=1)),("mid",(np.abs(y)>1)&(np.abs(y)<=2)),("strong",np.abs(y)>2))})
        diagnostic[f]["regions"]={}
        for k,mask in (("weak",(np.abs(y)>0)&(np.abs(y)<=1)),("mid",(np.abs(y)>1)&(np.abs(y)<=2)),("strong",np.abs(y)>2)):
            if mask.any():
                diagnostic[f]["regions"][k]=dict(n=int(mask.sum()),wrong_native=int((wrong(q)&mask).sum()),
                    wrong_new=int((wrong(p)&mask).sum()),
                    mag_bias_native=float((np.abs(q[mask])-np.abs(y[mask])).mean()),
                    mag_bias_new=float((np.abs(p[mask])-np.abs(y[mask])).mean()))
    checks["both_strong_nondecrease"]=all(diagnostic[f]["strength"]["strong"] is not None
                                         and diagnostic[f]["strength"]["strong"]>=0 for f in FOLDS)
    decision="PASS_V60B_PILOT_NEEDS_CONFIRMATION" if all(checks.values()) else "STOP_SAFE_V60B_SCREEN_FAILED"
    b.atomic(out/"report.json",dict(decision=decision,checks=checks,test_release=False,metrics=r,diagnostic=diagnostic))
    lines=["=== V60B_RESULT_BEGIN ===",f"RUN {out} SEED18 TEST_RELEASE=False",f"DECISION {decision} CHECKS {checks}",
           "METRICS MAE Corr Acc7 Acc5 Has0Acc Has0F1 Non0Acc Non0F1 (classification %)"]
    for part in ("selection","outer"):
        for f in ("D","E","pooled"):
            lines.append(f"SPLIT {part} {f}")
            for k,m in r[part][f].items():lines.append("ARM "+k+" "+" ".join(f"{m[key]*(1 if i<2 else 100):.{6 if i==0 else 5 if i==1 else 2}f}" for i,key in enumerate(b.METRICS)))
    for f in FOLDS:
        tr=b.read(out/f/"training_report.json");t=b.read(out/f/"trace.json")
        lines.append(f"JOB {f} best {tr['best']['epoch']} peak_reserved_MiB {tr['peak_reserved_mib']} replay_max_abs 0.0")
        lines.append("COMPOSITION "+f+" "+json.dumps(bound(out)["composition"][f]))
    lines.extend(["DIAGNOSTIC "+json.dumps(diagnostic),"=== V60B_RESULT_END ==="])
    (out/"terminal_result.txt").write_text("\n".join(lines)+"\n");print("\n".join(lines),flush=True)

def run(parallel):
    m=prepare()
    out=ROOT/"audit_outputs"/f"v60b_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    out.mkdir(parents=True,exist_ok=False)
    for f in FOLDS:(out/f).mkdir()
    b.atomic(out/"locked_manifest.json",m)
    print("V60B_RUN",out,flush=True)
    def phase(stage,n):
        for start in range(0,len(FOLDS),n):
            jobs=[]
            for f in FOLDS[start:start+n]:
                fp=(out/f/(stage+".log")).open("w")
                p=subprocess.Popen([sys.executable,"-u",__file__,stage,"--fold",f,"--out",str(out)],stdout=fp,stderr=subprocess.STDOUT)
                jobs.append((f,p,fp));print("START",stage,f,"GPU3",flush=True)
            failures=[]
            for f,p,fp in jobs:
                rc=p.wait();fp.close()
                if rc:
                    print((out/f/(stage+".log")).read_text()[-8000:],flush=True);failures.append(f)
            req(not failures,"Worker failed "+stage+" "+str(failures))
    phase("smoke",1)
    # Require measured reserved peak and conservative headroom; no forced co-location.
    free=int(subprocess.check_output(["nvidia-smi","-i","3","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).strip())
    peaks=[b.read(out/f/"smoke.json")["peak_reserved_mib"] for f in FOLDS]
    n=2 if parallel==2 and free>=sum(peaks)+3072 else 1
    print("V60B_GPU_PLAN",dict(requested=parallel,actual=n,free_mib=free,smoke_peaks_mib=peaks),flush=True)
    phase("train",n)
    b.atomic(out/"training_lock.json",dict(manifest=b.sha(out/"locked_manifest.json"),reports={f:b.sha(out/f/"training_report.json") for f in FOLDS}))
    phase("replay",1)
    b.atomic(out/"release.json",dict(lock=b.sha(out/"training_lock.json"),replays={f:b.sha(out/f/"replay.json") for f in FOLDS}))
    phase("outer",1);report(out)

def main():
    a=argparse.ArgumentParser();a.add_argument("stage",choices=("preflight","run","smoke","train","replay","outer"))
    a.add_argument("--fold",choices=FOLDS);a.add_argument("--out",type=Path);a.add_argument("--parallel",type=int,choices=(1,2),default=1)
    x=a.parse_args()
    if x.stage=="preflight":prepare();print("V60B_PREFLIGHT_PASS",flush=True)
    elif x.stage=="run":run(x.parallel)
    else:worker(x.out,x.fold,x.stage)
if __name__=="__main__":main()

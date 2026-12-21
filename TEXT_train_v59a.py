"""V59A: training-only raw language evidence supervision, unchanged EACA inference."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"
import argparse, importlib.util, json, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
HELPER_SHA="1e3a5b98ac7a95d5e0db55fe1a2ff3bfcc986948c4a2625e52a0dd0f107e6efc"
p=Path(os.environ["V59_HELPER"]).resolve()
spec=importlib.util.spec_from_file_location("v59_history_helper",p)
b=importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
req=b.req
req(b.sha(p)==HELPER_SHA,"V58B helper mismatch")
FOLDS=("D","E")
AUX_WEIGHT=.2
SPEC=dict(seed=18,gpu=3,batch_size=64,epochs=200,
    main="exact V27 Shared+PBR/EACA; same initialization, optimizer, schedule and batch order",
    auxiliary="raw text 50 slots, same trainable BERT, separate CLS->128->GELU->dropout .1->1; MSE+PBR, true Fit labels only",
    auxiliary_weight=AUX_WEIGHT, backward="main and auxiliary sequential backward; one optimizer step; independently seeded auxiliary torch RNG with native RNG restored",
    checkpoint="earliest minimum main Selection exact MAE; aux head not used for model selection or inference",
    test_release=False, official_valid_access=False, official_test_access=False,
    limitations=["Repeatedly inspected Train-derived D/E; exploratory, not independent Test.",
                 "Auxiliary task adds training compute and parameters only; effect not yet attributable specifically to raw inputs. A matched residual-text auxiliary control is required if promising.",
                 "No utility prediction, oracle label at inference, two-model deployment, input replacement, or post-hoc calibration.",
                 "Fixed .2 auxiliary weight is a pilot choice, not optimized."])
KEYS=b.METRICS+("Has0_F1_standard_weighted","Non0_F1_standard_weighted")

def prepare():
    b.check_runtime()
    ls,refs={},{}
    for f in FOLDS:
        l,r=b.history(f); ls[f]=l;refs[f]=r
        for part in ("selection","outer"):b.cached(l,r,part)
    b.verify_inputs(ls["D"]);c=b.catalog(ls["D"])
    req(not set(ls["D"]["fold"]["groups"]["outer"])&set(ls["E"]["fold"]["groups"]["outer"]),"Outer overlap")
    for f in FOLDS:
        for part in ("fit","selection","outer"):
            _,y,i,g=b.subset(c,ls[f],part)
            if part!="fit":
                a=b.cached(ls[f],refs[f],part)["shared_pbr"]
                b.pair(a,dict(ids=i,groups=g,labels=y))
    return dict(spec=SPEC,script_sha=b.sha(__file__),helper_sha=HELPER_SHA,refs=refs,
                catalog=c[-1],history_sha=b.REPORT_SHA)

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
    c=b.catalog(l);req(c[-1]==m["catalog"],"Raw catalog changed")
    for raw,native in zip(c[1:4],(full[1].numpy(),full[2],full[3])):
        req(np.array_equal(raw,native),"Raw/native row alignment")
    return torch,old,l,refs,ma,full,ix,torch.from_numpy(c[0].astype(np.float32)),env

def build(torch,old,l,ma):
    model,opt,sch,init=old.v25.build(l,"s18a",ma)
    # Preserve all native initialization RNG and the native training RNG stream.
    with torch.random.fork_rng(devices=[3]):
        torch.random.default_generator.manual_seed(590018); torch.cuda.manual_seed(590018)
        aux=torch.nn.Sequential(torch.nn.Linear(768,128),torch.nn.GELU(),torch.nn.Dropout(.1),
                                torch.nn.Linear(128,1)).to(ma.device_obj)
    bert_ids={id(p) for p in model.bertmodel.parameters()}
    other=[g for g in opt.param_groups if not bert_ids.intersection(id(p) for p in g["params"])]
    req(len(other)==1,"Expected one non-BERT optimizer group")
    other[0]["params"].extend(list(aux.parameters()))
    req(sum(p.numel() for p in model.parameters() if p.requires_grad)==old.v15.PARAMS,"Backbone trainability changed")
    return model,opt,sch,init,aux

def step(torch,old,model,aux,opt,fit,y,raw,ix,ma,inspect=False,aux_seed=590019):
    model.train();aux.train()
    batch,target=old.tr.make_batch(fit,y,ix,ma.device_obj)
    opt.zero_grad(set_to_none=True)
    main=model(**batch).reshape(-1)
    loss,mse,pbr=old.objective(main,target)
    req(bool(torch.isfinite(loss)),"Invalid main loss")
    loss.backward()
    values=[float(t.detach()) for t in (loss,mse,pbr)]
    del main,loss,mse,pbr,batch
    probe=None
    if inspect:
        for n,p in model.bertmodel.named_parameters():
            if p.requires_grad and p.grad is not None and "encoder.layer.11.attention.self.query.weight" in n:
                probe=p;break
        req(probe is not None,"Missing BERT probe gradient")
        prior=probe.grad.detach().clone()
    # Separate graph; no additional full multimodal forward and no change to main RNG.
    with torch.random.fork_rng(devices=[3]):
        torch.random.default_generator.manual_seed(aux_seed);torch.cuda.manual_seed(aux_seed)
        h=model.bertmodel(raw[ix].to(ma.device_obj))
        req(h.ndim==3 and h.shape[0]==len(ix) and h.shape[-1]==768,"Raw BERT output shape")
        pred=aux(h[:,0,:]).reshape(-1)
        al,am,ap=old.objective(pred,target)
        req(bool(torch.isfinite(al)),"Invalid auxiliary loss")
        (AUX_WEIGHT*al).backward()
        values.extend(float(t.detach()) for t in (al,am,ap))
        del h,pred,al,am,ap
    diag={}
    if inspect:
        delta=probe.grad.detach()-prior
        an=delta.norm();mn=prior.norm()
        req(bool(torch.isfinite(an)) and float(an)>0 and float(mn)>0,"Missing/nonfinite auxiliary BERT gradient")
        diag=dict(main_grad_norm=float(mn),weighted_aux_grad_norm=float(an),ratio=float(an/mn),
                  cosine=float((prior.flatten()@delta.flatten())/(mn*an)))
        req(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in aux.parameters()),"Aux head gradient")
    opt.step()
    return values,diag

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
    print("V59A_NATIVE_REPLAY",f,"max_abs",0.,flush=True)
    del model
    torch.cuda.empty_cache()

def worker(out,f,stage):
    torch,old,l,refs,ma,full,ix,raw,env=setup(out,f)
    metric=old.MetricsTop().getMetics("mosi")
    fit,y,fi,fg=old.v15.subset(*full,ix["fit"]);raw=raw[ix["fit"]]
    sel,sy,si,sg=old.v15.subset(*full,ix["selection"])
    d=out/f
    if stage=="smoke":
        native_replay(torch,old,l,refs,ma,full,ix,f)
    torch.cuda.reset_peak_memory_stats(3)
    if stage in ("smoke","train"):
        model,opt,sch,init,aux=build(torch,old,l,ma)
        if stage=="smoke":
            order=np.random.default_rng(100019).permutation(len(y))
            with old.patch(model,"shared_pbr"):
                for j in range(2):vals,diag=step(torch,old,model,aux,opt,fit,y,raw,order[j*64:(j+1)*64],ma,True,590019+j)
                mm,p,_=old.tr.evaluate(model,sel,sy,ma,metric)
                mm2,p2,_=old.tr.evaluate(model,sel,sy,ma,metric)
                req(mm==mm2 and np.array_equal(p,p2),"Candidate repeat mismatch")
            b.atomic(d/"smoke.json",dict(status="pass",init=init,diag=diag,peak_reserved_mib=torch.cuda.max_memory_reserved(3)//2**20,
                                         peak_allocated_mib=torch.cuda.max_memory_allocated(3)//2**20,repeat=0.,manifest=b.sha(out/"locked_manifest.json")))
            print("V59A_SMOKE_PASS",f,b.read(d/"smoke.json")["peak_reserved_mib"],"MiB",diag,flush=True)
            return
        sm=b.read(d/"smoke.json");req(sm["status"]=="pass" and sm["init"]==init and sm["manifest"]==b.sha(out/"locked_manifest.json"),"Smoke/init binding")
        cfg=dict(spec=SPEC,fold=f,manifest=b.sha(out/"locked_manifest.json"))
        best=None;trace=[];preds=[]
        with old.patch(model,"shared_pbr"):
            for e in range(1,201):
                bl,ol=old.v15.check_lr(opt,"v34a")
                order=np.random.default_rng(18+100000+e).permutation(len(y))
                total=np.zeros(6);diag={}
                for st in range(0,len(order),64):
                    j=order[st:st+64];vals,q=step(torch,old,model,aux,opt,fit,y,raw,j,ma,st==0,590100+e*100+st//64)
                    total+=np.array(vals)*len(j)
                    if q:diag=q
                mm,p,_=old.tr.evaluate(model,sel,sy,ma,metric);preds.append(p.copy())
                row=dict(epoch=e,bert_lr=bl,other_lr=ol,loss=(total/len(y)).tolist(),metrics=mm,
                         gradient_probe=diag,pred_sha=old.det.array_hash(p))
                trace.append(row)
                if best is None or mm["MAE_exact"]<best["metrics"]["MAE_exact"]:
                    best=dict(epoch=e,metrics=mm,state=old.det.full_state(model))
                    old.tr.atomic_checkpoint(d/"single.pth",model,e,mm,cfg)
                    torch.save(aux.state_dict(),d/"aux_head.pth.tmp");os.replace(d/"aux_head.pth.tmp",d/"aux_head.pth")
                sch.step()
                b.atomic(d/"progress.json",dict(epoch=e,best=best))
                print("V59A_EPOCH",f,e,mm["MAE_exact"],"best",best["epoch"],"loss",row["loss"],"gradient",diag,flush=True)
        b.save_npz(d/"selection_epochs.npz",pred=np.stack(preds),ids=si,groups=sg,labels=sy.numpy())
        b.atomic(d/"trace.json",trace);b.atomic(d/"initial.json",init);b.atomic(d/"environment.json",env)
        files={n:b.sha(d/n) for n in ("single.pth","aux_head.pth","selection_epochs.npz","trace.json","initial.json","environment.json","progress.json")}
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
    # Load the original inference architecture, without the training-only head.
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
            b.pair(a["shared_pbr"],z);a["v59a"]=z
            arrays[part][f]=a
            r[part][f]={k:old.v15.both_metrics(v["pred"],v["labels"]) for k,v in a.items()}
        pooled={k:{field:np.concatenate([arrays[part][f][k][field] for f in FOLDS]) for field in ("labels","pred","ids")} for k in a}
        r[part]["pooled"]={k:old.v15.both_metrics(v["pred"],v["labels"]) for k,v in pooled.items()}
    o=r["outer"]["pooled"];s=r["selection"]["pooled"];anchor=o["shared_pbr"];v=o["v59a"]
    gain=lambda x:x["shared_pbr"]["MAE_exact"]-x["v59a"]["MAE_exact"]
    checks=dict(outer_mae_gain=gain(o)>=.003,both_outer_positive=all(gain(r["outer"][f])>0 for f in FOLDS),
                selection_mae_gain=gain(s)>0,better_all_control_mae=all(v["MAE_exact"]<o[k]["MAE_exact"] for k in b.CONTROLS),
                other_seven_and_standard_f1_nondecrease=all(v[k]>=anchor[k]-1e-12 for k in KEYS[1:]),
                binary_strict=any(v[k]>anchor[k]+1e-12 for k in b.METRICS[4:]))
    diagnostic={}
    for f in FOLDS:
        a=arrays["outer"][f];y=a["v59a"]["labels"];p=a["v59a"]["pred"];q=a["shared_pbr"]["pred"]
        wrong=lambda x:(y!=0)&((x>0)!=(y>0))
        common=np.logical_and.reduce([wrong(a[k]["pred"]) for k in b.CONTROLS])
        ag=np.abs(q-y)-np.abs(p-y)
        diagnostic[f]=dict(fixed=int((wrong(q)&~wrong(p)).sum()),introduced=int((~wrong(q)&wrong(p)).sum()),
               common_wrong=int(common.sum()),common_wrong_fixed=int((common&~wrong(p)).sum()),
               abs_shift=float(np.abs(q-p).mean()),strength={k:float(ag[mask].mean()) if mask.any() else None for k,mask in
               (("neutral",y==0),("weak",(np.abs(y)>0)&(np.abs(y)<=1)),("mid",(np.abs(y)>1)&(np.abs(y)<=2)),("strong",np.abs(y)>2))})
    decision="PASS_V59A_PILOT_REQUIRES_MATCHED_AUX_CONTROL" if all(checks.values()) else "STOP_SAFE_V59A_SCREEN_FAILED"
    b.atomic(out/"report.json",dict(decision=decision,checks=checks,test_release=False,metrics=r,diagnostic=diagnostic))
    lines=["=== V59A_RESULT_BEGIN ===",f"RUN {out} SEED18 TEST_RELEASE=False",f"DECISION {decision} CHECKS {checks}",
           "METRICS MAE Corr Acc7 Acc5 Has0Acc Has0F1 Non0Acc Non0F1 (classification %)"]
    for part in ("selection","outer"):
        for f in ("D","E","pooled"):
            lines.append(f"SPLIT {part} {f}")
            for k,m in r[part][f].items():lines.append("ARM "+k+" "+" ".join(f"{m[key]*(1 if i<2 else 100):.{6 if i==0 else 5 if i==1 else 2}f}" for i,key in enumerate(b.METRICS)))
    for f in FOLDS:
        tr=b.read(out/f/"training_report.json");t=b.read(out/f/"trace.json")
        lines.append(f"JOB {f} best {tr['best']['epoch']} peak_reserved_MiB {tr['peak_reserved_mib']} replay_max_abs 0.0")
        lines.append("GRADIENT "+f+" "+json.dumps({k:float(np.mean([v["gradient_probe"][k] for v in t])) for k in ("ratio","cosine")}))
    lines.extend(["DIAGNOSTIC "+json.dumps(diagnostic),"=== V59A_RESULT_END ==="])
    (out/"terminal_result.txt").write_text("\n".join(lines)+"\n");print("\n".join(lines),flush=True)

def run(parallel):
    m=prepare()
    out=ROOT/"audit_outputs"/f"v59a_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    out.mkdir(parents=True,exist_ok=False)
    for f in FOLDS:(out/f).mkdir()
    b.atomic(out/"locked_manifest.json",m)
    print("V59A_RUN",out,flush=True)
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
    print("V59A_GPU_PLAN",dict(requested=parallel,actual=n,free_mib=free,smoke_peaks_mib=peaks),flush=True)
    phase("train",n)
    b.atomic(out/"training_lock.json",dict(manifest=b.sha(out/"locked_manifest.json"),reports={f:b.sha(out/f/"training_report.json") for f in FOLDS}))
    phase("replay",1)
    b.atomic(out/"release.json",dict(lock=b.sha(out/"training_lock.json"),replays={f:b.sha(out/f/"replay.json") for f in FOLDS}))
    phase("outer",1);report(out)

def main():
    a=argparse.ArgumentParser();a.add_argument("stage",choices=("preflight","run","smoke","train","replay","outer"))
    a.add_argument("--fold",choices=FOLDS);a.add_argument("--out",type=Path);a.add_argument("--parallel",type=int,choices=(1,2),default=1)
    x=a.parse_args()
    if x.stage=="preflight":prepare();print("V59A_PREFLIGHT_PASS",flush=True)
    elif x.stage=="run":run(x.parallel)
    else:worker(x.out,x.fold,x.stage)
if __name__=="__main__":main()

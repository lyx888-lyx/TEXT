"""V63: zero-initialized four-group gating of final joint summaries. End-to-end seed18."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"
import argparse, importlib.util, json, pickle, subprocess, sys, time
from contextlib import contextmanager
from types import MethodType
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
HELPER_SHA="1e3a5b98ac7a95d5e0db55fe1a2ff3bfcc986948c4a2625e52a0dd0f107e6efc"
p=Path(os.environ["V63_HELPER"]).resolve()
spec=importlib.util.spec_from_file_location("v63_history_helper",p)
b=importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
req=b.req
req(b.sha(p)==HELPER_SHA,"V58B helper mismatch")
FOLDS=("D","E")
BATCH=64
EPOCHS=200
GROUPS=4
DIM=128
EXTRA=3*GROUPS*(3*DIM+1)
GATE=dict(outer_mae_gain=.005,each_fold_mae_max_drop=.005,
          selection_mae_max_drop=.005,corr_max_drop=.002,ordinal_max_drop=.005,
          binary_max_drop=.01,magnitude_gain=.003)
SPEC=dict(implementation="fix1_warmup_aware_smoke",seed=18,gpu=3,batch_size=BATCH,epochs=EPOCHS,
    main="exact V27 Shared+PBR / EACA backbone, native MSE+PBR, same historical data, original random batches, scheduler and initialization",
    candidate="final fusion only: original sample logits [B,3] plus centered per-group offsets [B,4,3] from zero-initialized Linear(384,12); softmax over 3 modalities separately for each contiguous 32-channel group; native MLP and dropout retained",
    extra_parameters=EXTRA,groups=GROUPS,optimizer="new parameters added to existing non-BERT optimizer group; same LR, weight decay and schedule",
    initialization="exact native base build; zero offset, RNG preserved; native fusion output parity checked",
    checkpoint="earliest minimum Selection exact MAE, same as V27",
    screen=GATE, test_release=False,official_valid_access=False,official_test_access=False,
    limitations=["D/E repeatedly inspected Train-derived development splits, not independent confirmation.",
                 "Contiguous feature groups are fixed engineering subspaces, not verified semantic factors.",
                 "Extra parameters may increase capacity or overfit; matched-capacity ablation only after positive pilot.",
                 "Pilot tolerances predeclared, not final Test criteria; no automatic other seeds or Test."])
KEYS=b.METRICS+("Has0_F1_standard_weighted","Non0_F1_standard_weighted")

def batch_order(n,e):
    return np.random.default_rng(18+100000+e).permutation(n)

def attach_group_gate(torch,model):
    hd=model.cls_head
    req(isinstance(hd.gate,torch.nn.Sequential) and len(hd.gate)==2
        and isinstance(hd.gate[0],torch.nn.Linear) and hd.gate[0].in_features==3*DIM
        and hd.gate[0].out_features==3 and isinstance(hd.gate[1],torch.nn.Softmax)
        and hd.gate[1].dim==1,"Unexpected native fusion gate")
    req(not hasattr(hd,"group_delta"),"Group gate already exists")
    # Constructor's random initialization is discarded and CPU RNG restored.
    with torch.random.fork_rng(devices=[]):
        delta=torch.nn.Linear(3*DIM,GROUPS*3)
    with torch.no_grad():
        delta.weight.zero_();delta.bias.zero_()
    hd.group_delta=delta.to(device=hd.gate[0].weight.device,dtype=hd.gate[0].weight.dtype)
    req(sum(p.numel() for p in hd.group_delta.parameters())==EXTRA,"Group gate parameter count")
    return hd.group_delta

def add_optimizer(torch,old,model,opt,ma):
    rng=old.det.rng_state(ma.device_obj)
    delta=attach_group_gate(torch,model)
    req(old.det.rng_state(ma.device_obj)==rng,"Group expansion changed historical RNG")
    bert_ids={id(p) for p in model.bertmodel.parameters()}
    other=[g for g in opt.param_groups if not bert_ids.intersection(id(p) for p in g["params"])]
    req(len(other)==1 and len(opt.param_groups)==2,"Historical optimizer grouping")
    other[0]["params"].extend(delta.parameters())
    pp=[p for g in opt.param_groups for p in g["params"]]
    req(len({id(p) for p in pp})==len(pp) and {id(p) for p in pp}=={id(p) for p in model.parameters() if p.requires_grad},"Optimizer parameter coverage")
    req(sum(p.numel() for p in pp)==old.v15.PARAMS+EXTRA,"Total parameter count")
    return delta

@contextmanager
def grouped_fusion(torch,model,stats=None):
    hd=model.cls_head;saved=hd.forward
    def forward(self,text,audio,visual):
        req(text.ndim==2 and text.shape==audio.shape==visual.shape and text.shape[1]==DIM,"Fusion summary shape")
        x=torch.cat((text,audio,visual),dim=1)
        logits=self.gate[0](x)
        delta=self.group_delta(x).reshape(len(text),GROUPS,3)
        delta=delta-delta.mean(dim=1,keepdim=True)
        g=torch.softmax(logits[:,None,:]+delta,dim=-1)
        t,a,v=(z.reshape(len(z),GROUPS,DIM//GROUPS) for z in (text,audio,visual))
        fused=(g[:,:,0:1]*t+g[:,:,1:2]*a+g[:,:,2:3]*v).reshape(len(text),DIM)
        if stats is not None:
            with torch.no_grad():
                native=self.gate[1](logits)
                stats["n"]+=len(text)
                stats["sum"]+=g.sum(0).cpu().numpy()
                stats["abs_delta"]+=float((g-native[:,None,:]).abs().sum().cpu())
                stats["centered_logit_rms_sum"]+=float(delta.square().mean((1,2)).sqrt().sum().cpu())
        return self.cls_head(fused)
    hd.forward=MethodType(forward,hd)
    try:yield
    finally:hd.forward=saved

def gate_parity(torch,model):
    hd=model.cls_head;mode=model.training;model.eval()
    p=next(hd.parameters());x=torch.linspace(-1,1,5*DIM,device=p.device,dtype=p.dtype).reshape(5,DIM)
    with torch.no_grad():
        q=hd(x,x.flip(1),x*.3)
        with grouped_fusion(torch,model):r=hd(x,x.flip(1),x*.3)
    model.train(mode)
    diff=float((q-r).abs().max().cpu())
    req(torch.allclose(q,r,atol=1e-6,rtol=1e-6),"Zero-offset initial native parity")
    return diff

def self_test():
    import torch
    from model.module_layer import GatedFusion_mlp
    m=torch.nn.Module();m.cls_head=GatedFusion_mlp(DIM)
    state=torch.random.get_rng_state().clone()
    delta=attach_group_gate(torch,m)
    req(torch.equal(state,torch.random.get_rng_state()),"CPU RNG preservation")
    err=gate_parity(torch,m)
    # Exercise the actual repository scheduler and AdamW, including a
    # post-construction parameter attachment to the existing group.
    from core.scheduler import get_scheduler
    from types import SimpleNamespace
    native=[p for name,p in m.named_parameters() if not name.startswith("cls_head.group_delta.")]
    opt=torch.optim.AdamW(native,lr=1e-4,weight_decay=1e-4)
    sch=get_scheduler(opt,SimpleNamespace(n_epochs=EPOCHS))
    opt.param_groups[0]["params"].extend(delta.parameters())
    x=torch.linspace(-1,1,5*DIM).reshape(5,DIM)
    m.eval()
    lrs=[];norms=[]
    with grouped_fusion(torch,m):
        for i in range(2):
            lr=float(opt.param_groups[0]["lr"]); lrs.append(lr)
            opt.zero_grad(set_to_none=True)
            p=m.cls_head(x,x.flip(1),x*.3)
            (p-0.7).square().mean().backward()
            req(all(v.grad is not None and bool(torch.isfinite(v.grad).all()) for v in delta.parameters())
                and float(delta.weight.grad.abs().sum())>0,"Group gate gradient self-test")
            opt.step()
            norms.append(float(delta.weight.detach().norm()))
            sch.step()
    req(lrs[0]==0. and lrs[1]>0. and norms[0]==0. and np.isfinite(norms[1]) and norms[1]>0.,
        "CPU warmup-aware optimizer self-test")
    print("V63_CPU_SELF_TEST_PASS","parity_max_abs",err,"new_params",EXTRA,
          "warmup_lrs",lrs,"group_norms",norms,flush=True)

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
    for f in FOLDS:
        for part in ("fit","selection","outer"):
            m=np.isin(g,ls[f]["fold"]["groups"][part])
            req(ids[m].tolist()==ls[f]["fold"]["ids"][part],"Catalog split IDs mismatch")
            if part!="fit":b.pair(b.cached(ls[f],refs[f],part)["shared_pbr"],dict(ids=ids[m],groups=g[m],labels=y[m]))
    return dict(spec=SPEC,script_sha=b.sha(__file__),helper_sha=HELPER_SHA,refs=refs,history_sha=b.REPORT_SHA)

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
        gp=list(model.cls_head.group_delta.parameters())
        req(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in gp)
            and bool((model.cls_head.group_delta.weight.grad!=0).any()),"Missing/nonfinite grouped gate weight gradient")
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
    print("V63_NATIVE_REPLAY",f,"max_abs",0.,flush=True)
    del model
    torch.cuda.empty_cache()

def worker(out,f,stage):
    torch,old,l,refs,ma,full,ix,env=setup(out,f)
    metric=old.MetricsTop().getMetics("mosi")
    fit,y,fi,fg=old.v15.subset(*full,ix["fit"])
    sel,sy,si,sg=old.v15.subset(*full,ix["selection"])
    d=out/f
    if stage=="smoke":
        native_replay(torch,old,l,refs,ma,full,ix,f)
    torch.cuda.reset_peak_memory_stats(3)
    if stage in ("smoke","train"):
        model,opt,sch,base_init=old.v25.build(l,"s18a",ma)
        delta=add_optimizer(torch,old,model,opt,ma)
        init=dict(native=base_init,group_state=old.det.full_state(model),extra=EXTRA)
        if stage=="smoke":
            parity=gate_parity(torch,model)
            warmup_lrs=[];group_norms=[]
            # Disposable smoke only. The historical warmup has lr=0 at
            # epoch 1; a zero-lr optimizer step must not change the weights.
            # Step the real scheduler once to test a positive-lr update.
            with old.patch(model,"shared_pbr"),grouped_fusion(torch,model):
                for e in (1,2):
                    bl,ol=old.v15.check_lr(opt,"v34a")
                    warmup_lrs.append([float(bl),float(ol)])
                    order=batch_order(len(y),e)
                    vals=step(torch,old,model,opt,fit,y,order[:64],ma,True)
                    norm=float(delta.weight.detach().norm().cpu())
                    req(bool(torch.isfinite(delta.weight).all()) and bool(torch.isfinite(delta.bias).all()),"Nonfinite group gate")
                    group_norms.append(norm)
                    sch.step()
                req(warmup_lrs[0][1]==0. and group_norms[0]==0. and warmup_lrs[1][1]>0.
                    and group_norms[1]>0.,"Warmup-aware group gate update failed: "+str((warmup_lrs,group_norms)))
                print("V63_WARMUP_CHECK",f,"lrs",warmup_lrs,"group_norms",group_norms,flush=True)
                mm,p,_=old.tr.evaluate(model,sel,sy,ma,metric)
                mm2,p2,_=old.tr.evaluate(model,sel,sy,ma,metric)
                req(mm==mm2 and np.array_equal(p,p2),"Candidate repeat mismatch")
            b.atomic(d/"smoke.json",dict(status="pass",init=init,initial_parity_max_abs=parity,peak_reserved_mib=torch.cuda.max_memory_reserved(3)//2**20,
                                         group_weight_norm=group_norms[-1],warmup_lrs=warmup_lrs,group_norms=group_norms,
                                         peak_allocated_mib=torch.cuda.max_memory_allocated(3)//2**20,repeat=0.,manifest=b.sha(out/"locked_manifest.json")))
            print("V63_SMOKE_PASS",f,b.read(d/"smoke.json")["peak_reserved_mib"],"MiB",flush=True)
            return
        sm=b.read(d/"smoke.json");req(sm["status"]=="pass" and sm["init"]==init and sm["manifest"]==b.sha(out/"locked_manifest.json"),"Smoke/init binding")
        cfg=dict(spec=SPEC,fold=f,manifest=b.sha(out/"locked_manifest.json"))
        best=None;trace=[];preds=[]
        with old.patch(model,"shared_pbr"),grouped_fusion(torch,model):
            for e in range(1,201):
                bl,ol=old.v15.check_lr(opt,"v34a")
                order=batch_order(len(y),e)
                total=np.zeros(3)
                for st in range(0,len(order),64):
                    j=order[st:st+64];vals=step(torch,old,model,opt,fit,y,j,ma)
                    total+=np.array(vals)*len(j)
                mm,p,_=old.tr.evaluate(model,sel,sy,ma,metric);preds.append(p.copy())
                row=dict(epoch=e,bert_lr=bl,other_lr=ol,loss=(total/len(y)).tolist(),metrics=mm,
                         group_weight_norm=float(delta.weight.detach().norm().cpu()),order_sha=old.det.array_hash(order),pred_sha=old.det.array_hash(p))
                trace.append(row)
                if best is None or mm["MAE_exact"]<best["metrics"]["MAE_exact"]:
                    best=dict(epoch=e,metrics=mm,state=old.det.full_state(model))
                    old.tr.atomic_checkpoint(d/"single.pth",model,e,mm,cfg)
                sch.step()
                b.atomic(d/"progress.json",dict(epoch=e,best=best))
                print("V63_EPOCH",f,e,mm["MAE_exact"],"best",best["epoch"],"loss",row["loss"],"group_norm",row["group_weight_norm"],flush=True)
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
        order=batch_order(len(y),e)
        req(row["epoch"]==e and row["order_sha"]==old.det.array_hash(order)
            and row["pred_sha"]==old.det.array_hash(z["pred"][e-1]),"Training trace/order mismatch")
    # Load the exact original inference architecture.
    old.seed_all(18);model=old.v15.model_for(ma,"v34a")
    attach_group_gate(torch,model)
    ck=torch.load(d/"single.pth",map_location="cpu")
    req(ck["config"]==r["config"] and ck["epoch"]==best["epoch"] and ck["metrics"]==best["metrics"],"Checkpoint identity")
    model.load_state_dict(ck["state_dict"],strict=True);del ck
    req(old.det.full_state(model)==best["state"],"Checkpoint state mismatch")
    model=model.to(ma.device_obj).eval().requires_grad_(True)
    real=b.cached(l,refs,"selection")["shared_pbr"]
    b.pair(real,dict(ids=si,groups=sg,labels=sy.numpy()))
    with old.patch(model,"shared_pbr"),grouped_fusion(torch,model):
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
        stats=dict(n=0,sum=np.zeros((GROUPS,3)),abs_delta=0.,centered_logit_rms_sum=0.)
        with grouped_fusion(torch,model,stats):
            _,p,_=old.tr.evaluate(model,x,yy,ma,metric)
        req(stats["n"]==len(yy),"Outer group gate coverage")
        gate=dict(mean_by_group=(stats["sum"]/stats["n"]).tolist(),
            mean_abs_weight_delta=stats["abs_delta"]/(stats["n"]*GROUPS*3),
            mean_centered_logit_rms=stats["centered_logit_rms_sum"]/stats["n"],
            group_weight_norm=float(model.cls_head.group_delta.weight.detach().norm().cpu()))
        b.save_npz(d/"outer.npz",pred=p,labels=yy.numpy(),ids=i,groups=g)
        b.atomic(d/"outer_report.json",dict(sha=b.sha(d/"outer.npz"),release=b.sha(out/"release.json"),gate=gate))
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
            b.pair(a["shared_pbr"],z);a["v63"]=z
            arrays[part][f]=a
            r[part][f]={k:old.v15.both_metrics(v["pred"],v["labels"]) for k,v in a.items()}
        pooled={k:{field:np.concatenate([arrays[part][f][k][field] for f in FOLDS]) for field in ("labels","pred","ids")} for k in a}
        r[part]["pooled"]={k:old.v15.both_metrics(v["pred"],v["labels"]) for k,v in pooled.items()}
    o=r["outer"]["pooled"];s=r["selection"]["pooled"];anchor=o["shared_pbr"];v=o["v63"]
    gain=lambda x:x["shared_pbr"]["MAE_exact"]-x["v63"]["MAE_exact"]
    checks=dict(outer_mae_gain=gain(o)>=GATE["outer_mae_gain"],
                no_fold_collapse=all(gain(r["outer"][f])>=-GATE["each_fold_mae_max_drop"] for f in FOLDS) and any(gain(r["outer"][f])>0 for f in FOLDS),
                selection_nondegradation=gain(s)>=-GATE["selection_mae_max_drop"],
                better_all_control_mae=all(v["MAE_exact"]<o[k]["MAE_exact"] for k in b.CONTROLS),
                corr_preserved=v["Corr"]>=anchor["Corr"]-GATE["corr_max_drop"],
                ordinal_progress=all(v[k]>=anchor[k]-GATE["ordinal_max_drop"] for k in ("Mult_acc_5","Mult_acc_7"))
                    and any(v[k]>anchor[k] for k in ("Mult_acc_5","Mult_acc_7")),
                binary_preserved=all(v[k]>=anchor[k]-GATE["binary_max_drop"] for k in KEYS[4:]))
    ays=np.concatenate([arrays["outer"][f]["v63"]["labels"] for f in FOLDS]).astype(float)
    aps=np.concatenate([arrays["outer"][f]["v63"]["pred"] for f in FOLDS]).astype(float)
    ans=np.concatenate([arrays["outer"][f]["shared_pbr"]["pred"] for f in FOLDS]).astype(float)
    mag_gain=float(np.mean(np.abs(np.abs(ans)-np.abs(ays))-np.abs(np.abs(aps)-np.abs(ays))))
    checks["magnitude_gain"]=mag_gain>=GATE["magnitude_gain"]
    strict_eight=bool(gain(o)>0 and all(v[k]>=anchor[k] for k in KEYS[1:]))
    diagnostic={}
    for f in FOLDS:
        a=arrays["outer"][f];y=a["v63"]["labels"];p=a["v63"]["pred"];q=a["shared_pbr"]["pred"]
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
    decision="PASS_V63_PILOT_NEEDS_CONFIRMATION" if all(checks.values()) else "V63_NO_PROMOTION"
    b.atomic(out/"report.json",dict(decision=decision,checks=checks,test_release=False,metrics=r,diagnostic=diagnostic,strict_eight_nondecrease=strict_eight,outer_magnitude_gain=mag_gain))
    lines=["=== V63_RESULT_BEGIN ===",f"RUN {out} SEED18 TEST_RELEASE=False",f"DECISION {decision} CHECKS {checks}",f"OUTER_MAGNITUDE_GAIN {mag_gain:.6f} STRICT_EIGHT_NONDECREASE {strict_eight}",
           "METRICS MAE Corr Acc7 Acc5 Has0Acc Has0F1 Non0Acc Non0F1 (classification %)"]
    for part in ("selection","outer"):
        for f in ("D","E","pooled"):
            lines.append(f"SPLIT {part} {f}")
            for k,m in r[part][f].items():lines.append("ARM "+k+" "+" ".join(f"{m[key]*(1 if i<2 else 100):.{6 if i==0 else 5 if i==1 else 2}f}" for i,key in enumerate(b.METRICS)))
    for f in FOLDS:
        tr=b.read(out/f/"training_report.json");t=b.read(out/f/"trace.json")
        lines.append(f"JOB {f} best {tr['best']['epoch']} peak_reserved_MiB {tr['peak_reserved_mib']} replay_max_abs 0.0")
        lines.append("GROUP_GATE "+f+" "+json.dumps(b.read(out/f/"outer_report.json")["gate"]))
    lines.extend(["DIAGNOSTIC "+json.dumps(diagnostic),"=== V63_RESULT_END ==="])
    (out/"terminal_result.txt").write_text("\n".join(lines)+"\n");print("\n".join(lines),flush=True)

def run(parallel):
    m=prepare()
    out=ROOT/"audit_outputs"/f"v63_fix1_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    out.mkdir(parents=True,exist_ok=False)
    for f in FOLDS:(out/f).mkdir()
    b.atomic(out/"locked_manifest.json",m)
    print("V63_RUN",out,flush=True)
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
    print("V63_GPU_PLAN",dict(requested=parallel,actual=n,free_mib=free,smoke_peaks_mib=peaks),flush=True)
    phase("train",n)
    b.atomic(out/"training_lock.json",dict(manifest=b.sha(out/"locked_manifest.json"),reports={f:b.sha(out/f/"training_report.json") for f in FOLDS}))
    phase("replay",1)
    b.atomic(out/"release.json",dict(lock=b.sha(out/"training_lock.json"),replays={f:b.sha(out/f/"replay.json") for f in FOLDS}))
    phase("outer",1);report(out)

def main():
    a=argparse.ArgumentParser();a.add_argument("stage",choices=("preflight","run","smoke","train","replay","outer"))
    a.add_argument("--fold",choices=FOLDS);a.add_argument("--out",type=Path);a.add_argument("--parallel",type=int,choices=(1,2),default=1)
    x=a.parse_args()
    if x.stage=="preflight":self_test();prepare();print("V63_PREFLIGHT_PASS",flush=True)
    elif x.stage=="run":run(x.parallel)
    else:worker(x.out,x.fold,x.stage)
if __name__=="__main__":main()

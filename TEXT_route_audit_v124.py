"""V12.4 frozen routing mechanism audit. MOSI Train/Valid only.

Six pinned models, three paired Valid seeds. GPU3 may run the three V123
Train diagnostics sequentially. No new weights, no optimization, no Test
loader or Test prediction archive. Intervene on routing input only while
holding expert input tokens, checkpoint and inference dispatch fixed.
Counterfactuals are off-policy diagnostics, not trained candidate models.
"""
import argparse
import csv
import subprocess
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import f1_score
import TEXT_train_v3 as tr
import TEXT_train_v12 as v12
import TEXT_train_v12_ext as ext
import TEXT_test_v3 as t3
import TEXT_utility_audit_v7 as v7
from TEXT_valid_audit import seed_all, sha256, metric_dict
from core.metric import MetricsTop
from model.module_layer import LanguageRouterMoeTransformer

SEEDS=(18,1111,1112)
MODES=("natural","text","fixed","audio","visual","opposite")
PIN={
 "v34a_seed18":(60,"389292d7609dd307fdf3c020962599948a30f7d61d21a3154bf36830ee7dff2d"),
 "v34a_seed1111":(48,"cf6a5e8160fbcba10dc0fd41e987d8ab857dc29fba003dbf843392a4c235ad59"),
 "v34a_seed1112":(27,"75616a7827ebb7d42d98dcf00e56b07edc5795058c12a9e57e72a96c0965fff2"),
 "v123_seed18":(66,"ebfbe269aa29783e47aa158a8190b917faee80cfe80213f74f7fb314570f9313"),
 "v123_seed1111":(126,"38eb714d5116c80a30100cb42895269dac7aa83052f6cac656c6bf1ec6cf933c"),
 "v123_seed1112":(50,"e5a89790beafeafc6bc1f5be9a21784de81a7d599eb4dca24981626f3cbf84ba"),
}
SCREEN_PINS={
 "report.json":"fb8ac82ca06abb20ce15f99cdcd866624dbe1332db097494b798a810ef0dd8bd",
 "valid_predictions.npz":"1350d7cd499598de429f53dd37c06b11fc12dd85b5e838c8eda83f210d95f72b",
}
V4_MANIFEST_SHA="81142e7851089d09dd907df4290b61b4dd20a70836fb9ee794cb349b82d6b422"
PROTOCOL="V124 frozen router audit; Train/Valid only; deterministic no-drop"
require=t3.require
read=t3.read_json
atomic=tr.atomic_json
key=ext.key
JOBS=tuple(f"valid_seed{s}" for s in SEEDS)+("train_all",)

def git_head():
    return subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()

def verify_screen(screen):
    for n,h in SCREEN_PINS.items():
        require(sha256(Path(screen)/n)==h,"Screen fingerprint mismatch: "+n)
    sr=read(Path(screen)/"report.json")
    require(sr["status"]=="complete" and sr["protocol"]==ext.PROTOCOL and
            sr["three_seed_shortlist"]==["v123"],"Unexpected screen")
    return sr

def prepare(args):
    root=Path(args.runs)
    screen=Path(args.screen).resolve()
    sr=verify_screen(screen)
    old=Path(args.v4_manifest).resolve()
    require(sha256(old)==V4_MANIFEST_SHA,"V4 metadata fingerprint mismatch")
    lm=read(old)
    dh=sha256(args.data)
    bh=sha256(Path(args.bert_path)/"config.json")
    items={}
    metric=MetricsTop().getMetics("mosi")
    with np.load(screen/"valid_predictions.npz",allow_pickle=False) as z:
        y,ids,g=(z[n] for n in ("labels","ids","groups"))
        require(y.shape==ids.shape==g.shape==(229,) and len(np.unique(ids))==229
                and len(np.unique(g))==10,"Invalid Valid sample set")
        for k,(epoch,digest) in PIN.items():
            r=sr["results"][k]
            v,s=r["variant"],r["seed"]
            cfg=r["config"]
            require(k==key(v,s) and r["epoch"]==epoch and
                    cfg["data_sha256"]==dh and cfg["bert_config_sha256"]==bh and
                    cfg["trainable_parameters"]==v12.PARAMS and cfg["dataset"]=="mosi" and
                    cfg["protocol"]=="train only; validation only; no test scoring" and
                    all(cfg[n]==sr["results"][key("v34a",s)]["config"][n] for n in t3.MATCH),
                    "Config mismatch: "+k)
            if v=="v34a" and s!=1112:
                i=lm["items"][k]
                require(i["config"]==cfg and i["selected_epoch"]==epoch and
                        i["checkpoint_sha256"]==digest and i["valid_npz_sha256"]==r["valid_npz_sha256"],
                        "Historical baseline mismatch")
            else:
                require(r["checkpoint_sha256"]==digest,"Checkpoint pin mismatch")
            require(cfg["alignment"]==("reverse" if v=="v34a" else "discrepancy_route"),
                    "Unexpected model class")
            prefix="v3" if v=="v34a" else "v12"
            d=(root/f"{prefix}_mosi_{v}_seed{s}").resolve()
            ck, vp=d/"best_mae.pth",d/"best_mae_valid.npz"
            require(sha256(ck)==digest and sha256(vp)==r["valid_npz_sha256"],
                    "Local checkpoint/prediction fingerprint mismatch: "+k)
            with np.load(vp,allow_pickle=False) as a:
                require(all(np.array_equal(a[n],z[n]) for n in ("labels","ids","groups"))
                        and np.array_equal(a["pred"].reshape(-1),z[k]),"Valid arrays differ")
            t3.metric_match(metric_dict(metric,z[k],y),r["metrics"],1e-8)
            items[k]=dict(variant=v,seed=s,config=cfg,checkpoint=str(ck),
                checkpoint_sha256=digest,valid_npz=str(vp),valid_npz_sha256=r["valid_npz_sha256"],
                selected_epoch=epoch,valid_metrics=r["metrics"])
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    (out/"jobs").mkdir()
    atomic(out/"locked_manifest.json",dict(protocol=PROTOCOL,git_commit=git_head(),items=items,
        jobs=JOBS,screen=str(screen),screen_hashes=SCREEN_PINS,v4_manifest=str(old),
        v4_manifest_sha256=V4_MANIFEST_SHA,data=str(Path(args.data).resolve()),data_sha256=dh,
        bert_path=str(Path(args.bert_path).resolve()),bert_config_sha256=bh))
    print("V124_PREPARE_COMPLETE",out.resolve(),flush=True)

def get_lock(out):
    l=read(out/"locked_manifest.json")
    require(l["protocol"]==PROTOCOL and l["git_commit"]==git_head() and
            tuple(l["jobs"])==JOBS and set(l["items"])==set(PIN),"Manifest mismatch")
    require(l["screen_hashes"]==SCREEN_PINS and l["v4_manifest_sha256"]==V4_MANIFEST_SHA
            and sha256(l["v4_manifest"])==V4_MANIFEST_SHA,"Archive pins changed")
    sr=verify_screen(l["screen"])
    require(sha256(l["data"])==l["data_sha256"] and
            sha256(Path(l["bert_path"])/"config.json")==l["bert_config_sha256"],"Data changed")
    for k,i in l["items"].items():
        r=sr["results"][k]
        require(i["variant"]==r["variant"] and i["seed"]==r["seed"] and i["config"]==r["config"]
                and i["valid_metrics"]==r["metrics"] and i["valid_npz_sha256"]==r["valid_npz_sha256"]
                and i["config"]["data_sha256"]==l["data_sha256"]
                and i["config"]["bert_config_sha256"]==l["bert_config_sha256"]
                and (i["selected_epoch"],i["checkpoint_sha256"])==PIN[k],"Item binding changed")
    return l

def restore(lock,k,device):
    i=lock["items"][k]
    cfg=i["config"]
    require(sha256(i["checkpoint"])==i["checkpoint_sha256"] and
            sha256(i["valid_npz"])==i["valid_npz_sha256"],"Checkpoint/Valid changed")
    args=SimpleNamespace(data=lock["data"],bert_path=lock["bert_path"],
                         device_obj=torch.device("cpu" if device<0 else f"cuda:{device}"))
    ma=t3.model_args(cfg,args)
    seed_all(ma.seed)
    ck=torch.load(i["checkpoint"],map_location="cpu")
    require(ck["config"]==cfg and ck["epoch"]==i["selected_epoch"]
            and ck["epoch_semantics"]=="actual completed epoch","Checkpoint metadata mismatch")
    t3.metric_match(ck["metrics"],i["valid_metrics"],1e-8)
    model=(v12.BASE(ma,cfg["alignment"]) if i["variant"]=="v34a"
           else v12.TEXTV12(ma,cfg["alignment"]))
    model.load_state_dict(ck["state_dict"],strict=True)
    del ck
    require(sum(p.numel() for p in model.parameters() if p.requires_grad)==v12.PARAMS,
            "Parameter mismatch")
    return model.to(ma.device_obj).eval().requires_grad_(False),ma

def replay(model,ma,item,data,y,ids,g):
    m,p,_=tr.evaluate(model,data,y,ma,MetricsTop().getMetics("mosi"))
    with np.load(item["valid_npz"],allow_pickle=False) as z:
        require(np.array_equal(ids,z["ids"]) and np.array_equal(g,z["groups"])
                and np.array_equal(y.numpy(),z["labels"]),"Valid sample mismatch")
        saved=z["pred"].reshape(-1)
    d=np.abs(p-saved)
    r=dict(max_abs=float(d.max()),mean_abs=float(d.mean()),metrics=m)
    require(r["max_abs"]<=.002 and r["mean_abs"]<=.0002 and
            abs(m["MAE_exact"]-item["valid_metrics"]["MAE_exact"])<=.0002,"Valid replay failed")
    return r,p

def features_and_routes(x):
    require(x.ndim==3 and x.shape[1:]==(153,128),"Unexpected fusion input")
    t, a, v=x.split(51,dim=1)
    tm,am,vm=t.mean(1),a.mean(1),v.mean(1)
    d=torch.stack((1-F.cosine_similarity(tm,am,dim=-1,eps=1e-8),
                   1-F.cosine_similarity(tm,vm,dim=-1,eps=1e-8)),dim=-1)
    w=(d/v12.TEMPERATURE).softmax(-1)
    rev=(-d/v12.TEMPERATURE).softmax(-1)
    routes=dict(text=t,fixed=v12.route_input(t,torch.cat((a,v),1),"text_anchor_route"),
        audio=(tm+.25*(am-tm)).unsqueeze(1),visual=(tm+.25*(vm-tm)).unsqueeze(1),
        opposite=(tm+.25*(rev[:,0:1]*(am-tm)+rev[:,1:2]*(vm-tm))).unsqueeze(1))
    natural=v12.route_input(t,torch.cat((a,v),1),"discrepancy_route")
    # Coefficients do not measure actual feature contribution.
    feat=dict(distance=d,aux_weights=w,modal_norms=torch.stack([u.norm(dim=-1) for u in (tm,am,vm)],-1),
              residual_norms=torch.stack([(am-tm).norm(dim=-1),(vm-tm).norm(dim=-1)],-1),
              route_shift=(natural.squeeze(1)-tm).norm(dim=-1))
    return routes,natural,feat

def self_test():
    v12.self_test()
    seed_all(18)
    x=torch.randn(4,153,128)
    routes,nat,f=features_and_routes(x)
    t,a,v=x.split(51,1)
    require(torch.allclose(nat,v12.route_input(t,torch.cat((a,v),1),"discrepancy_route")),
            "Natural route mismatch")
    require(torch.allclose((routes["audio"]+routes["visual"])/2,routes["fixed"],atol=2e-6),
            "Fixed budget mismatch")
    require(torch.allclose((nat+routes["opposite"])/2,routes["fixed"],atol=2e-6),
            "Opposite weighting budget mismatch")
    same=torch.cat((t,t,t),1)
    rr,nn,ff=features_and_routes(same)
    require(all(torch.allclose(z.mean(1),t.mean(1),atol=2e-6) for z in (*rr.values(),nn)),
            "Identical modality parity")
    moe=LanguageRouterMoeTransformer(num_frames=153,token_len=None,dim=128,depth=3,
        heads=8,mlp_dim=128,num_experts=5,top_k=3,capacity_factor=1.,dropout=0.,emb_dropout=0.).eval()
    with torch.no_grad(),tr.validation_routing(moe):
        hooks, records=install_router_hooks(moe)
        try:
            z=moe(nat,x)
            ar=take_records(records,len(x))
            require(z.shape==x.shape and ar["weights"].shape==(4,3,5)
                    and ar["indices"].shape==(4,3,3),"Hook integration failed")
        finally:
            for hook in hooks: hook.remove()
    print("V124_SELF_TEST_PASS",flush=True)

def install_router_hooks(fusion):
    records={}
    hooks=[]
    require(len(fusion.encoder.layers)==3,"Expected three MoE layers")
    for layer,(_,ff) in enumerate(fusion.encoder.layers):
        router=ff.fn.router
        def hook(m,inp,out,layer=layer):
            require(layer not in records,"Duplicate router call")
            w,idx=out
            logits=m.topkroute_linear(inp[0].mean(1))
            records[layer]=(w.detach().cpu().numpy(),idx.detach().cpu().numpy(),
                            logits.detach().cpu().numpy())
        hooks.append(router.register_forward_hook(hook))
    return hooks,records

def take_records(records,n):
    require(set(records)=={0,1,2},"Missing router call")
    ar={name:np.stack([records[j][i] for j in range(3)],1)
        for i,name in enumerate(("weights","indices","logits"))}
    records.clear()
    check_routes(ar,n)
    return ar

def check_routes(ar,n):
    w,idx,logits=(ar[k] for k in ("weights","indices","logits"))
    require(w.shape==logits.shape==(n,3,5) and idx.shape==(n,3,3) and
            np.isfinite(w).all() and np.isfinite(logits).all() and
            (idx>=0).all() and (idx<5).all() and
            (np.diff(np.sort(idx,axis=-1),axis=-1)>0).all() and
            np.allclose(w.sum(-1),1,atol=1e-6) and (w>=0).all(),"Invalid routing arrays")
    chosen=np.zeros_like(w,dtype=bool)
    np.put_along_axis(chosen,idx,True,axis=-1)
    require((w[~chosen]==0).all(),"Weight outside Top-K")

def audit_split(model,ma,item,data,y,ids,g):
    modes=MODES if item["variant"]=="v123" else ("natural",)
    fusion=model.text_router_moe_trans
    captured={}
    def capture(m,args):
        captured["r"],captured["x"]=args
    pre=fusion.register_forward_pre_hook(capture)
    hooks,records=install_router_hooks(fusion)
    chunks={}
    def add(k,a): chunks.setdefault(k,[]).append(a)
    try:
        with torch.no_grad(),tr.validation_routing(model):
            for start in range(0,len(y),ma.batch_size):
                ix=np.arange(start,min(start+ma.batch_size,len(y)))
                b,_=tr.make_batch(data,y,ix,ma.device_obj)
                p=model(**b).reshape(-1)
                # Capture the real pre-position fusion sequence exactly once.
                x,actual=captured["x"],captured["r"]
                routes,nat,feat=features_and_routes(x)
                expected=nat if item["variant"]=="v123" else routes["text"]
                require(torch.allclose(actual.mean(1),expected.mean(1),atol=2e-6,rtol=1e-5),
                        "Natural router input mismatch")
                ar=take_records(records,len(ix))
                add("natural_pred",p.cpu().numpy())
                for k,a in ar.items(): add("natural_"+k,a)
                for k,a in feat.items(): add(k,a.cpu().numpy())
                for mode in modes[1:]:
                    # Same checkpoint and SAME expert tokens, change router input only.
                    z=fusion(routes[mode],x)
                    q=model.cls_head(z[:,0,:],z[:,51,:],z[:,102,:]).reshape(-1)
                    add(mode+"_pred",q.cpu().numpy())
                    for k,a in take_records(records,len(ix)).items(): add(mode+"_"+k,a)
    finally:
        pre.remove()
        for hook in hooks: hook.remove()
    arrays={k:np.concatenate(v,axis=0) for k,v in chunks.items()}
    require(all(len(a)==len(y) and np.isfinite(a).all() for a in arrays.values()),
            "Nonfinite audit arrays")
    return dict(labels=y.numpy(),ids=ids,groups=g,**arrays)

def metric_both(p,y):
    m=metric_dict(MetricsTop().getMetics("mosi"),p,y)
    require(all(np.isfinite(v) for v in m.values()),"Nonfinite metrics")
    nz=y!=0
    # Legacy TEXT F1 reverses truth/prediction support. Report BOTH without
    # changing the original metrics or checkpoint selection.
    m["Has0_F1_standard_weighted"]=float(f1_score(y>=0,p>=0,average="weighted",zero_division=0))
    m["Non0_F1_standard_weighted"]=float(f1_score(y[nz]>0,p[nz]>0,average="weighted",zero_division=0))
    return m

def masks(y):
    return dict(all=np.ones(len(y),bool),negative=y<0,positive=y>0,neutral=y==0,
        weak=np.abs(y)<=.5,medium=(np.abs(y)>.5)&(np.abs(y)<2),strong=np.abs(y)>=2,
        strong_negative=y<=-2,strong_positive=y>=2)

def error(p,y): return np.abs(p.astype(np.float64)-y)
def mean(x): return float(np.mean(x))
def spearman(x,y):
    if len(x)<3 or np.ptp(x)==0 or np.ptp(y)==0: return None
    val=float(spearmanr(x,y).statistic)
    return val if np.isfinite(val) else None

def summarize(z,modes):
    y,g=z["labels"],z["groups"]
    n=len(y)
    p0=z["natural_pred"]
    e0=error(p0,y)
    w0=z["natural_weights"]
    idx0=z["natural_indices"]
    metrics={}
    usage=[]
    changes=[]
    regions=[]
    for mode in modes:
        p=z[mode+"_pred"]
        w,idx,logits=(z[mode+"_"+k] for k in ("weights","indices","logits"))
        check_routes(dict(weights=w,indices=idx,logits=logits),n)
        metrics[mode]=metric_both(p,y)
        d=error(p,y)-e0 # Positive means natural route is better than intervention.
        for region,m in masks(y).items():
            if not m.any(): continue
            regions.append(dict(mode=mode,region=region,n=int(m.sum()),mae=mean(error(p[m],y[m])),
                signed_bias=mean(p[m]-y[m]),natural_gain=mean(d[m])))
            for layer in range(3):
                wi=w[m,layer]
                ii=idx[m,layer]
                sorted_logits=np.sort(logits[m,layer],axis=-1)
                for expert in range(5):
                    usage.append(dict(mode=mode,region=region,layer=layer+1,expert=expert+1,n=int(m.sum()),
                        inclusion_rate=mean((ii==expert).any(-1)),mean_weight=mean(wi[:,expert]),
                        entropy=mean(-(wi*np.log(np.maximum(wi,1e-30))).sum(-1)),
                        top3_margin=mean(sorted_logits[:,-3]-sorted_logits[:,-4])))
        for layer in range(3):
            i,j=idx0[:,layer],idx[:,layer]
            overlap=(i[:,:,None]==j[:,None,:]).any(-1).sum(-1)
            changes.append(dict(mode=mode,layer=layer+1,top3_set_changed=mean(overlap<3),
                top1_changed=mean(i[:,0]!=j[:,0]),jaccard=mean(overlap/(6-overlap)),
                weight_l1=mean(np.abs(w0[:,layer]-w[:,layer]).sum(-1)),
                prediction_abs_change=mean(np.abs(p-p0)),natural_mae_gain=mean(d)))
    assoc={}
    if "audio" in modes:
        # Positive distance delta prefers audio; positive utility delta means
        # audio-only ROUTE (not audio-only prediction) has lower error.
        dd=z["distance"][:,0]-z["distance"][:,1]
        ud=error(z["visual_pred"],y)-error(z["audio_pred"],y)
        for region,m in masks(y).items():
            if not m.any(): continue
            nz=m&(np.abs(dd)>1e-8)&(np.abs(ud)>1e-8)
            assoc[region]=dict(n=int(m.sum()),non_ties=int(nz.sum()),
                spearman=spearman(dd[m],ud[m]),
                direction_agreement=mean(np.sign(dd[nz])==np.sign(ud[nz])) if nz.any() else None,
                distance_delta_mean=mean(dd[m]),route_utility_delta_mean=mean(ud[m]),
                natural_vs_fixed_gain=mean((error(z["fixed_pred"],y)-e0)[m]),
                natural_vs_opposite_gain=mean((error(z["opposite_pred"],y)-e0)[m]))
    f=dict(distance_mean=z["distance"].mean(0).tolist(),aux_weight_mean=z["aux_weights"].mean(0).tolist(),
           aux_weight_sd=z["aux_weights"].std(0).tolist(),modal_norm_mean=z["modal_norms"].mean(0).tolist(),
           residual_norm_mean=z["residual_norms"].mean(0).tolist(),route_shift_mean=mean(z["route_shift"]))
    return dict(metrics=metrics,usage=usage,changes=changes,regions=regions,association=assoc,features=f)

def run_one(out,lock,k,split,device):
    i=lock["items"][k]
    dest=out/"jobs"/f"{split}_{k}"
    require(not dest.exists(),"Job already exists: "+str(dest))
    model,ma=restore(lock,k,device)
    valid,vy,vi,vg=tr.load_split(ma,"valid")
    r,p=replay(model,ma,i,valid,vy,vi,vg)
    print("V124_VALID_REPLAY_PASS",k,r["max_abs"],flush=True)
    if split=="valid":
        data,y,ids,g=valid,vy,vi,vg
    else:
        require(split=="train" and i["variant"]=="v123","Unexpected split")
        data,y,ids,g=tr.load_split(ma,"train")
        require(len(y)==1284 and not set(ids)&set(vi) and not set(g)&set(vg),"Train/Valid overlap")
    z=audit_split(model,ma,i,data,y,ids,g)
    if split=="valid":
        require(np.max(np.abs(z["natural_pred"]-p))<=.002 and
                mean(np.abs(z["natural_pred"]-p))<=.0002,"Instrumented prediction changed")
    modes=MODES if i["variant"]=="v123" else ("natural",)
    result=summarize(z,modes)
    dest.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(dest/"arrays.npz",**z)
    atomic(dest/"report.json",dict(status="complete",protocol=PROTOCOL,variant=i["variant"],
        seed=i["seed"],split=split,modes=modes,epoch=i["selected_epoch"],n=len(y),n_groups=len(np.unique(g)),
        manifest_sha256=sha256(out/"locked_manifest.json"),checkpoint_sha256=i["checkpoint_sha256"],
        arrays_sha256=sha256(dest/"arrays.npz"),replay=r,**result))
    print("V124_JOB_COMPLETE",split,k,flush=True)
    del model, data, valid
    t3.cleanup()

def audit(args):
    out=Path(args.out)
    l=get_lock(out)
    if args.job=="train_all":
        for s in SEEDS: run_one(out,l,key("v123",s),"train",args.device)
    else:
        s=int(args.job.split("seed")[-1])
        for v in ("v34a","v123"): run_one(out,l,key(v,s),"valid",args.device)
    print("V124_WORKER_COMPLETE",args.job,flush=True)

def merge(args):
    out=Path(args.out)
    l=get_lock(out)
    require(not (out/"report.json").exists(),"Already merged")
    results={}
    arrays={}
    metrics_rows=[]; usage=[]; changes=[]; regions=[]; associations=[]; features=[]
    refs={}
    for split,variants in (("valid",("v34a","v123")),("train",("v123",))):
        for s in SEEDS:
            for v in variants:
                k=key(v,s)
                job=f"{split}_{k}"
                dest=out/"jobs"/job
                r=read(dest/"report.json")
                require(r["status"]=="complete" and r["protocol"]==PROTOCOL and r["seed"]==s
                        and r["variant"]==v and r["split"]==split and r["epoch"]==PIN[k][0]
                        and r["checkpoint_sha256"]==PIN[k][1]
                        and r["manifest_sha256"]==sha256(out/"locked_manifest.json")
                        and sha256(dest/"arrays.npz")==r["arrays_sha256"],"Worker binding failed: "+job)
                rr=r["replay"]
                require(0<=rr["max_abs"]<=.002 and 0<=rr["mean_abs"]<=.0002 and
                        abs(rr["metrics"]["MAE_exact"]-l["items"][k]["valid_metrics"]["MAE_exact"])<=.0002,
                        "Replay record failed")
                with np.load(dest/"arrays.npz",allow_pickle=False) as a: z={n:a[n] for n in a.files}
                n=229 if split=="valid" else 1284
                sample=tuple(z[n] for n in ("labels","ids","groups"))
                require(all(a.shape==(n,) for a in sample) and len(np.unique(sample[1]))==n
                        and r["n"]==n and r["n_groups"]==len(np.unique(sample[2])),"Sample invalid")
                if split in refs:
                    require(all(np.array_equal(a,b) for a,b in zip(refs[split],sample)),"Sample order mismatch")
                else: refs[split]=sample
                if split=="valid":
                    with np.load(Path(l["screen"])/"valid_predictions.npz",allow_pickle=False) as a:
                        require(all(np.array_equal(z[name],a[name]) for name in ("labels","ids","groups"))
                                and np.max(np.abs(z["natural_pred"]-a[k]))<=.002 and
                                mean(np.abs(z["natural_pred"]-a[k]))<=.0002,"Archived replay mismatch")
                modes=MODES if v=="v123" else ("natural",)
                require(tuple(r["modes"])==modes,"Modes changed")
                rs=summarize(z,modes)
                require(all(rs[name]==r[name] for name in rs),"Recomputed audit mismatch")
                results[job]=r; arrays[job]=z
                prefix=dict(split=split,variant=v,seed=s)
                metrics_rows.extend(dict(**prefix,mode=mode,**m) for mode,m in rs["metrics"].items())
                usage.extend(dict(**prefix,**x) for x in rs["usage"])
                changes.extend(dict(**prefix,**x) for x in rs["changes"])
                regions.extend(dict(**prefix,**x) for x in rs["regions"])
                associations.extend(dict(**prefix,region=region,**x) for region,x in rs["association"].items())
                features.append(dict(**prefix,**rs["features"]))
    require(not set(refs["train"][1])&set(refs["valid"][1]) and
            not set(refs["train"][2])&set(refs["valid"][2]),"Train/Valid overlap")
    comparisons=[]
    for split in ("valid","train"):
        y,ids,g=refs[split]
        for mode in MODES[1:]:
            ds=np.stack([error(arrays[f"{split}_v123_seed{s}"][mode+"_pred"],y)-
                         error(arrays[f"{split}_v123_seed{s}"]["natural_pred"],y) for s in SEEDS])
            d=ds.mean(0)
            comparisons.append(dict(split=split,contrast=f"natural_vs_{mode}",n_seeds=3,
                seed_gains={str(s):mean(a) for s,a in zip(SEEDS,ds)},mean_gain=mean(d),
                conditional_video_ci=v7.interval(d,g) if split=="valid" else None,
                all_seeds_positive=bool((ds.mean(1)>0).all()),
                subgroup_gains={region:mean(d[m]) for region,m in masks(y).items() if m.any()}))
    y,ids,g=refs["valid"]
    ds=np.stack([error(arrays[f"valid_v34a_seed{s}"]["natural_pred"],y)-
                 error(arrays[f"valid_v123_seed{s}"]["natural_pred"],y) for s in SEEDS])
    comparisons.append(dict(split="valid",contrast="trained_v123_vs_trained_v34a",n_seeds=3,
        seed_gains={str(s):mean(a) for s,a in zip(SEEDS,ds)},mean_gain=mean(ds),
        conditional_video_ci=v7.interval(ds.mean(0),g),all_seeds_positive=bool((ds.mean(1)>0).all()),
        subgroup_gains={region:mean(ds.mean(0)[m]) for region,m in masks(y).items() if m.any()}))
    for name,table in (("metrics.csv",metrics_rows),("expert_usage.csv",usage),("route_changes.csv",changes),
                       ("subgroups.csv",regions),("distance_utility.csv",associations),("features.csv",features)):
        with (out/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]))
            w.writeheader(); w.writerows(table)
    atomic(out/"report.json",dict(status="complete",protocol=PROTOCOL,jobs=results,
        comparisons=comparisons,manifest_sha256=sha256(out/"locked_manifest.json"),
        limitations=["No Test split access or new training. Original pickle loader deserializes container.",
            "Frozen route interventions can be off-policy; not a deployable performance comparison.",
            "Audio/visual routes use aligned AV representations and keep ALL expert tokens; not modality ablations.",
            "Feature cosine distance is not calibrated reliability; rank association is descriptive.",
            "Expert indices across separately trained models are not semantically aligned.",
            "Utilization reflects deterministic no-drop evaluation, not noisy capacity-limited training.",
            "Train diagnostics are in-sample; Valid is repeatedly inspected; no independent generalization.",
            "Video bootstrap conditional on fixed seeds; no correction for multiplicity.",
            "Report both original reversed-support weighted F1 and standard weighted F1; no metric change for selection."]))
    print("V124_ROUTE_COMPARISONS",comparisons,flush=True)
    print("V124_AUDIT_COMPLETE",out.resolve(),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test")
    q=sub.add_parser("prepare")
    q.add_argument("--runs",default="audit_outputs")
    q.add_argument("--screen",required=True)
    q.add_argument("--v4-manifest",required=True)
    q.add_argument("--data",required=True)
    q.add_argument("--bert-path",required=True)
    q.add_argument("--out",required=True)
    q=sub.add_parser("audit")
    q.add_argument("--out",required=True)
    q.add_argument("--job",choices=JOBS,required=True)
    q.add_argument("--device",type=int,required=True)
    q=sub.add_parser("merge")
    q.add_argument("--out",required=True)
    args=p.parse_args()
    if args.mode=="self-test": self_test()
    else: {"prepare":prepare,"audit":audit,"merge":merge}[args.mode](args)

if __name__=="__main__":
    main()

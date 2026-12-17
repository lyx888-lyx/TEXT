"""V30C: frozen-checkpoint Train gradient audit for Shared vs Shared+PBR.
Same real batches, same graph for component VJPs, train and deterministic eval routing.
No optimizer step, no Test, no new training or checkpoint selection.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse,gc,sys,subprocess,tarfile,time
from pathlib import Path
from contextlib import nullcontext
import numpy as np
import torch
import TEXT_eval_v281 as lock
import TEXT_train_v28 as v

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"audit_outputs/v30c_gradient_audit"
LOG=ROOT/"audit_logs/v30c"
ARCHIVE=ROOT/"TEXT_v30c_gradient_audit_results.tar.gz"
V30A=ROOT/"audit_outputs/v30a_mosi_eaca_pbr_factorial/report.json"
V30B=ROOT/"audit_outputs/v30b_explanation_compression/report.json"
PINS={str(V30A.relative_to(ROOT)):"b6c1ec605f5439bf4ed87fd0b50cabf95670b32093eaa2f8612d228bde40ed05",
      str(V30B.relative_to(ROOT)):"89715599d6acef0da77c0f58e2282422fbfb6f059fc30041c791ce3c2695bc5c"}
HELPER_BLOB="59754731d53ee650336284f83cb1beb5912c0647"
SEEDS=(18,1111,1112)
MODELS=("shared","shared_pbr")
ROUTINGS=("eval","train")
BATCHES=6
ORDER_SEED=300018
GROUPS=("neg_weak","pos_weak","neg_other","pos_other","neutral")
COMPONENTS=tuple("mse_"+k for k in GROUPS)+tuple("pbr_"+k for k in GROUPS[:-1])
SHARED={
 "shared18":(76,"f7ff6289123bdbd111670a233bcae615f021430d65213b8d6bbd4e3328d4ca1d"),
 "shared1111":(128,"dcd2bc9c1c7d5f062b9fbb97a04002250799c6a2738d0a5d1c0d44da2e6f39cc"),
 "shared1112":(42,"8cf4ae0eed54a7da86d9e62ee8070be7e85f9a8c6d054a1ca5419643c3c3c088")
}
SPEC=dict(protocol="V30C selected-parameter gradient snapshot",split="original Train only for gradients; Valid only for checkpoint replay",
    models=list(MODELS),seeds=list(SEEDS),routing=list(ROUTINGS),batches=BATCHES,batch_size=64,order_seed=ORDER_SEED,
    weak="0<abs(y)<=0.5",groups=list(GROUPS),components=list(COMPONENTS),
    parameters="all trainable non-BERT tensors plus final BERT encoder layer; no other BERT parameters",
    gradients="VJP of same scalar predictions with exact MSE/PBR output derivatives, full-batch denominator",
    pbr_cap=.25,pbr_lambda=1.,train_rng="fixed paired seed per batch, not historical training RNG",
    optimizer_steps=0,original_test_access=False)
LIMITS=[
 "Checkpoint snapshots, not recorded historical gradients or actual optimizer updates.",
 "Selected parameters only; earlier BERT layers and BERT pooler excluded. No full-network gradient claim.",
 "Six fixed nonoverlapping Train batches (384 examples) per routing/model; not all training samples. Same membership across seeds.",
 "Train-mode uses native noisy routing, dropout and capacity. Eval-mode uses deterministic no-drop routing, with autograd enabled.",
 "Groups share one forward graph, so different subgroup gradients do not arise from rerouting separate batches.",
 "Gradient contributions use full-batch denominator; magnitudes reflect both group size and difficulty. Also report output gradient mass per sample.",
 "Gram matrix aggregation sums inner products across batch/seed snapshots; it is not an inner product of a single pooled gradient.",
 "Gradient conflict and gradient size alone do not prove harmful optimization or generalization effects. No causal claims.",
 "Original Valid and Test previously examined; this diagnostic does not access Test or select a candidate.",
 "No weight updates; require exact state hash and native Valid replay before/after. Trusted pickle reads container."
]
require,read,atomic,sha=v.require,v.read,v.atomic,v.sha256

def check():
    require(subprocess.check_output(["git","hash-object",str(ROOT/"TEXT_eval_v281.py")],text=True).strip()==HELPER_BLOB,"Helper changed")
    for name,h in PINS.items():
        path=ROOT/name; require(sha(path)==h,"Historical report changed "+name)
        r=read(path); require(r["status"]=="complete" and r["original_test_release"] is False and r["v28_pins"]==lock.PINS,"Historical report binding")
    require(v.pbr.CAP==.25 and v.pbr.LAMBDA==1.,"PBR configuration")
    l=lock.check()
    for j,(epoch,h) in SHARED.items():
        d=lock.TRAIN/"jobs"/j; b=read(d/"training_report.json")["best"]["mae"]
        require(b["epoch"]==epoch and b["checkpoint_sha256"]==h and sha(d/"mae.pth")==h,"Shared checkpoint changed")
    return l

def load_model(l,j,gpu):
    if j.startswith("shared_pbr"):
        return lock.prepare_model(l,j,gpu)
    r,h,z=v.verify(lock.TRAIN,l,j); b=r["best"]["mae"]
    ma,env,data=v.setup(l,j,gpu); _,_,x,y,ids,g,_=data
    v.dual.paired(dict(ids=ids,groups=g,labels=y.numpy()),z)
    model,opt,_=v.build(l,j,ma); del opt
    ck=torch.load(lock.TRAIN/"jobs"/j/"mae.pth",map_location="cpu")
    require(ck["config"]==r["config"] and ck["epoch"]==b["epoch"] and ck["metrics"]==b["metrics"] and ck["epoch_semantics"]=="actual completed epoch","Checkpoint metadata")
    model.load_state_dict(ck["state_dict"],strict=True); del ck
    state=h[b["epoch"]-1]["full_state"]
    require(v.det.full_state(model)==state,"Shared state binding")
    model.eval()
    with v.v25.patch(model,"shared"): m,p=v.evaluate(model,x,y,ma)
    diff=np.abs(p.astype(float)-z["pred"][b["epoch"]-1].astype(float))
    require(float(diff.max())==0. and m==b["metrics"] and v.det.full_state(model)==state,"Shared replay")
    q=dict(job=j,choice=dict(epoch=b["epoch"],checkpoint_sha256=b["checkpoint_sha256"]),max_abs=0.,mean_abs=0.,state_equal=True,metrics=m)
    return ma,model,state,q

def module_name(n):
    if n.startswith("bertmodel."):
        return "bert_last" if n.startswith("bertmodel.model.encoder.layer.11.") else None
    if n.startswith(("proj_a0.","proj_v0.","proj_a_feat.","proj_v_feat.")): return "raw_av"
    if n.startswith(("proj_a_clue0.","proj_v_clue0.","proj_a_clue.","proj_v_clue.")): return "clue_av"
    if n.startswith(("proj_t.","proj_t0.")): return "text"
    if n.startswith(("corss_fusion_audio.","corss_fusion_visual.")):
        if any(s in n for s in (".to_q.",".to_k.",".norm_q.",".norm_k.")): return "ea_qk"
        if any(s in n for s in (".to_v.",".to_out.",".norm_v.")): return "ea_value_out"
        return "ea_other"
    if n.startswith("cross_align_a_v."): return "ta"
    if n.startswith("text_router_moe_trans."): return "moe"
    if n.startswith("cls_head."): return "head"
    return "other"

def select(model):
    names=[]; params=[]; mods=[]
    for n,p in model.named_parameters():
        m=module_name(n)
        if m is not None and p.requires_grad:
            names.append(n); params.append(p); mods.append(m)
    require(set(mods)>={"bert_last","head","ea_qk","ea_value_out","raw_av","clue_av","moe","ta","text"},"Missing parameter groups")
    require(sum(p.numel() for p in model.parameters() if p.requires_grad)==v.v15.PARAMS,"Trainability changed")
    modules=sorted(set(mods)); idx={m:[i for i,k in enumerate(mods) if k==m] for m in modules}
    meta={m:dict(names=[names[i] for i in ii],n_params=sum(params[i].numel() for i in ii)) for m,ii in idx.items()}
    return params,modules,idx,meta

def derivatives(p,y):
    p=p.reshape(-1); y=y.reshape(-1)
    s=y.sign(); delta=y.abs().clamp(max=.25)
    gm=2*(p-y); gp=-2*s*(delta-s*p).clamp_min(0)*(y!=0)
    require(bool((gm*gp>=-1e-8).all()),"Scalar derivative sign")
    masks=[(y<0)&(y.abs()<=.5),(y>0)&(y.abs()<=.5),y<-.5,y>.5,y==0]
    require(bool((torch.stack(masks).sum(0)==1).all()),"Group partition")
    weights=[gm*m/len(y) for m in masks]+[gp*m/len(y) for m in masks[:-1]]
    return weights,masks,gm,gp

def gram_from_vectors(vectors,params,idx,modules):
    out=np.zeros((len(modules),len(COMPONENTS),len(COMPONENTS)),dtype=np.float64)
    # Accumulate in chunks, treating unused parameter gradients as exact zero.
    for mi,m in enumerate(modules):
        for i in idx[m]:
            n=params[i].numel()
            for start in range(0,n,131072):
                end=min(n,start+131072)
                a=np.zeros((len(COMPONENTS),end-start),dtype=np.float64)
                for k,gr in enumerate(vectors):
                    if gr[i] is not None: a[k]=gr[i][start:end]
                out[mi]+=a@a.T
    require(np.isfinite(out).all(),"Nonfinite Gram")
    return out

def one_batch(model,ma,x,y,ix,params,modules,idx,routing,seed,verify_sum):
    model.train(routing=="train"); v.seed_all(seed)
    b,target=v.tr.make_batch(x,y,ix,ma.device_obj)
    ctx=v.tr.validation_routing(model) if routing=="eval" else nullcontext()
    with ctx, v.v25.patch(model,"shared"), torch.enable_grad():
        pred=model(**b).reshape(-1)
        require(bool(torch.isfinite(pred).all()),"Nonfinite prediction")
        weights,masks,gm,gp=derivatives(pred.detach(),target)
        vectors=[]; active=[]
        for w in weights:
            if not bool(torch.count_nonzero(w)):
                vectors.append([None]*len(params)); active.append(False); continue
            grad=torch.autograd.grad(pred,params,grad_outputs=w,retain_graph=True,allow_unused=True)
            cpu=[None if z is None else z.detach().cpu().contiguous().view(-1).numpy().copy() for z in grad]
            require(all(z is None or np.isfinite(z).all() for z in cpu),"Nonfinite parameter gradient")
            vectors.append(cpu); active.append(True); del grad
        parity=None
        if verify_sum:
            direct=torch.autograd.grad(pred,params,grad_outputs=(gm+gp)/len(target),retain_graph=False,allow_unused=True)
            num=den=0.
            for i,z in enumerate(direct):
                if z is None: ref=np.zeros(params[i].numel(),dtype=np.float64)
                else: ref=z.detach().cpu().contiguous().view(-1).numpy().astype(np.float64)
                s=np.zeros_like(ref)
                for vec in vectors:
                    if vec[i] is not None: s+=vec[i]
                num+=float(np.square(s-ref).sum()); den+=float(np.square(ref).sum())
            parity=float(np.sqrt(num/max(den,1e-30)))
            require(parity<=2e-4,"VJP component additivity failed "+str(parity))
            del direct
        gram=gram_from_vectors(vectors,params,idx,modules)
        gm0=gm.detach().cpu().numpy().astype(float); gp0=gp.detach().cpu().numpy().astype(float)
        mask=np.stack([m.detach().cpu().numpy() for m in masks])
        counts=mask.sum(1)
        mass=np.stack([(mask*np.abs(z)[None,:]).sum(1) for z in (gm0,gp0)])
        pred0=pred.detach().cpu().numpy()
        require(int(counts.sum())==len(ix),"Counts")
        out=dict(gram=gram,counts=counts,mass=mass,active=np.asarray(active),pred=pred0,parity=parity)
        del vectors,pred,weights,b,target
    return out

def coefficient(loss,polarity="all",strength="all"):
    c=np.zeros(len(COMPONENTS))
    for i,n in enumerate(COMPONENTS):
        l,g=n.split("_",1)
        if loss!="total" and l!=loss: continue
        if polarity=="neg" and not g.startswith("neg"): continue
        if polarity=="pos" and not g.startswith("pos"): continue
        if strength=="weak" and not g.endswith("weak"): continue
        if strength=="other" and not g.endswith("other"): continue
        c[i]=1
    return c

PAIRS={
 "mse_vs_pbr":(coefficient("mse"),coefficient("pbr")),
 "mse_neg_vs_pos":(coefficient("mse","neg"),coefficient("mse","pos")),
 "pbr_neg_vs_pos":(coefficient("pbr","neg"),coefficient("pbr","pos")),
 "total_neg_vs_pos":(coefficient("total","neg"),coefficient("total","pos")),
 "mse_weak_vs_other":(coefficient("mse",strength="weak"),coefficient("mse",strength="other")),
 "pbr_weak_vs_other":(coefficient("pbr",strength="weak"),coefficient("pbr",strength="other")),
 "total_weak_vs_other":(coefficient("total",strength="weak"),coefficient("total",strength="other")),
 "mse_weak_vs_pbr":(coefficient("mse",strength="weak"),coefficient("pbr")),
 "mse_neg_vs_pbr":(coefficient("mse","neg"),coefficient("pbr")),
 "mse_pos_vs_pbr":(coefficient("mse","pos"),coefficient("pbr"))
}
def pair_stats(grams,a,b):
    aa=np.maximum(0,np.einsum("i,...ij,j->...",a,grams,a)); bb=np.maximum(0,np.einsum("i,...ij,j->...",b,grams,b))
    ab=np.einsum("i,...ij,j->...",a,grams,b)
    den=np.sqrt(aa*bb); use=den>1e-20
    return dict(pooled_cosine=float(ab.sum()/max(np.sqrt(aa.sum()*bb.sum()),1e-30)) if use.any() else None,
        mean_batch_cosine=float(np.mean(ab[use]/den[use])) if use.any() else None,
        negative_cosine_fraction=float(np.mean(ab[use]<0)) if use.any() else None,
        valid_batches=int(use.sum()),rms_norm_a=float(np.sqrt(aa.mean())),rms_norm_b=float(np.sqrt(bb.mean())),
        rms_norm_ratio_b_to_a=float(np.sqrt(bb.sum()/aa.sum())) if aa.sum()>1e-30 else None)

def self_test():
    p=torch.tensor([.1,-.1,-.05,.05,.4,2.,-2.],requires_grad=True)
    y=torch.tensor([-.6,.6,-.1,.1,0.,2.,-2.])
    w,_,gm,gp=derivatives(p.detach(),y)
    a,b,c=v.pbr.objective(p,y); direct=torch.autograd.grad(a,p)[0]
    require(torch.allclose(torch.stack(w).sum(0),direct),"VJP scalar objective")
    # One parameter with two coordinates, known opposing and orthogonal vectors.
    vs=[[np.array([1.,0.])],[np.array([-1.,0.])]]+[[None] for _ in COMPONENTS[2:]]
    g=gram_from_vectors(vs,[torch.zeros(2)],{"x":[0]},["x"])
    require(g[0,0,0]==1. and g[0,0,1]==-1. and g[0,1,1]==1.,"Gram")
    require(np.allclose(g,g.transpose(0,2,1)),"Gram symmetry")
    print("V30C_CPU_SELF_TEST_PASS",flush=True)

def worker(seed,gpu):
    l=check(); d=OUT/"jobs"/str(seed)
    require(d.is_dir() and not (d/"report.json").exists(),"Output exists")
    reports={}; batch_ref=None
    for m in MODELS:
        j=m+str(seed); ma,model,state,replay=load_model(l,j,gpu)
        x,y,vx,vy,vi,vg,info=v.load_train_valid(ma)
        require(info==l["splits"] and len(y)==1284 and ma.batch_size==64,"Train binding")
        ids=np.asarray(info["train"]["ids"]); groups=np.asarray(info["train"]["groups"])
        order=np.random.default_rng(ORDER_SEED).permutation(len(y))[:BATCHES*64].reshape(BATCHES,64)
        if batch_ref is None: batch_ref=order.copy()
        else: require(np.array_equal(batch_ref,order),"Batch membership")
        params,modules,idx,meta=select(model)
        results={}; parity={}
        for routing in ROUTINGS:
            rows=[]
            for bi,ix in enumerate(order):
                r=one_batch(model,ma,x,y,ix,params,modules,idx,routing,300000+seed*10+bi,bi==0)
                rows.append(r)
                print("V30C_BATCH",seed,m,routing,bi+1,"counts",r["counts"].tolist(),"parity",r["parity"],flush=True)
            parity[routing]=rows[0]["parity"]
            for k in ("gram","counts","mass","active","pred"):
                results[routing+"_"+k]=np.stack([r[k] for r in rows])
        model.eval()
        with v.v25.patch(model,"shared"): mm,pp=v.evaluate(model,vx,vy,ma)
        z=np.load(lock.TRAIN/"valid_predictions.npz",allow_pickle=False)
        require(np.array_equal(pp,z[m+"_"+str(seed)+"_mae"]) and mm==replay["metrics"] and v.det.full_state(model)==state,"Restoration replay")
        z.close()
        path=d/(m+".npz")
        np.savez_compressed(path,modules=np.asarray(modules),components=np.asarray(COMPONENTS),
            batch_indices=order,ids=ids[order],groups=groups[order],labels=y.numpy()[order],**results)
        reports[m]=dict(checkpoint=replay["choice"],fresh_replay=replay,parameter_groups=meta,parity=parity,
            state_unchanged=True,restored_replay=True,sha256=sha(path))
        del model,params,x,y,vx,vy,rows,results,r,mm,pp; gc.collect(); torch.cuda.empty_cache()
    atomic(d/"report.json",dict(seed=seed,spec=SPEC,script_sha256=sha(Path(__file__)),models=reports))
    print("V30C_JOB_COMPLETE",seed,flush=True)

def merge():
    l=check(); all_data={m:{r:[] for r in ROUTINGS} for m in MODELS}; hashes={}; ref=None; meta=None
    for seed in SEEDS:
        d=OUT/"jobs"/str(seed); r=read(d/"report.json")
        require(r["seed"]==seed and r["spec"]==SPEC and r["script_sha256"]==sha(Path(__file__)),"Report binding")
        hashes[str(seed)]=sha(d/"report.json")
        for m in MODELS:
            rr=r["models"][m]; path=d/(m+".npz")
            require(rr["sha256"]==sha(path) and rr["state_unchanged"] is True and rr["restored_replay"] is True,"Job binding")
            require(all(0<=p<=2e-4 for p in rr["parity"].values()) and rr["fresh_replay"]["max_abs"]==0.,"Replay or gradient parity")
            with np.load(path,allow_pickle=False) as f: z={k:f[k] for k in f.files}
            ix=z["batch_indices"]; expected=np.random.default_rng(ORDER_SEED).permutation(1284)[:BATCHES*64].reshape(BATCHES,64)
            require(np.array_equal(ix,expected) and z["components"].tolist()==list(COMPONENTS),"Batch or component binding")
            require(np.array_equal(z["ids"],np.asarray(l["splits"]["train"]["ids"])[ix]) and np.array_equal(z["groups"],np.asarray(l["splits"]["train"]["groups"])[ix]),"Train IDs changed")
            if ref is None: ref=z; meta=rr["parameter_groups"]
            else:
                require(all(np.array_equal(z[k],ref[k]) for k in ("ids","groups","labels","modules")) and rr["parameter_groups"]==meta,"Pairing changed")
            for routing in ROUTINGS:
                g=z[routing+"_gram"]; require(g.shape==(BATCHES,len(z["modules"]),9,9) and np.isfinite(g).all(),"Gram shape")
                require(np.allclose(g,g.transpose(0,1,3,2),rtol=1e-10,atol=1e-12),"Gram symmetry")
                require(np.all(np.linalg.eigvalsh(g)>=-1e-8*np.maximum(1,np.abs(g).max(axis=(-2,-1)))[...,None]),"Gram PSD")
                # Recompute scalar output-gradient masses from archived prediction vectors.
                p=z[routing+"_pred"]; y=z["labels"]; gm=2*(p.astype(float)-y); gp=-2*np.sign(y)*np.maximum(0,np.minimum(np.abs(y),.25)-np.sign(y)*p)*(y!=0)
                mask=np.stack([(y<0)&(np.abs(y)<=.5),(y>0)&(np.abs(y)<=.5),y<-.5,y>.5,y==0],axis=1)
                counts=mask.sum(2); mass=np.stack([(mask*np.abs(q)[:,None,:]).sum(2) for q in (gm,gp)],axis=1)
                require(np.array_equal(counts,z[routing+"_counts"]) and np.allclose(mass,z[routing+"_mass"],rtol=1e-6,atol=1e-6),"Scalar mass changed")
                all_data[m][routing].append(z)
    summary={}
    for m in MODELS:
        summary[m]={}
        for routing in ROUTINGS:
            zz=all_data[m][routing]
            g=np.concatenate([z[routing+"_gram"] for z in zz],axis=0)
            modules=ref["modules"].tolist(); blocks={k:g[:,i] for i,k in enumerate(modules)}; blocks["selected_all"]=g.sum(1)
            counts=np.concatenate([z[routing+"_counts"] for z in zz]).sum(0)
            mass=np.concatenate([z[routing+"_mass"] for z in zz]).sum(0)
            pred=np.concatenate([z[routing+"_pred"].reshape(-1) for z in zz]); y=np.concatenate([z["labels"].reshape(-1) for z in zz])
            masks=[(y<0)&(np.abs(y)<=.5),(y>0)&(np.abs(y)<=.5),y<-.5,y>.5,y==0]
            summary[m][routing]=dict(gradient_pairs={k:{name:pair_stats(a,*pair) for name,pair in PAIRS.items()} for k,a in blocks.items()},
                per_seed_selected_all={str(s):{name:pair_stats(z[routing+"_gram"].sum(1),*pair) for name,pair in PAIRS.items()} for s,z in zip(SEEDS,zz)},
                output_groups={k:dict(n=int(n),mae=float(np.abs(pred[mask]-y[mask]).mean()) if n else None,
                    mse_abs_gradient_per_sample=float(mass[0,i]/n) if n else None,pbr_abs_gradient_per_sample=float(mass[1,i]/n) if n else None,
                    pbr_abs_mass_fraction=float(mass[1,i]/max(mass[1].sum(),1e-30))) for i,(k,n,mask) in enumerate(zip(GROUPS,counts,masks))})
    atomic(OUT/"report.json",dict(status="complete",spec=SPEC,limitations=LIMITS,pins=PINS,v28_pins=lock.PINS,
        job_reports=hashes,parameter_groups=meta,unique_train_samples=BATCHES*64,unique_train_videos=len(np.unique(ref["groups"])),
        summary=summary,original_test_release=False,decision="diagnostic only; no loss or weight changes"))
    print("V30C_COMPLETE",flush=True)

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
    check(); self_test()
    require(torch.cuda.is_available() and len(gpus)>0 and len(set(gpus))==len(gpus) and all(0<=i<torch.cuda.device_count() for i in gpus),"Invalid GPU list")
    require(not any(p.exists() for p in (OUT,LOG,ARCHIVE,Path(str(ARCHIVE)+".tmp"))),"Existing V30C output; preserve it")
    OUT.mkdir(parents=True); LOG.mkdir(parents=True)
    try:
        atomic(OUT/"protocol.json",dict(spec=SPEC,limitations=LIMITS,pins=PINS,v28_pins=lock.PINS,script_sha256=sha(Path(__file__)),gpus=gpus))
        for start in range(0,len(SEEDS),len(gpus)):
            ps=[]
            for seed,gpu in zip(SEEDS[start:start+len(gpus)],gpus):
                (OUT/"jobs"/str(seed)).mkdir(parents=True); path=LOG/(str(seed)+".log")
                with path.open("w") as f:
                    p=subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),"worker","--seed",str(seed),"--device",str(gpu)],stdout=f,stderr=subprocess.STDOUT)
                ps.append((p,path)); print("START V30C",seed,"GPU",gpu,flush=True)
            bad=[]
            for p,path in ps:
                if p.wait()!=0: bad.append(path)
            for path in bad: print("FAILED",path,"\n"+"\n".join(path.read_text(errors="replace").splitlines()[-60:]),flush=True)
            require(not bad,"STOP_SAFE_V30C_WORKER_FAILED")
        merge(); pack(ARCHIVE); print("V30C_ARCHIVE_CHECK_PASS",ARCHIVE,flush=True)
    except Exception:
        p=ROOT/("TEXT_v30c_failed_"+time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid())+".tar.gz")
        try: pack(p); print("Failure archive",p,flush=True)
        except Exception as e: print("Failure archive error",e,flush=True)
        raise

def main():
    os.chdir(ROOT)
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test")
    q=sub.add_parser("run"); q.add_argument("--gpus",default="1,2,3")
    q=sub.add_parser("worker"); q.add_argument("--seed",type=int,choices=SEEDS,required=True); q.add_argument("--device",type=int,required=True)
    a=p.parse_args()
    if a.mode=="self-test": self_test()
    elif a.mode=="run": run([int(x) for x in a.gpus.split(",")])
    else: worker(a.seed,a.device)
if __name__=="__main__": main()

"""V16.2: first ten epochs of V34a on historical D fold.
Two ordinary and two strict deterministic repeats. No outer scoring, no
checkpoint selection, no modification of model/dispatch. Trace instrumentation
can perturb CUDA scheduling. Per-batch parameter/gradient fingerprints sample
each tensor; epoch-end and initialization parameter hashes are complete.
"""
import argparse
import os
import sys
# CUBLAS environment MUST be set before CUDA initialization/import.
if len(sys.argv)>1 and sys.argv[1]=="run" and "--job" in sys.argv:
    if sys.argv[sys.argv.index("--job")+1].startswith("strict_"):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import csv
import hashlib
import json
import platform
import subprocess
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import transformers
import TEXT_train_v15 as v15
import TEXT_train_v161 as v161
import TEXT_train_v3 as tr
from TEXT_valid_audit import seed_all, sha256
from core.metric import MetricsTop
from core.scheduler import get_scheduler
from model.module_layer import Sample_SparseMoE

JOBS=("ordinary_a","ordinary_b","strict_a","strict_b")
EPOCHS=10
HORIZON=200
PROTOCOL="V162 D V34a ten-epoch reproducibility audit; no outer evaluation"
require=v15.require
read=v15.read
atomic=v15.atomic
PRIOR_SHA="884cbdd14f2132a2897a8ba9beb5182cb3c1bba1ee3082927d97eaea1d4bc624"
SEED=v15.SEED

def digest_bytes(x):
    return hashlib.sha256(x).hexdigest()

def array_hash(a):
    a=np.ascontiguousarray(a)
    h=hashlib.sha256()
    h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()

def ids_hash(ids):
    return digest_bytes(json.dumps([str(i) for i in ids],ensure_ascii=False,separators=(",",":")).encode())

def tensor_hash(t):
    return array_hash(t.detach().cpu().numpy())

def full_state(model,gradient=False):
    h=hashlib.sha256()
    groups={}
    items=((n,p.grad) for n,p in model.named_parameters()) if gradient else model.state_dict().items()
    for n,p in items:
        g="bert" if n.startswith("bertmodel.") else "other"
        gh=groups.setdefault(g,hashlib.sha256())
        if p is None:
            meta=(n+"|None|").encode()
            h.update(meta); gh.update(meta)
            continue
        a=p.detach().cpu().contiguous()
        meta=(n+"|"+str(a.dtype)+"|"+str(tuple(a.shape))+"|").encode()
        raw=a.view(torch.uint8).numpy().tobytes() if a.ndim else a.reshape(1).view(torch.uint8).numpy().tobytes()
        for target in (h,gh):
            target.update(meta); target.update(raw)
    return dict(all=h.hexdigest(),**{k:v.hexdigest() for k,v in groups.items()})

def sampled_state(model,gradient=False):
    # At most 24 values per tensor, including beginning, middle and end.
    # Missing gradients are included in the metadata, not interpreted as zero.
    groups={"bert":[],"other":[],"moe":[]}; meta={k:[] for k in groups}
    for name,p in model.named_parameters():
        t=p.grad if gradient else p
        keys=["bert" if name.startswith("bertmodel.") else "other"]
        if "text_router_moe_trans" in name: keys.append("moe")
        for k in keys: meta[k].append((name,tuple(p.shape),str(p.dtype),t is None))
        if t is None: continue
        q=t.detach().reshape(-1); n=q.numel(); k=min(8,n)
        if not k: continue
        val=torch.cat((q[:k],q[(n-k)//2:(n-k)//2+k],q[-k:])).float()
        for key in keys: groups[key].append(val)
    out={}
    for key,items in groups.items():
        a=torch.cat(items).cpu().numpy() if items else np.zeros(0,np.float32)
        out[key]=dict(sha256=digest_bytes(json.dumps(meta[key]).encode()+a.tobytes()),
                      values=len(a),l2=float(np.linalg.norm(a.astype(np.float64))),
                      finite=bool(np.isfinite(a).all()))
    return out

def rng_state(device):
    return dict(cpu=tensor_hash(torch.get_rng_state()),
                cuda=tensor_hash(torch.cuda.get_rng_state(device)) if device.type=="cuda" else None)

def fingerprint_bert(path):
    root=Path(path)
    # Hash all local regular files, not just config.json; weights may be sharded.
    files={str(p.relative_to(root)):sha256(p) for p in sorted(root.rglob("*")) if p.is_file()}
    require("config.json" in files and any(n.endswith((".bin",".safetensors")) for n in files),"BERT weights missing")
    return files

def environment(device,strict):
    props=torch.cuda.get_device_properties(device)
    try:
        gpu=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,name,driver_version","--format=csv,noheader"],text=True).strip()
    except Exception as ex: gpu=str(ex)
    return dict(python=sys.version,platform=platform.platform(),torch=str(torch.__version__),
        transformers=transformers.__version__,numpy=np.__version__,cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),gpu_name=props.name,device=str(device),
        capability=list(torch.cuda.get_device_capability(device)),gpu_inventory=gpu,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        pythonhashseed=os.environ.get("PYTHONHASHSEED"),
        cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        cudnn_deterministic=torch.backends.cudnn.deterministic,cudnn_benchmark=torch.backends.cudnn.benchmark,
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32,tf32_cudnn=torch.backends.cudnn.allow_tf32,
        float32_matmul_precision=torch.get_float32_matmul_precision(),strict=strict)

def prepare(args):
    prior=Path(args.prior).resolve()
    require(sha256(prior/"locked_manifest.json")==PRIOR_SHA,"V161 manifest mismatch")
    old=read(prior/"locked_manifest.json")
    require(old["protocol"]==v161.PROTOCOL,"Prior protocol mismatch")
    require(sha256(args.data)==v15.DATA_SHA and sha256(Path(args.bert_path)/"config.json")==v15.BERT_SHA,"Data/BERT mismatch")
    ma=v15.args_for(args.data,args.bert_path,-1)
    _,_,ids,g=v15.dataset(ma)
    fold=v161.plan_for(ids,g)
    require(fold==old["fold"] and fold["counts"]==dict(fit=850,selection=173,outer=261),"D split mismatch")
    out=Path(args.out); out.mkdir(parents=True,exist_ok=False); (out/"jobs").mkdir()
    atomic(out/"locked_manifest.json",dict(protocol=PROTOCOL,git_commit=v15.head(),
        jobs=JOBS,epochs=EPOCHS,horizon=HORIZON,seed=SEED,batch_size=v15.BATCH,
        data=str(Path(args.data).resolve()),data_sha256=v15.DATA_SHA,
        bert_path=str(Path(args.bert_path).resolve()),bert_hashes=fingerprint_bert(args.bert_path),
        prior=str(prior),prior_manifest_sha256=PRIOR_SHA,fold=fold,
        limitations=["No original Valid/Test or internal Outer evaluation.",
        "Ordinary and strict repeats use different GPUs unless run sequentially on the same GPU.",
        "Strict mode changes deterministic algorithm selection and sets CUBLAS workspace; it is a diagnostic bundle.",
        "Trace hooks/synchronization can change execution timing; sampled hashes after batch one do not prove all gradients/parameters equal.",
        "Capacity mask reconstructed from router output using a separate sort; not an actual internal dispatch hook.",
        "No causal identification of an individual CUDA operator from this screen."]))
    get_lock(out)
    print("V162_PREPARE_COMPLETE",fold["counts"],flush=True)

def get_lock(out):
    l=read(Path(out)/"locked_manifest.json")
    require(l["protocol"]==PROTOCOL and l["git_commit"]==v15.head() and tuple(l["jobs"])==JOBS
        and l["epochs"]==EPOCHS and l["horizon"]==HORIZON and l["seed"]==SEED
        and l["batch_size"]==v15.BATCH and l["prior_manifest_sha256"]==PRIOR_SHA,"Manifest mismatch")
    require(sha256(Path(l["prior"])/"locked_manifest.json")==PRIOR_SHA and
        read(Path(l["prior"])/"locked_manifest.json")["fold"]==l["fold"],"Historical D changed")
    require(sha256(l["data"])==l["data_sha256"]==v15.DATA_SHA,"Data changed")
    return l

def dispatch_snapshot(indices,capacity):
    # Same sort as original implementation; ties have no promised stability.
    flat=indices.detach().reshape(-1)
    sorted_exp,order=torch.sort(flat)
    ex=sorted_exp.cpu().numpy(); order=order.cpu().numpy()
    keep=np.zeros(len(ex),dtype=bool)
    _,counts=np.unique(ex,return_counts=True)
    ptr=0
    for n in counts:
        keep[ptr:ptr+min(int(n),capacity)]=True; ptr+=int(n)
    return dict(sort_sha256=array_hash(order),kept_assignment_sha256=array_hash(order[keep]),
                kept_count=int(keep.sum()),dropped_count=int((~keep).sum()))

class Trace:
    def __init__(self,model):
        self.enabled=False; self.routes={}; self.handles=[]
        for name,m in model.named_modules():
            if isinstance(m,Sample_SparseMoE):
                self.handles.append(m.router.register_forward_hook(self.router_hook(name,m)))
                self.handles.append(m.register_forward_hook(self.moe_hook(name)))
        require(len(self.handles)==6,"Expected three MoE layers")
    def router_hook(self,name,m):
        def f(module,inputs,output):
            if not self.enabled:return
            weights,ix=output
            cap=max(1,int(ix.shape[0]*m.top_k/m.num_experts*m.capacity_factor))
            self.routes[name]=dict(indices=ix.detach().cpu().tolist(),indices_sha256=tensor_hash(ix),
                weights_sha256=tensor_hash(weights),capacity=cap,**dispatch_snapshot(ix,cap))
        return f
    def moe_hook(self,name):
        def f(module,inputs,output):
            if self.enabled:self.routes[name]["moe_output_sha256"]=tensor_hash(output)
        return f
    def start(self):
        self.routes={}; self.enabled=True
    def stop(self):
        self.enabled=False; return self.routes

def append(path,row):
    with Path(path).open("a",encoding="utf-8") as f:
        f.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")

def self_test():
    from torch import nn
    a=nn.Linear(4,3)
    h=full_state(a)
    q=sampled_state(a)
    require(h==full_state(a) and q==sampled_state(a),"Hash repeat mismatch")
    a(torch.ones(2,4)).square().mean().backward()
    require(sampled_state(a,True)["other"]["values"]>0,"Gradient sampling failed")
    require(full_state(a,gradient=True)==full_state(a,gradient=True),"Full gradient hash repeat failed")
    with torch.no_grad():a.weight[0,0]+=1
    require(h!=full_state(a) and q!=sampled_state(a),"Hash sensitivity failed")
    z=dispatch_snapshot(torch.tensor([[0,1,2],[0,1,2],[0,1,2]]),2)
    require(z["kept_count"]==6 and z["dropped_count"]==3,"Capacity arithmetic failed")
    print("V162_SELF_TEST_PASS",flush=True)

def run(args):
    out=Path(args.out); l=get_lock(out); j=args.job; d=out/"jobs"/j
    d.mkdir(exist_ok=False)
    strict=j.startswith("strict_"); stage="environment"; e=0; step=0; row={}; tracer=None
    try:
        require(fingerprint_bert(l["bert_path"])==l["bert_hashes"],"BERT file changed")
        torch.use_deterministic_algorithms(strict,warn_only=False)
        seed_all(SEED)
        ma,full,ix=v161.data_plan(l,args.device)
        torch.cuda.set_device(ma.device_obj)
        fit,fy,fi,fg=v15.subset(*full,ix["fit"])
        sel,sy,si,sg=v15.subset(*full,ix["selection"])
        del full
        env=environment(ma.device_obj,strict)
        require(env["deterministic_algorithms"]==strict and not env["deterministic_warn_only"],"Strict mode mismatch")
        if strict:require(env["cublas_workspace"] in (":4096:8",":16:8"),"Unsupported CUBLAS workspace configuration")
        atomic(d/"environment.json",env)
        stage="initialization"
        seed_all(SEED)
        model=v15.model_for(ma,"v34a")
        initial=full_state(model)
        require(sum(p.numel() for p in model.parameters() if p.requires_grad)==v15.PARAMS,"Parameter count mismatch")
        model=model.to(ma.device_obj)
        seed_all(SEED+300000)
        opt,groups=v15.make_optimizer(model,"v34a")
        sch=get_scheduler(opt,SimpleNamespace(n_epochs=HORIZON))
        atomic(d/"initial.json",dict(full_state=initial,rng=rng_state(ma.device_obj),group_params=groups,
            torch_version=str(torch.__version__),first_lr=list(v15.check_lr(opt,"v34a"))))
        tracer=Trace(model); metric=MetricsTop().getMetics("mosi")
        pred_epochs=[]
        for e in range(1,EPOCHS+1):
            model.train()
            lr=v15.check_lr(opt,"v34a")
            order=np.random.default_rng(SEED+100000+e).permutation(len(fy))
            total=0.
            for step,start in enumerate(range(0,len(order),ma.batch_size),1):
                stage="batch_input"; row={}
                indices=order[start:start+ma.batch_size]
                b,target=tr.make_batch(fit,fy,indices,ma.device_obj)
                opt.zero_grad(set_to_none=True)
                row=dict(epoch=e,batch=step,n=len(indices),ids_sha256=ids_hash(fi[indices]),
                    rng_before=rng_state(ma.device_obj))
                stage="forward"
                tracer.start()
                p=model(**b).reshape(-1)
                row["routes"]=tracer.stop()
                loss=tr.loss_value(p,target,"mse")
                require(torch.isfinite(loss),"Nonfinite loss")
                row.update(pred=p.detach().cpu().tolist(),pred_sha256=tensor_hash(p),loss=float(loss.detach()),
                    rng_after_forward=rng_state(ma.device_obj))
                stage="backward"
                loss.backward()
                row["grad"]=sampled_state(model,True)
                if e==1 and step==1:row["first_full_grad"]=full_state(model,gradient=True)
                stage="optimizer"
                opt.step()
                row["param"]=sampled_state(model)
                if e==1 and step==1:row["first_full_param"]=full_state(model)
                row["rng_after_step"]=rng_state(ma.device_obj)
                append(d/"batch_trace.jsonl",row)
                total+=float(loss.detach())*len(indices)
            stage="selection"; row={}
            m,p,_=tr.evaluate(model,sel,sy,ma,metric)
            pred_epochs.append(p)
            append(d/"epoch_trace.jsonl",dict(epoch=e,bert_lr=lr[0],other_lr=lr[1],train_loss=total/len(fy),
                metrics=m,selection_sha256=array_hash(p),full_state=full_state(model),rng=rng_state(ma.device_obj)))
            np.savez_compressed(d/"selection_epochs.npz",pred=np.stack(pred_epochs),labels=sy.numpy(),ids=si,groups=sg)
            sch.step()
            print("V162_EPOCH",j,e,m["MAE_exact"],flush=True)
        status="complete"; err=None
    except Exception as ex:
        message=str(ex)
        deterministic_error=(strict and isinstance(ex,RuntimeError) and
            ("determin" in message.lower() or "cublas_workspace_config" in message.lower()))
        status="blocked_deterministic_operator" if deterministic_error else "failed"
        err=dict(type=type(ex).__name__,message=message,traceback=traceback.format_exc(),stage=stage,epoch=e,batch=step)
        if row:
            if stage=="forward" and tracer is not None:row["partial_routes"]=tracer.stop()
            atomic(d/"partial_batch.json",row)
        atomic(d/"error.json",err)
        print("V162_ERROR",j,status,stage,e,step,message,flush=True)
    files={p.name:sha256(p) for p in sorted(d.iterdir()) if p.is_file()}
    atomic(d/"report.json",dict(protocol=PROTOCOL,job=j,manifest_sha256=sha256(out/"locked_manifest.json"),
        status=status,error=err,files=files))
    print("V162_RUN_END",j,status,flush=True)
    # A blocked strict run is a valid diagnostic result; ordinary/unexpected failures remain errors.
    if status=="failed":raise SystemExit(1)

def lines(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines()] if Path(path).exists() else []

def first_diff(a,b,key):
    for x,y in zip(a,b):
        if x.get(key)!=y.get(key):return dict(epoch=x["epoch"],batch=x.get("batch"))
    return None

def compare_pair(out,a,b):
    x=out/"jobs"/a; y=out/"jobs"/b
    ra,rb=read(x/"report.json"),read(y/"report.json")
    res=dict(pair=[a,b],status=[ra["status"],rb["status"]])
    if not (x/"initial.json").exists() or not (y/"initial.json").exists():return res
    ia,ib=read(x/"initial.json"),read(y/"initial.json")
    ta,tb=lines(x/"batch_trace.jsonl"),lines(y/"batch_trace.jsonl")
    ea,eb=lines(x/"epoch_trace.jsonl"),lines(y/"epoch_trace.jsonl")
    require(all((u["epoch"],u["batch"],u["ids_sha256"])==(v["epoch"],v["batch"],v["ids_sha256"]) for u,v in zip(ta,tb)),"Batch order changed")
    res.update(initial_equal=ia["full_state"]==ib["full_state"],initial_rng_equal=ia["rng"]==ib["rng"],
        common_batches=min(len(ta),len(tb)),common_epochs=min(len(ea),len(eb)),
        first_difference={k:first_diff(ta,tb,k) for k in ("rng_before","pred_sha256","loss","routes","grad","first_full_grad","param","first_full_param","rng_after_step")},
        first_epoch_state_difference=first_diff(ea,eb,"full_state"),
        first_epoch_prediction_difference=first_diff(ea,eb,"selection_sha256"))
    # Separate the actual route choices from probabilities, reconstructed capacity and layer output.
    for field in ("indices_sha256","weights_sha256","kept_assignment_sha256","moe_output_sha256"):
        res["first_difference"]["route_"+field]=None
        for u,v in zip(ta,tb):
            if {k:r[field] for k,r in u["routes"].items()}!={k:r[field] for k,r in v["routes"].items()}:
                res["first_difference"]["route_"+field]=dict(epoch=u["epoch"],batch=u["batch"],
                    differing_layers=[k for k in u["routes"] if u["routes"][k][field]!=v["routes"].get(k,{}).get(field)]);break
    if ea and eb:
        res["selection_mae_max_abs"]=max(abs(u["metrics"]["MAE_exact"]-v["metrics"]["MAE_exact"]) for u,v in zip(ea,eb))
        za=np.load(x/"selection_epochs.npz",allow_pickle=False); zb=np.load(y/"selection_epochs.npz",allow_pickle=False)
        try:
            require(all(np.array_equal(za[k],zb[k]) for k in ("ids","groups","labels")),"Selection samples changed")
            n=min(len(za["pred"]),len(zb["pred"]))
            diff=np.abs(za["pred"][:n].astype(float)-zb["pred"][:n].astype(float))
            res["selection_prediction_max_abs"]=float(diff.max())
            res["selection_prediction_mean_abs"]=float(diff.mean())
        finally:za.close();zb.close()
    if ta and tb:
        res["batch_prediction_max_abs"] = max(
            float(np.max(np.abs(np.array(u["pred"]) - np.array(v["pred"]))))
            for u, v in zip(ta, tb)
        )
    res["trace_equal_complete"]=bool(ra["status"]==rb["status"]=="complete" and res["initial_equal"] and res["initial_rng_equal"] and
        len(ta)==len(tb)==EPOCHS*14 and len(ea)==len(eb)==EPOCHS and
        all(v is None for v in res["first_difference"].values()) and
        res["first_epoch_state_difference"] is None and res["first_epoch_prediction_difference"] is None)
    return res

def merge(args):
    out=Path(args.out); l=get_lock(out); reports={}
    for j in JOBS:
        d=out/"jobs"/j; r=read(d/"report.json")
        require(r["job"]==j and r["protocol"]==PROTOCOL and r["manifest_sha256"]==sha256(out/"locked_manifest.json"),"Report binding mismatch")
        for n,h in r["files"].items():require(sha256(d/n)==h,"Trace changed "+j+"/"+n)
        if r["status"]=="complete":
            ta=lines(d/"batch_trace.jsonl"); ea=lines(d/"epoch_trace.jsonl")
            require(len(ta)==140 and len(ea)==10,"Incomplete trace "+j)
            ids=np.asarray(l["fold"]["ids"]["fit"])
            # Recompute exact data order and warmup LR for all ten epochs.
            for e in range(1,11):
                order=np.random.default_rng(SEED+100000+e).permutation(len(ids))
                for b,start in enumerate(range(0,len(order),v15.BATCH),1):
                    row=ta[(e-1)*14+b-1]; ix=order[start:start+v15.BATCH]
                    require(row["ids_sha256"]==ids_hash(ids[ix]) and row["n"]==len(ix),"Batch IDs mismatch "+j)
                require(all(np.isclose(ea[e-1][k],(e-1)/20*1e-4,rtol=1e-8,atol=1e-12) for k in ("bert_lr","other_lr")),"Warmup LR mismatch")
            require("first_full_grad" in ta[0] and "first_full_param" in ta[0],"First batch full trace missing")
            require([(x["epoch"],x["batch"]) for x in ta]==[(e,b) for e in range(1,11) for b in range(1,15)],"Batch coordinates mismatch")
            with np.load(d/"selection_epochs.npz",allow_pickle=False) as z:
                require(z["pred"].shape==(10,173) and z["ids"].tolist()==l["fold"]["ids"]["selection"],"Selection arrays mismatch")
                for row,p in zip(ea,z["pred"]):
                    require(array_hash(p)==row["selection_sha256"] and abs(float(np.abs(p.astype(float)-z["labels"]).mean())-row["metrics"]["MAE_exact"])<1e-8,"Selection MAE mismatch")
        reports[j]=r
    pairs={name:compare_pair(out,a,b) for name,a,b in (("ordinary","ordinary_a","ordinary_b"),
        ("strict","strict_a","strict_b"),("ordinary_vs_strict","ordinary_a","strict_a"))}
    atomic(out/"report.json",dict(status="complete",protocol=PROTOCOL,results=reports,pairs=pairs,limitations=l["limitations"]))
    print("V162_PAIRS",json.dumps(pairs,ensure_ascii=False),flush=True)
    print("V162_COMPLETE",out.resolve(),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test")
    q=sub.add_parser("prepare")
    for k in ("data","bert-path","prior","out"):q.add_argument("--"+k,required=True)
    q=sub.add_parser("run");q.add_argument("--out",required=True);q.add_argument("--job",choices=JOBS,required=True);q.add_argument("--device",type=int,required=True)
    q=sub.add_parser("merge");q.add_argument("--out",required=True)
    a=p.parse_args()
    if a.mode=="self-test":self_test()
    else:{"prepare":prepare,"run":run,"merge":merge}[a.mode](a)

if __name__=="__main__":main()

"""V30W single-GPU memory/runtime probe, Windows or Linux.
Real MOSI Train batches and Valid evaluation. No checkpoint, no Test.
Separate numerical protocol; not a reproduction of locked V28 results.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse, json, time, sys, traceback
from pathlib import Path
from contextlib import nullcontext
import numpy as np
import torch
import transformers
import TEXT_train_v15 as v
import TEXT_train_v3 as tr
import TEXT_train_v27 as pbr
from core.metric import MetricsTop

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--data",required=True); a.add_argument("--bert-path",required=True)
    a.add_argument("--mode",choices=("fp32","fp32_ckpt","bf16_ckpt"),required=True)
    a.add_argument("--batch",type=int,default=64); a.add_argument("--steps",type=int,default=3)
    a.add_argument("--out",default="local_probe")
    a=a.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    if not (1<=a.batch<=64 and a.steps>=2 and a.steps*a.batch<=1284):
        raise ValueError("Need >=2 real training steps, batch in 1..64")
    path=Path(a.out)/(a.mode+"_b"+str(a.batch)+".json")
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists(): raise FileExistsError(str(path)+" already exists; use a fresh --out")
    d=torch.device("cuda:0"); torch.cuda.set_device(d)
    free,total=torch.cuda.mem_get_info(d)
    mib=lambda n: round(n/1024**2,2)
    result=dict(mode=a.mode,batch=a.batch,steps=a.steps,torch=str(torch.__version__),cuda=torch.version.cuda,
        transformers=transformers.__version__,gpu=torch.cuda.get_device_name(d),
        capability=list(torch.cuda.get_device_capability(d)),free_start_mib=mib(free),total_mib=mib(total),
        protocol="local feasibility only; no Test; not strict V28 replication",status="started")
    def memory():
        f,t=torch.cuda.mem_get_info(d)
        return dict(allocated_mib=mib(torch.cuda.memory_allocated(d)),reserved_mib=mib(torch.cuda.memory_reserved(d)),
            peak_allocated_mib=mib(torch.cuda.max_memory_allocated(d)),peak_reserved_mib=mib(torch.cuda.max_memory_reserved(d)),
            free_mib=mib(f))
    def save():
        path.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
        print("V30W_REPORT",path,flush=True)
    try:
        if v.sha256(Path(a.data))!=v.DATA_SHA: raise RuntimeError("Dataset SHA256 differs from V28 MOSI")
        if not Path(a.bert_path,"config.json").is_file(): raise FileNotFoundError("Local BERT config missing")
        torch.use_deterministic_algorithms(True,warn_only=False)
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        ma=v.args_for(a.data,a.bert_path,0); ma.seed=18; ma.batch_size=a.batch
        v.seed_all(18)
        x,y,ids,g=tr.load_split(ma,"train"); vx,vy,vi,vg=tr.load_split(ma,"valid")
        if len(y)!=1284 or len(vy)!=229 or set(g)&set(vg): raise RuntimeError("Train/Valid mismatch")
        v.seed_all(18)
        model=v.model_for(ma,"v34a").to(d)
        if a.mode.endswith("_ckpt"):
            model.bertmodel.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        v.seed_all(300018); opt,_=v.make_optimizer(model,"v34a")
        model.train()
        if a.mode=="bf16_ckpt" and not torch.cuda.is_bf16_supported(): raise RuntimeError("BF16 unavailable")
        order=np.random.default_rng(100019).permutation(len(y))
        result["batches"]=[]
        torch.cuda.reset_peak_memory_stats(d)
        for step in range(a.steps):
            ix=order[step*a.batch:(step+1)*a.batch]
            b,target=tr.make_batch(x,y,ix,d)
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(d); start=time.perf_counter()
            ctx=torch.autocast(device_type="cuda",dtype=torch.bfloat16) if a.mode=="bf16_ckpt" else nullcontext()
            with ctx: pred=model(**b).reshape(-1)
            loss,mse,pen=pbr.objective(pred.float(),target.float())
            if not torch.isfinite(loss): raise RuntimeError("Nonfinite loss")
            loss.backward()
            for k,param in model.named_parameters():
                if param.grad is not None and not torch.isfinite(param.grad).all(): raise RuntimeError("Nonfinite gradient "+k)
            opt.step()
            torch.cuda.synchronize(d)
            rec=dict(step=step+1,seconds=time.perf_counter()-start,loss=float(loss.detach()),**memory())
            result["batches"].append(rec); print("V30W_STEP",rec,flush=True)
            del b,target,pred,loss,mse,pen
        opt.zero_grad(set_to_none=True)
        # FP32 Valid, matching original inference dtype; optimizer state retained.
        start=time.perf_counter()
        m,p,_=tr.evaluate(model,vx,vy,ma,MetricsTop().getMetics("mosi"))
        torch.cuda.synchronize(d)
        result.update(status="pass",valid_seconds=time.perf_counter()-start,valid_metrics=m,**memory())
        print("V30W_PASS",result,flush=True)
    except torch.cuda.OutOfMemoryError as e:
        result.update(status="oom",error=str(e),**memory()); print("V30W_OOM",str(e),flush=True)
    except Exception as e:
        result.update(status="error",error=str(e),traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        save()
    if result["status"]!="pass": sys.exit(2)
if __name__=="__main__": main()

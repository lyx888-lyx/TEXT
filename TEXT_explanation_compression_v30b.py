"""V30B: frozen explanation K/V compression and exact shared-query compute audit.
Original MOSI Valid only, V28 locked Shared+PBR weights, no training or Test.
Use original V28 HEAD, pinned V28.1 helper, configurable GPU scheduling.
"""
import argparse, os, sys, subprocess, tarfile, gc, time, math
from pathlib import Path
from contextlib import contextmanager
from types import MethodType, SimpleNamespace
import numpy as np
import torch
from model.module_layer import Attention, PreNormAttention
import TEXT_eval_v281 as lock
import TEXT_train_v28 as v

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"audit_outputs/v30b_explanation_compression"
LOG=ROOT/"audit_logs/v30b"
ARCHIVE=ROOT/"TEXT_v30b_explanation_compression_results.tar.gz"
V30A=ROOT/"audit_outputs/v30a_mosi_eaca_pbr_factorial/report.json"
V30A_SHA="b6c1ec605f5439bf4ed87fd0b50cabf95670b32093eaa2f8612d228bde40ed05"
HELPER_BLOB="59754731d53ee650336284f83cb1beb5912c0647"
JOBS=tuple("shared_pbr"+str(s) for s in (18,1111,1112))
MODES=("full","q2","uniform_value","summary_only","tail_mean","pool1","pool2","pool4","pool8","pool16","pool4_unweighted")
CASES={m+"_"+c:dict(mode=m,donor=c=="donor") for m in MODES for c in ("clean","donor")}
BASE="full_clean"
KV_COUNTS=dict(full=51,q2=51,uniform_value=51,summary_only=1,tail_mean=1,pool1=1,pool2=2,pool4=4,pool8=8,pool16=16,pool4_unweighted=4)
TOL=1e-5
SPEC=dict(protocol="V30B frozen explanation K/V compression",reference=BASE,cases=CASES,
    checkpoints=lock.CHOICES,split="original Valid",n=229,groups=10,
    q2="mean normalized ordinary Q once; keep summary Q; broadcast update to original 51 target positions",
    pooling="mean normalized K/V per group; keep summary separate for >=2 groups; consecutive ordinary token groups; log group size on logits except unweighted control",
    pool1="all 51 normalized K/V mean",tail_mean="ordinary 50 mean, excludes summary",
    uniform_value="replace normalized V at every position by its sample mean, preserve K and Q",
    donor="same cross-video permutation for both explanation inputs; real modalities unchanged",
    numerical_tolerance=TOL,original_test_access=False)
LIMITS=[
 "Frozen inference diagnostic only, not retrained candidate performance.",
 "Original Valid used in checkpoint selection and earlier experiments, not independent confirmation.",
 "Q2 is algebraically equivalent in eval mode without dropout; floating-point kernels may differ. No training equivalence claim.",
 "Pooling is performed after normalization of the encoded sequence including position embeddings; ordinary slots may include padding. Not valid-token masking or physical time alignment.",
 "For pools >=2, log multiplicity is exact only when all K and V within each group are identical. Otherwise pooling is an approximation.",
 "Single-token attention ignores query/key scores. Value averaging and pool1 are mathematically equivalent in eval mode up to floating-point error.",
 "Only attention Q/K/V length is reduced; BERT, clue Transformer, real residual, FFN, TA, MoE unchanged. No end-to-end speedup or parameter reduction claim.",
 "Donor replacement changes identity and content together; not an explanation correctness ground truth.",
 "Conditional bootstrap fixes seeds and has only ten videos; all compression contrasts exploratory, no automatic promotion."
]
require,read,atomic,sha=v.require,v.read,v.atomic,v.sha256

def check():
    require(subprocess.check_output(["git","hash-object",str(ROOT/"TEXT_eval_v281.py")],text=True).strip()==HELPER_BLOB,"Helper changed")
    require(sha(V30A)==V30A_SHA,"V30A report changed")
    r=read(V30A)
    require(r["status"]=="complete" and r["original_test_release"] is False and r["v28_pins"]==lock.PINS,"V30A binding")
    return lock.check()

def groups_for(mode):
    if mode=="summary_only": return [np.array([0])]
    if mode=="tail_mean": return [np.arange(1,51)]
    if mode=="pool1": return [np.arange(51)]
    n=int(mode.split("_")[0][4:])
    return [np.array([0])]+list(np.array_split(np.arange(1,51),n-1))

def shared_q(q,compact):
    require(q.shape[1]==51,"Query sequence length")
    tail=q[:,1:,:].mean(1,keepdim=True)
    return torch.cat((q[:,:1,:],tail if compact else tail.expand_as(q[:,1:,:])),dim=1)

def pooled(x,groups):
    return torch.cat([x[:,int(g[0]):int(g[-1])+1,:].mean(1,keepdim=True) for g in groups],dim=1)

def weighted_attention(fn,q,k,value,counts):
    # Equivalent to native Attention except additive log group multiplicity.
    b,n,_=q.shape; h=fn.heads
    def heads(x,proj):
        z=proj(x); return z.reshape(b,z.shape[1],h,-1).transpose(1,2)
    q,k,value=heads(q,fn.to_q),heads(k,fn.to_k),heads(value,fn.to_v)
    dots=torch.einsum("b h i d,b h j d->b h i j",q,k)*fn.scale
    bias=torch.as_tensor(counts,dtype=dots.dtype,device=dots.device).log().reshape(1,1,1,-1)
    weights=fn.attend(dots+bias)
    z=torch.einsum("b h i j,b h j d->b h i d",weights,value)
    return fn.to_out(z.transpose(1,2).reshape(b,n,-1))

def operation(pre,q,k,value,mode):
    require(q.shape==k.shape==value.shape and q.shape[1:]==(51,128),"Cross attention shape changed")
    q=pre.norm_q(q); k=pre.norm_k(k); value=pre.norm_v(value)
    compact=mode!="full"
    q=shared_q(q,compact)
    if mode=="full" or mode=="q2":
        z=pre.fn(q,k,value)
    elif mode=="uniform_value":
        z=pre.fn(q,k,value.mean(1,keepdim=True).expand_as(value))
    else:
        groups=groups_for(mode)
        kp=pooled(k,groups); vp=pooled(value,groups)
        counts=[len(g) for g in groups]
        if mode.endswith("_unweighted"): counts=[1]*len(groups)
        z=weighted_attention(pre.fn,q,kp,vp,counts)
    if not compact: return z
    return torch.cat((z[:,:1,:],z[:,1:,:].expand(-1,50,-1)),dim=1)

@contextmanager
def patch(model,mode,observe=None):
    saved=[]; hooks=[]
    try:
        for key,b in (("audio",model.corss_fusion_audio),("visual",model.corss_fusion_visual)):
            require(len(b.CrossTransformerEncoder.layers)==1,"Cross depth")
            pre=b.CrossTransformerEncoder.layers[0][0]
            require(isinstance(pre,PreNormAttention) and isinstance(pre.fn,Attention) and not pre.training,"Attention/eval mismatch")
            old=pre.forward; had="forward" in pre.__dict__
            def forward(self,q,k,v,**kw):
                return operation(self,q,k,v,mode)
            saved.append((pre,old,had)); pre.forward=MethodType(forward,pre)
            if observe is not None:
                def obs(mod,args,p,key=key):
                    p=p.detach().double()
                    require(p.shape[-2:]==(51,51),"Full attention observation shape")
                    # Average across heads; separate summary and ordinary query rows.
                    ent=-(p*p.clamp_min(1e-30).log()).sum(-1)/math.log(51)
                    mx=p.max(-1).values; sm=p[...,0]
                    spread=(p[:,:,1:,:]-p[:,:,1:,:].mean(2,keepdim=True)).square().mean((1,2,3)).sqrt()
                    observe[key].append(torch.stack([ent[:,:,0].mean(1),ent[:,:,1:].mean((1,2)),
                        mx[:,:,0].mean(1),mx[:,:,1:].mean((1,2)),sm[:,:,0].mean(1),sm[:,:,1:].mean((1,2)),spread],1).cpu().numpy())
                hooks.append(pre.fn.attend.register_forward_hook(obs))
        yield
    finally:
        for h in hooks: h.remove()
        for pre,old,had in saved:
            if had: pre.forward=old
            else: del pre.forward

def crossperm(g):
    ix=np.argsort(g,kind="stable"); p=np.empty(len(g),dtype=np.int64)
    p[ix]=np.roll(ix,len(ix)//2)
    require(np.array_equal(np.sort(p),np.arange(len(g))) and np.all(g[p]!=g),"Invalid donor permutation")
    return p

def self_test():
    torch.manual_seed(300018)
    pre=PreNormAttention(128,Attention(128,heads=8,dim_head=16,dropout=0.)).eval()
    q=torch.randn(2,51,128); k=torch.randn_like(q); value=torch.randn_like(q)
    with torch.no_grad():
        full=operation(pre,q,k,value,"full")
        q2=operation(pre,q,k,value,"q2")
        require(float((full-q2).abs().max())<=TOL,"Q2 parity")
        require(float((operation(pre,q,k,value,"uniform_value")-operation(pre,q,k,value,"pool1")).abs().max())<=TOL,"Uniform-value equivalence")
        for mode in ("pool2","pool4","pool8","pool16"):
            groups=groups_for(mode); ix=np.concatenate(groups)
            require(np.array_equal(ix,np.arange(51)) and len(groups)==KV_COUNTS[mode],"Pool partition")
            # Make each group internally identical; weighted pooling should now be exact.
            kk=torch.empty_like(k); vv=torch.empty_like(value)
            for g in groups:
                kk[:,g,:]=k[:,int(g[0]):int(g[0])+1,:]
                vv[:,g,:]=value[:,int(g[0]):int(g[0])+1,:]
            require(float((operation(pre,q,kk,vv,"full")-operation(pre,q,kk,vv,mode)).abs().max())<=TOL,"Multiplicity parity "+mode)
        for mode in MODES:
            z=operation(pre,q,k,value,mode)
            require(z.shape==q.shape and torch.isfinite(z).all(),"Output shape/finite "+mode)
    crossperm(np.repeat(np.arange(10),4).astype(str))
    print("V30B_CPU_SELF_TEST_PASS",flush=True)

def worker(j,gpu):
    l=check(); d=OUT/"jobs"/j
    require(d.is_dir() and not (d/"report.json").exists(),"Invalid job output")
    ma,model,state,replay=lock.prepare_model(l,j,gpu)
    _,_,x,y,ids,g,info=v.load_train_valid(ma)
    require(info==l["splits"] and len(y)==229 and len(set(g))==10,"Valid binding")
    p=crossperm(g); donor=dict(x)
    for k in ("audio_clue","visual_clue"): donor[k]=x[k][p]
    with v.v25.patch(model,"shared"):
        native_m,native=v.evaluate(model,x,y,ma)
        donor_m,native_donor=v.evaluate(model,donor,y,ma)
    require(native_m==replay["metrics"],"Native metric replay")
    predictions={}; metrics={}; diag={}; observations={"audio":[],"visual":[]}
    for name,case in CASES.items():
        ref=native_donor if case["donor"] else native
        with patch(model,case["mode"],observations if name==BASE else None):
            m,z=v.evaluate(model,donor if case["donor"] else x,y,ma)
        predictions[name]=z; metrics[name]=m
        diff=np.abs(z.astype(float)-ref.astype(float))
        diag[name]=dict(mean_abs_change=float(diff.mean()),max_abs_change=float(diff.max()),
            has0_sign_changes=int(((z>=0)!=(ref>=0)).sum()),
            non0_sign_changes=int((((z>0)!=(ref>0))&(y.numpy()!=0)).sum()))
        if case["mode"]=="full":
            require(diag[name]["max_abs_change"]==0. and m==(donor_m if case["donor"] else native_m),"Full parity failed")
        if case["mode"]=="q2":
            require(diag[name]["max_abs_change"]<=TOL,"Q2 prediction tolerance failed")
        print("V30B_CASE",j,name,m["MAE_exact"],diag[name],flush=True)
    for cond in ("clean","donor"):
        require(float(np.max(np.abs(predictions["uniform_value_"+cond]-predictions["pool1_"+cond])))<=TOL,"Pool1/uniform prediction parity")
    with v.v25.patch(model,"shared"):
        restored_m,restored=v.evaluate(model,x,y,ma)
    require(np.array_equal(restored,native) and restored_m==native_m and v.det.full_state(model)==state,"Restoration failed")
    obs={k:np.concatenate(z,0) for k,z in observations.items()}
    require(all(z.shape==(229,7) and np.isfinite(z).all() for z in obs.values()),"Attention observation shape")
    path=d/"valid_predictions.npz"
    np.savez_compressed(path,labels=y.numpy(),ids=ids,groups=g,donor_perm=p,native=native,native_donor=native_donor,
        audio_attention=obs["audio"],visual_attention=obs["visual"],**predictions)
    atomic(d/"report.json",dict(job=j,checkpoint=lock.CHOICES[j],spec=SPEC,script_sha256=sha(Path(__file__)),
        predictions_sha256=sha(path),fresh_replay=replay,metrics=metrics,diagnostics=diag,
        baseline_parity=True,restored_replay=True,state_unchanged=True))
    print("V30B_JOB_COMPLETE",j,flush=True)
    del model,x,donor; gc.collect(); torch.cuda.empty_cache()

def merge():
    l=check(); arrays={}; rows={}; ref=None
    for j in JOBS:
        d=OUT/"jobs"/j; r=read(d/"report.json"); path=d/"valid_predictions.npz"
        require(r["job"]==j and r["checkpoint"]==lock.CHOICES[j] and r["spec"]==SPEC and r["script_sha256"]==sha(Path(__file__)),"Job binding")
        require(all(r[k] is True for k in ("baseline_parity","restored_replay","state_unchanged")) and r["fresh_replay"]["max_abs"]==0.,"Replay binding")
        require(sha(path)==r["predictions_sha256"],"Prediction hash")
        with np.load(path,allow_pickle=False) as f: z={k:f[k] for k in f.files}
        s=l["splits"]["valid"]
        require(z["ids"].tolist()==s["ids"] and z["groups"].tolist()==s["groups"] and v.det.array_hash(z["labels"])==s["labels_sha256"],"Partition changed")
        require(np.array_equal(z["donor_perm"],crossperm(z["groups"])) and np.array_equal(z["native"],z[BASE]) and np.array_equal(z["native_donor"],z["full_donor"]),"Parity/donor changed")
        if ref is None: ref=z
        else: v.dual.paired(ref,z)
        arrays[j]=z; rows[j]=r
        for name in CASES:
            require(v.v15.both_metrics(z[name],z["labels"])==r["metrics"][name],"Metric changed")
    y=ref["labels"]; g=ref["groups"]
    def compare(a,b):
        ds=[]; cc=[]
        for j,z in arrays.items():
            x=dict(pred=z[a],labels=y,ids=z["ids"],groups=g); w=dict(x,pred=z[b])
            ds.append(np.abs(x["pred"].astype(float)-y)-np.abs(w["pred"].astype(float)-y))
            cc.append(v.dual.contrast(x,w))
        q=v.aggregate.aggregate(ds,cc,g); q["by_seed"]={j:c for j,c in zip(JOBS,cc)}
        return q
    stats={}; pair={}; costs={}; obs={}
    for name in CASES:
        mm=[rows[j]["metrics"][name] for j in JOBS]
        stats[name]=dict(metrics={k:dict(mean=float(np.mean([m[k] for m in mm])),sd=float(np.std([m[k] for m in mm],ddof=1))) for k in mm[0]},
            by_seed={j:rows[j]["metrics"][name] for j in JOBS},
            vs_full_same_condition=compare("full_donor" if CASES[name]["donor"] else BASE,name),
            diagnostics={k:float(np.mean([rows[j]["diagnostics"][name][k] for j in JOBS])) for k in rows[JOBS[0]]["diagnostics"][name]})
    for mode in MODES:
        pair[mode]=compare(mode+"_donor",mode+"_clean")
        qn=51 if mode=="full" else 2; kn=KV_COUNTS[mode]
        costs[mode]=dict(query_rows=qn,kv_rows=kn,score_elements_per_head=qn*kn,score_fraction_of_full=qn*kn/(51*51))
    # Difference-in-differences: matched-explanation gain retained by each mode.
    retention={}
    for mode in MODES:
        ds=[]
        for z in arrays.values():
            e=lambda n:np.abs(z[n].astype(float)-y)
            ds.append((e(mode+"_donor")-e(mode+"_clean"))-(e("full_donor")-e(BASE)))
        d=np.stack(ds).mean(0)
        retention[mode]=dict(matched_gain_change=float(d.mean()),conditional_video_ci=v.v15.v7.interval(d,g))
    fields=("summary_entropy","tail_entropy","summary_peak","tail_peak","summary_key_mass_summary_query","summary_key_mass_tail_query","tail_row_spread")
    for key in ("audio","visual"):
        ar=np.stack([z[key+"_attention"] for z in arrays.values()])
        obs[key]={n:dict(mean=float(ar[:,:,i].mean()),per_seed=[float(x) for x in ar[:,:,i].mean(1)]) for i,n in enumerate(fields)}
    atomic(OUT/"report.json",dict(status="complete",spec=SPEC,limitations=LIMITS,v28_pins=lock.PINS,v30a_report_sha256=V30A_SHA,
        summary=stats,matched_explanation_gain=pair,matched_gain_retention=retention,attention_observations=obs,
        theoretical_attention_score_cost=costs,job_reports={j:sha(OUT/"jobs"/j/"report.json") for j in JOBS},
        original_test_release=False,decision="frozen diagnostic only; no promotion"))
    print("V30B_COMPLETE",flush=True)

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
    require(not any(p.exists() for p in (OUT,LOG,ARCHIVE,Path(str(ARCHIVE)+".tmp"))),"Existing V30B output; preserve it")
    OUT.mkdir(parents=True); LOG.mkdir(parents=True)
    try:
        atomic(OUT/"protocol.json",dict(spec=SPEC,limitations=LIMITS,v28_pins=lock.PINS,v30a_report_sha256=V30A_SHA,script_sha256=sha(Path(__file__)),gpus=gpus))
        for start in range(0,len(JOBS),len(gpus)):
            ps=[]
            for j,gpu in zip(JOBS[start:start+len(gpus)],gpus):
                (OUT/"jobs"/j).mkdir(parents=True); path=LOG/(j+".log")
                with path.open("w") as f:
                    p=subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),"worker","--job",j,"--device",str(gpu)],stdout=f,stderr=subprocess.STDOUT)
                ps.append((p,path)); print("START V30B",j,"GPU",gpu,flush=True)
            bad=[]
            for p,path in ps:
                if p.wait()!=0: bad.append(path)
            for path in bad: print("FAILED",path,"\n"+"\n".join(path.read_text(errors="replace").splitlines()[-50:]),flush=True)
            require(not bad,"STOP_SAFE_V30B_WORKER_FAILED")
        merge(); pack(ARCHIVE); print("V30B_ARCHIVE_CHECK_PASS",ARCHIVE,flush=True)
    except Exception:
        p=ROOT/("TEXT_v30b_failed_"+time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid())+".tar.gz")
        try: pack(p); print("Failure archive",p,flush=True)
        except Exception as e: print("Failure archive error",e,flush=True)
        raise

def main():
    os.chdir(ROOT)
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test")
    q=sub.add_parser("run"); q.add_argument("--gpus",default="1,2,3")
    q=sub.add_parser("worker"); q.add_argument("--job",choices=JOBS,required=True); q.add_argument("--device",type=int,required=True)
    a=p.parse_args()
    if a.mode=="self-test": self_test()
    elif a.mode=="run": run([int(x) for x in a.gpus.split(",")])
    else: worker(a.job,a.device)
if __name__=="__main__": main()

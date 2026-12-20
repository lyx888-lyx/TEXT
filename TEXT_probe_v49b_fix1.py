"""V49B: frozen directional BERT literal-evidence isolation. Seed 18 only.
No fitting, original Valid, or Test. Uses the unchanged V28 runtime and V27 checkpoints.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse, hashlib, pickle, subprocess, sys, time
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import TEXT_probe_v38a as prev

ROOT=Path(__file__).resolve().parent
req,sha,read,atomic=prev.require,prev.sha256,prev.read,prev.atomic
FOLDS=("D","E")
PARTS=("selection","outer")
ARMS=("native","full3d","protect","reverse")
TOL=1e-5
SPEC=dict(implementation="fix1_encoder_4d_additive",seed=18,folds=list(FOLDS),fit=False,test_release=False,arms=list(ARMS),
          mask="main BERT only; CLS and verified literal prefix queries cannot read generated suffix keys in protect; reverse blocks suffix-to-prefix reads",
          min_outer_gain=.003,full3d_tolerance=TOL,minimum_eligible_fraction=.50)

def active(row):
    m=row[1]
    if not np.isin(m,(0,1)).all(): return None
    n=int(m.sum())
    if not np.array_equal(m,np.arange(len(m))<n): return None
    return row[0,:n].astype(np.int64)

def boundaries(native,raw,cls,sep,pipe):
    out=np.full(len(native),-1,dtype=np.int64)
    for i,(a,b) in enumerate(zip(native,raw)):
        a,b=active(a),active(b)
        if a is None or b is None or len(a)<6 or len(b)<4: continue
        if a[0]!=cls or b[0]!=cls or b[-1]!=sep or sep in b[1:-1]: continue
        pos=np.flatnonzero(a==pipe)
        if len(pos)!=1: continue
        k=int(pos[0])
        tail=a[k+1:]
        if k<3 or len(tail)-(tail[-1]==sep if len(tail) else 0)<2: continue
        if sep in a[:k] or sep in tail[:-1] or cls in a[1:]: continue
        if np.array_equal(a[:k],b[:-1]): out[i]=k
    return out

def masks(keymask,bound,arm):
    b,n=keymask.shape
    a=np.broadcast_to(keymask[:,None,:],(b,n,n)).copy()
    pos=np.arange(n)
    pre=pos[None,:]<bound[:,None]
    suf=(pos[None,:]>=bound[:,None]) & keymask.astype(bool) & (bound[:,None]>=0)
    pre &= bound[:,None]>=0
    if arm=="protect": a[pre[:,:,None]&suf[:,None,:]]=0
    elif arm=="reverse": a[suf[:,:,None]&pre[:,None,:]]=0
    else: req(arm=="full3d","Unknown arm")
    req((a.sum(2)>0).all(),"Empty attention row")
    return a

def self_test():
    native=np.zeros((3,3,10),dtype=np.float32); raw=native.copy()
    for i in range(3):
        native[i,0,:7]=[101,11,12,99,13,14,102]; native[i,1,:7]=1
        raw[i,0,:4]=[101,11,12,102];raw[i,1,:4]=1
    raw[1,0,2]=19; native[2,0,3]=17
    k=boundaries(native,raw,101,102,99)
    req(k.tolist()==[3,-1,-1],"Prefix self-test")
    a,p,r=[masks(native[:,1],k,x) for x in ARMS[1:]]
    req(np.array_equal(a[1:],p[1:]) and np.array_equal(a[1:],r[1:]),"Ineligible mask")
    req(int((a-p).sum())==int((a-r).sum())==12 and p[0,0,4]==0 and p[0,4,0]==1 and r[0,4,0]==0 and r[0,0,4]==1,"Directional mask")
    req(np.array_equal(a[:,:,7:],p[:,:,7:]) and np.array_equal(a[:,:,7:],r[:,:,7:]),"Padding leak")
    print("V49B_NUMPY_SELF_TEST_PASS",flush=True)

def catalog(l,full):
    v=Path(l["bert_path"])/"vocab.txt"
    req(sha(v)==l["bert_hashes"]["vocab.txt"],"Vocabulary fingerprint")
    vocab=v.read_text().splitlines()
    cls,sep,pipe=[vocab.index(t) for t in ("[CLS]","[SEP]","|")]
    with open(l["data"],"rb") as f: train=pickle.load(f)["train"]
    ids=np.asarray([str(i) for i in train["id"]]); req(np.array_equal(ids,full[2]),"Data IDs")
    def clip(a):
        a=np.asarray(a); req(a.ndim==3 and a.shape[1]==3,"Token tensor shape")
        z=np.zeros((len(a),3,50),np.float32); n=min(50,a.shape[2]);z[:,:,:n]=a[:,:,:n]
        req(np.isfinite(z).all() and np.array_equal(z,z.astype(np.int64)),"Nonintegral tokens")
        return z
    native=clip(train["text_residual_bert"]); raw=clip(train["text_bert"])
    req(np.array_equal(native,full[0]["text"].numpy()),"Native data mismatch")
    k=boundaries(native,raw,cls,sep,pipe)
    req((k>=0).mean()>=SPEC["minimum_eligible_fraction"],"Insufficient exact literal-prefix coverage")
    return k

@contextmanager
def encoder_intervention(bert, input_ids, keymask, a, torch, expected_calls):
    """Leave BertModel's 2-D attention_mask API intact.
    Override only the first BertEncoder call, after HF's SDPA mask preparation.
    All layers consume the same additive 4-D mask; later BERT calls are untouched.
    """
    calls=[0,0]
    def verify_main(module,args,kwargs):
        calls[0]+=1
        if calls[0]!=1:return
        req("input_ids" in kwargs and "attention_mask" in kwargs,"Unexpected BERT invocation")
        req(torch.equal(kwargs["input_ids"],input_ids) and torch.equal(kwargs["attention_mask"],keymask),"Main BERT binding")
        req(kwargs["attention_mask"].ndim==2,"BERT public mask must stay 2-D")
    def inject(module,args,kwargs):
        calls[1]+=1
        req(calls[0]==calls[1],"BERT/encoder call order")
        if calls[1]!=1:return
        hidden=args[0] if args else kwargs["hidden_states"]
        b,n=keymask.shape
        req(tuple(hidden.shape[:2])==(b,n) and "attention_mask" in kwargs,"Encoder input binding")
        allowed=keymask.to(device=hidden.device,dtype=torch.bool)[:,None,None,:].expand(b,1,n,n)
        target=torch.as_tensor(a,device=hidden.device,dtype=torch.bool)[:,None,:,:]
        req(tuple(target.shape)==(b,1,n,n) and not bool((target & ~allowed).any()),"Invalid directional mask")
        original=kwargs["attention_mask"]
        if original is None:
            req(bool(allowed.all()),"Missing native padding mask")
            base=torch.zeros((b,1,n,n),device=hidden.device,dtype=hidden.dtype)
        else:
            req(original.ndim==4 and original.shape[0]==b and original.shape[-1]==n
                and original.shape[1]==1 and original.shape[2] in (1,n)
                and original.dtype==hidden.dtype and original.device==hidden.device,"Unexpected encoder mask")
            base=original.expand(b,1,n,n)
            req(torch.equal(base==0,allowed) and bool((base[~allowed]<=-1e4).all()),"Native padding mask mismatch")
        # Match native padding penalties exactly, mask only the new directed edges.
        extended=base.masked_fill(allowed & ~target,torch.finfo(hidden.dtype).min).contiguous()
        return args,dict(kwargs,attention_mask=extended)
    h1=bert.register_forward_pre_hook(verify_main,with_kwargs=True)
    try:
        h2=bert.encoder.register_forward_pre_hook(inject,with_kwargs=True)
        try:yield
        finally:h2.remove()
    finally:h1.remove()
    req(calls==[expected_calls,expected_calls],"Unexpected BERT/encoder call count "+str(calls))

def runtime_smoke():
    # Small random CPU BERT, no model files, data, or GPU. Test the installed implementation.
    import torch
    from transformers import BertConfig,BertModel
    torch.manual_seed(18)
    c=BertConfig(vocab_size=64,hidden_size=24,num_hidden_layers=2,num_attention_heads=4,
                 intermediate_size=32,hidden_dropout_prob=0.,attention_probs_dropout_prob=0.)
    c._attn_implementation="sdpa"
    bert=BertModel(c).eval()
    req("Sdpa" in type(bert.encoder.layer[0].attention.self).__name__,"CPU smoke did not select SDPA")
    ids=torch.tensor([[1,11,12,13,14,15,2,0],[1,21,22,23,24,25,26,2]])
    km=torch.tensor([[1,1,1,1,1,1,1,0],[1,1,1,1,1,1,1,1]],dtype=torch.float32)
    bound=np.array([3,3])
    def ev(ids,km,arm):
        with torch.no_grad():
            if arm=="native":return bert(input_ids=ids,attention_mask=km).last_hidden_state
            a=masks(km.numpy(),bound[:len(ids)],arm)
            with encoder_intervention(bert,ids,km,a,torch,1):
                return bert(input_ids=ids,attention_mask=km).last_hidden_state
    for i,j in ((0,2),(1,2)):
        ids0,km0=ids[i:j],km[i:j]
        native=ev(ids0,km0,"native")
        req(torch.allclose(native,ev(ids0,km0,"full3d"),rtol=0,atol=TOL),"CPU SDPA parity failed")
        suffix=ids0.clone();suffix[:,4:6]+=5
        prefix=ids0.clone();prefix[:,1:3]+=5
        p=ev(ids0,km0,"protect");p2=ev(suffix,km0,"protect")
        r=ev(ids0,km0,"reverse");r2=ev(prefix,km0,"reverse")
        req(torch.allclose(p[:,:3],p2[:,:3],rtol=0,atol=TOL),"Protect failed literal isolation")
        # Active suffix only: padding-query outputs are not claimed to be isolated.
        active_suffix=km0[:,3:].bool()
        req(torch.allclose(r[:,3:][active_suffix],r2[:,3:][active_suffix],rtol=0,atol=TOL),"Reverse failed suffix isolation")
        req(torch.max(torch.abs(p-native)).item()>TOL and torch.max(torch.abs(r-native)).item()>TOL,"Intervention inactive")
        req(torch.equal(native,ev(ids0,km0,"native")),"Hooks not restored")
    print("V49B_FIX1_CPU_SDPA_SMOKE_PASS",flush=True)

def evaluate(model,x,y,ma,old,torch,bound,arm):
    if arm=="native":
        with old.patch(model,"shared_pbr"):
            return old.tr.evaluate(model,x,y,ma,old.MetricsTop().getMetics("mosi"))[1]
    model.eval(); p=[]
    with old.patch(model,"shared_pbr"), old.tr.validation_routing(model),torch.no_grad():
        for start in range(0,len(y),ma.batch_size):
            ii=np.arange(start,min(start+ma.batch_size,len(y)))
            b,_=old.tr.make_batch(x,y,ii,ma.device_obj)
            a=masks(x["text"][ii,1,:].numpy(),bound[ii],arm)
            with encoder_intervention(model.bertmodel.model,b["text"][:,0,:].long(),b["text"][:,1,:].float(),a,torch,3):
                p.append(model(**b).reshape(-1).cpu().numpy())
    p=np.concatenate(p);req(np.isfinite(p).all(),"Nonfinite prediction")
    return p

def worker(fold,gpu,out):
    torch,old=prev.dependencies()
    l,d,r,meta=prev.reference(fold+"_s18a",prev.context())
    ma,full,ix,_=old.setup(l,"s18a",gpu)
    h=old.det.lines(d/"epoch_trace.jsonl"); b=r["best"]["single"]
    req(len(h)==old.EPOCHS and b["epoch"]==int(np.argmin([e["metrics"]["MAE_exact"] for e in h]))+1,"Checkpoint selection")
    z=old.dual.load_npz(d/"selection_epochs.npz")
    req(old.det.array_hash(z["pred"][b["epoch"]-1])==h[b["epoch"]-1]["selection_sha256"],"Selection hash")
    m=old.v25.load_weights(l,"s18a",ma,d,r,h,"single").requires_grad_(True)
    state=old.det.full_state(m);req(state==h[b["epoch"]-1]["full_state"],"Initial state")
    k=catalog(l,full); files={}
    for part in PARTS:
        x,y,ids,g=prev.source_part(old,full,ix,l,part)
        bound=k[ix[part]]
        req((bound>=0).mean()>=SPEC["minimum_eligible_fraction"],"Insufficient fold coverage")
        aa=dict(ids=ids,groups=g,labels=y.numpy())
        hist=z if part=="selection" else old.dual.load_npz(d/"single_outer.npz")
        old.dual.paired(aa,hist)
        expected=hist["pred"][b["epoch"]-1] if part=="selection" else hist["pred"]
        aa["native"]=evaluate(m,x,y,ma,old,torch,bound,"native")
        req(np.array_equal(aa["native"],expected),"Native historical replay failed")
        for arm in ARMS[1:]:
            print("V49B_ARM_START",fold,part,arm,flush=True)
            aa[arm]=evaluate(m,x,y,ma,old,torch,bound,arm)
            compare=aa["native"] if arm=="full3d" else aa["full3d"]
            delta=np.abs(aa[arm]-compare)
            subset=delta if arm=="full3d" else delta[bound<0]
            req(not len(subset) or float(subset.max())<=TOL,"Numerical control failed "+arm)
        req(np.array_equal(evaluate(m,x,y,ma,old,torch,bound,"native"),expected),"Native post-intervention replay")
        aa["prefix_end"]=bound
        path=out/(fold+"_"+part+".npz");prev.save_npz(path,**aa);files[path.name]=sha(path)
        print("V49B_PART_PASS",fold,part,"eligible",int((bound>=0).sum()),"/",len(bound),flush=True)
    req(old.det.full_state(m)==state,"Weights changed")
    atomic(out/(fold+".json"),dict(files=files,epoch=b["epoch"],checkpoint=b["checkpoint_sha256"],state_unchanged=True,replay_exact=True))
    print("V49B_WORKER_PASS",fold,flush=True)

def summary(out):
    _,old=prev.dependencies()
    keys=("MAE_exact","Corr","Mult_acc_7","Mult_acc_5")+old.BINARY+("Has0_F1_standard_weighted","Non0_F1_standard_weighted")
    def metrics(p,y): return old.v15.both_metrics(p,y)
    def gain(a,b): return {k:float(a[k]-b[k] if k=="MAE_exact" else b[k]-a[k]) for k in keys}
    def fmt(m):return " ".join([f"{m[keys[0]]:.6f}",f"{m[keys[1]]:.5f}"]+[f"{100*m[k]:.2f}" for k in keys[2:8]])
    def diag(y,a,b):
        err=np.abs(y-a)-np.abs(y-b); nz=y!=0; wa=(a>0)!=(y>0);wb=(b>0)!=(y>0)
        def mean(mask):return float(err[mask].mean()) if mask.any() else None
        return dict(strength={n:mean(s) for n,s in (("neutral",y==0),("weak",(abs(y)>0)&(abs(y)<=1)),("mid",(abs(y)>1)&(abs(y)<=2)),("strong",abs(y)>2))},fixed=int((nz&wa&~wb).sum()),introduced=int((nz&~wa&wb).sum()),magnitude_gain=float((np.abs(abs(y)-abs(a))-np.abs(abs(y)-abs(b))).mean()))
    print("=== V49B_RESULT_BEGIN ===");print("RUN",out,"IMPLEMENTATION",SPEC["implementation"],"SEED 18 FROZEN TRAIN-DERIVED ONLY TEST_RELEASE=False")
    print("METRICS MAE Corr Acc7 Acc5 Has0Acc Has0F1 Non0Acc Non0F1 (classification %)")
    zs={}; gns={}; report={}
    for f in FOLDS:
        rec=read(out/(f+".json"));req(rec["state_unchanged"] and rec["replay_exact"],"Replay record")
        for part in PARTS:
            name=f+"_"+part+".npz";req(sha(out/name)==rec["files"][name],"Artifact mismatch")
            z=prev.load_npz(out/name);zs[f,part]=z;y=z["labels"]
            print("FOLD",f,part,"epoch",rec["epoch"],"eligible",int((z["prefix_end"]>=0).sum()),"/",len(y))
            mm={a:metrics(z[a],y) for a in ARMS}
            for a in ARMS: print("ARM",a,fmt(mm[a]))
            gns[f,part]=gain(mm["native"],mm["protect"])
            print("GAIN protect",fmt(gns[f,part]),"reverse",fmt(gain(mm["native"],mm["reverse"])))
            print("CONTROL max_abs",float(np.max(abs(z["native"]-z["full3d"]))),"DIAGNOSTIC",diag(y,z["native"],z["protect"]))
            report[f+"_"+part]=dict(metrics=mm,diagnostic=diag(y,z["native"],z["protect"]))
    for part in PARTS:
        req(not set(zs["D",part]["groups"])&set(zs["E",part]["groups"]),"Fold group overlap "+part)
        z={k:np.concatenate([zs[f,part][k] for f in FOLDS]) for k in zs["D",part]}
        mm={a:metrics(z[a],z["labels"]) for a in ARMS}; gg=gain(mm["native"],mm["protect"])
        print("POOLED",part)
        for a in ARMS:print("ARM",a,fmt(mm[a]))
        print("GAIN protect",fmt(gg),"STD_F1_GAIN",*[round(100*gg[k],4) for k in keys[8:]],"reverse_mae",gain(mm["native"],mm["reverse"])["MAE_exact"])
        print("DIAGNOSTIC",diag(z["labels"],z["native"],z["protect"]))
        report["pooled_"+part]=dict(metrics=mm,gain=gg,diagnostic=diag(z["labels"],z["native"],z["protect"]))
    gg=report["pooled_outer"]["gain"]; m=report["pooled_outer"]["metrics"]
    checks=dict(outer_gain=gg["MAE_exact"]>=SPEC["min_outer_gain"],each_outer_positive=all(gns[f,"outer"]["MAE_exact"]>0 for f in FOLDS),selection_nonnegative=all(gns[f,"selection"]["MAE_exact"]>=0 for f in FOLDS),other_seven_and_standard_f1_nondecrease=all(gg[k]>=-1e-12 for k in keys[1:]),better_reverse=m["protect"]["MAE_exact"]<m["reverse"]["MAE_exact"])
    decision="V49B_SEED18_FROZEN_PROMISING_REVIEW_TRAIN" if all(checks.values()) else "STOP_SAFE_V49B_FROZEN_SCREEN_FAILED"
    print("CHECKS",checks);print("DECISION",decision,"TEST_RELEASE=False");print("=== V49B_RESULT_END ===",flush=True)
    atomic(out/"report.json",dict(spec=SPEC,checks=checks,decision=decision,test_release=False,results=report))

def run(gpus):
    req(len(gpus) in (1,2) and len(set(gpus))==len(gpus),"Provide one or two distinct GPU IDs")
    prev.preserve_check(); hist=prev.context()
    for f in FOLDS:prev.reference(f+"_s18a",hist)
    tag="v49b_fix1_"+time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid())
    out=ROOT/"audit_outputs"/tag;log=ROOT/"audit_logs"/tag;out.mkdir(parents=True);log.mkdir(parents=True)
    atomic(out/"manifest.json",dict(spec=SPEC,script_sha256=sha(__file__),history_sha256=prev.V27_PIN))
    print("V49B_RUN",out, "LOG",log,flush=True)
    for start in range(0,2,len(gpus)):
        procs=[]
        for f,g in zip(FOLDS[start:start+len(gpus)],gpus):
            path=log/(f+".log");fh=path.open("w")
            p=subprocess.Popen([sys.executable,"-u",__file__,"worker","--fold",f,"--device",str(g),"--out",str(out)],stdout=fh,stderr=subprocess.STDOUT)
            procs.append((p,fh,path));print("START",f,"seed18 GPU",g,flush=True)
        failed=[]
        for p,fh,path in procs:
            rc=p.wait();fh.close()
            if rc: print("FAILED",path,"\n",path.read_text()[-7000:],flush=True);failed.append(str(path))
        req(not failed,"Worker failed "+str(failed))
    prev.preserve_check()
    summary(out)

def main():
    a=argparse.ArgumentParser();a.add_argument("stage",choices=("self-test","preflight","run","worker","summary"));a.add_argument("--gpus",default="1,2");a.add_argument("--fold",choices=FOLDS);a.add_argument("--device",type=int);a.add_argument("--out",type=Path);x=a.parse_args()
    self_test()
    if x.stage=="preflight":
        runtime_smoke()
        h=prev.context();prev.preserve_check()
        for f in FOLDS:prev.reference(f+"_s18a",h)
        print("V49B_PREFLIGHT_PASS",flush=True)
    elif x.stage=="run":run([int(s) for s in x.gpus.split(",")])
    elif x.stage=="worker":worker(x.fold,x.device,x.out)
    elif x.stage=="summary":summary(x.out)
if __name__=="__main__":main()

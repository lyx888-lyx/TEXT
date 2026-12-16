"""V29B frozen cross-modal explanation retrieval audit, original Valid only.
Preserve V28 HEAD and V28.1 selected Shared+PBR weights. No training or Test.
"""
import argparse, gc, os, subprocess, sys, tarfile, hashlib
from pathlib import Path
from types import MethodType, SimpleNamespace
from contextlib import contextmanager
import numpy as np
import torch
import TEXT_eval_v281 as lock
import TEXT_train_v28 as v
from model.module_layer import CrossTransformer

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"audit_outputs/v29b_cross_retrieval"
LOG=ROOT/"audit_logs/v29b"
ARCHIVE=ROOT/"TEXT_v29b_cross_retrieval_results.tar.gz"
V29A=ROOT/"audit_outputs/v29a_explanation_common/report.json"
V29A_SHA="8477256688870c1392fd175f547eefd1a78938096fff7398083f93d2a85c4a76"
HELPER_BLOB="59754731d53ee650336284f83cb1beb5912c0647"
JOBS=tuple("shared_pbr"+str(s) for s in (18,1111,1112))
MODES=("eaca","retrieval","anchored_retrieval")
QUERIES=("shared","independent")
SOURCES=("own","cross")
BASE="eaca_own_shared"
CASES={}
for mode in MODES:
    for source in SOURCES:
        for query in QUERIES:
            CASES[mode+"_"+source+"_"+query]=dict(mode=mode,source=source,query=query,donor=False)
for source in ("audio_cross","visual_cross"):
    CASES["eaca_"+source+"_shared"]=dict(mode="eaca",source=source,query="shared",donor=False)
for mode in MODES:
    for source in SOURCES:
        CASES[mode+"_"+source+"_shared_donor"]=dict(mode=mode,source=source,query="shared",donor=True)
SPEC=dict(protocol="V29B frozen cross-modal explanation retrieval",cases=CASES,reference=BASE,
          checkpoints=lock.CHOICES,split="original Valid",n=229,groups=10,
          donor="group-sorted cyclic shift by floor(n/2); same donor for both explanations",
          positions="source and target positions follow original wrapper; anchored retrieval raw residual uses target positions",
          shared="V25 exact normalized tail mean, summary unchanged",original_test_access=False)
LIMITS=[
 "Frozen interventions on Shared+PBR weights, not retrained alternatives or performance promotion.",
 "Valid used to select the reference checkpoints and in previous research; exploratory only.",
 "Crossed explanation tensors originate from their own modality-specific encoders; switching inputs changes distributions and coordinate roles.",
 "Retrieval changes both Q/KV direction and residual domain. Anchored retrieval isolates residual choice under fixed retrieval direction, but changes representation scale too.",
 "Shared/independent contrast at frozen weights does not establish training-time effect.",
 "No frame-level localization or exact physical time alignment is measured.",
 "Donor replacement changes explanation identity and content together. It is not a clean semantic correctness intervention.",
 "Bootstrap conditional on the three fixed seeds and ten videos. Multiple contrasts are exploratory, not adjusted.",
 "No model training, Test access, checkpoint selection, or automatic advancement."
]

def require(ok,msg):
    if not bool(ok): raise RuntimeError(msg)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,d): v.atomic(p,d)

def check():
    require(subprocess.check_output(["git","hash-object",str(ROOT/"TEXT_eval_v281.py")],text=True).strip()==HELPER_BLOB,"V28.1 helper changed")
    require(sha(V29A)==V29A_SHA,"V29A report changed")
    r=v.read(V29A)
    require(r["status"]=="complete" and r["original_test_release"] is False and r["v28_pins"]==lock.PINS,"V29A binding")
    return lock.check()

def align(block,raw,clue,mode):
    if mode=="eaca":
        return block(source_x=clue,target_x=raw)
    if mode=="retrieval":
        return block(source_x=raw,target_x=clue)
    require(mode=="anchored_retrieval","Unknown alignment")
    require(block.token_len is None and len(block.CrossTransformerEncoder.layers)==1 and not block.training,"Unexpected alignment wrapper")
    # Same input positions, Q/K/V and attention as retrieval, but replace its
    # first residual only. FFN residual is unchanged. v25.patch handles Q.
    src=block.dropout(raw+block.pos_embedding_s[:,:raw.shape[1]])
    tgt=block.dropout(clue+block.pos_embedding_t[:,:clue.shape[1]])
    residual=block.dropout(raw+block.pos_embedding_t[:,:raw.shape[1]])
    attn,ff=block.CrossTransformerEncoder.layers[0]
    z=attn(tgt,src,src)+residual
    return ff(z)+z

@contextmanager
def patch(model,case):
    old=model.forward
    had="forward" in model.__dict__
    def forward(self,text,audio,visual,audio_clue,visual_clue):
        self.last_gate_stats=None
        text=self.proj_t(self.proj_t0(self.bertmodel(text)))
        a=self.proj_a_feat(self.proj_a0(audio))
        b=self.proj_v_feat(self.proj_v0(visual))
        ea=self.proj_a_clue(self.proj_a_clue0(self.bertmodel(audio_clue)))
        ev=self.proj_v_clue(self.proj_v_clue0(self.bertmodel(visual_clue)))
        sa=ev if case["source"] in ("cross","audio_cross") else ea
        sv=ea if case["source"] in ("cross","visual_cross") else ev
        ca=align(self.corss_fusion_audio,a,sa,case["mode"])
        cv=align(self.corss_fusion_visual,b,sv,case["mode"])
        av=self.cross_align_a_v(ca,cv)
        z=self.text_router_moe_trans(text,torch.cat((text,av),dim=1))
        return self.cls_head(z[:,0,:],z[:,51,:],z[:,102,:])
    model.forward=MethodType(forward,model)
    try:
        with v.v25.patch(model,"shared" if case["query"]=="shared" else "base"):
            yield
    finally:
        if had: model.forward=old
        else: del model.forward

def crossperm(g):
    ix=np.argsort(g,kind="stable")
    p=np.empty(len(g),dtype=np.int64)
    p[ix]=np.roll(ix,len(ix)//2)
    require(np.array_equal(np.sort(p),np.arange(len(g))) and np.all(g[p]!=g),"Invalid donor permutation")
    return p

def self_test():
    torch.manual_seed(290018)
    def block():
        return CrossTransformer(source_num_frames=51,tgt_num_frames=51,token_len=None,dim=128,depth=1,heads=8,mlp_dim=128,dropout=0.,emb_dropout=0.).eval()
    model=SimpleNamespace(corss_fusion_audio=block(),corss_fusion_visual=block())
    a=torch.randn(2,51,128); e=torch.randn_like(a); b=model.corss_fusion_audio
    with torch.no_grad():
        for query in ("base","shared"):
            with v.v25.patch(model,query):
                require(torch.equal(align(b,a,e,"eaca"),b(source_x=e,target_x=a)),"EACA parity")
                require(torch.equal(align(b,a,e,"retrieval"),b(source_x=a,target_x=e)),"Retrieval parity")
                require(torch.equal(align(b,a,a,"anchored_retrieval"),align(b,a,a,"retrieval")),"Equal input residual parity")
                src=a+b.pos_embedding_s; tgt=e+b.pos_embedding_t; residual=a+b.pos_embedding_t
                attn,ff=b.CrossTransformerEncoder.layers[0]
                z=attn(tgt,src,src)+residual
                require(torch.equal(align(b,a,e,"anchored_retrieval"),ff(z)+z),"Anchored residual equation")
    g=np.repeat(np.arange(10),4).astype(str); crossperm(g)
    require(len(CASES)==20,"Case count")
    print("V29B_CPU_SELF_TEST_PASS",flush=True)

def worker(j,gpu):
    l=check(); d=OUT/"jobs"/j
    require(d.is_dir() and not (d/"report.json").exists(),"Invalid job output")
    ma,model,state,replay=lock.prepare_model(l,j,gpu)
    _,_,x,y,ids,g,info=v.load_train_valid(ma)
    require(info==l["splits"] and len(y)==229 and len(set(g))==10,"Valid partition binding")
    require(model.alignment=="reverse" and not model.training,"Expected frozen reverse EACA")
    with v.v25.patch(model,"shared"):
        native_m,native=v.evaluate(model,x,y,ma)
    require(native_m==replay["metrics"],"Native metrics differ")
    p=crossperm(g); donor=dict(x)
    for k in ("audio_clue","visual_clue"): donor[k]=x[k][p]
    predictions={}; metrics={}; diag={}
    for name,case in CASES.items():
        with patch(model,case):
            m,z=v.evaluate(model,donor if case["donor"] else x,y,ma)
        predictions[name]=z; metrics[name]=m
        diff=np.abs(z.astype(float)-native.astype(float))
        diag[name]=dict(mean_abs_change=float(diff.mean()),max_abs_change=float(diff.max()),
                        sign_changes=int(((z>=0)!=(native>=0)).sum()))
        if name==BASE: require(diag[name]["max_abs_change"]==0. and m==native_m,"Patched baseline parity failed")
        print("V29B_CASE",j,name,m["MAE_exact"],diag[name],flush=True)
    with v.v25.patch(model,"shared"):
        restored_m,restored=v.evaluate(model,x,y,ma)
    require(np.array_equal(restored,native) and restored_m==native_m,"Restoration replay failed")
    require(v.det.full_state(model)==state,"Frozen state changed")
    path=d/"valid_predictions.npz"
    np.savez_compressed(path,labels=y.numpy(),ids=ids,groups=g,donor_perm=p,native=native,**predictions)
    atomic(d/"report.json",dict(job=j,checkpoint=lock.CHOICES[j],spec=SPEC,script_sha256=sha(Path(__file__)),
        predictions_sha256=sha(path),fresh_replay=replay,native_metrics=native_m,metrics=metrics,diagnostics=diag,
        baseline_parity=True,restored_replay=True,state_unchanged=True))
    print("V29B_JOB_COMPLETE",j,flush=True)
    del model,x,donor; gc.collect(); torch.cuda.empty_cache()

def abs_err(p,y): return np.abs(p.astype(float)-y.astype(float))

def merge():
    l=check(); arrays={}; rows={}; g=None; ref=None
    for j in JOBS:
        d=OUT/"jobs"/j; r=v.read(d/"report.json"); path=d/"valid_predictions.npz"
        require(r["job"]==j and r["checkpoint"]==lock.CHOICES[j] and r["spec"]==SPEC and r["script_sha256"]==sha(Path(__file__)),"Report binding")
        require(all(r[k] is True for k in ("baseline_parity","restored_replay","state_unchanged")) and r["fresh_replay"]["max_abs"]==0.,"Replay binding")
        require(sha(path)==r["predictions_sha256"],"Prediction hash")
        with np.load(path,allow_pickle=False) as f: z={k:f[k] for k in f.files}
        s=l["splits"]["valid"]
        require(z["ids"].tolist()==s["ids"] and z["groups"].tolist()==s["groups"] and v.det.array_hash(z["labels"])==s["labels_sha256"],"Partition changed")
        require(np.array_equal(z["donor_perm"],crossperm(z["groups"])) and np.array_equal(z["native"],z[BASE]),"Parity or donor changed")
        if ref is None: ref=z
        else: v.dual.paired(ref,z)
        g=z["groups"]; arrays[j]=z; rows[j]=r
        for name in CASES: require(v.v15.both_metrics(z[name],z["labels"])==r["metrics"][name],"Metrics changed")
    def compare(a,b):
        ds=[]; cc=[]
        for j,z in arrays.items():
            x=dict(pred=z[a],labels=z["labels"],ids=z["ids"],groups=g)
            y=dict(x,pred=z[b])
            ds.append(abs_err(x["pred"],x["labels"])-abs_err(y["pred"],y["labels"]))
            cc.append(v.dual.contrast(x,y))
        return v.aggregate.aggregate(ds,cc,g)
    stats={}
    for name in CASES:
        mm=[rows[j]["metrics"][name] for j in JOBS]
        stats[name]=dict(metrics={k:dict(mean=float(np.mean([m[k] for m in mm])),sd=float(np.std([m[k] for m in mm],ddof=1))) for k in mm[0]},
                         vs_reference=compare(BASE,name),
                         by_seed={j:rows[j]["metrics"][name] for j in JOBS},
                         diagnostics={k:float(np.mean([rows[j]["diagnostics"][name][k] for j in JOBS])) for k in rows[JOBS[0]]["diagnostics"][name]})
    contrasts={}
    for mode in MODES:
        for q in QUERIES:
            a=mode+"_own_"+q; b=mode+"_cross_"+q
            contrasts[b+"_vs_"+a]=compare(a,b)
        for src in SOURCES:
            a=mode+"_"+src+"_shared"; b=mode+"_"+src+"_independent"
            contrasts[b+"_vs_"+a]=compare(a,b)
            contrasts[a+"_vs_donor"]=compare(a+"_donor",a)
    for src in SOURCES:
        for q in QUERIES:
            a="retrieval_"+src+"_"+q; b="anchored_retrieval_"+src+"_"+q
            contrasts[b+"_vs_"+a]=compare(a,b)
    atomic(OUT/"report.json",dict(status="complete",spec=SPEC,limitations=LIMITS,v28_pins=lock.PINS,
        v29a_report_sha256=V29A_SHA,summary=stats,contrasts=contrasts,original_test_release=False,
        decision="frozen diagnostic only; no promotion or training",
        job_reports={j:sha(OUT/"jobs"/j/"report.json") for j in JOBS}))
    print("V29B_COMPLETE",flush=True)

def pack(p):
    tmp=Path(str(p)+".tmp"); require(not p.exists() and not tmp.exists(),"Archive exists")
    with tarfile.open(tmp,"w:gz") as t:
        for d in (OUT,LOG):
            if d.exists(): t.add(d,arcname=str(d.relative_to(ROOT)),filter=lambda i:None if i.name.endswith((".pth",".tmp")) else i)
    with tarfile.open(tmp,"r:gz") as t:
        if p==ARCHIVE: require(str((OUT/"report.json").relative_to(ROOT)) in t.getnames(),"Archive missing report")
    tmp.rename(p)

def run():
    check(); self_test()
    require(torch.cuda.is_available() and torch.cuda.device_count()==4,"Expected four visible GPUs")
    require(not any(p.exists() for p in (OUT,LOG,ARCHIVE)),"Existing V29B output; preserve it")
    OUT.mkdir(parents=True); LOG.mkdir(parents=True)
    try:
        atomic(OUT/"protocol.json",dict(spec=SPEC,limitations=LIMITS,v28_pins=lock.PINS,v29a_report_sha256=V29A_SHA,script_sha256=sha(Path(__file__))))
        ps=[]
        for gpu,j in enumerate(JOBS,1):
            (OUT/"jobs"/j).mkdir(parents=True); p=LOG/(j+".log")
            with p.open("w") as f:
                proc=subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),"worker","--job",j,"--device",str(gpu)],stdout=f,stderr=subprocess.STDOUT)
            ps.append((proc,p)); print("START V29B",j,"GPU",gpu,flush=True)
        bad=[]
        for proc,p in ps:
            if proc.wait()!=0: bad.append(p)
        for p in bad: print("FAILED",p,"\n"+"\n".join(p.read_text(errors="replace").splitlines()[-40:]),flush=True)
        require(not bad,"STOP_SAFE_V29B_WORKER_FAILED")
        merge(); pack(ARCHIVE); print("V29B_ARCHIVE_CHECK_PASS",ARCHIVE,flush=True)
    except Exception:
        import time
        p=ROOT/("TEXT_v29b_failed_"+time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid())+".tar.gz")
        try: pack(p); print("Failure archive:",p,flush=True)
        except Exception as e: print("Failure archive error:",e,flush=True)
        raise

def main():
    os.chdir(ROOT)
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test"); sub.add_parser("run")
    q=sub.add_parser("worker"); q.add_argument("--job",choices=JOBS,required=True); q.add_argument("--device",type=int,required=True)
    a=p.parse_args()
    if a.mode=="self-test": self_test()
    elif a.mode=="run": run()
    else: worker(a.job,a.device)
if __name__=="__main__": main()

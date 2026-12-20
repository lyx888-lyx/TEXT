"""V47: explicit exploratory full-Train/Valid confirmation of unchanged V46.
No Test access, no automatic release. V46 did NOT pass D/E gate.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[k]="1"
import argparse,csv,gc,hashlib,importlib.util,pickle,subprocess,sys,tarfile,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import TEXT_train_v28 as full
from TEXT_train_v28 import v15,v25,pbr,det,dual,tr,strict,require,read,atomic,sha256,get_scheduler
ROOT=Path(__file__).resolve().parent
HISTORY=ROOT/"audit_outputs/v28_mosi_eaca_full_train"
V46ROOT=ROOT/"audit_outputs/v46_20261220_064117_1742283"
V30ROOT=ROOT/"audit_outputs/v30a_mosi_eaca_pbr_factorial"
V46PIN="59dfdf8798d95d279cb25d0be5a24699b5ca6b2ac863413c4ad0d9f11b2c0434"
HELPER_SHA="39632d7374e1969951ed0d8eb976432602f0ea53b5497b666cd3f248718cdf4d"
HEAD="5a17ae9ed747d1444373bd5d9195d82bb3a0ad14"
PINS={"locked_manifest.json":"6771dac9faf2333ec3713282ae52b62212a809220681187ef97f4349c4f036a8","training_lock.json":"e90a603c2aa733f880d6fd10597006a091f8d69915a0b7b1c4cb9835c77096fc","report.json":"a022892ac842ba6726b0283312dc070677616d6272137a80577ff38fe5feb80a","valid_predictions.npz":"6118528cbef3abfced030effe2b5e1977fe179dc74f0730110ec71713a306665"}
V30PIN="b6c1ec605f5439bf4ed87fd0b50cabf95670b32093eaa2f8612d228bde40ed05"
SEEDS=(18,1111,1112); JOBS=tuple("shared_pbr"+str(s) for s in SEEDS)
METRICS=("MAE_exact","Corr","Mult_acc_7","Mult_acc_5","Has0_acc_2","Has0_F1_score","Non0_acc_2","Non0_F1_score","Has0_F1_standard_weighted","Non0_F1_standard_weighted")
MODES=("base","shared","base_pbr","shared_pbr","v47")
SPEC=dict(protocol="V47 unchanged V46 on original MOSI Train/Valid; explicit exploratory confirmation after D/E gate failed",seed=list(SEEDS),epochs=200,batch_size=64,
    input="exact V46 raw transcript context width 100; first 50 hidden positions; unchanged AV Shared/PBR",loss=pbr.LOSS,pbr_lambda=1.,pbr_cap=.25,
    selection="minimum exact Valid MAE earliest tie, 3 independent seeds",gate=dict(mae_gain_vs_shared_pbr=.003,min_positive_seeds=2,all_other_7_and_standard_f1_nondecrease=True,better_base_all_8=True),
    original_test_access=False,automatic_test_release=False)
LIMITS=["V46 failed its preregistered D/E screen (6/7 checks); this separate exploratory formal Train/Valid run neither revises that decision nor guarantees Test.",
 "Input and optimization unchanged from V46; no new hyperparameter; historical original Valid has already been used for development.",
 "Training/fitting uses only original Train; Valid used for checkpoint selection; Test is not indexed or scored.",
 "Raw context length affects BERT compute and dropout; cannot attribute gains to raw semantics alone. Frozen matched/donor is not a matched re-training experiment.",
 "All three jobs must finish, lock, and replay exactly. New checkpoints require same V46 context construction and hook.",
 "No automated Test release; separate review even if passes."]
def helper():
    f=Path(os.environ["V47_V46_SOURCE"]).resolve()
    require(f.parent==ROOT and sha256(f)==HELPER_SHA,"V46 helper fingerprint")
    spec=importlib.util.spec_from_file_location("_v46_pinned",f); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m
q=helper()
def context():
    require(v15.head()==HEAD,"V28 runtime HEAD")
    q.preserve_check()
    require(sha256(V46ROOT/"report.json")==V46PIN,"V46 report changed")
    rr=read(V46ROOT/"report.json")
    require(sha256(V46ROOT/"locked_manifest.json")==rr["audit"]["manifest_sha256"],"V46 manifest changed")
    require(rr["decision"]=="STOP_SAFE_V46_SCREEN_FAILED" and not rr["screen"]["passed"] and sum(rr["screen"]["checks"].values())==6,"V46 outcome")
    for n,h in PINS.items():require(sha256(HISTORY/n)==h,"V28 pin "+n)
    require(sha256(V30ROOT/"report.json")==V30PIN,"V30A report changed")
    require(sha256(V30ROOT/"valid_predictions.npz")==read(V30ROOT/"report.json")["valid_predictions_sha256"],"V30A predictions changed")
    return full.get_lock(HISTORY)
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def catalog(l):
    from transformers import BertTokenizer
    require(sha256(l["data"])==v15.DATA_SHA,"Data fingerprint")
    with open(l["data"],"rb") as f: d=pickle.load(f)
    tok=BertTokenizer.from_pretrained(l["bert_path"],local_files_only=True)
    def normalize(x):
        if isinstance(x,str):return x
        if isinstance(x,bytes):return x.decode("utf-8")
        if isinstance(x,(tuple,list,np.ndarray)) and all(isinstance(t,str) for t in x):return " ".join(x)
        raise RuntimeError("Unsupported raw_text format: "+str(type(x)))
    r={};meta={}
    for split in ("train","valid"):
        z=d[split]; ids=np.asarray([str(i) for i in z["id"]]); native=q.clip50(z["text_residual_bert"]); stored=q.clip50(z["text_bert"])
        texts=[normalize(x) for x in z["raw_text"]]
        require(len(texts)==len(ids)==l["splits"][split]["n"] and ids.tolist()==l["splits"][split]["ids"],"Split IDs")
        enc=tok(texts,max_length=50,padding="max_length",truncation=True,return_tensors="np")
        raw=np.stack([enc[k] for k in ("input_ids","attention_mask","token_type_ids")],1).astype(np.float32)
        pair=q.combined(native,raw,tok.cls_token_id,tok.sep_token_id,tok.pad_token_id)
        def active(a,i):return tuple(a[i,0,a[i,1]>0].tolist())
        meta[split]=dict(total=len(ids),raw_stored_active_equal=sum(active(raw,i)==active(stored,i) for i in range(len(ids))),
            raw_residual_active_equal=sum(active(raw,i)==active(native,i) for i in range(len(ids))),raw_payload_nonempty=int((raw[:,1].sum(1)>2).sum()),
            raw_fifty_slots=int((raw[:,1].sum(1)==50).sum()),raw_sha256=digest(raw),combined_sha256=digest(pair),native_sha256=digest(native))
        r[split]=(native,pair)
    require(meta["train"]==read(V46ROOT/"locked_manifest.json")["text_catalog"],"Exact V46 Train input changed")
    require(meta["valid"]["raw_stored_active_equal"]==meta["valid"]["total"] and meta["valid"]["raw_payload_nonempty"]>0,"Valid transcript provenance")
    return r,meta
def manifest():
    l=context();_,meta=catalog(l)
    return dict(spec=SPEC,limitations=LIMITS,script_sha256=sha256(__file__),helper_sha256=HELPER_SHA,v46_report_sha256=V46PIN,v28_pins=PINS,v30a_report_sha256=V30PIN,text_catalog=meta,head=HEAD)
def lock():
    m=read(OUT/"locked_manifest.json");require(m["spec"]==SPEC and m["script_sha256"]==sha256(__file__) and m["helper_sha256"]==HELPER_SHA,"Manifest binding")
    return m
def setup(j,g):
    l=context();ma,env,data=full.setup(l,j,g);x,y,v,vy,vi,vg,info=data
    cat,meta=catalog(l);require(meta==lock()["text_catalog"],"Catalog changed")
    require(np.array_equal(x["text"].numpy(),cat["train"][0]) and np.array_equal(v["text"].numpy(),cat["valid"][0]),"Original slots mismatch")
    return l,ma,env,x,y,v,vy,vi,vg,dict(x,text=torch.from_numpy(cat["train"][1])),dict(v,text=torch.from_numpy(cat["valid"][1]))
def native_replay(j,ma,l,v,vy):
    r,h,z=full.verify(HISTORY,l,j); b=r["best"]["mae"];model,opt,_=full.build(l,j,ma);del opt
    ck=torch.load(HISTORY/"jobs"/j/"mae.pth",map_location="cpu")
    require(ck["config"]==r["config"] and ck["epoch"]==b["epoch"],"Native checkpoint")
    model.load_state_dict(ck["state_dict"],strict=True);del ck
    with v25.patch(model,"shared"): _,p=full.evaluate(model,v,vy,ma)
    require(np.array_equal(p,z["pred"][b["epoch"]-1]) and det.full_state(model)==h[b["epoch"]-1]["full_state"],"Native Valid replay failed")
    del model;gc.collect();torch.cuda.empty_cache()
    return b["epoch"]
def smoke(j,g):
    l,ma,env,x,y,v,vy,vi,vg,x1,v1=setup(j,g); e=native_replay(j,ma,l,v,vy)
    model,opt,init=full.build(l,j,ma);model.train()
    ix=np.random.default_rng(ma.seed+100001).permutation(len(y))[:ma.batch_size];b,target=tr.make_batch(x1,y,ix,ma.device_obj)
    with q.contextual(model):
        opt.zero_grad(set_to_none=True);p=model(**b).reshape(-1);loss,_,_=pbr.objective(p,target);require(torch.isfinite(loss),"Smoke loss");loss.backward()
        for lin in (model.proj_t0,model.corss_fusion_audio.CrossTransformerEncoder.layers[0][0].fn.to_q,model.corss_fusion_visual.CrossTransformerEncoder.layers[0][0].fn.to_q):
            grad=lin.weight.grad;require(grad is not None and torch.isfinite(grad).all() and grad.abs().sum()>0,"Smoke gradient")
        opt.step(); met,pp=full.evaluate(model,v1,vy,ma)
    atomic(OUT/"smoke"/(j+".json"),dict(status="pass",manifest_sha256=sha256(OUT/"locked_manifest.json"),native_epoch=e,native_max_abs=0.,loss=float(loss.detach()),initial=init,metrics=met))
    print("V47_GPU_SMOKE_PASS",j,flush=True)
def train(j,g):
    sm=read(OUT/"smoke"/(j+".json"));require(sm["status"]=="pass" and sm["manifest_sha256"]==sha256(OUT/"locked_manifest.json"),"Smoke binding")
    l,ma,env,x,y,v,vy,vi,vg,x1,v1=setup(j,g);del x,v
    model,opt,init=full.build(l,j,ma);require(init==sm["initial"],"Initial mismatch");sch=get_scheduler(opt,SimpleNamespace(n_epochs=200))
    d=OUT/"jobs"/j;d.mkdir(exist_ok=False)
    cfg=dict(job=j,seed=ma.seed,spec=SPEC,manifest_sha256=sha256(OUT/"locked_manifest.json"),group_params=init["group_params"])
    for k,z in (("config",cfg),("initial",init),("environment",env)):atomic(d/(k+".json"),z)
    best=None;preds=[]
    with q.contextual(model):
        for e in range(1,201):
            bl,ol=v15.check_lr(opt,"v34a");loss,mse,pen=pbr.train_epoch(model,opt,x1,y,ma,e);m,p=full.evaluate(model,v1,vy,ma);preds.append(p.copy())
            det.append(d/"history.jsonl",dict(epoch=e,bert_lr=bl,other_lr=ol,train_loss=loss,train_mse=mse,train_pbr=pen,metrics=m,valid_sha256=det.array_hash(p),full_state=det.full_state(model),rng=det.rng_state(ma.device_obj)))
            if best is None or m["MAE_exact"]<best["criterion"]:
                best=dict(epoch=e,criterion=m["MAE_exact"],metrics=m);tr.atomic_checkpoint(d/"mae.pth",model,e,m,cfg)
            sch.step();atomic(d/"progress.json",dict(completed_epochs=e,best=best))
            print("V47_EPOCH",j,e,m["MAE_exact"],m["Has0_acc_2"],m["Non0_acc_2"],"best",best["epoch"],flush=True)
    np.savez_compressed(d/"valid_epochs.npz",pred=np.stack(preds),labels=vy.numpy(),ids=vi,groups=vg)
    best["checkpoint_sha256"]=sha256(d/"mae.pth")
    atomic(d/"training_report.json",dict(status="complete",config=cfg,best={"mae":best},files={n:sha256(d/n) for n in ("config.json","initial.json","environment.json","history.jsonl","valid_epochs.npz","progress.json")}))
    print("V47_TRAIN_COMPLETE",j,flush=True)
def verify(j,l):
    d=OUT/"jobs"/j;r=read(d/"training_report.json");cfg=read(d/"config.json")
    require(r["status"]=="complete" and cfg==r["config"] and cfg["job"]==j and cfg["spec"]==SPEC and cfg["manifest_sha256"]==sha256(OUT/"locked_manifest.json"),"Report binding")
    require(set(r["files"])=={"config.json","initial.json","environment.json","history.jsonl","valid_epochs.npz","progress.json"} and all(sha256(d/n)==h for n,h in r["files"].items()),"Artifact changed")
    ref=HISTORY/"jobs"/j;require(read(d/"initial.json")==read(ref/"initial.json"),"Init changed")
    env=read(d/"environment.json");benv=read(ref/"environment.json");require(all(env[k]==benv[k] for k in strict.ENV_KEYS),"Environment changed")
    z=dual.load_npz(d/"valid_epochs.npz");h=det.lines(d/"history.jsonl");bh=det.lines(ref/"history.jsonl")
    require(len(h)==len(bh)==200 and z["pred"].shape==(200,229),"Incomplete training")
    for e,(row,old,p) in enumerate(zip(h,bh,z["pred"]),1):
        require(row["epoch"]==e and all(row[k]==old[k] for k in ("epoch","bert_lr","other_lr")) and abs(row["train_loss"]-row["train_mse"]-row["train_pbr"])<1e-5,"Schedule/loss")
        full.bind(dict(z,pred=p),l["splits"]["valid"])
        require(det.array_hash(p)==row["valid_sha256"] and v15.both_metrics(p,z["labels"])==row["metrics"],"Valid metrics")
    b=r["best"]["mae"];e=int(np.argmin([a["metrics"]["MAE_exact"] for a in h]))+1
    require(b["epoch"]==e and b["criterion"]==h[e-1]["metrics"]["MAE_exact"] and b["metrics"]==h[e-1]["metrics"] and sha256(d/"mae.pth")==b["checkpoint_sha256"],"Best binding")
    require(read(d/"progress.json")==dict(completed_epochs=200,best={k:b[k] for k in ("epoch","criterion","metrics")}),"Progress")
    return r,h,z
def locked():
    t=read(OUT/"training_lock.json");require(t["manifest_sha256"]==sha256(OUT/"locked_manifest.json") and set(t["reports"])==set(JOBS) and all(sha256(OUT/"jobs"/j/"training_report.json")==h for j,h in t["reports"].items()),"Lock changed")
def replay(j,g):
    locked();l,ma,env,x,y,v,vy,vi,vg,x1,v1=setup(j,g);r,h,z=verify(j,l);b=r["best"]["mae"];d=OUT/"jobs"/j
    model,opt,_=full.build(l,j,ma);del opt
    ck=torch.load(d/"mae.pth",map_location="cpu");require(ck["config"]==r["config"] and ck["epoch"]==b["epoch"] and ck["metrics"]==b["metrics"],"Candidate checkpoint")
    model.load_state_dict(ck["state_dict"],strict=True);del ck
    with q.contextual(model): m,p=full.evaluate(model,v1,vy,ma)
    require(np.array_equal(p,z["pred"][b["epoch"]-1]) and m==b["metrics"] and det.full_state(model)==h[b["epoch"]-1]["full_state"],"V47 exact replay failed")
    atomic(d/"replay.json",dict(job=j,choice=b,max_abs=0.,state_unchanged=True,lock_sha256=sha256(OUT/"training_lock.json")))
    print("V47_REPLAY_PASS",j,flush=True)
def mean(a):return {k:float(np.mean([r[k] for r in a])) for k in METRICS}
def gain(a,b):return {k:(a[k]-b[k] if k=="MAE_exact" else b[k]-a[k]) for k in METRICS}
def csvwrite(p,rows):
    with p.open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def merge():
    l=context();locked();z=dual.load_npz(V30ROOT/"valid_predictions.npz");hist=dual.load_npz(HISTORY/"valid_predictions.npz")
    dual.paired(z,hist);y=z["labels"];g=z["groups"];rows=[];m={};p={};epochs={};replays={}
    for j,s in zip(JOBS,SEEDS):
        r,h,a=verify(j,l);b=r["best"]["mae"];d=OUT/"jobs"/j;rep=read(d/"replay.json")
        require(rep["job"]==j and rep["choice"]==b and rep["max_abs"]==0. and rep["state_unchanged"] and rep["lock_sha256"]==sha256(OUT/"training_lock.json"),"Replay binding")
        replays[j]=sha256(d/"replay.json");dual.paired(z,a);p["v47",s]=a["pred"][b["epoch"]-1];epochs["v47",s]=b["epoch"]
        for k in MODES[:-1]:
            key=k+"_"+str(s)+"_mae";p[k,s]=z[key]
            if k!="base_pbr":require(np.array_equal(p[k,s],hist[key]),"V28/V30A baseline differs")
        for k in MODES:
            raw=v15.both_metrics(p[k,s],y);m[k,s]={n:raw[n] for n in METRICS}
            rows.append(dict(split="valid",fold="original_valid",seed=s,variant=k,epoch=epochs.get((k,s),""),**m[k,s]))
    means={k:mean([m[k,s] for s in SEEDS]) for k in MODES};ms=[dict(split="valid",fold="original_valid",variant=k,**means[k]) for k in MODES]
    a=gain(means["shared_pbr"],means["v47"]);b=gain(means["base"],means["v47"])
    checks=dict(mae_gain=a["MAE_exact"]>=.003,positive_seeds=sum(gain(m["shared_pbr",s],m["v47",s])["MAE_exact"]>0 for s in SEEDS)>=2,
        other_seven_and_standard_f1_nondecrease=all(a[k]>=-1e-12 for k in METRICS[1:]),better_base_all_8=all(b[k]>0 for k in METRICS[:8]))
    def diagnostic(k):
        base=np.stack([p["shared_pbr",s] for s in SEEDS]).astype(float);cand=np.stack([p[k,s] for s in SEEDS]).astype(float)
        err=abs(base-y)-abs(cand-y); nz=y!=0;w=((base>0)!=(y>0))&nz;w2=((cand>0)!=(y>0))&nz
        return dict(mae_gain_by_strength={n:float(err[:,ok].mean()) if ok.any() else None for n,ok in (("neutral",y==0),("weak",(abs(y)<=1)&nz),("mid",(abs(y)>1)&(abs(y)<=2)),("strong",abs(y)>2),("negative",y<0),("positive",y>0))},old_wrong=w.sum(1).tolist(),new_wrong=w2.sum(1).tolist(),fixed=(w&~w2).sum(1).tolist(),introduced=(~w&w2).sum(1).tolist(),old_all_wrong=int(w.all(0).sum()),new_all_wrong=int(w2.all(0).sum()))
    csvwrite(OUT/"comparison_per_seed.csv",rows);csvwrite(OUT/"comparison_mean.csv",ms)
    np.savez_compressed(OUT/"valid_predictions.npz",ids=z["ids"],groups=g,labels=y,**{k+"_"+str(s)+"_mae":v for (k,s),v in p.items()})
    decision="V47_VALID_SCREEN_PASS" if all(checks.values()) else "STOP_SAFE_V47_VALID_SCREEN_FAILED"
    atomic(OUT/"report.json",dict(status="complete",decision=decision,spec=SPEC,limitations=LIMITS,manifest_sha256=sha256(OUT/"locked_manifest.json"),training_lock_sha256=sha256(OUT/"training_lock.json"),replays=replays,screen=dict(passed=all(checks.values()),checks=checks,valid_mean_gain=a,valid_vs_base_gain=b),diagnostic=diagnostic("v47"),comparison_sha256={n:sha256(OUT/n) for n in ("comparison_per_seed.csv","comparison_mean.csv","valid_predictions.npz")},original_test_release=False))
    print(decision,checks,a,flush=True)
def locations(tag):
    global OUT,LOG,ARCHIVE,TAG
    require(tag.isascii() and tag.replace("_","").isalnum(),"Run tag");TAG=tag
    OUT=ROOT/"audit_outputs"/("v47_"+tag);LOG=ROOT/"audit_logs"/("v47_"+tag);ARCHIVE=ROOT/("TEXT_v47_"+tag+"_results.tar.gz")
def phase(stage,gpus):
    for i in range(0,len(JOBS),len(gpus)):
        procs=[]
        for j,g in zip(JOBS[i:i+len(gpus)],gpus):
            path=LOG/(stage+"_"+j+".log")
            with path.open("w") as f:p=subprocess.Popen([sys.executable,"-u",__file__,stage,"--tag",TAG,"--job",j,"--device",str(g)],stdout=f,stderr=subprocess.STDOUT)
            procs.append((p,path));print("START",stage,j,"GPU",g,flush=True)
        failed=[path for p,path in procs if p.wait()!=0]
        for path in failed:print("FAILED",path,"\n"+"\n".join(path.read_text(errors="replace").splitlines()[-30:]),flush=True)
        require(not failed,"V47 phase failed "+stage)
def pack(p):
    require(not p.exists(),"Archive exists")
    temp=p.with_name(p.name+".tmp")
    with tarfile.open(temp,"w:gz") as t:
        for d in (OUT,LOG):t.add(d,arcname=str(d.relative_to(ROOT)),filter=lambda f:None if f.name.endswith((".pth",".tmp")) else f)
        t.add(__file__,arcname=Path(__file__).name)
    temp.rename(p)
def run(gpus):
    require(torch.cuda.is_available() and gpus and len(set(gpus))==len(gpus) and all(0<=i<torch.cuda.device_count() for i in gpus),"GPU list")
    m=manifest();require(not OUT.exists() and not LOG.exists() and not ARCHIVE.exists(),"Run already exists")
    OUT.mkdir(parents=True);(OUT/"jobs").mkdir();(OUT/"smoke").mkdir();LOG.mkdir(parents=True)
    print("V47_RUN",OUT,"RESULT",ARCHIVE,flush=True)
    try:
        atomic(OUT/"locked_manifest.json",m);phase("smoke",gpus);phase("train",gpus)
        l=context()
        for j in JOBS:verify(j,l)
        atomic(OUT/"training_lock.json",dict(manifest_sha256=sha256(OUT/"locked_manifest.json"),reports={j:sha256(OUT/"jobs"/j/"training_report.json") for j in JOBS}))
        phase("replay",gpus);merge();require(lock()==manifest(),"Final context changed");pack(ARCHIVE);print("V47_ARCHIVE",ARCHIVE,flush=True)
    except Exception:
        p=ARCHIVE.with_name(ARCHIVE.name[:-7]+"_failed.tar.gz")
        try:pack(p);print("V47_FAILURE_ARCHIVE",p,flush=True)
        except Exception as e:print("Archive failure",e,flush=True)
        raise
def main():
    os.chdir(ROOT);p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="mode",required=True);sub.add_parser("preflight")
    a=sub.add_parser("run");a.add_argument("--gpus",default="1,2,3");a.add_argument("--tag",default=time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid()))
    for mode in ("smoke","train","replay"):
        a=sub.add_parser(mode);a.add_argument("--tag",required=True);a.add_argument("--job",choices=JOBS,required=True);a.add_argument("--device",type=int,required=True)
    a=p.parse_args()
    if a.mode=="preflight":
        q.self_test();m=manifest();print("V47_PREFLIGHT_PASS",m["text_catalog"],flush=True)
    else:
        locations(a.tag)
        if a.mode=="run":run([int(i) for i in a.gpus.split(",")])
        else:{"smoke":smoke,"train":train,"replay":replay}[a.mode](a.job,a.device)
if __name__=="__main__":main()

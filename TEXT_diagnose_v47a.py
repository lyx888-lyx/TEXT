"""Read-only frozen checkpoint attribution for V47 on original Valid. No Test or training."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[k]="1"
import argparse,hashlib,importlib.util,json,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
V47ROOT=ROOT/"audit_outputs/v47_20261220_090348_1744525"
V47REPORT_SHA="414b9bd7553e60655233d709eb62f4e43f77d2204b13c3d59bdd61b7f39d4623"
V47CODE_SHA="a7bf1b55d519fed80ec330da0a3370fdcbed127e1acd852a48c71ad6761c898d"
SEEDS=(18,1111,1112);ARMS=("orig50","masked","matched","donor");TYPES=("v28","v47")
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def require(x,m):
    if not x:raise RuntimeError(m)
def write(p,x):
    p=Path(p);tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(x,indent=2));tmp.rename(p)
def helper():
    p=Path(os.environ["V47A_SOURCE"]).resolve()
    require(p.parent==ROOT and sha(p)==V47CODE_SHA,"V47 helper fingerprint")
    spec=importlib.util.spec_from_file_location("_v47_frozen",p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.OUT=V47ROOT
    require(sha(V47ROOT/"report.json")==V47REPORT_SHA,"V47 report hash")
    r=read(V47ROOT/"report.json")
    require(r["decision"]=="STOP_SAFE_V47_VALID_SCREEN_FAILED" and not r["original_test_release"],"V47 decision")
    require(all(sha(V47ROOT/n)==h for n,h in r["comparison_sha256"].items()),"V47 artifact changed")
    require(sha(V47ROOT/"locked_manifest.json")==r["manifest_sha256"] and sha(V47ROOT/"training_lock.json")==r["training_lock_sha256"],"V47 lock changed")
    m.lock();m.locked()
    return m
def frozen(m,seed,gpu,out):
    j="shared_pbr"+str(seed)
    l,ma,env,x,y,v,vy,vi,vg,x1,v1=m.setup(j,gpu);del x,y,x1
    q=m.q;full=m.full;det=m.det;torch.cuda.set_device(ma.device_obj)
    perm=q.cross_video(vg);masked=v1["text"].clone();masked[:,1,50:]=0
    donor=v1["text"].clone();donor[:,:,51:]=v1["text"][perm,:,51:]
    require(torch.equal(masked[:,:,:50],v["text"]) and torch.equal(donor[:,:,:51],v1["text"][:,:,:51]),"Native slots changed")
    inputs={"orig50":v,"matched":v1,"masked":dict(v1,text=masked),"donor":dict(v1,text=donor)}
    ar={"ids":vi,"groups":vg,"labels":vy.numpy(),"donor_perm":perm}
    info={}
    for typ in TYPES:
        if typ=="v28":r,h,z=full.verify(m.HISTORY,l,j);d=m.HISTORY/"jobs"/j
        else:r,h,z=m.verify(j,l);d=V47ROOT/"jobs"/j
        b=r["best"]["mae"];m.dual.paired(z,ar)
        model,opt,_=full.build(l,j,ma);del opt
        ck=torch.load(d/"mae.pth",map_location="cpu")
        require(sha(d/"mae.pth")==b["checkpoint_sha256"] and ck["epoch"]==b["epoch"] and ck["config"]==r["config"],"Checkpoint binding")
        model.load_state_dict(ck["state_dict"],strict=True);del ck
        state=det.full_state(model);require(state==h[b["epoch"]-1]["full_state"],"Native state")
        info[typ]={"epoch":b["epoch"],"checkpoint_sha256":b["checkpoint_sha256"],"metrics":{}}
        for arm in ARMS:
            with (m.v25.patch(model,"shared") if arm=="orig50" else q.contextual(model)):
                metrics,p=full.evaluate(model,inputs[arm],vy,ma)
            require(np.isfinite(p).all() and det.full_state(model)==state,"Non-finite or weights changed")
            if (typ,arm) in (("v28","orig50"),("v47","matched")):
                require(np.array_equal(p,z["pred"][b["epoch"]-1]) and metrics==b["metrics"],"Strict native replay failed")
            ar[typ+"_"+arm]=p;info[typ]["metrics"][arm]=metrics
        del model;torch.cuda.empty_cache()
    path=out/("seed"+str(seed)+".npz");require(not path.exists(),"Existing output");np.savez_compressed(path,**ar)
    write(path.with_suffix(".json"),dict(seed=seed,native_max_abs=0.,state_unchanged=True,arrays_sha256=sha(path),results=info))
    print("V47A_NATIVE_REPLAY_PASS",seed,flush=True)
def analyze(out):
    zs=[];meta=[]
    for seed in SEEDS:
        path=out/("seed"+str(seed)+".npz");z=dict(np.load(path,allow_pickle=False));j=read(path.with_suffix(".json"));require(sha(path)==j["arrays_sha256"] and j["native_max_abs"]==0 and j["state_unchanged"],"Artifact changed")
        if zs:require(all(np.array_equal(z[k],zs[0][k]) for k in ("ids","groups","labels","donor_perm")),"Pair mismatch")
        require(np.all(z["groups"]!=z["groups"][z["donor_perm"]]),"Donor mismatch")
        zs.append(z);meta.append(j)
    y=zs[0]["labels"].reshape(-1).astype(float);g=zs[0]["groups"];n=len(y);nz=y!=0
    masks={"neutral":y==0,"weak":nz&(abs(y)<=1),"mid":(abs(y)>1)&(abs(y)<=2),"strong":abs(y)>2}
    ps={typ+"_"+arm:np.stack([z[typ+"_"+arm].reshape(-1) for z in zs]).astype(float) for typ in TYPES for arm in ARMS}
    def result(k):
        p=ps[k];err=abs(p-y);w=((p>0)!=(y>0))&nz
        return dict(mae=err.mean(1).tolist(),mae_mean=float(err.mean()),non0_wrong=w.sum(1).tolist(),strong_mae=float(err[:,masks["strong"]].mean()),mean_abs_prediction=float(abs(p).mean()))
    def contrast(a,b): # positive = b better than a
        p,q=ps[a],ps[b];gain=abs(p-y)-abs(q-y);w=((p>0)!=(y>0))&nz;w2=((q>0)!=(y>0))&nz
        mag1=abs(abs(p)-abs(y));mag2=abs(abs(q)-abs(y))
        return dict(mae_gain=gain.mean(1).tolist(),mean=float(gain.mean()),groups={k:float(gain[:,mask].mean()) for k,mask in masks.items()},
            magnitude_gain=float((mag1-mag2).mean()),extra_polarity_gain=float(gain.mean()-(mag1-mag2).mean()),changed_sign=int(((p>0)!=(q>0)).sum()),
            fixed=int((w&~w2).sum()),introduced=int((~w&w2).sum()),video_improved=int(sum(gain[:,g==v].mean()>0 for v in np.unique(g))),mean_abs_shift=float(abs(q-p).mean()))
    pairs=(("v28_orig50","v28_masked"),("v28_orig50","v28_matched"),("v28_donor","v28_matched"),("v47_matched","v47_masked"),("v47_matched","v47_orig50"),("v47_donor","v47_matched"),("v28_orig50","v47_matched"),("v28_orig50","v47_orig50"))
    scores={k:result(k) for k in ps};effects={a+" -> "+b:contrast(a,b) for a,b in pairs}
    # fixed bins are descriptive, not used to select deployment policy
    p,q=ps["v28_orig50"],ps["v47_matched"];gain=abs(p-y)-abs(q-y)
    conf={}
    for name,mask in (("abs_p_le_0.5",abs(p)<=.5),("0.5_to_1.5",(abs(p)>.5)&(abs(p)<=1.5)),("gt_1.5",abs(p)>1.5)):
        conf[name]=dict(n=int(mask.sum()),gain=float(gain[mask].mean()) if mask.any() else None)
    data=dict(decision="DIAGNOSTIC_ONLY",original_test_release=False,n=n,counts={k:int(v.sum()) for k,v in masks.items()},scores=scores,contrasts=effects,confidence=conf,metrics_per_seed=meta)
    write(out/"report.json",data)
    print("=== V47A_RESULT_BEGIN ===")
    print("RUN",out,"N",n,"native_replay=3x2 exact","TEST_RELEASE=False")
    print("STRENGTH_COUNTS",data["counts"])
    for k,v in scores.items():print("ARM",k,"MAE",*[round(x,6) for x in v["mae"]],"mean",round(v["mae_mean"],6),"Non0wrong",v["non0_wrong"],"strong_mae",round(v["strong_mae"],6),"mean_abs_p",round(v["mean_abs_prediction"],6))
    for k,v in effects.items():print("GAIN",k,"seeds",*[round(x,6) for x in v["mae_gain"]],"mean",round(v["mean"],6),"strength",*(round(v["groups"][s],6) for s in masks),"mag/extra",round(v["magnitude_gain"],6),round(v["extra_polarity_gain"],6),"fix/new",v["fixed"],v["introduced"],"vid+",v["video_improved"],"shift",round(v["mean_abs_shift"],6))
    print("CONFIDENCE_BINS",json.dumps(conf,separators=(",",":")))
    print("=== V47A_RESULT_END ===")
def main():
    os.chdir(ROOT)
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("run","worker","summary"));p.add_argument("--gpus",default="1,2,3");p.add_argument("--out");p.add_argument("--seed",type=int);p.add_argument("--gpu",type=int)
    a=p.parse_args()
    if a.mode=="summary":analyze(Path(a.out));return
    m=helper()
    if a.mode=="worker":frozen(m,a.seed,a.gpu,Path(a.out));return
    gpus=[int(x) for x in a.gpus.split(",")];require(torch.cuda.is_available() and gpus and len(set(gpus))==len(gpus) and all(0<=g<torch.cuda.device_count() for g in gpus),"GPU list")
    tag=time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid());out=ROOT/"audit_outputs"/("v47a_"+tag);out.mkdir(parents=True,exist_ok=False)
    print("V47A_RUN",out,flush=True)
    for i in range(0,len(SEEDS),len(gpus)):
        jobs=[]
        for s,g in zip(SEEDS[i:i+len(gpus)],gpus):
            log=out/("seed"+str(s)+".log")
            with log.open("w") as f:pr=subprocess.Popen([sys.executable,"-u",__file__,"worker","--out",str(out),"--seed",str(s),"--gpu",str(g)],stdout=f,stderr=subprocess.STDOUT)
            jobs.append((pr,log))
        bad=[l for pr,l in jobs if pr.wait()!=0]
        for l in bad:print("FAILED",l,"\n"+"\n".join(l.read_text(errors="replace").splitlines()[-25:]))
        require(not bad,"Worker failed")
    analyze(out)
if __name__=="__main__":main()

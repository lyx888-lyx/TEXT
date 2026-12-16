"""V28.1: retrospective original MOSI Test evaluation, only locked Shared+PBR MAE checkpoints.
Keep V28 training HEAD. No new training, no Has0 checkpoint or alternative model Test score.
"""
import argparse, csv, gc, os, shutil, subprocess, sys, tarfile
from pathlib import Path
import numpy as np
import torch
import TEXT_train_v28 as v
import TEXT_train_v172 as source
import TEXT_train_v18 as fair
import TEXT_test_v3 as test

require,read,atomic,sha256=v.require,v.read,v.atomic,v.sha256
ROOT=Path(__file__).resolve().parent
TRAIN=ROOT/"audit_outputs/v28_mosi_eaca_full_train"
OUT=ROOT/"audit_outputs/v281_mosi_shared_pbr_locked_test"
LOG=ROOT/"audit_logs/v281"
ARCHIVE=ROOT/"TEXT_v281_mosi_shared_pbr_locked_test_results.tar.gz"
HEAD="5a17ae9ed747d1444373bd5d9195d82bb3a0ad14"
PROTOCOL="V28.1 original MOSI Test; locked Shared+PBR; MAE rule only"
SEEDS=(18,1111,1112)
JOBS={"shared_pbr"+str(s):s for s in SEEDS}
PINS={
 "locked_manifest.json":"6771dac9faf2333ec3713282ae52b62212a809220681187ef97f4349c4f036a8",
 "training_lock.json":"e90a603c2aa733f880d6fd10597006a091f8d69915a0b7b1c4cb9835c77096fc",
 "report.json":"a022892ac842ba6726b0283312dc070677616d6272137a80577ff38fe5feb80a",
 "valid_predictions.npz":"6118528cbef3abfced030effe2b5e1977fe179dc74f0730110ec71713a306665"
}
CHOICES={
 "shared_pbr18":dict(epoch=113,criterion=0.624941736231985,checkpoint_sha256="4cce5950bc0c651670a6130ffaa294b996cf825d191d71ad1721435c85fb6685"),
 "shared_pbr1111":dict(epoch=97,criterion=0.6146325441362035,checkpoint_sha256="21fb9343c6e0bfddabc9022afd498659d73917e6f7836952d9bc3eaa4dde416e"),
 "shared_pbr1112":dict(epoch=108,criterion=0.611627053127799,checkpoint_sha256="caeac21543ee390738e098cd2a57b1fc5e0724fd21496f84215ad16a146d4a4a")
}
LIMITS=[
 "Explicit user authorization after V28 Valid gate; retrospective Test evaluation, not a pristine blind holdout.",
 "Original MOSI Test previously inspected in earlier research; no new claim of independent confirmation.",
 "Only Shared+PBR, all three seeds and the primary minimum Valid MAE rule. No alternative rule or model scoring.",
 "No model updates, no calibration, no Test-based selection. Existing V172 MAE-selected base arrays reused.",
 "Compare exact MAE with paper rounded MAE; other metrics follow repository metric rounding, including its F1 convention.",
 "Paper results are reported values, not matched-seed controls. Paired comparison is against V172 V3.4a.",
 "Conditional video bootstrap fixes the three seeds; it does not capture population seed uncertainty.",
 "All outcomes reported including failure to exceed paper. No MOSEI."
]

def check():
    require(v.v15.head()==HEAD,"Keep original V28 HEAD; do not checkout V28.1 branch")
    require(not subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],text=True).strip(),"Tracked files modified")
    require(os.environ.get("PYTHONHASHSEED")=="18" and os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8","Set launch environment before Python")
    require("CUDA_VISIBLE_DEVICES" not in os.environ,"Unset CUDA_VISIBLE_DEVICES")
    for n,h in PINS.items(): require(sha256(TRAIN/n)==h,"V28 pin changed "+n)
    l=v.get_lock(TRAIN); v.locked(TRAIN); r=read(TRAIN/"report.json")
    require(r["status"]=="complete" and r["protocol"]==v.PROTOCOL and r["git_commit"]==HEAD
       and r["original_test_release"] is False and r["primary_rule"]=="mae"
       and r["manifest_sha256"]==PINS["locked_manifest.json"] and r["training_lock_sha256"]==PINS["training_lock.json"]
       and r["valid_predictions_sha256"]==PINS["valid_predictions.npz"] and r["replays"]==v.replay_hashes(TRAIN)
       and r["screen"]["passed"] is True and r["screen"]["candidate"]=="shared_pbr"
       and r["screen"]["rule"]=="mae" and r["screen"]["thresholds"]==v.GATE
       and all(r["screen"]["candidates"]["shared_pbr"]["checks"].values()),"V28 gate binding failed")
    for j,c in CHOICES.items():
        d=TRAIN/"jobs"/j; b=read(d/"training_report.json")["best"]["mae"]
        require(all(b[k]==x for k,x in c.items()) and sha256(d/"mae.pth")==c["checkpoint_sha256"],"Selected checkpoint changed "+j)
    return l

def prepare_model(l,j,gpu):
    require(j in JOBS,"Unknown job")
    r,h,z=v.verify(TRAIN,l,j); b=r["best"]["mae"]; c=CHOICES[j]; d=TRAIN/"jobs"/j
    require(all(b[k]==x for k,x in c.items()),"Choice changed")
    ma,env,data=v.setup(l,j,gpu); _,_,x,y,ids,g,_=data
    v.dual.paired(dict(ids=ids,groups=g,labels=y.numpy()),z)
    model,opt,_=v.build(l,j,ma); del opt
    ck=torch.load(d/"mae.pth",map_location="cpu")
    require(ck["config"]==r["config"] and ck["epoch"]==b["epoch"] and ck["metrics"]==b["metrics"]
       and ck["epoch_semantics"]=="actual completed epoch","Checkpoint metadata")
    model.load_state_dict(ck["state_dict"],strict=True); del ck
    state=h[b["epoch"]-1]["full_state"]
    require(v.det.full_state(model)==state,"Checkpoint state mismatch")
    model.eval()
    require(sum(p.numel() for p in model.parameters() if p.requires_grad)==v.v15.PARAMS,"Trainability changed")
    with v.v25.patch(model,"shared"):
        m,p=v.evaluate(model,x,y,ma)
    diff=np.abs(p.astype(float)-z["pred"][b["epoch"]-1].astype(float))
    q=dict(job=j,choice=c,manifest_sha256=PINS["locked_manifest.json"],script_sha256=sha256(Path(__file__)),
        max_abs=float(diff.max()),mean_abs=float(diff.mean()),state_equal=v.det.full_state(model)==state,metrics=m)
    print("V281_VALID_REPLAY",j,q,flush=True)
    require(q["max_abs"]==q["mean_abs"]==0. and q["state_equal"] and m==b["metrics"],"Strict Valid replay failed")
    del data,x,y,z
    return ma,model,state,q

def replay_pins():
    pins={}
    for j in JOBS:
        p=OUT/"jobs"/j/"fresh_replay.json"; q=read(p)
        require(q["job"]==j and q["choice"]==CHOICES[j] and q["manifest_sha256"]==PINS["locked_manifest.json"]
            and q["script_sha256"]==sha256(Path(__file__)) and q["max_abs"]==q["mean_abs"]==0.
            and q["state_equal"] is True,"Fresh replay mismatch "+j)
        pins[j]=sha256(p)
    return pins

def release_record():
    return dict(protocol=PROTOCOL,explicit_test_authorization=True,training_head=HEAD,
        script_sha256=sha256(Path(__file__)),v28_pins=PINS,choices=CHOICES,
        primary_rule="mae",fresh_replays=replay_pins(),paper=source.PAPER,limitations=LIMITS)

def check_release():
    require(read(OUT/"release.json")==release_record(),"Test release mismatch")

def worker(stage,j,gpu):
    l=check(); d=OUT/"jobs"/j; gpu=int(gpu)
    require(d.is_dir(),"Missing job directory")
    if stage=="score": check_release()
    ma,model,state,q=prepare_model(l,j,gpu)
    if stage=="replay":
        require(not (d/"fresh_replay.json").exists(),"Replay already exists")
        atomic(d/"fresh_replay.json",q)
        return
    require(stage=="score" and q==read(d/"fresh_replay.json"),"Replay differs from release")
    require(not (d/"test_report.json").exists() and not (d/"mae_test.npz").exists(),"Test output already exists")
    # First access to the new model's Test data, after all three fresh replays.
    x,y,ids,g=test.load_test(ma); info=source.partition_info(y,ids,g)
    require(info["n"]==686 and len(set(g))==31,"Unexpected Test partition")
    for part in l["splits"].values(): source.disjoint(info,part)
    with v.v25.patch(model,"shared"):
        m,p=v.evaluate(model,x,y,ma)
    require(v.det.full_state(model)==state,"Evaluation changed checkpoint")
    ar=dict(pred=p,labels=y.numpy(),ids=ids,groups=g); source.bind(ar,info)
    path=d/"mae_test.npz"; np.savez_compressed(path,**ar)
    atomic(d/"test_report.json",dict(job=j,choice=CHOICES[j],release_sha256=sha256(OUT/"release.json"),
        fresh_replay_sha256=sha256(d/"fresh_replay.json"),test_info=info,metrics=m,
        predictions_sha256=sha256(path),state_equal=True))
    print("V281_TEST_SCORE_COMPLETE",j,flush=True)

def baseline(l,s,info):
    root=Path(l["v172_prior"]); j="base"+str(s); d=root/"jobs"/j
    old=fair.prior(l["prior"],root)
    for name,h in fair.PINS.items(): require(sha256(root/name)==h,"V172 final pin mismatch "+name)
    r,_,_=fair.verify(root,dict(old,prior=l["prior"]),j,archived=True)
    q=read(d/"test_report.json"); b=q["rules"]["mae"]; chosen=r["best"]["mae"]
    require(q["job"]==j and q["lock_sha256"]==fair.PINS["training_lock.json"]
        and q["release_sha256"]==fair.PINS["release.json"] and q["test_info"]==info
        and b["epoch"]==chosen["epoch"] and b["checkpoint_sha256"]==chosen["checkpoint_sha256"]
        and b["max_abs"]==0. and b["prob_max_abs"] is None,"Historical Test binding mismatch")
    p=d/"mae_test.npz"; require(sha256(p)==b["predictions_sha256"],"Historical Test array changed")
    z=v.dual.load_npz(p); source.bind(z,info)
    require(v.v15.both_metrics(z["pred"],z["labels"])==b["metrics"],"Historical Test metrics changed")
    return z,chosen,dict(report_sha256=sha256(d/"test_report.json"),predictions_sha256=sha256(p))

def merge():
    l=check(); check_release()
    require(not (OUT/"report.json").exists(),"Already merged")
    rows=[]; arrays={}; pairs={}; deltas=[]; historical={}; ref=None; test_info=None
    for j,s in JOBS.items():
        d=OUT/"jobs"/j; q=read(d/"test_report.json"); info=q["test_info"]
        require(q["job"]==j and q["choice"]==CHOICES[j] and q["release_sha256"]==sha256(OUT/"release.json")
            and q["fresh_replay_sha256"]==sha256(d/"fresh_replay.json") and q["state_equal"] is True,"Test report binding")
        require(info["n"]==686 and len(set(info["groups"]))==31,"Test size mismatch")
        for part in l["splits"].values(): source.disjoint(info,part)
        if test_info is None: test_info=info
        else: require(test_info==info,"Test partition differs")
        p=d/"mae_test.npz"; require(sha256(p)==q["predictions_sha256"],"Test predictions changed")
        z=v.dual.load_npz(p); source.bind(z,info)
        require(v.v15.both_metrics(z["pred"],z["labels"])==q["metrics"],"Test metrics mismatch")
        b,chosen,h=baseline(l,s,info); historical[str(s)]=h; v.dual.paired(b,z)
        if ref is None: ref=z
        else: v.dual.paired(ref,z)
        for name,ar,c in (("v34a",b,chosen),("shared_pbr",z,CHOICES[j])):
            m=v.v15.both_metrics(ar["pred"],ar["labels"]); pc=source.paper_compare(m)
            rows.append(dict(model=name,seed=s,rule="mae",epoch=c["epoch"],valid_mae=c["criterion"],
                **m,paper_wins=len(pc["strictly_better"]),paper_all_eight=pc["all_eight_better"]))
            arrays[name,s]=ar["pred"]
        pairs[str(s)]=v.dual.contrast(b,z)
        deltas.append(np.abs(b["pred"].astype(float)-b["labels"])-np.abs(z["pred"].astype(float)-z["labels"]))
    stats={}
    for name in ("v34a","shared_pbr"):
        rr=[r for r in rows if r["model"]==name]
        metrics={k:dict(mean=float(np.mean([r[k] for r in rr])),sd=float(np.std([r[k] for r in rr],ddof=1)))
            for k in v.v15.both_metrics(ref["pred"],ref["labels"])}
        stats[name]=dict(metrics=metrics,paper=source.paper_compare({k:x["mean"] for k,x in metrics.items()}))
    paired=v.aggregate.aggregate(deltas,[pairs[str(s)] for s in SEEDS],ref["groups"]); paired["by_seed"]=pairs
    with (OUT/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    np.savez_compressed(OUT/"test_predictions.npz",labels=ref["labels"],ids=ref["ids"],groups=ref["groups"],
        **{m+"_"+str(s):p for (m,s),p in arrays.items()})
    result=dict(status="complete",protocol=PROTOCOL,release_sha256=sha256(OUT/"release.json"),
        v28_pins=PINS,script_sha256=sha256(Path(__file__)),primary_rule="mae",paper=source.PAPER,
        n_test=686,n_test_groups=31,rows=rows,three_seed_stats=stats,paired=paired,historical=historical,
        test_reports={j:sha256(OUT/"jobs"/j/"test_report.json") for j in JOBS},
        test_predictions_sha256=sha256(OUT/"test_predictions.npz"),limitations=LIMITS)
    atomic(OUT/"report.json",result)
    print("V281_PRIMARY",stats,flush=True)
    print("V281_PAPER_ALL_EIGHT_PASS" if stats["shared_pbr"]["paper"]["all_eight_better"] else "V281_PAPER_TARGET_NOT_MET",
        stats["shared_pbr"]["paper"],flush=True)
    print("V281_COMPLETE",flush=True)

def phase(stage):
    ps=[]
    for gpu,j in enumerate(JOBS,1):
        path=LOG/(stage+"_"+j+".log")
        with path.open("w") as f:
            p=subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),stage,"--job",j,"--device",str(gpu)],stdout=f,stderr=subprocess.STDOUT)
        ps.append((p,path)); print("START:",stage,j,"GPU",gpu,flush=True)
    failed=[]
    for p,path in ps:
        if p.wait()!=0: failed.append(path)
    for path in failed: print("FAILED:",path,"\n"+"\n".join(path.read_text(errors="replace").splitlines()[-50:]),flush=True)
    require(not failed,"STOP_SAFE_V281_PHASE_FAILED "+stage)

def pack(path):
    tmp=Path(str(path)+".tmp")
    require(not path.exists() and not tmp.exists(),"Archive path exists")
    with tarfile.open(tmp,"w:gz") as t:
        for d in (OUT,LOG):
            if d.exists(): t.add(d,arcname=str(d.relative_to(ROOT)),filter=lambda i:None if i.name.endswith((".pth",".tmp")) else i)
    with tarfile.open(tmp,"r:gz") as t:
        names=t.getnames()
        if path==ARCHIVE: require(str((OUT/"report.json").relative_to(ROOT)) in names,"Archive missing report")
    tmp.rename(path)

def run(a):
    require(a.release_test,"Explicit --release-test required")
    check()
    require(torch.cuda.is_available() and torch.cuda.device_count()==4,"Expected 4 visible GPUs")
    require(not any(p.exists() for p in (OUT,LOG,ARCHIVE,Path(str(ARCHIVE)+".tmp"))),"V28.1 path exists; do not overwrite")
    OUT.mkdir(parents=True); LOG.mkdir(parents=True)
    try:
        for j in JOBS: (OUT/"jobs"/j).mkdir(parents=True)
        shutil.copyfile(Path(__file__),OUT/"TEXT_eval_v281.py")
        shutil.copyfile(TRAIN/"report.json",OUT/"v28_valid_report.json")
        phase("replay")
        atomic(OUT/"release.json",release_record()); print("V281_TEST_RELEASE_COMPLETE",flush=True)
        phase("score")
        merge()
        pack(ARCHIVE)
        print("V281_ARCHIVE_CHECK_PASS",ARCHIVE,flush=True)
        print("========== V28.1 TEST STAGE FINISHED ==========",flush=True)
    except Exception:
        import time
        failed=ROOT/("TEXT_v281_failed_"+time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid())+".tar.gz")
        try: pack(failed); print("Failure archive:",failed,flush=True)
        except Exception as e: print("Failure archive error:",e,flush=True)
        raise

def main():
    os.chdir(ROOT)
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True)
    q=sub.add_parser("run"); q.add_argument("--release-test",action="store_true")
    for mode in ("replay","score"):
        q=sub.add_parser(mode); q.add_argument("--job",choices=JOBS,required=True); q.add_argument("--device",type=int,required=True)
    a=p.parse_args()
    if a.mode=="run": run(a)
    else: worker(a.mode,a.job,a.device)

if __name__=="__main__": main()

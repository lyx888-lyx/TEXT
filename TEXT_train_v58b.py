"""V58B: independently trained raw-language expert, paired D/E Seed18.
No learned router, no official Valid/Test, no changes to history.
"""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","TOKENIZERS_PARALLELISM"):
    os.environ[key] = "false" if key=="TOKENIZERS_PARALLELISM" else "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, fcntl, hashlib, json, math, pickle, random, subprocess, sys, tarfile, time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
HIST=ROOT/"audit_outputs/v27_mosi_eaca_polarity_boundary"
HEAD="5a17ae9ed747d1444373bd5d9195d82bb3a0ad14"
REPORT_SHA="f45c3c2de0df27d5fa4b2fd4a591ae2c5b605bc0c5be5fba82002641fefe2459"
DATA_SHA="168ca74ff1bab715bc7863757bcee18d7152b7f6e2fcd8a3ee9a551cfb325b18"
RAW_SHA="419bb5c4cf4da8fca195a5f44a23e9b429e6ff2273b8f41aafd72a74425c01fe"
FOLDS=("D","E")
CONTROLS=("base","shared","base_pbr","shared_pbr")
PRIMARY="shared_pbr"
SEED=18
GPU=3
BATCH=64
EPOCHS=80
PATIENCE=15
MIN_EPOCHS=30
BERT_LR=2e-5
HEAD_LR=1e-4
WD=1e-4
MIB=1024**2
METRICS=("MAE_exact","Corr","Mult_acc_7","Mult_acc_5","Has0_acc_2","Has0_F1_score","Non0_acc_2","Non0_F1_score")
GATE=dict(pooled_oracle_gain=.03,each_fold_oracle_gain=.015,raw_max_mae_gap=.10,
          raw_max_non0_acc_drop=.05,pooled_anchor_wrong_fixed=8,each_fold_anchor_wrong_fixed=2,
          common_four_controls_fixed=4)
SPEC=dict(protocol="V58B independent text expert feasibility, NOT a deployable router",
    seed=SEED, gpu=GPU, source="original Train raw_text only, exact 50-token catalog as V47",
    model="local pretrained BERT-base-uncased, CLS -> 128 -> GELU -> dropout .1 -> scalar",
    loss="MSE + label-capped squared PBR (cap .25; lambda 1)",
    optimizer="AdamW; clip grad norm 1; 3 epoch warmup then cosine decay",
    batch=BATCH,max_epochs=EPOCHS,min_epochs=MIN_EPOCHS,patience=PATIENCE,
    bert_lr=BERT_LR,head_lr=HEAD_LR,weight_decay=WD,selection="earliest minimum exact Selection MAE",
    gate=GATE,official_valid=False,official_test=False,
    limits=["Repeatedly inspected Train-derived D/E; not full OOF or independent test.",
            "Existing experts are locked cached predictions, not retrained or changed.",
            "Oracle chooses by evaluation labels; NOT a deployable model or achieved performance.",
            "Fixed mean is descriptive; no learned router, probability variance, or fitted calibration.",
            "Raw specialist differs in architecture/input/optimizer; not a causal explanation-only ablation.",
            "One Seed18 feasibility screen; no claims for other seeds."])

def req(ok,msg):
    if not ok: raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()

def read(p):
    return json.loads(Path(p).read_text())

def atomic(p,obj):
    p=Path(p); tmp=p.with_name(p.name+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    tmp.replace(p)

def npz(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}

def save_npz(p,**a):
    p=Path(p); tmp=p.with_name(p.name+".tmp")
    with tmp.open("wb") as f:np.savez_compressed(f,**a)
    tmp.replace(p)

def binding(p,h):
    req(sha(p)==h,"Artifact changed: "+str(p))

def check_runtime():
    req(subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()==HEAD,"Keep locked V28 runtime HEAD")
    req(not subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],text=True).strip(),"Tracked runtime changes")
    req(os.environ.get("PYTHONHASHSEED")=="18" and os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8"
        and "CUDA_VISIBLE_DEVICES" not in os.environ,"Launch environment mismatch")

def array_check(a,l,part):
    req(a["ids"].tolist()==l["fold"]["ids"][part] and
        a["pred"].shape==a["labels"].shape==a["ids"].shape==a["groups"].shape,
        "Historical array shape/ID mismatch "+part)
    req(np.array_equal(a["groups"],np.array([i.split("$_$",1)[0] for i in a["ids"]])) and
        set(a["groups"])==set(l["fold"]["groups"][part]) and
        np.isfinite(a["pred"]).all() and np.isfinite(a["labels"]).all(),"Historical array content "+part)

def pair(a,b):
    req(all(np.array_equal(a[k],b[k]) for k in ("labels","ids","groups")),"Paired IDs/groups/labels differ")

def history(f,root=HIST):
    """Resolve sealed V27 cache metadata. Reading weights not needed for cached inference."""
    binding(root/"report.json",REPORT_SHA); report=read(root/"report.json")
    req(report["status"]=="complete" and report["original_test_release"] is False,"V27 protocol")
    d=root/f; b=report["bindings"][f]
    for name,key in (("locked_manifest.json","manifest"),("training_lock.json","lock"),("release.json","release")):
        binding(d/name,b[key])
    l=read(d/"locked_manifest.json"); t=read(d/"training_lock.json"); rel=read(d/"release.json")
    req(l["data_sha256"]==DATA_SHA and l["fold"]["counts"]==({"fit":850,"selection":173,"outer":261} if f=="D" else {"fit":849,"selection":197,"outer":238}),"Historical split")
    gs=l["fold"]["groups"]; parts=[set(gs[k]) for k in ("fit","selection","outer")]
    req(not any(parts[i]&parts[j] for i in range(3) for j in range(i)) and len(set.union(*parts))==52,"Group leakage")
    refs={}
    for m in CONTROLS:
        if m in ("base","shared"):
            refs[m]={}
            for part in ("selection","outer"):
                name=f"{m}_s18a_single_{part}.npz"
                refs[m][part]=dict(path=str(d/"controls"/name),sha=b["controls"][name])
        else:
            j=m+"_s18a"; q=d/"jobs"/j
            binding(q/"training_report.json",t["reports"][j]); binding(q/"replay.json",rel["replays"][j])
            binding(q/"outer_report.json",b["outer_reports"][j])
            tr=read(q/"training_report.json"); best=tr["best"]["single"]; o=read(q/"outer_report.json")["rules"]["single"]
            req(tr["status"]=="complete" and tr["config"]["seed"]==SEED and tr["config"]["variant"]==m
                and tr["config"]["manifest_sha256"]==b["manifest"] and o["epoch"]==best["epoch"]
                and o["checkpoint_sha256"]==best["checkpoint_sha256"] and o["max_abs"]==0.,"Historical job identity")
            refs[m]=dict(selection=dict(path=str(q/"selection_epochs.npz"),sha=tr["files"]["selection_epochs.npz"],epoch=best["epoch"]),
                         outer=dict(path=str(q/"single_outer.npz"),sha=o["predictions_sha256"]))
    return l,refs

def cached(l,refs,part):
    a={}
    for m in CONTROLS:
        r=refs[m][part]; binding(r["path"],r["sha"]); z=npz(r["path"])
        if "epoch" in r:z["pred"]=z["pred"][r["epoch"]-1].copy()
        array_check(z,l,part)
        if a:pair(next(iter(a.values())),z)
        a[m]=z
    return a

def normalize(x):
    if isinstance(x,str):return x
    if isinstance(x,bytes):return x.decode("utf-8")
    if isinstance(x,(tuple,list,np.ndarray)) and all(isinstance(t,str) for t in x):return " ".join(x)
    raise RuntimeError("Unsupported raw_text type "+str(type(x)))

def clip50(a):
    a=np.asarray(a);req(a.ndim==3 and a.shape[1]==3,"Stored token shape")
    out=np.zeros((len(a),3,50),np.float32);n=min(a.shape[-1],50);out[:,:,:n]=a[:,:,:n]
    req(np.isfinite(out).all() and np.array_equal(out,out.astype(np.int64)),"Stored token values")
    return out

def verify_inputs(l):
    binding(l["data"],DATA_SHA)
    # This exact local safetensors file and tokenizer are used; no HF downloads.
    for name in ("config.json","model.safetensors","vocab.txt","tokenizer_config.json","tokenizer.json"):
        binding(Path(l["bert_path"])/name,l["bert_hashes"][name])

def catalog(l):
    from transformers import BertTokenizer
    # The trusted existing pickle is deserialized; only original Train fields are extracted.
    with open(l["data"],"rb") as fp: t=pickle.load(fp)["train"]
    ids=np.asarray([str(i) for i in t["id"]]); y=np.asarray(t["regression_labels"],np.float32).reshape(-1)
    req(len(ids)==len(y)==1284 and len(set(ids))==1284 and all("$_$" in i for i in ids)
        and np.isfinite(y).all() and (np.abs(y)<=3).all(),"Train IDs/labels")
    groups=np.asarray([i.split("$_$",1)[0] for i in ids]);req(len(set(groups))==52,"Train video count")
    tok=BertTokenizer.from_pretrained(l["bert_path"],local_files_only=True)
    enc=tok([normalize(t) for t in t["raw_text"]],max_length=50,padding="max_length",truncation=True,return_tensors="np")
    raw=np.stack([enc[k] for k in ("input_ids","attention_mask","token_type_ids")],1).astype(np.float32)
    stored=clip50(t["text_bert"]); residual=clip50(t["text_residual_bert"])
    def act(a,i):return a[i,0,a[i,1]>0].tolist()
    meta=dict(n=len(ids),raw_sha=hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest(),
        matched_raw=sum(act(raw,i)==act(stored,i) for i in range(len(ids))),
        matched_residual=sum(act(raw,i)==act(residual,i) for i in range(len(ids))),
        nonempty=int((raw[:,1].sum(1)>2).sum()))
    req(meta==dict(n=1284,raw_sha=RAW_SHA,matched_raw=1284,matched_residual=0,nonempty=1284),"Raw input provenance mismatch: "+str(meta))
    req(raw.shape==(1284,3,50) and np.isin(raw[:,1:],(0,1)).all(),"Token mask/type")
    return raw.astype(np.int64),y,ids,groups,meta

def subset(c,l,part):
    x,y,ids,g,_=c
    ix=np.flatnonzero(np.isin(g,l["fold"]["groups"][part]))
    req(ids[ix].tolist()==l["fold"]["ids"][part] and len(ix)==l["fold"]["counts"][part],"Partition membership "+part)
    return x[ix],y[ix],ids[ix],g[ix]

def load_manifest(out):
    m=read(out/"locked_manifest.json")
    req(m["spec"]==SPEC and m["script_sha"]==sha(__file__),"Manifest changed")
    return m

def prepare_info():
    check_runtime()
    ls={}; refs={}
    for f in FOLDS:
        l,r=history(f);ls[f]=l;refs[f]=r
    req(ls["D"]["data"]==ls["E"]["data"] and ls["D"]["bert_path"]==ls["E"]["bert_path"]
        and ls["D"]["bert_hashes"]==ls["E"]["bert_hashes"]
        and not set(ls["D"]["fold"]["groups"]["outer"])&set(ls["E"]["fold"]["groups"]["outer"]),"Cross-fold pairing")
    verify_inputs(ls["D"]); c=catalog(ls["D"])
    for f in FOLDS:
        l=ls[f]
        for part in ("fit","selection","outer"):
            x,y,i,g=subset(c,l,part)
            if part!="fit":
                # Bind labels & IDs, do not generate Outer metrics at preflight.
                for a in cached(l,refs[f],part).values():
                    pair(dict(labels=y,ids=i,groups=g),a)
    return dict(spec=SPEC,script_sha=sha(__file__),history_report_sha=REPORT_SHA,
        head=HEAD,refs=refs,catalog=c[-1],folds={f:ls[f]["fold"] for f in FOLDS})

def gpu_setup():
    import torch
    req(torch.cuda.is_available() and torch.cuda.device_count()>GPU,"Physical GPU 3 unavailable")
    torch.cuda.set_device(GPU); torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True,warn_only=False)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    return torch,torch.device(f"cuda:{GPU}")

def seed(torch,n):
    random.seed(n);np.random.seed(n);torch.manual_seed(n);torch.cuda.manual_seed_all(n)

def build(torch,device,l):
    from transformers import BertModel
    nn=torch.nn
    class RawExpert(nn.Module):
        def __init__(self):
            super().__init__()
            self.bert=BertModel.from_pretrained(l["bert_path"],local_files_only=True,use_safetensors=True,
                            add_pooling_layer=False,attn_implementation="eager")
            req(self.bert.config.hidden_size==768,"Unexpected BERT hidden dimension")
            self.head=nn.Sequential(nn.Linear(768,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,1))
        def forward(self,x):
            h=self.bert(input_ids=x[:,0],attention_mask=x[:,1],token_type_ids=x[:,2]).last_hidden_state
            return self.head(h[:,0]).reshape(-1)
    seed(torch,SEED)
    model=RawExpert().to(device)
    opt=torch.optim.AdamW([dict(params=model.bert.parameters(),lr=BERT_LR),
                           dict(params=model.head.parameters(),lr=HEAD_LR)],weight_decay=WD)
    seed(torch,SEED+300000)
    return model,opt

def rate_factor(e):
    return e/3 if e<=3 else .5*(1+math.cos(math.pi*(e-3)/(EPOCHS-3)))

def batch(torch,device,x,y,ix):
    return torch.as_tensor(x[ix],device=device,dtype=torch.long),torch.as_tensor(y[ix],device=device,dtype=torch.float32)

def step(torch,model,opt,b,t):
    opt.zero_grad(set_to_none=True); p=model(b)
    mse=(p-t).square().mean()
    pbr=((t.abs().clamp(max=.25)-t.sign()*p).clamp_min(0.).square()*(t!=0)).mean()
    loss=mse+pbr
    req(bool(torch.isfinite(loss)),"Nonfinite loss")
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return [float(loss.detach()),float(mse.detach()),float(pbr.detach()),float(grad.detach())]

def predict(torch,device,model,x):
    model.eval(); ans=[]
    with torch.no_grad():
        for i in range(0,len(x),BATCH):
            b=torch.as_tensor(x[i:i+BATCH],device=device,dtype=torch.long)
            ans.append(model(b).detach().cpu().numpy().copy())
    p=np.concatenate(ans)
    req(p.shape==(len(x),) and np.isfinite(p).all(),"Prediction shape/nonfinite")
    return p

def exact_mae(p,y):
    return float(np.abs(p.astype(np.float64)-y.astype(np.float64)).mean())

def save_model(torch,file,model,epoch):
    tmp=file.with_name(file.name+".tmp")
    # Store model tensors only, plus the selection epoch.
    torch.save(dict(epoch=epoch,state_dict=model.state_dict()),tmp)
    tmp.replace(file)

def worker(out,f,mode):
    m=load_manifest(out); check_runtime()
    l,r=history(f);req(r==m["refs"][f] and l["fold"]==m["folds"][f],"Historical references changed")
    verify_inputs(l)
    c=catalog(l);req(c[-1]==m["catalog"],"Raw catalog changed")
    tr=subset(c,l,"fit"); se=subset(c,l,"selection")
    torch,device=gpu_setup(); torch.cuda.reset_peak_memory_stats(device)
    model,opt=build(torch,device,l)
    d=out/"jobs"/f
    if mode=="smoke":
        model.train();order=np.random.default_rng(SEED+100001).permutation(len(tr[1]))
        for pg,lr in zip(opt.param_groups,(BERT_LR,HEAD_LR)):pg["lr"]=lr*rate_factor(1)
        # Two full training steps cover both first Adam state allocation and steady state.
        for start in (0,BATCH):
            b,t=batch(torch,device,tr[0],tr[1],order[start:start+BATCH]);loss=step(torch,model,opt,b,t)
        for module in (model.bert.embeddings.word_embeddings,model.bert.encoder.layer[-1].attention.self.query,model.head[-1]):
            g=module.weight.grad;req(g is not None and bool(torch.isfinite(g).all()) and float(g.abs().sum())>0,"Smoke gradient absent")
        p=predict(torch,device,model,se[0])
        p2=predict(torch,device,model,se[0]);req(np.array_equal(p,p2),"Smoke replay failed")
        rec=dict(fold=f,manifest_sha=sha(out/"locked_manifest.json"),loss=loss,selection_mae=exact_mae(p,se[1]),
                 peak_reserved_mib=math.ceil(torch.cuda.max_memory_reserved(device)/MIB),
                 peak_allocated_mib=math.ceil(torch.cuda.max_memory_allocated(device)/MIB),
                 parameters=sum(p.numel() for p in model.parameters()),repeat_max_abs=0.)
        print("V58B_SMOKE_PASS",rec,flush=True);return rec
    if mode=="train":
        d.mkdir(parents=True,exist_ok=False); trace=[];preds=[];best=None
        for e in range(1,EPOCHS+1):
            for pg,lr in zip(opt.param_groups,(BERT_LR,HEAD_LR)):pg["lr"]=lr*rate_factor(e)
            model.train();order=np.random.default_rng(SEED+100000+e).permutation(len(tr[1]))
            total=np.zeros(4,np.float64)
            for start in range(0,len(order),BATCH):
                ix=order[start:start+BATCH]; b,t=batch(torch,device,tr[0],tr[1],ix)
                total+=np.asarray(step(torch,model,opt,b,t))*len(ix)
            p=predict(torch,device,model,se[0]);preds.append(p); val=exact_mae(p,se[1])
            if best is None or val<best["mae"]:
                best=dict(epoch=e,mae=val); save_model(torch,d/"single.pth",model,e)
            row=dict(epoch=e,mae=val,train=(total/len(tr[1])).tolist(),lr=[pg["lr"] for pg in opt.param_groups])
            trace.append(row)
            atomic(d/"progress.json",dict(last=row,best=best))
            print("V58B_EPOCH",f,e,"valid_mae",round(val,6),"best",best,flush=True)
            if e>=MIN_EPOCHS and e-best["epoch"]>=PATIENCE:break
        save_npz(d/"selection_epochs.npz",pred=np.stack(preds),labels=se[1],ids=se[2],groups=se[3])
        atomic(d/"trace.json",trace)
        report=dict(status="complete",fold=f,seed=SEED,manifest_sha=sha(out/"locked_manifest.json"),best=best,epochs=len(trace),
            peak_reserved_mib=math.ceil(torch.cuda.max_memory_reserved(device)/MIB),
            files={n:sha(d/n) for n in ("single.pth","selection_epochs.npz","trace.json","progress.json")})
        atomic(d/"training_report.json",report);print("V58B_TRAIN_COMPLETE",f,report["best"],flush=True);return
    report=verify_training(out,f)
    ck=torch.load(d/"single.pth",map_location="cpu",weights_only=True)
    req(ck["epoch"]==report["best"]["epoch"],"Checkpoint epoch")
    model.load_state_dict(ck["state_dict"],strict=True);del ck,opt
    z=npz(d/"selection_epochs.npz"); p=predict(torch,device,model,se[0])
    expected=z["pred"][report["best"]["epoch"]-1]
    req(np.array_equal(p,expected),"Raw historical selection replay failed: max_abs="+str(float(np.max(np.abs(p-expected)))))
    rec=dict(best=report["best"],training_sha=sha(d/"training_report.json"),max_abs=0.)
    if mode=="replay":
        atomic(d/"replay.json",rec); print("V58B_REPLAY_PASS",f,flush=True);return
    req(mode=="score" and read(d/"replay.json")==rec and read(out/"release.json")==release_record(out),"Outer not released")
    x,y,i,g=subset(c,l,"outer");p=predict(torch,device,model,x)
    save_npz(d/"single_outer.npz",pred=p,labels=y,ids=i,groups=g)
    atomic(d/"outer_report.json",dict(release_sha=sha(out/"release.json"),prediction_sha=sha(d/"single_outer.npz"),**rec))
    print("V58B_OUTER_COMPLETE",f,flush=True)

def verify_training(out,f):
    d=out/"jobs"/f;r=read(d/"training_report.json")
    req(r["status"]=="complete" and r["fold"]==f and r["seed"]==SEED and
        r["manifest_sha"]==sha(out/"locked_manifest.json"),"Training report")
    for n,h in r["files"].items():binding(d/n,h)
    t=read(d/"trace.json"); z=npz(d/"selection_epochs.npz")
    vals=[exact_mae(p,z["labels"]) for p in z["pred"]]
    req(len(t)==len(vals)==r["epochs"] and [a["mae"] for a in t]==vals
        and r["best"]==dict(epoch=int(np.argmin(vals))+1,mae=min(vals)),"Selection lock")
    return r

def release_record(out):
    locked=read(out/"training_lock.json")
    req(locked=={f:sha(out/"jobs"/f/"training_report.json") for f in FOLDS},"Training lock changed")
    x={}
    for f in FOLDS:
        d=out/"jobs"/f;r=verify_training(out,f);q=read(d/"replay.json")
        req(q==dict(best=r["best"],training_sha=sha(d/"training_report.json"),max_abs=0.),"Replay lock")
        x[f]=dict(training_sha=sha(d/"training_report.json"),replay_sha=sha(d/"replay.json"))
    return dict(manifest_sha=sha(out/"locked_manifest.json"),training_lock_sha=sha(out/"training_lock.json"),jobs=x,official_test_release=False)

def analysis(a):
    """Diagnostic only; oracle is label-aware and forbidden as a predictor."""
    y=a[PRIMARY]["labels"].astype(float);p=a[PRIMARY]["pred"].astype(float);q=a["raw"]["pred"].astype(float)
    e=np.abs(p-y); v=np.abs(q-y); nz=y!=0
    oldwrong=nz&((p>0)!=(y>0)); newwrong=nz&((q>0)!=(y>0))
    common=nz.copy()
    for k in CONTROLS:common&=(a[k]["pred"]>0)!=(y>0)
    oracle=np.minimum(e,v);avg=(p+q)*.5
    same=(p>0)==(q>0);fixed=oldwrong&~newwrong
    win=v<e-1e-4; lose=e<v-1e-4
    strengths={"neutral":y==0,"weak":(np.abs(y)>0)&(np.abs(y)<=1),
               "mid":(np.abs(y)>1)&(np.abs(y)<=2),"strong":np.abs(y)>2}
    def bymask(mask):
        return dict(n=int(mask.sum()),raw_win=int((mask&win).sum()),raw_lose=int((mask&lose).sum()),
            anchor_wrong=int((mask&oldwrong).sum()),fixed=int((mask&fixed).sum()),
            oracle_gain=float((e[mask]-oracle[mask]).mean()) if mask.any() else None)
    # AUC of fixed, unfitted scalar signals for relative utility; diagnostic, NOT model performance.
    from sklearn.metrics import roc_auc_score
    decisive=win|lose
    signals={"raw_minus_anchor_abs_score":np.abs(q)-np.abs(p),"absolute_prediction_gap":np.abs(q-p),
             "raw_score":q,"anchor_score":p}
    auc={}
    for k,s in signals.items():
        auc[k]=float(roc_auc_score(win[decisive],s[decisive])) if win.any() and lose.any() else None
    return dict(n=len(y),nonzero=int(nz.sum()),anchor_mae=float(e.mean()),raw_mae=float(v.mean()),
        fixed_mean_mae=float(np.abs(avg-y).mean()),oracle_mae=float(oracle.mean()),
        oracle_gain_vs_better=float(min(e.mean(),v.mean())-oracle.mean()),
        anchor_wrong=int(oldwrong.sum()),raw_wrong=int(newwrong.sum()),both_wrong=int((oldwrong&newwrong).sum()),
        anchor_wrong_fixed=int(fixed.sum()),raw_wrong_introduced=int((~oldwrong&newwrong).sum()),
        common_four_controls_wrong=int(common.sum()),common_four_controls_fixed=int((common&~newwrong).sum()),
        sign_disagreement=int((nz&~same).sum()),non0_acc_drop=float((newwrong.sum()-oldwrong.sum())/nz.sum()) if nz.any() else 0.,
        raw_wins=int(win.sum()),raw_loses=int(lose.sum()),ties=int((~decisive).sum()),
        mean_abs_prediction_gap=float(np.abs(p-q).mean()),strength={k:bymask(s) for k,s in strengths.items()},
        sign_disagree=bymask(nz&~same),same_sign=bymask(nz&same),unfitted_signal_auroc=auc)

def gates(byfold,allr):
    return dict(pooled_oracle_gain=allr["oracle_gain_vs_better"]>=GATE["pooled_oracle_gain"],
        each_fold_oracle_gain=all(v["oracle_gain_vs_better"]>=GATE["each_fold_oracle_gain"] for v in byfold.values()),
        raw_quality_mae=allr["raw_mae"]-allr["anchor_mae"]<=GATE["raw_max_mae_gap"],
        raw_quality_nonzero=allr["non0_acc_drop"]<=GATE["raw_max_non0_acc_drop"],
        pooled_anchor_wrong_fixed=allr["anchor_wrong_fixed"]>=GATE["pooled_anchor_wrong_fixed"],
        each_fold_anchor_wrong_fixed=all(v["anchor_wrong_fixed"]>=GATE["each_fold_anchor_wrong_fixed"] for v in byfold.values()),
        common_four_controls_fixed=allr["common_four_controls_fixed"]>=GATE["common_four_controls_fixed"])

def summarize(out):
    # Exact historical eight metrics incl. legacy and supplementary standard weighted F1.
    from TEXT_train_v15 import both_metrics
    m=load_manifest(out); req(read(out/"release.json")==release_record(out),"Release changed")
    res={}; stats={}
    for part in ("selection","outer"):
        folds={};res[part]={};stats[part]={}
        for f in FOLDS:
            l,r=history(f);req(r==m["refs"][f],"Reference changed")
            a=cached(l,r,part); d=out/"jobs"/f; tr=verify_training(out,f)
            if part=="outer":
                qr=read(d/"outer_report.json");req(qr["release_sha"]==sha(out/"release.json"),"Outer release")
                binding(d/"single_outer.npz",qr["prediction_sha"]);z=npz(d/"single_outer.npz")
            else:
                z=npz(d/"selection_epochs.npz");z["pred"]=z["pred"][tr["best"]["epoch"]-1]
            array_check(z,l,part);pair(a[PRIMARY],z);a["raw"]=z
            a["fixed_mean"]=dict(z,pred=(z["pred"]+a[PRIMARY]["pred"])*np.float32(.5))
            folds[f]=a
            res[part][f]={k:both_metrics(v["pred"],v["labels"]) for k,v in a.items()}
            stats[part][f]=analysis(a)
        a={k:{n:np.concatenate([folds[f][k][n] for f in FOLDS]) for n in ("pred","labels","ids","groups")} for k in folds["D"]}
        req(len(set(a[PRIMARY]["ids"]))==len(a[PRIMARY]["ids"]),"Overlapping pooled samples")
        res[part]["pooled"]={k:both_metrics(v["pred"],v["labels"]) for k,v in a.items()}
        stats[part]["pooled"]=analysis(a)
    checks=gates({f:stats["outer"][f] for f in FOLDS},stats["outer"]["pooled"])
    decision="V58B_COMPLEMENTARITY_PILOT_PASS" if all(checks.values()) else "STOP_SAFE_V58B_COMPLEMENTARITY_FAILED"
    r=dict(status="complete",decision=decision,spec=SPEC,metrics=res,diagnostics=stats,checks=checks,
        training={f:verify_training(out,f) for f in FOLDS},test_release=False)
    atomic(out/"report.json",r)
    lines=["=== V58B_RESULT_BEGIN ===",f"RUN {out} DECISION {decision} SEED 18 TEST_RELEASE=False",
        "CHECKS "+str(checks),"METRICS MAE Corr Acc7 Acc5 Has0Acc Has0F1 Non0Acc Non0F1 (classification %)"]
    def fmt(v):
        return " ".join(f"{v[k]:.6f}" if i==0 else f"{v[k]:.5f}" if i==1 else f"{100*v[k]:.2f}" for i,k in enumerate(METRICS))
    for part in ("selection","outer"):
        for f in (*FOLDS,"pooled"):
            lines.append(f"SPLIT {part} {f}")
            for k,v in res[part][f].items():lines.append("ARM "+k+" "+fmt(v))
            s=stats[part][f]
            lines.append("DIAGNOSTIC "+json.dumps(s,ensure_ascii=False,separators=(",",":")))
    for f in FOLDS:
        t=r["training"][f];lines.append(f"JOB {f} {t['epochs']} epochs best {t['best']} replay_max_abs 0.0 peak_reserved_mib {t['peak_reserved_mib']}")
    lines.append("=== V58B_RESULT_END ===")
    (out/"terminal_result.txt").write_text("\n".join(lines)+"\n");print("\n".join(lines),flush=True)

def memory():
    """Use nvidia-smi (no CUDA context in supervisor)."""
    p=subprocess.check_output(["nvidia-smi","-i",str(GPU),"--query-gpu=memory.free,memory.total","--format=csv,noheader,nounits"],text=True)
    vals=[int(x.strip()) for x in p.strip().split(",")];req(len(vals)==2,"GPU memory query");return vals

def launch(out,log,mode,folds,attempt):
    workers=[]
    for f in folds:
        path=log/f"{mode}_{f}_{attempt}.log"
        cmd=[sys.executable,"-u",str(Path(__file__).resolve()),"worker","--out",str(out),"--fold",f,"--mode",mode,"--attempt",attempt]
        fp=path.open("x");p=subprocess.Popen(cmd,stdout=fp,stderr=subprocess.STDOUT);fp.close()
        workers.append((f,p,path));print("START",mode,f,"GPU",GPU,"attempt",attempt,flush=True)
    fail=[]
    try:
        for f,p,path in workers:
            if p.wait()!=0:
                s=path.read_text(errors="replace");print("FAILED",path,"\n"+"\n".join(s.splitlines()[-45:]),flush=True)
                fail.append((f,"out of memory" in s.lower() or "OutOfMemoryError" in s))
    finally:
        for _,p,_ in workers:
            if p.poll() is None:p.terminate();p.wait()
    return fail

def ensure_free(min_mib):
    # Short wait for exited worker CUDA contexts; never kill other users.
    for _ in range(12):
        free,total=memory()
        if free>=min_mib:return free
        time.sleep(5)
    raise RuntimeError(f"GPU3 free {free} MiB; requires {min_mib} MiB; other jobs unchanged")

def serial(out,log,mode,folds,attempt,budget):
    for f in folds:
        ensure_free(budget)
        req(not launch(out,log,mode,[f],attempt),"Serial "+mode+" failed "+f)

def pack(out,log,suffix=""):
    file=ROOT/("TEXT_"+out.name+"_results"+suffix+".tar.gz")
    with tarfile.open(file,"w:gz") as t:
        for d in (out,log):
            t.add(d,arcname=str(d.relative_to(ROOT)),filter=lambda i:None if i.name.endswith((".pth",".tmp")) else i)
        t.add(Path(__file__),arcname=Path(__file__).name)
    print("V58B_ARCHIVE",file,flush=True)

def run(parallel):
    m=prepare_info(); tag=time.strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid())
    out=ROOT/"audit_outputs"/("v58b_"+tag);log=ROOT/"audit_logs"/out.name
    out.mkdir(parents=True,exist_ok=False);log.mkdir(parents=True,exist_ok=False);(out/"jobs").mkdir()
    atomic(out/"locked_manifest.json",m); print("V58B_RUN",out,"LOG",log,flush=True)
    # Exclusive supervisor lock among V58B invocations on GPU3.
    with open("/tmp/TEXT_v58b_gpu3.lock","a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            serial(out,log,"smoke",FOLDS,"serial",7000)
            peaks=[read(out/f"smoke_{f}_serial.json")["peak_reserved_mib"] for f in FOLDS]
            budget=max(peaks)+1536
            dual_budget=sum(peaks)+2*1536+1024
            free,total=memory()
            chosen=1
            if parallel==2 and free>=dual_budget:
                fail=launch(out,log,"smoke",FOLDS,"dual")
                if not fail:chosen=2
                else:req(all(oom for _,oom in fail),"Non-OOM parallel smoke failure")
            atomic(out/"gpu_plan.json",dict(gpu=GPU,peak_reserved_mib=peaks,free_mib=free,total_mib=total,
                single_budget_mib=budget,dual_budget_mib=dual_budget,train_concurrency=chosen))
            print("V58B_GPU_PLAN",read(out/"gpu_plan.json"),flush=True)
            if chosen==2 and memory()[0]>=dual_budget:
                fail=launch(out,log,"train",FOLDS,"dual")
                if fail:
                    req(all(oom for _,oom in fail),"Non-OOM parallel train failure")
                    for f,_ in fail:
                        d=out/"jobs"/f
                        if d.exists():
                            dst=out/"failed_attempts"/(f+"_dual_oom");dst.parent.mkdir(exist_ok=True);d.rename(dst)
                    print("V58B_OOM_FALLBACK_SERIAL",fail,flush=True)
                    serial(out,log,"train",[f for f,_ in fail],"serial_retry",budget)
            else:serial(out,log,"train",FOLDS,"serial",budget)
            atomic(out/"training_lock.json",{f:sha(out/"jobs"/f/"training_report.json") for f in FOLDS})
            for f in FOLDS:verify_training(out,f)
            serial(out,log,"replay",FOLDS,"serial",budget)
            atomic(out/"release.json",release_record(out))
            serial(out,log,"score",FOLDS,"serial",budget)
            summarize(out);pack(out,log)
        except BaseException:
            pack(out,log,"_failed");raise

def self_test():
    # Pure CPU tests including exactly paired legacy V27 cached files when supplied separately.
    y=np.array([-2.,-1.,0.,1.,2.,-1.])
    p=np.array([-1.,.4,.1,-.3,1.,.8]);q=np.array([-2.,-.4,.2,.7,2.,.4])
    a={k:dict(pred=p.copy(),labels=y) for k in CONTROLS};a["raw"]=dict(pred=q,labels=y)
    r=analysis(a);req(r["anchor_wrong"]==3 and r["anchor_wrong_fixed"]==2 and r["both_wrong"]==1
        and r["common_four_controls_fixed"]==2 and r["oracle_mae"]<=min(r["anchor_mae"],r["raw_mae"]),"Diagnostic test")
    req(rate_factor(1)>0 and rate_factor(3)==1 and rate_factor(EPOCHS)==0,"LR schedule")
    req(clip50(np.ones((2,3,20))).shape==(2,3,50),"Token padding")
    print("V58B_CPU_SELF_TEST_PASS",flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest="stage",required=True)
    sub.add_parser("self-test");sub.add_parser("preflight")
    r=sub.add_parser("run");r.add_argument("--parallel",type=int,choices=(1,2),default=2)
    w=sub.add_parser("worker");w.add_argument("--out",type=Path,required=True);w.add_argument("--fold",choices=FOLDS,required=True)
    w.add_argument("--mode",choices=("smoke","train","replay","score"),required=True);w.add_argument("--attempt",choices=("serial","dual","serial_retry"),required=True)
    a=parser.parse_args()
    if a.stage=="self-test":self_test()
    elif a.stage=="preflight":
        self_test();m=prepare_info();print("V58B_PREFLIGHT_PASS",m["catalog"],flush=True)
    elif a.stage=="run":self_test();run(a.parallel)
    elif a.stage=="worker":
        z=worker(a.out,a.fold,a.mode)
        if a.mode=="smoke":atomic(a.out/f"smoke_{a.fold}_{a.attempt}.json",z)
if __name__=="__main__":main()

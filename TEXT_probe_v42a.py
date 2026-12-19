"""MOSI V42A. CPU-only, Fit-only temporal probes and fixed transfer to V41A native predictions."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import argparse, csv, hashlib, json, pickle, sys, tarfile, time, traceback
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.sparse import csr_matrix
from scipy.linalg import cho_factor, cho_solve
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import f1_score
import scipy, sklearn

ROOT=Path(__file__).resolve().parent
HIST=ROOT/"audit_outputs/v41a_bert_role_gradient"
DATA_SHA="168ca74ff1bab715bc7863757bcee18d7152b7f6e2fcd8a3ee9a551cfb325b18"
PRIOR_SHA="8fdb7b524652e18f71ce64f3d2395ffc0d0a25f879238ff255ebc1ef8d3d1b53"
SEEDS={18:"s18a",1111:"s1111",1112:"s1112"}
FOLDS=("D","E")
M=["MAE_exact","Corr","Mult_acc_7","Mult_acc_5","Has0_acc_2","Has0_F1_score","Non0_acc_2","Non0_F1_score"]
EXTRA=["Has0_F1_standard_weighted","Non0_F1_standard_weighted"]
REPS=5
SHUF=["shuffle"+str(i) for i in range(REPS)]
DONOR=["donor"+str(i) for i in range(REPS)]
ARMS=["text","global","ordered"]+SHUF+DONOR
TRANSFER=["native","global_add","ordered_add"]+[k+"_add" for k in SHUF+DONOR]
SPEC=dict(version="42A.1",reps=REPS,probe="centered linear kernel ridge, alpha=1 on summed blocks; no search",
          text="three separate train-fitted TF-IDF bags, BERT attention-mask positions first 50, excluding special IDs 0/101/102",
          global_features="nonzero-row count, mean, std, min, max per modality",
          time="relative linear and quadratic contrasts, mean absolute difference and lag-one product on within-clip standardized channels; nonzero rows only",
          controls="5 fixed within-clip permutations and 5 fixed cross-video derangements; compare mean of separate scores, no ensembling",
          transfer="native + clip(probe(extended)-probe(parent),-0.25,0.25). Parent of global is text, parent of all temporal arms is global",
          primary="ordered_add versus native, shuffled_add and donor_add. Direct probe tests ordered vs global, shuffled and donor",
          gate=dict(outer_transfer_gain=.001,outer_control_gain=.0005,positive_seeds=2,max_corr_drop=.0005,max_acc_f1_drop=.002,
                    selection_direct_and_transfer_nonnegative=True,outer_direct_positive=True,outer_each_fold_transfer_positive=True),
          primary_target="further investigation only. No Valid/Test scoring or automatic training")
def check(cond,msg):
    if not cond: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    with Path(p).open("x",encoding="utf-8") as f:json.dump(x,f,indent=2,allow_nan=False,sort_keys=True)
def csvout(p,rows):
    with p.open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def rng(tag):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(("V42A|"+tag).encode()).digest()[:8],"little"))
def brief(a):
    a=np.asarray(a)
    return dict(n=len(a),minimum=float(a.min()),median=float(np.median(a)),mean=float(a.mean()),maximum=float(a.max()))
def score(y,p):
    p=np.asarray(p,dtype=float);y=np.asarray(y,dtype=float)
    check(y.shape==p.shape and np.isfinite(p).all() and np.isfinite(y).all(),"Nonfinite predictions")
    z=y!=0
    out=dict(MAE_exact=float(abs(y-p).mean()),Corr=round(float(np.corrcoef(y,p)[0,1]),4) if p.std()>0 else 0.)
    for i in (3,2):out["Mult_acc_"+str(2*i+1)]=round(float((np.rint(p.clip(-i,i))==np.rint(y.clip(-i,i))).mean()),4)
    for n,a,b in [("Has0",y>=0,p>=0),("Non0",y[z]>0,p[z]>0)]:
        out[n+"_acc_2"]=round(float((a==b).mean()),4)
        # Preserve core/metric.py prediction-first F1 and expose standard truth-first F1 separately.
        out[n+"_F1_score"]=round(float(f1_score(b,a,average="weighted",zero_division=0)),4)
        out[n+"_F1_standard_weighted"]=float(f1_score(a,b,average="weighted",zero_division=0))
    return out
def avg(rows):
    return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
def gain(ref,new):
    return {k:float((ref[k]-new[k])*(1 if k=="MAE_exact" else -1)) for k in ref}
def history(root):
    check(sha(root/"report.json")==PRIOR_SHA,"Expected original V41A report.json")
    r=read(root/"report.json");m=read(root/"locked_manifest.json");l=read(root/"selection_lock.json")
    check(r["decision"]=="STOP_SAFE_V41A_ROLE_GRADIENT_SCREEN_FAILED" and r["original_test_release"] is False,"Wrong V41A")
    check(sha(root/"locked_manifest.json")==r["manifest_sha256"]==l["manifest_sha256"] and
          sha(root/"selection_lock.json")==r["selection_lock_sha256"],"V41A manifest binding")
    for n,h in r["comparison_sha256"].items():check(sha(root/n)==h,"Prior file changed "+n)
    splits={}; native={}; hist={}
    for row in csv.DictReader((root/"comparison_per_seed.csv").open()):
        if row["variant"] in ("base","shared","base_pbr","shared_pbr"):
            f=row["fold"] if row["fold"] in FOLDS else "DE"
            hist[row["split"],f,int(row["seed"]),row["variant"]]={k:float(row[k]) for k in M}
    for f in FOLDS:
        fold=m["refs"][f+"_s18a"]["fold"]; splits[f]=fold
        all_ids=sum([fold["ids"][part] for part in ("fit","selection","outer")],[])
        check(len(all_ids)==len(set(all_ids))==1284,"Split IDs")
        gg=[set(i.split("$_$",1)[0] for i in fold["ids"][part]) for part in ("fit","selection","outer")]
        check(len(set.union(*gg))==sum(map(len,gg))==52,"Split group leak")
        for s,tag in SEEDS.items():
            j=f+"_"+tag;d=root/"jobs"/j
            check(m["refs"][j]["fold"]==fold,"Fold changed with seed")
            for stage in ("selection","outer"):
                h=l["reports"][j] if stage=="selection" else r["outer_reports"][j]
                path=d/(stage+".json");a=d/(stage+".npz")
                check(sha(path)==h,"Prior job changed "+j);q=read(path)
                check(sha(a)==q["arrays_sha256"] and q["native_replay_max_abs"]==0 and q["state_unchanged"],"Prior replay "+j)
                with np.load(a,allow_pickle=False) as z:
                    b={k:z[k] for k in ("ids","groups","labels","native")}
                check(b["ids"].tolist()==fold["ids"][stage] and b["groups"].tolist()==[i.split("$_$",1)[0] for i in b["ids"]],"Native ID mismatch")
                mm=score(b["labels"],b["native"])
                check(all(abs(mm[k]-hist[stage,f,s,"shared_pbr"][k])<1e-10 for k in M),"Native metric mismatch "+j)
                native[stage,f,s]=b
    check(not set(splits["D"]["groups"]["outer"])&set(splits["E"]["groups"]["outer"]),"D/E Outer overlap")
    return splits,native,hist

def windows(raw,dim):
    # Reproduce core/dataset.py Truncated: first nonzero frame, capped at T-50.
    x=np.asarray(raw,dtype=np.float32).copy()
    check(x.ndim==3 and x.shape[2]==dim and x.shape[1]>=50,"Unexpected raw shape "+str(x.shape))
    bad=int(np.isneginf(x).sum()) if dim==5 else 0
    if dim==5:x[np.isneginf(x)]=0
    nz=np.any(x!=0,axis=2);n,t,_=x.shape
    first=np.where(nz.any(1),nz.argmax(1),t)
    start=np.minimum(first,t-50)
    w=x[np.arange(n)[:,None],start[:,None]+np.arange(50)]
    check(np.isfinite(w).all(),"Nonfinite 50-frame window")
    keep=(w!=0).any(2);count=keep.sum(1);lost=nz.sum(1)-count
    lo=np.where(count>0,keep.argmax(1),0);hi=np.where(count>0,50-keep[:,::-1].argmax(1),0)
    info=dict(raw_shape=list(x.shape),negative_inf_replaced=bad,start=brief(start),retained_nonzero=brief(count),
        all_zero=int(sum(count==0)),fewer_than_three=int(sum(count<3)),internal_zero_rows_samples=int(sum(hi-lo>count)),
        clipped_nonzero_samples=int(sum(lost>0)),nonzero_rows_outside=int(lost.sum()))
    return w,info,dict(start=start,nz_in=count,nz_total=nz.sum(1),lost=lost,internal_zero=hi-lo-count)
def token_data(raw,n):
    q=np.asarray(raw)
    check(q.ndim==3 and q.shape[:2]==(n,3) and np.isin(q[:,1,:],[0,1]).all(),"Unexpected BERT array")
    ids=q[:,0,:50];mask=q[:,1,:50].astype(bool)
    check(np.isfinite(ids).all() and (ids>=0).all() and (ids==np.floor(ids)).all(),"Bad token IDs")
    docs=[v[m&~np.isin(v,[0,101,102])].astype(int).tolist() for v,m in zip(ids,mask)]
    return docs,dict(shape=list(q.shape),active=brief(mask.sum(1)),active_beyond_50=int((q[:,1,50:].sum(1)>0).sum()),
                     empty_documents=sum(not d for d in docs))
def read_inputs(data,splits,native):
    check(sha(data)==DATA_SHA,"MOSI file fingerprint mismatch. No pickle loaded.")
    with open(data,"rb") as f:train=pickle.load(f)["train"]
    ids=np.asarray([str(i) for i in train["id"]]); y=np.asarray(train["regression_labels"],dtype=np.float32).reshape(-1)
    check(len(set(ids))==len(ids)==len(y)==1284 and np.isfinite(y).all(),"Train count")
    index={i:j for j,i in enumerate(ids)}; ix={}
    for fold in FOLDS:
        for part in ("fit","selection","outer"):
            ii=np.array([index[i] for i in splits[fold]["ids"][part]])
            check((np.diff(ii)>0).all(),"Historical order changed")
            ix[fold,part]=ii
            if part!="fit":
                for s in SEEDS:check(np.array_equal(y[ii],native[part,fold,s]["labels"]),"Train label mismatch")
    docs={};audit={};meta={}; win={}
    for name in ("text_residual_bert","audio_clue_bert","visual_clue_bert"):
        docs[name],audit[name]=token_data(train[name],len(ids))
        meta[name+"_tokens"]=np.array([len(d) for d in docs[name]])
        meta[name+"_clipped_active"]=np.asarray(train[name])[:,1,50:].sum(1).astype(int)
    if "text_bert" in train:
        q=np.asarray(train["text_bert"])
        if q.ndim==3 and q.shape[:2]==(len(ids),3):
            original,audit["text_bert"]=token_data(q,len(ids))
            meta["text_token_ids_differ"]=np.array([int(a!=b) for a,b in zip(original,docs["text_residual_bert"])])
            audit["text_different_first50"]=int(meta["text_token_ids_differ"].sum())
    for name,dim in [("audio",5),("vision",20)]:
        w,info,detail=windows(train[name],dim);check(len(w)==len(ids),"AV sample count")
        key=name+"_lengths"
        if key in train:
            lengths=np.asarray(train[key]).reshape(-1)
            if len(lengths)==len(ids) and np.issubdtype(lengths.dtype,np.number) and np.isfinite(lengths).all():
                info["reported_lengths"]=brief(lengths)
                info["length_differs_from_nz_total"]=int((lengths!=detail["nz_total"]).sum())
                info["length_gt50"]=int((lengths>50).sum())
                detail["reported_length"]=lengths
            else:info["length_field"]="unusable"
        else:info["length_field"]="absent"
        win[name]=w;audit[name]=info
        meta.update({name+"_"+k:v for k,v in detail.items()})
    # Verify exact model input equivalence when running inside TEXT.
    from core.dataset import MMDataset
    from types import SimpleNamespace
    args=SimpleNamespace(dataPath=str(data),datasetName="mosi",use_bert=True,text_bert="text_residual_bert",
        train_mode="regression",need_data_aligned=True,need_truncated=True,need_normalize=False,seq_lens=[50,50,50])
    del train
    ds=MMDataset(args,mode="train")
    check(np.array_equal(ds.audio,win["audio"]) and np.array_equal(ds.vision,win["vision"]) and
          [str(i) for i in ds.ids]==ids.tolist() and np.array_equal(ds.labels["M"].reshape(-1),y),"Historical loader window mismatch")
    for field,attr in [("text_residual_bert","text"),("audio_clue_bert","audio_clue_bert"),("visual_clue_bert","visual_clue_bert")]:
        check(token_data(getattr(ds,attr),len(ids))[0]==docs[field],"Historical text window mismatch")
    audit["loader_replay"]=True
    return ids,y,ix,docs,win,audit,meta

def donor(groups,tag):
    g=np.asarray(groups);n=len(g);names,c=np.unique(g,return_counts=True)
    mx=int(c.max());check(2*mx<=n,"No complete cross-video donor")
    r=rng(tag); order=np.concatenate([r.permutation(np.flatnonzero(g==v)) for v in r.permutation(names)])
    q=np.empty(n,dtype=int);q[order]=np.roll(order,int(r.integers(mx,n-mx+1)))
    check(np.array_equal(np.sort(q),np.arange(n)) and (g!=g[q]).all(),"Invalid donor")
    return q
def temporal(x):
    n,d=x.shape
    if n<3:return np.zeros(4*d)
    u=np.linspace(-1.,1.,n);h=u*u; h-=h.mean()
    z=(x-x.mean(0))/np.maximum(x.std(0),1e-6)
    return np.concatenate([(u[:,None]*z).mean(0),(h[:,None]*z).mean(0),
        abs(np.diff(z,axis=0)).mean(0),(z[1:]*z[:-1]).mean(0)])
def features(win,ids):
    blocks=[]
    for mod in ("audio","vision"):
        rows={k:[] for k in ["global","ordered"]+SHUF}
        for clip,ident in zip(win[mod],ids):
            x=clip[(clip!=0).any(1)].astype(float);n=len(x)
            rows["global"].append(np.concatenate([[n],x.mean(0),x.std(0),x.min(0),x.max(0)]) if n else np.zeros(1+4*x.shape[1]))
            rows["ordered"].append(temporal(x))
            for k in SHUF:
                perm=rng(k+"|"+mod+"|"+str(ident)).permutation(n)
                rows[k].append(temporal(x[perm]))
        blocks.append({k:np.stack(v) for k,v in rows.items()})
    return blocks
def text_block(documents,fit):
    # Only Fit tokens can enter the vocabulary and inverse document frequencies.
    vocab=sorted(set(t for i in fit for t in documents[i]));check(vocab,"Empty Fit vocabulary")
    ix={v:i for i,v in enumerate(vocab)};row=[];col=[];val=[]
    for i,d in enumerate(documents):
        for t,c in Counter(d).items():
            if t in ix:row.append(i);col.append(ix[t]);val.append(c)
    x=csr_matrix((np.asarray(val,dtype=float),(row,col)),shape=(len(documents),len(vocab)))
    return TfidfTransformer().fit(x[fit]).transform(x).tocsr()
def normalize(x,fit):
    std=x[fit].std(0);x=(x-x[fit].mean(0))/np.where(std>1e-7,std,1.)
    return x.clip(-5,5)/np.sqrt(x.shape[1])
def build(f,ids,ix,docs,blocks,y):
    fit=ix[f,"fit"];n=len(ids);groups=np.array([i.split("$_$",1)[0] for i in ids])
    T=[text_block(docs[k],fit) for k in sorted(docs)]
    G=[normalize(b["global"],fit) for b in blocks]
    D={k:[normalize(b[k],fit) for b in blocks] for k in ["ordered"]+SHUF}
    inds={}; alphas={}; centers={}
    for k in DONOR:
        for stage in ("fit","selection","outer"):
            ii=ix[f,stage];inds[k,stage]=ii[donor(groups[ii],f+"|"+stage+"|"+k)]
    def kernels(stage):
        ii=ix[f,stage]
        t=sum((x[ii]@x[fit].T).toarray() for x in T)/len(T)
        g=t+sum(x[ii]@x[fit].T for x in G)/len(G)
        yield "text",t
        yield "global",g
        for k in ["ordered"]+SHUF+DONOR:
            a,b=(inds[k,stage],inds[k,"fit"]) if k in DONOR else (ii,fit)
            xx=D["ordered" if k in DONOR else k]
            yield k,g+sum(x[a]@x[b].T for x in xx)/len(xx)
    mu=float(y[fit].astype(float).mean());target=y[fit].astype(float)-mu
    for k,A in kernels("fit"):
        c=A.mean(0);centers[k]=c
        H=A-c[None,:]-c[:,None]+c.mean()
        H.flat[::len(fit)+1]+=1.
        alphas[k]=cho_solve(cho_factor(H,lower=True),target)
    def predict(stage):
        out={}
        for k,B in kernels(stage):
            c=centers[k];B=B-c[None,:]-B.mean(1)[:,None]+c.mean()
            out[k]=mu+B@alphas[k]
            check(np.isfinite(out[k]).all(),"Nonfinite probe")
        return out
    state=dict(fit=fit,mean=np.array([mu]),**{"alpha_"+k:v for k,v in alphas.items()},
        **{"center_"+k:v for k,v in centers.items()},**{k+"_"+s:a for (k,s),a in inds.items()})
    return predict,state

def apply_delta(probes,p):
    ans={"native":p.astype(float)}
    for k in ARMS[1:]:
        parent="text" if k=="global" else "global"
        ans[k+"_add"]=p.astype(float)+(probes[k]-probes[parent]).clip(-.25,.25)
    return ans
def hard_audit(y,preds,meta):
    p=np.stack([a["native"] for a in preds]);v=y!=0
    err=((p>0)!=(y>0))&v;hard=err.all(0)
    def describe(mask):
        return dict(n=int(mask.sum()),weak=int(sum(mask&(abs(y)<=1)&v)),negative=int(sum(mask&(y<0))),
          strong=int(sum(mask&(abs(y)>2))),frame_stats={k:brief(x[mask]) for k,x in meta.items()} if mask.any() else {})
    return dict(common=describe(hard),common_correct=describe(v&~err.any(0)),nonzero_errors=int(err.sum()),
       common_errors=int(3*hard.sum()),common_corrected_by_ordered=[int(sum(hard&((a["ordered_add"]>0)==(y>0)))) for a in preds])
def changes(y,p,q):
    ix=y!=0;before=((p>0)!=(y>0))&ix;after=((q>0)!=(y>0))&ix;d=abs(p-y)-abs(q-y)
    return dict(fixed=int(sum(before&~after)),broken=int(sum(~before&after)),nonzero_errors=int(after.sum()),
        mae_gain=float(d.mean()),weak=float(d[ix&(abs(y)<=1)].mean()),medium=float(d[(abs(y)>1)&(abs(y)<=2)].mean()),
        strong=float(d[abs(y)>2].mean()),neg=float(d[y<0].mean()),pos=float(d[y>0].mean()),
        delta_abs_mean=float(abs(q-p).mean()),delta_mean=float((q-p).mean()))
def controls(scores,suffix):
    for name,keys in [("shuffle",SHUF),("donor",DONOR)]:
        scores[name+suffix]=avg([scores[k+suffix] for k in keys])
    return scores
def stage_eval(stage,ix,y,models,native,meta,out):
    result={};diag={}; video=[]; stored={}
    for f in FOLDS:
        ii=ix[f,stage];yy=y[ii].astype(float); probes=models[f](stage)
        a=native[stage,f,18]
        check(np.array_equal(yy,a["labels"]),"Scoring alignment")
        pred={s:apply_delta(probes,native[stage,f,s]["native"]) for s in SEEDS}
        stored[f]=(yy,a["groups"],probes,pred)
        np.savez_compressed(out/(stage+"_"+f+".npz"),ids=a["ids"],groups=a["groups"],labels=yy,
            **{"probe_"+k:x for k,x in probes.items()},**{str(s)+"_"+k:v for s,z in pred.items() for k,v in z.items()})
        diag[f]=dict(hard=hard_audit(yy,list(pred.values()),{k:v[ii] for k,v in meta.items()}),
                     changes={str(s):changes(yy,p["native"],p["ordered_add"]) for s,p in pred.items()})
    if stage=="outer":
        a,b=stored["D"],stored["E"]
        cat=lambda p,q:np.concatenate([p,q])
        stored["DE"]=(cat(a[0],b[0]),cat(a[1],b[1]),{k:cat(a[2][k],b[2][k]) for k in ARMS},
            {s:{k:cat(a[3][s][k],b[3][s][k]) for k in TRANSFER} for s in SEEDS})
    for f,(yy,gg,probes,pred) in stored.items():
        direct=controls({k:score(yy,p) for k,p in probes.items()},"")
        moves={str(s):controls({k:score(yy,p) for k,p in z.items()},"_add") for s,z in pred.items()}
        result[f]=dict(direct=direct,transfer=moves)
        if f!="DE":
            for g in np.unique(gg):
                mask=gg==g
                for s,z in pred.items():
                    delta=abs(z["native"]-yy)-abs(z["ordered_add"]-yy)
                    video.append(dict(stage=stage,fold=f,video=g,seed=s,n=int(mask.sum()),mae_gain=float(delta[mask].mean())))
        else:
            diag[f]=dict(changes={str(s):changes(yy,p["native"],p["ordered_add"]) for s,p in pred.items()})
            delta=np.mean([abs(p["native"]-yy)-abs(p["ordered_add"]-yy) for p in pred.values()],axis=0)
            loo=[float(delta[gg!=g].mean()) for g in np.unique(gg)]
            diag[f]["leave_one_video_out_gain"]=brief(loo)
            diag[f]["positive_videos"]=sum(int(delta[gg==g].mean()>0) for g in np.unique(gg))
            boot=np.zeros((5000,2))
            for fold in FOLDS:
                names=np.unique(stored[fold][1])
                parts=np.array([[delta[gg==g].sum(),(gg==g).sum()] for g in names])
                boot+=parts[rng("boot|"+fold).integers(len(names),size=(5000,len(names)))].sum(1)
            diag[f]["conditional_video_interval_95"]=np.quantile(boot[:,0]/boot[:,1],[.025,.975]).tolist()
    if stage=="selection":
        result["DE"]=dict(direct={k:avg([result[f]["direct"][k] for f in FOLDS]) for k in result["D"]["direct"]},
          transfer={s:{k:avg([result[f]["transfer"][s][k] for f in FOLDS]) for k in result["D"]["transfer"][s]}
                    for s in result["D"]["transfer"]})
    for f,r in result.items():
        z=r["transfer"];z["mean"]={k:avg([z[str(s)][k] for s in SEEDS]) for k in z["18"]}
    return result,diag,video
def screen(sel,outer):
    g=SPEC["gate"]
    def contrasts(r):
        d=r["DE"]["direct"];p=r["DE"]["transfer"]["mean"]
        return dict(direct={k:gain(d[k],d["ordered"]) for k in ("global","shuffle","donor")},
            transfer={k:gain(p[k],p["ordered_add"]) for k in ("native","shuffle_add","donor_add")})
    a,b=contrasts(sel),contrasts(outer);m=b["transfer"]["native"]
    def diff(r,f,s):
        x=r[f]["transfer"][s];return gain(x["native"],x["ordered_add"])["MAE_exact"]
    seeds={str(s):diff(outer,"DE",str(s)) for s in SEEDS}
    checks=dict(selection_direct=all(v["MAE_exact"]>=0 for v in a["direct"].values()),
        selection_transfer=all(v["MAE_exact"]>=0 for v in a["transfer"].values()),
        outer_direct=all(v["MAE_exact"]>0 for v in b["direct"].values()),
        outer_transfer=m["MAE_exact"]>=g["outer_transfer_gain"],
        controls=all(b["transfer"][k]["MAE_exact"]>=g["outer_control_gain"] for k in ("shuffle_add","donor_add")),
        both_folds=all(diff(outer,f,"mean")>0 for f in FOLDS),
        positive_seeds=sum(x>0 for x in seeds.values())>=g["positive_seeds"],
        corr=m["Corr"]>=-g["max_corr_drop"],classification=all(m[k]>=-g["max_acc_f1_drop"] for k in M[2:]))
    return dict(passed=all(checks.values()),checks=checks,selection=a,outer=b,outer_seed_mae_gain=seeds)

def tables(out,results,hist):
    rows=[];means=[];gains=[];direct=[]
    for stage,byfold in results.items():
        for f,r in byfold.items():
            for k,v in r["direct"].items():direct.append(dict(split=stage,fold=f,variant=k,**v))
            for s,z in r["transfer"].items():
                old={name:avg([hist[stage,f,t,name] for t in SEEDS]) if s=="mean" else hist[stage,f,int(s),name]
                     for name in ("base","shared","base_pbr","shared_pbr")}
                check(all(abs(z["native"][k]-old["shared_pbr"][k])<1e-10 for k in M),"Historical mean replay")
                modes=dict(old)
                modes.update({name:{k:v[k] for k in M} for name,v in z.items() if name!="native"})
                for name,v in modes.items():
                    (means if s=="mean" else rows).append(dict(split=stage,fold=f,seed=s,variant=name,**v))
                    if name!="ordered_add":gains.append(dict(split=stage,fold=f,seed=s,reference=name,**gain(v,modes["ordered_add"])))
    for name,items in [("comparison_per_seed",rows),("comparison_mean",means),("metric_gain",gains),("direct_probe",direct)]:
        csvout(out/(name+".csv"),items)

def experiment(out,inputs,prior):
    splits,native,hist=prior;ids,y,ix,docs,win,audit,meta=inputs
    write(out/"locked_manifest.json",dict(spec=SPEC,script_sha256=sha(__file__),prior_sha256=PRIOR_SHA,
        expected_data_sha256=DATA_SHA,python=sys.version,numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,
        verified_native_count=len(native),split_counts={f:splits[f]["counts"] for f in FOLDS}))
    write(out/"input_audit.json",audit)
    np.savez_compressed(out/"window_audit.npz",ids=ids,**meta)
    print("V42A_FEATURES",len(ids),flush=True);blocks=features(win,ids);models={}
    for f in FOLDS:
        print("FIT",f,flush=True)
        models[f],state=build(f,ids,ix,docs,blocks,y)
        np.savez_compressed(out/("fit_"+f+".npz"),**state)
    sel,sd,sv=stage_eval("selection",ix,y,models,native,meta,out)
    write(out/"selection.json",dict(scores=sel,diagnostics=sd))
    hashes={p.name:sha(p) for p in out.iterdir() if p.is_file()}
    write(out/"selection_lock.json",hashes)
    check(all(sha(out/k)==v for k,v in read(out/"selection_lock.json").items()),"Selection lock changed")
    print("V42A_SELECTION_LOCK_COMPLETE",flush=True)
    outer,od,ov=stage_eval("outer",ix,y,models,native,meta,out)
    write(out/"outer.json",dict(scores=outer,diagnostics=od))
    csvout(out/"by_video.csv",sv+ov)
    tables(out,dict(selection=sel,outer=outer),hist)
    gate=screen(sel,outer)
    decision="V42A_EVIDENCE_PASS_DESIGN_ONLY" if gate["passed"] else "STOP_SAFE_V42A_TEMPORAL_SCREEN_FAILED"
    report=dict(status="complete",decision=decision,spec=SPEC,screen=gate,outer_diagnostics=od,
        files={p.name:sha(p) for p in out.iterdir() if p.is_file()},original_valid_scored=False,
        original_test_scored=False,neural_optimizer_steps=0,
        limitations=["Train-derived D/E repeatedly inspected. Historical checkpoints selected on Selection. No formal Test inference.",
        "Fit-only token bags are lexical controls, not frozen BERT representations. Probes share a fold across seeds.",
        "Zero rows are excluded as a proxy, not verified padding. Time indices in audio and vision are separate, not word-aligned.",
        "Native transfer uses a bounded prediction difference. Negative evidence is limited to this feature family and action.",
        "Controls report average metrics over five separate deterministic permutations. Hard cohorts and intervals are descriptive.",
        "Primary F1 follows historical prediction-first weighting. Standard truth-first F1 appears separately in JSON."])
    write(out/"report.json",report)
    print("Outer MAE gain per seed",gate["outer_seed_mae_gain"],flush=True)
    print(decision,gate["checks"],flush=True)

def self_test():
    x=np.zeros((4,59,5),np.float32);x[0,4:57,0]=np.arange(1,54);x[1,55:,0]=2;x[2,0,0]=-np.inf
    w,info,detail=windows(x,5)
    check(detail["start"].tolist()==[4,9,9,9] and detail["lost"].tolist()==[3,0,0,0] and info["all_zero"]==2,"Window edges")
    check(np.array_equal(w[0],x[0,4:54]),"Loader convention")
    t=np.arange(45.).reshape(15,3)
    check(np.allclose(temporal(t)[:3],-temporal(t[::-1])[:3]) and np.linalg.norm(temporal(t)[:3])>0,"Signed temporal trend")
    check(not temporal(np.ones((50,2))).any() and not temporal(np.zeros((0,5))).any(),"Degenerate clip")
    ids=np.array(["v"+str(i//4)+"$_$"+str(i) for i in range(72)])
    ii={("D",s):np.arange(a,a+24) for s,a in [("fit",0),("selection",24),("outer",48)]}
    raw={k:rng(k).normal(size=(72,50,d)) for k,d in [("audio",5),("vision",20)]}
    docs={"t":[[123,150+i%9] for i in range(72)]};blocks=features(raw,ids);y=rng("y").normal(size=72)
    fn,st=build("D",ids,ii,docs,blocks,y);p=fn("outer")
    alt=y.copy();alt[24:]+=1e3
    fn2,_=build("D",ids,ii,docs,blocks,alt);q=fn2("outer")
    check(all(np.array_equal(p[k],q[k]) for k in ARMS),"Holdout labels affected prediction")
    check(set(st["donor0_outer"])==set(ii["D","outer"]),"Cross-split donor")
    check(not np.allclose(p["ordered"],p["shuffle0"]),"Ineffective shuffle")
    moves=apply_delta(p,y[48:])
    check(max(abs(v-moves["native"]).max() for v in moves.values())<=.2500001,"Transfer cap")
    print("V42A_CPU_SELF_TEST_PASS",flush=True)
def pack(out,path):
    check(not path.exists(),"Archive exists")
    with tarfile.open(path,"x:gz") as t:
        t.add(out,arcname="audit_outputs/"+out.name)
        t.add(Path(__file__),arcname=Path(__file__).name)
    with tarfile.open(path,"r:gz") as t:
        for p in out.iterdir():
            if p.is_file():
                with t.extractfile("audit_outputs/"+out.name+"/"+p.name) as f:
                    check(hashlib.sha256(f.read()).hexdigest()==sha(p),"Bad archive "+p.name)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["self-test","preflight","run"])
    parser.add_argument("--data",type=Path)
    args=parser.parse_args()
    self_test()
    if args.mode=="self-test":return
    data=args.data
    if data is None:
        data=next((p for p in [Path("/data4t/lyx/datasets/TEXT/mosi_unaligned_50_reason.pkl"),ROOT/"datasets/mosi_unaligned_50_reason.pkl"] if p.is_file()),None)
    check(data is not None and data.is_file(),"Provide --data pointing to the historical trusted MOSI pickle")
    prior=history(HIST)
    print("V42A_NATIVE_METRICS_REPLAY_PASS",flush=True)
    inputs=read_inputs(data,*prior[:2])
    print("V42A_PREFLIGHT_PASS",json.dumps(inputs[-2],ensure_ascii=False),flush=True)
    if args.mode=="preflight":return
    out=ROOT/"audit_outputs/v42a_temporal_evidence"
    archive=ROOT/"TEXT_v42a_temporal_evidence_results.tar.gz"
    if out.exists() or archive.exists():
        suffix=time.strftime("_%Y%m%d_%H%M%S")+"_"+str(os.getpid())
        out=out.with_name(out.name+suffix);archive=archive.with_name("TEXT_v42a_temporal_evidence_results"+suffix+".tar.gz")
    out.mkdir(parents=True,exist_ok=False)
    try:
        experiment(out,inputs,prior)
        pack(out,archive)
        print("V42A_ARCHIVE_CHECK_PASS",archive,flush=True)
    except Exception:
        (out/"failure.log").write_text(traceback.format_exc())
        failed=archive.with_name("TEXT_v42a_failed_"+str(time.time_ns())+".tar.gz")
        pack(out,failed);print("Failure archive",failed,flush=True)
        raise
if __name__=="__main__":main()

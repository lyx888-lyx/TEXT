"""Read-only compact result query. Usage: python TEXT_result_summary.py v47
or python TEXT_result_summary.py v47 --run audit_outputs/v47_<tag>.
No model loading; no Test access. Prints only useful experiment evidence.
"""
import argparse,csv,hashlib,json,re
from pathlib import Path
M=("MAE_exact","Corr","Mult_acc_7","Mult_acc_5","Has0_acc_2","Has0_F1_score","Non0_acc_2","Non0_F1_score")
def j(p):return json.loads(p.read_text())
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fmt(r):return " ".join([f"{float(r[M[0]]):.6f}",f"{float(r[M[1]]):.5f}"]+[f"{100*float(r[k]):.2f}" for k in M[2:]])
def delta(a,b):return " ".join([f"{float(a[M[0]])-float(b[M[0]]):+.6f}",f"{float(b[M[1]])-float(a[M[1]]):+.5f}"]+[f"{100*(float(b[k])-float(a[k])):+.2f}" for k in M[2:]])
def main():
    p=argparse.ArgumentParser();p.add_argument("version");p.add_argument("--run");a=p.parse_args()
    if not re.fullmatch(r"v[0-9]+[a-z]?",a.version):p.error("Invalid version")
    roots=Path("audit_outputs")
    runs=sorted((x for x in roots.glob(a.version+"_*") if x.is_dir()),key=lambda x:x.name)
    r=Path(a.run) if a.run else (runs[-1] if runs else None)
    if r is None or not r.is_dir():raise SystemExit("No run directory. cd /code/TEXT-audit and check version.")
    print("=== TEXT_RESULT_BEGIN ===");print("RUN",r)
    if not (r/"report.json").exists():
        print("STATUS INCOMPLETE/FAILED (no report.json)")
        for d in sorted((r/"jobs").glob("*")):
            pp=d/"progress.json"
            if pp.exists():
                z=j(pp);print("PROGRESS",d.name,z.get("completed_epochs"),z.get("best",{}))
        logs=Path("audit_logs")/r.name
        for f in sorted(logs.glob("*.log")):
            tail=f.read_text(errors="replace").splitlines()[-12:]
            if any("Traceback" in x or "Error" in x for x in tail):print("ERROR",f.name,"\n"+"\n".join(tail))
        print("=== TEXT_RESULT_END ===");return
    rep=j(r/"report.json");s=rep.get("screen",{})
    print("DECISION",rep.get("decision",rep.get("status")),"TEST_RELEASE",rep.get("original_test_release",False),"SHA",h(r/"report.json"))
    pins=rep.get("comparison_sha256",{});bad=[n for n,sha in pins.items() if not (r/n).is_file() or h(r/n)!=sha]
    print("ARTIFACT_HASH", "PASS" if pins and not bad else "UNVERIFIED" if not pins else "FAIL "+str(bad))
    print("CHECKS",json.dumps(s.get("checks",{}),separators=(",",":")))
    if (r/"locked_manifest.json").exists():
        l=j(r/"locked_manifest.json");cat=l.get("text_catalog")
        if cat:
            print("INPUT_CATALOG",json.dumps({k:v for k,v in cat.items() if not isinstance(v,str)},separators=(",",":")) if not isinstance(cat.get("total"),int) else json.dumps({k:v for k,v in cat.items() if not k.endswith("sha256")},separators=(",",":")))
    print("METRICS MAE Corr Acc7 Acc5 Has0Acc Has0F1 Non0Acc Non0F1 (classification %)")
    if (r/"comparison_per_seed.csv").exists() and (r/"comparison_mean.csv").exists():
        rows=list(csv.DictReader((r/"comparison_per_seed.csv").open()))
        means=list(csv.DictReader((r/"comparison_mean.csv").open()))
        split="valid" if any(x["split"]=="valid" for x in rows) else "outer"
        fold="original_valid" if split=="valid" else "DE_pooled";mf="original_valid" if split=="valid" else "DE"
        chosen=[x for x in rows if x["split"]==split and x["fold"]==fold]
        meanrows=[x for x in means if x["split"]==split and x["fold"]==mf]
        print("SPLIT",split,"FOLD",fold)
        for x in chosen:
            if x["variant"] in ("base","shared_pbr",a.version):print("SEED",x["seed"],x["variant"],"epoch="+str(x.get("epoch","")),fmt(x))
        for x in meanrows:print("MEAN",x["variant"],fmt(x))
        for seed in sorted(set(x["seed"] for x in chosen),key=int):
            aa=next((x for x in chosen if x["seed"]==seed and x["variant"]=="shared_pbr"),None)
            bb=next((x for x in chosen if x["seed"]==seed and x["variant"]==a.version),None)
            if aa and bb:print("GAIN",seed,delta(aa,bb))
        aa=next((x for x in meanrows if x["variant"]=="shared_pbr"),None);bb=next((x for x in meanrows if x["variant"]==a.version),None)
        if aa and bb:print("GAIN mean",delta(aa,bb),"STD_F1_GAIN",*[round(100*(float(bb[k])-float(aa[k])),4) for k in ("Has0_F1_standard_weighted","Non0_F1_standard_weighted") if k in bb])
        if split=="outer":
            for spl in ("selection","outer"):
                for fd in ("D","E"):
                    gains=[]
                    for seed in ("18","1111","1112"):
                        a0=next((x for x in rows if x["split"]==spl and x["fold"]==fd and x["seed"]==seed and x["variant"]=="shared_pbr"),None)
                        b0=next((x for x in rows if x["split"]==spl and x["fold"]==fd and x["seed"]==seed and x["variant"]==a.version),None)
                        if a0 and b0:gains.append(round(float(a0["MAE_exact"])-float(b0["MAE_exact"]),6))
                    if gains:print("FOLD_MAE_GAIN",spl,fd,gains)
    for d in sorted((r/"jobs").glob("*")):
        if (d/"training_report.json").is_file():
            z=j(d/"training_report.json");b=z["best"].get("mae",z["best"].get("single",{}));rep0=j(d/"replay.json") if (d/"replay.json").exists() else {}
            pg=j(d/"progress.json") if (d/"progress.json").exists() else {}
            print("JOB",d.name,"epochs",pg.get("completed_epochs"),"best",b.get("epoch"),"replay_max_abs",rep0.get("max_abs","missing"))
    aud=[j(x) for x in sorted((r/"audit").glob("*.json"))]
    if aud and all("frozen_mae" in x for x in aud):
        print("FROZEN_MEAN",json.dumps({"native":round(sum(x["native_mae"] for x in aud)/len(aud),6),**{k:round(sum(x["frozen_mae"][k] for x in aud)/len(aud),6) for k in aud[0]["frozen_mae"]}},separators=(",",":")))
    if rep.get("diagnostic"):print("DIAGNOSTIC",json.dumps(rep["diagnostic"],separators=(",",":")))
    print("=== TEXT_RESULT_END ===")
if __name__=="__main__":main()

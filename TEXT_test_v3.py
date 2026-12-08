"""Fixed-checkpoint exploratory test evaluation for the five V3 screening runs.

No training, no checkpoint/threshold search on test. Requires complete runs
and replays their saved validation predictions before opening the test split.
This is an exploratory test release, not a pristine final holdout.
Run from repo root; only use trusted local pickle/checkpoint files.
"""
import argparse
import csv
import gc
import json
import math
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from core.dataset import MMDataset
from core.metric import MetricsTop
from TEXT_train_v3 import TEXTV3, VARIANTS, evaluate, load_split, atomic_json
from TEXT_valid_audit import seed_all, sha256

CANDIDATES = ("v30", "v31", "v32", "v34a", "v34")
METRICS = ("Has0_acc_2", "Has0_F1_score", "Non0_acc_2", "Non0_F1_score",
           "Mult_acc_3", "Mult_acc_5", "Mult_acc_7", "MAE", "Corr", "MAE_exact")
# MOSI reference only, from TEXT paper Table 1 (arXiv:2512.22741).
# No Acc-3 reference. Paper rounded MAE is also used for exact-MAE comparison.
PAPER = dict(Has0_acc_2=.8644, Has0_F1_score=.8655, Non0_acc_2=.8872,
             Non0_F1_score=.8876, Mult_acc_5=.5262, Mult_acc_7=.4592,
             MAE=.666, Corr=.829)
MATCH = ("dataset", "seed", "epochs", "batch_size", "depth", "num_experts",
         "top_k", "capacity_factor", "text_bert", "data_sha256",
         "bert_config_sha256", "scheduler_horizon", "train_routing",
         "valid_routing", "primary_selection")


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def metric_match(a, b, tol):
    for k in METRICS:
        require(k in a and k in b and math.isfinite(float(a[k])) and
                abs(float(a[k])-float(b[k])) <= tol, f"Metric mismatch: {k}: {a.get(k)} vs {b.get(k)}")


def preflight(args):
    data_hash = sha256(args.data)
    bert_hash = sha256(Path(args.bert_path) / "config.json")
    reference = None
    manifest = []
    for variant in CANDIDATES:
        run = Path(args.runs) / f"v3_mosi_{variant}_seed{args.seed}"
        report = read_json(run / "report.json")
        config = read_json(run / "config.json")
        progress = read_json(run / "progress.json")
        require(report["status"] == "complete", f"Incomplete: {run}")
        require(config == report["config"], f"Config/report mismatch: {run}")
        require(config["variant"] == variant and config["dataset"] == "mosi"
                and config["seed"] == args.seed and config["epochs"] == 200,
                f"Unexpected variant/seed/budget: {run}")
        require(config["protocol"] == "train only; validation only; no test scoring",
                f"Unexpected training protocol: {run}")
        require(config["valid_routing"] == "deterministic no-drop, fixed sample order"
                and config["primary_selection"] == "minimum unrounded Valid MAE; earliest tie",
                f"Unexpected selection protocol: {run}")
        require(config["data_sha256"] == data_hash and config["bert_config_sha256"] == bert_hash,
                f"Dataset/BERT config fingerprint mismatch: {run}")
        expected = VARIANTS[variant]
        require((config["alignment"], config["loss"], config["clue_drop_probability"]) == expected,
                f"Variant mismatch: {run}")
        signature = {k: config[k] for k in MATCH}
        if reference is None:
            reference = signature
        require(signature == reference, f"Non-matching training setup: {run}")
        with open(run / "history.csv", newline="") as f:
            hist = list(csv.DictReader(f))
        require([int(r["epoch"]) for r in hist] == list(range(1, 201)),
                f"Incomplete or duplicate history: {run}")
        require(all(math.isfinite(float(r["MAE_exact"])) for r in hist),
                f"Nonfinite history: {run}")
        require(progress["completed_epochs"] == 200 and report["last_epoch"]["epoch"] == 200,
                f"Progress mismatch: {run}")
        best = min(hist, key=lambda r: (float(r["MAE_exact"]), int(r["epoch"])))
        require(int(best["epoch"]) == report["best_mae"]["epoch"] ==
                progress["best_mae"]["epoch"], f"Selected epoch mismatch: {run}")
        metric_match(best, report["best_mae"], 1e-8)
        metric_match(progress["best_mae"], report["best_mae"], 1e-8)
        ckpt = run / "best_mae.pth"
        valid_npz = run / "best_mae_valid.npz"
        manifest.append(dict(variant=variant, run=str(run.resolve()), checkpoint=str(ckpt.resolve()),
                             checkpoint_sha256=sha256(ckpt), valid_npz=str(valid_npz.resolve()),
                             valid_npz_sha256=sha256(valid_npz), config=config,
                             selected_epoch=int(best["epoch"]), valid_metrics=report["best_mae"]))
    return manifest, reference


def model_args(config, args):
    return SimpleNamespace(dataset=config["dataset"], seed=config["seed"], data=args.data,
                           bert_path=args.bert_path, device_obj=args.device_obj,
                           batch_size=config["batch_size"], depth=config["depth"],
                           num_experts=config["num_experts"], top_k=config["top_k"],
                           capacity_factor=config["capacity_factor"], text_bert=config["text_bert"])


def restore(item, args):
    require(sha256(item["checkpoint"]) == item["checkpoint_sha256"], "Checkpoint changed after lock")
    cfg = item["config"]
    ma = model_args(cfg, args)
    seed_all(ma.seed)
    model = TEXTV3(ma, cfg["alignment"])
    checkpoint = torch.load(item["checkpoint"], map_location="cpu")
    require(checkpoint["config"] == cfg and checkpoint["epoch"] == item["selected_epoch"],
            f"Checkpoint metadata mismatch: {item['variant']}")
    require(checkpoint["epoch_semantics"] == "actual completed epoch", "Unknown epoch semantics")
    metric_match(checkpoint["metrics"], item["valid_metrics"], 1e-8)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    del checkpoint
    require(sum(p.numel() for p in model.parameters() if p.requires_grad) ==
            cfg["trainable_parameters"], "Parameter count mismatch")
    model.to(args.device_obj).eval().requires_grad_(False)
    return model, ma


def cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_test(ma):
    opt = SimpleNamespace(dataPath=ma.data, datasetName=ma.dataset, use_bert=True,
                          text_bert=ma.text_bert, train_mode="regression",
                          need_data_aligned=True, need_truncated=True,
                          need_normalize=False, seq_lens=[50,50,50])
    ds = MMDataset(opt, mode="test")
    t = {k: torch.as_tensor(v, dtype=torch.float32) for k,v in
         dict(text=ds.text, audio=ds.audio, visual=ds.vision,
              audio_clue=ds.audio_clue_bert, visual_clue=ds.visual_clue_bert).items()}
    y = torch.as_tensor(ds.labels["M"], dtype=torch.float32).reshape(-1)
    ids = np.asarray([str(x) for x in ds.ids])
    n = len(y)
    shapes = dict(text=(n,3,50), audio=(n,50,5), visual=(n,50,20),
                  audio_clue=(n,3,50), visual_clue=(n,3,50))
    require(n == 686 and len(ids) == n and len(np.unique(ids)) == n,
            "Unexpected MOSI test size or duplicate IDs")
    require(all("$_$" in s for s in ids), "Unknown video ID format")
    require(torch.isfinite(y).all().item(), "Nonfinite test labels")
    for k, v in t.items():
        require(tuple(v.shape) == shapes[k] and torch.isfinite(v).all().item(),
                f"Invalid test tensor: {k}")
    return t, y, ids, np.asarray([s.split("$_$",1)[0] for s in ids])


def improvements(base, candidate):
    return {k: float(base[k]-candidate[k] if k.startswith("MAE")
                     else candidate[k]-base[k]) for k in base if k in candidate}


def group_bootstrap(delta, groups, seed):
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    sums = np.array([delta[groups==k].sum() for k in unique])
    counts = np.array([(groups==k).sum() for k in unique])
    ix = rng.integers(0, len(unique), (10000, len(unique)))
    draws = sums[ix].sum(1)/counts[ix].sum(1)
    return np.quantile(draws, [.025,.975]).tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", default="audit_outputs")
    p.add_argument("--data", required=True)
    p.add_argument("--bert-path", required=True)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--seed", type=int, default=18)
    p.add_argument("--out", required=True)
    p.add_argument("--release-test", action="store_true",
                   help="Explicitly authorize this exploratory test release after validation replay")
    args = p.parse_args()
    args.device_obj = torch.device("cpu" if args.device < 0 else f"cuda:{args.device}")
    manifest, signature = preflight(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    locked = dict(protocol="exploratory MOSI test release; all five prespecified best_valid_mae checkpoints",
                  test_authorized=args.release_test, candidate_order=CANDIDATES,
                  git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  device=str(args.device_obj), torch_version=str(torch.__version__),
                  config_signature=signature, candidates=manifest,
                  inference="eval; deterministic no-drop; original training batch size; fixed order",
                  replay_tolerance_max_abs=0.002, replay_tolerance_mean_abs=0.0002,
                  limitations=["One seed only; test may influence future research decisions.",
                               "Paper comparisons are descriptive, with different evaluation protocols.",
                               "BERT config fingerprint is not a hash of all pretrained weights.",
                               "Original pickle loader deserializes whole container.",
                               "Group bootstrap is descriptive and not corrected for model selection."])
    atomic_json(out/"locked_manifest.json", locked)
    ma = model_args(manifest[0]["config"], args)
    valid, vy, vids, vg = load_split(ma, "valid")
    metric = MetricsTop().getMetics("mosi")
    require(len(vy)==229, "Unexpected MOSI validation size")
    replay = {}
    for item in manifest:
        model, ma = restore(item,args)
        require(sha256(item["valid_npz"]) == item["valid_npz_sha256"], "Saved valid predictions changed")
        with np.load(item["valid_npz"], allow_pickle=False) as z:
            require(np.array_equal(vids,z["ids"]) and np.array_equal(vy.numpy(),z["labels"])
                    and np.array_equal(vg,z["groups"]), "Validation sample binding mismatch")
            saved = z["pred"].reshape(-1)
        require(saved.shape == (len(vy),) and np.isfinite(saved).all(), "Invalid saved validation predictions")
        metrics, pred, _ = evaluate(model,valid,vy,ma,metric)
        delta = np.abs(pred-saved)
        max_delta, mean_delta = float(delta.max()), float(delta.mean())
        require(max_delta<=.002 and mean_delta<=.0002,
                f"Validation replay failed {item['variant']}: max={max_delta}, mean={mean_delta}")
        require(abs(metrics["MAE_exact"]-item["valid_metrics"]["MAE_exact"])<=.0002,
                "Replayed validation MAE mismatch")
        replay[item["variant"]] = dict(max_abs=max_delta,mean_abs=mean_delta,metrics=metrics)
        print(f"VALID_REPLAY_PASS {item['variant']} epoch={item['selected_epoch']} "
              f"MAE={metrics['MAE_exact']:.6f} max_delta={max_delta:.6g}",flush=True)
        del model
        cleanup()
    atomic_json(out/"validation_replay.json",replay)
    if not args.release_test:
        print("PREFLIGHT_PASS: no test split evaluated; use a new --out with --release-test to evaluate.",flush=True)
        return
    del valid
    require(sha256(args.data)==signature["data_sha256"], "Data changed after lock")
    # Check train group provenance before scoring test.
    train,ty,tids,tg=load_split(ma,"train")
    require(len(ty)==1284, "Unexpected MOSI train size")
    del train,ty
    test,y,ids,groups=load_test(ma)
    require(not set(groups)&(set(tg)|set(vg)), "Train/valid/test video overlap")
    require(not set(ids)&(set(tids)|set(vids)), "Train/valid/test ID overlap")
    results, arrays = {}, {}
    for item in manifest:
        model, ma = restore(item,args)
        m,pred,gates = evaluate(model,test,y,ma,metric)
        name=item["variant"]
        arrays[name]=pred
        if gates is not None:
            arrays[name+"_gate_means"]=gates
        results[name]=dict(epoch=item["selected_epoch"],valid=item["valid_metrics"],test=m)
        print(f"TEST {name} MAE={m['MAE_exact']:.6f} Corr={m['Corr']:.4f} "
              f"Non0_Acc2={m['Non0_acc_2']:.4f} Acc7={m['Mult_acc_7']:.4f}",flush=True)
        del model
        cleanup()
    labels=y.numpy()
    base_error=np.abs(arrays["v30"]-labels)
    for name,r in results.items():
        r["improvement_vs_v30"]=improvements(results["v30"]["test"],r["test"])
        r["improvement_vs_paper"]=improvements(PAPER,r["test"])
        delta=base_error-np.abs(arrays[name]-labels)
        r["mae_gain_group_bootstrap_95ci"]=group_bootstrap(delta,groups,args.seed)
        r["subgroups"]={}
        for key,mask in dict(negative=labels<0,neutral=labels==0,positive=labels>0,
                             weak=np.abs(labels)<=.5,
                             medium=(np.abs(labels)>.5)&(np.abs(labels)<2),
                             strong=np.abs(labels)>=2).items():
            if mask.any():
                r["subgroups"][key]=dict(n=int(mask.sum()),mae=float(np.abs(arrays[name][mask]-labels[mask]).mean()),
                                         gain_vs_v30=float(delta[mask].mean()))
    np.savez_compressed(out/"test_predictions.npz",labels=labels,ids=ids,groups=groups,**arrays)
    report=dict(status="complete",protocol=locked["protocol"],n_test=len(y),
                n_test_groups=len(np.unique(groups)),reference_paper=PAPER,
                paper_reference="TEXT arXiv:2512.22741 Table 1; rounded reported values",
                results=results,limitations=locked["limitations"])
    atomic_json(out/"test_report.json",report)
    columns=["variant","epoch","valid_MAE_exact"]+list(METRICS)+["MAE_gain_vs_v30","MAE_gain_vs_paper"]
    with open(out/"test_summary.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=columns)
        w.writeheader()
        for name,r in results.items():
            w.writerow(dict(variant=name,epoch=r["epoch"],valid_MAE_exact=r["valid"]["MAE_exact"],
                            **r["test"],MAE_gain_vs_v30=r["improvement_vs_v30"]["MAE_exact"],
                            MAE_gain_vs_paper=PAPER["MAE"]-r["test"]["MAE_exact"]))
    print("V3_TEST_COMPLETE",out.resolve(),flush=True)


if __name__=="__main__":
    main()

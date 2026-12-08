"""Valid-only, checkpoint-frozen diagnostics for the original TEXT model.

No training, no test split evaluation, no edits to original model files.
Use trusted checkpoints and pickle datasets only.
"""
import argparse
import hashlib
import json
import math
import random
from datetime import datetime
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import torch
from core.dataset import MMDataset
from core.metric import MetricsTop
from model.TEXT import TEXT
from model.module_layer import Sample_SparseMoE


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def deterministic_router(self, router_input):
    logits = self.topkroute_linear(router_input.mean(dim=1))
    top_logits, indices = logits.topk(self.top_k, dim=-1)
    sparse = torch.full_like(logits, float("-inf")).scatter(-1, indices, top_logits)
    return torch.softmax(sparse, dim=-1), indices


def capacity_stats(weights, indices, capacity):
    """Reconstruct the original dispatch mask (same sort and per-expert truncation)."""
    b, k = indices.shape
    experts = weights.shape[1]
    flat = indices.reshape(-1)
    sorted_experts, order = torch.sort(flat)
    counts = torch.bincount(sorted_experts, minlength=experts)
    starts = torch.cumsum(counts, dim=0) - counts
    within = torch.arange(flat.numel(), device=flat.device) - starts[sorted_experts]
    keep = within < capacity
    samples = torch.arange(b, device=flat.device).repeat_interleave(k)[order]
    sorted_weights = weights.gather(1, indices).reshape(-1)[order]
    mass = weights.new_zeros(b)
    mass.index_add_(0, samples[keep], sorted_weights[keep])
    kept = torch.zeros(b, device=flat.device, dtype=torch.long)
    kept.index_add_(0, samples[keep], torch.ones_like(samples[keep]))
    accepted = torch.bincount(sorted_experts[keep], minlength=experts)
    return counts, accepted, mass, kept


class RoutingAudit:
    """Instrument the original dispatch, optionally normalize retained weight mass."""
    def __init__(self, model):
        self.layers = [m for m in model.modules() if isinstance(m, Sample_SparseMoE)]
        if not self.layers:
            raise RuntimeError("No Sample_SparseMoE found; incompatible model version")
        self.originals = [(m.router.forward, m.capacity_factor) for m in self.layers]
        self.handles = []
        self.records = []
        self.renorm = False
        self.batch_rows = None
        self.sample_stats = None
        self.last_mass = {}
        for i, layer in enumerate(self.layers):
            self.handles.append(layer.router.register_forward_hook(self.router_hook(i, layer)))
            self.handles.append(layer.register_forward_hook(self.output_hook(i)))

    def configure(self, deterministic=False, no_drop=False, renorm=False, n=0):
        self.renorm = renorm
        self.last_mass.clear()
        self.records = []
        self.sample_stats = []
        for layer, (forward, factor) in zip(self.layers, self.originals):
            layer.router.forward = (MethodType(deterministic_router, layer.router)
                                    if deterministic else forward)
            # Capacity >= B ensures every selected expert can accept every sample.
            layer.capacity_factor = (layer.num_experts + 1.0) if no_drop else factor
            self.records.append(dict(requested=np.zeros(layer.num_experts, dtype=np.int64),
                                     accepted=np.zeros(layer.num_experts, dtype=np.int64),
                                     zero=0, partial=0, mass_sum=0.0, samples=0))
            self.sample_stats.append(dict(mass=np.zeros(n), kept=np.zeros(n, dtype=np.int64)))

    def router_hook(self, i, layer):
        def hook(_module, _inputs, output):
            weights, indices = output
            b, k = indices.shape
            cap = max(1, int(b * k / layer.num_experts * layer.capacity_factor))
            requested, accepted, mass, kept = capacity_stats(weights, indices, cap)
            self.last_mass[i] = mass
            r = self.records[i]
            r["requested"] += requested.cpu().numpy()
            r["accepted"] += accepted.cpu().numpy()
            r["zero"] += int((kept == 0).sum().item())
            r["partial"] += int(((kept > 0) & (kept < k)).sum().item())
            r["mass_sum"] += float(mass.sum().item())
            r["samples"] += b
            self.sample_stats[i]["mass"][self.batch_rows] = mass.cpu().numpy()
            self.sample_stats[i]["kept"][self.batch_rows] = kept.cpu().numpy()
        return hook

    def output_hook(self, i):
        def hook(_module, _inputs, output):
            if self.renorm:
                mass = self.last_mass[i].to(output.dtype)
                # A fully dropped sample has a zero expert output; leave it zero.
                denom = torch.where(mass > 0, mass, torch.ones_like(mass))
                return output / denom[:, None, None]
        return hook

    def report(self):
        rows = []
        for i, r in enumerate(self.records):
            req = int(r["requested"].sum())
            acc = int(r["accepted"].sum())
            rows.append(dict(layer=i + 1, requested=r["requested"].tolist(),
                             accepted=r["accepted"].tolist(),
                             dropped=req - acc, drop_rate=(req - acc) / req,
                             zero_samples=r["zero"], partial_samples=r["partial"],
                             mean_retained_mass=r["mass_sum"] / r["samples"]))
        return rows

    def close(self):
        for h in self.handles:
            h.remove()
        for layer, (forward, factor) in zip(self.layers, self.originals):
            layer.router.forward = forward
            layer.capacity_factor = factor


def metric_dict(metric, pred, labels):
    out = metric(torch.from_numpy(pred), torch.from_numpy(labels))
    out = {k: float(v) for k, v in out.items()}
    out["MAE_exact"] = float(np.mean(np.abs(pred.astype(np.float64) - labels)))
    return out


def summary(records):
    result = {}
    for key in records[0]["metrics"]:
        values = np.array([r["metrics"][key] for r in records])
        result[key] = dict(mean=float(values.mean()), std=float(values.std(ddof=0)))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["mosi", "mosei"], default="mosi")
    p.add_argument("--data", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", type=int, default=0, help="-1 for CPU")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=18)
    p.add_argument("--depth", type=int)
    p.add_argument("--num-experts", type=int, default=5)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--capacity-factor", type=float, default=1.0)
    p.add_argument("--text-bert", default="text_residual_bert")
    p.add_argument("--bert-path", default="./pretrained_model/bert-base-uncased")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    if args.repeats < 2 or args.batch_size < 1:
        p.error("Use repeats >= 2 and batch-size >= 1")
    if not 1 <= args.top_k <= args.num_experts or args.capacity_factor <= 0:
        p.error("Invalid MoE parameters")
    out = Path(args.out or ("audit_outputs/" + args.dataset + "_" +
                            datetime.now().strftime("%Y%m%d_%H%M%S")))
    out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cpu" if args.device == -1 else f"cuda:{args.device}")
    seed_all(args.seed)
    opt = SimpleNamespace(dataPath=args.data, datasetName=args.dataset,
                          use_bert=True, text_bert=args.text_bert,
                          train_mode="regression", need_data_aligned=True,
                          need_truncated=True, need_normalize=False,
                          seq_lens=[50, 50, 50])
    # The original pickle reader deserializes the whole container, but only
    # the valid split is accessed by MMDataset. No test loader is constructed.
    ds = MMDataset(opt, mode="valid")
    labels = np.asarray(ds.labels["M"], dtype=np.float32).reshape(-1)
    n = len(labels)
    if n < 2 or not np.isfinite(labels).all():
        raise RuntimeError("Invalid validation labels")
    tensors = {
        "text": torch.as_tensor(ds.text, dtype=torch.float32),
        "audio": torch.as_tensor(ds.audio, dtype=torch.float32),
        "visual": torch.as_tensor(ds.vision, dtype=torch.float32),
        "audio_clue": torch.as_tensor(ds.audio_clue_bert, dtype=torch.float32),
        "visual_clue": torch.as_tensor(ds.visual_clue_bert, dtype=torch.float32),
    }
    dims = {"mosi": (5, 20), "mosei": (74, 35)}[args.dataset]
    expected = {"text": (n, 3, 50), "audio": (n, 50, dims[0]),
                "visual": (n, 50, dims[1]), "audio_clue": (n, 3, 50),
                "visual_clue": (n, 3, 50)}
    for name, t in tensors.items():
        if tuple(t.shape) != expected[name] or not torch.isfinite(t).all():
            raise RuntimeError(f"Invalid {name}: shape={tuple(t.shape)}, expected={expected[name]}")
    depth = args.depth if args.depth is not None else {"mosi": 3, "mosei": 2}[args.dataset]
    model = TEXT(dataset=args.dataset, fusion_layer_depth=depth,
                 num_experts=args.num_experts, top_k=args.top_k,
                 capacity_factor=args.capacity_factor, dropout=0.0,
                 bert_pretrained=args.bert_path)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    saved_epoch = checkpoint.get("epoch")
    del checkpoint
    model.to(device).eval()
    model.requires_grad_(False)
    audit = RoutingAudit(model)
    metric = MetricsTop().getMetics(args.dataset)
    rng = np.random.default_rng(args.seed + 937)
    # One fixed, label-independent permutation with no self-matches.
    order = rng.permutation(n)
    donor = np.empty(n, dtype=np.int64)
    donor[order] = np.roll(order, 1)
    assert np.all(donor != np.arange(n))
    # Blank explanation is a correctly tokenized empty string, not invalid all-zero IDs.
    tok = model.bertmodel.get_tokenizer()
    blank_tokens = tok("", max_length=50, truncation=True, padding="max_length",
                       return_tensors="pt")
    blank = torch.stack([blank_tokens[k][0] for k in
                         ("input_ids", "attention_mask", "token_type_ids")]).float()
    fixed = np.arange(n)
    shuffled = rng.permutation(n)
    reverse = fixed[::-1].copy()
    all_runs = {}
    predictions = {}
    sample_arrays = {}
    def run(name, *, deterministic=False, no_drop=False, renorm=False,
            ordering=fixed, bs=None, perturb=None, repeats=1):
        bs = bs or args.batch_size
        records, preds = [], []
        for rep in range(repeats):
            seed_all(args.seed + rep)
            audit.configure(deterministic, no_drop, renorm, n)
            pred = np.empty(n, dtype=np.float32)
            with torch.no_grad():
                for offset in range(0, n, bs):
                    rows = np.asarray(ordering[offset:offset + bs], dtype=np.int64)
                    audit.batch_rows = rows
                    batch = {}
                    for key, value in tensors.items():
                        selected = value[rows]
                        if perturb and key in ("audio_clue", "visual_clue"):
                            mode, target = perturb
                            if target == "both" or key.startswith(target):
                                selected = (value[donor[rows]] if mode == "swap"
                                            else blank.unsqueeze(0).expand(len(rows), -1, -1))
                        batch[key] = selected.to(device)
                    pred[rows] = model(**batch).reshape(-1).cpu().numpy()
            if not np.isfinite(pred).all():
                raise RuntimeError("Non-finite model predictions in " + name)
            stats = audit.report()
            if no_drop and any(r["dropped"] for r in stats):
                raise RuntimeError("No-drop intervention still dropped assignments")
            m = metric_dict(metric, pred, labels)
            records.append(dict(seed=args.seed + rep, metrics=m, routing=stats))
            preds.append(pred.copy())
            for i, values in enumerate(audit.sample_stats):
                for key, array in values.items():
                    sample_arrays[f"{name}__r{rep}__l{i+1}__{key}"] = array.copy()
            print(f"{name} [{rep+1}/{repeats}] MAE={m['MAE_exact']:.6f} "
                  f"Acc2={m['Non0_acc_2']:.4f} "
                  f"drop={[round(r['drop_rate'], 4) for r in stats]}", flush=True)
        all_runs[name] = dict(batch_size=bs, deterministic=deterministic,
                              no_drop=no_drop, renorm=renorm,
                              perturb=perturb, runs=records, summary=summary(records))
        predictions[name] = np.stack(preds)

    try:
        # Original forward, fixed sample order and repeated RNG seeds.
        run("original", repeats=args.repeats)
        run("deterministic", deterministic=True)
        run("noise_no_drop", no_drop=True, repeats=args.repeats)
        run("det_no_drop", deterministic=True, no_drop=True, repeats=2)
        run("det_renorm", deterministic=True, renorm=True)
        # Reorder batches while keeping per-sample prediction alignment.
        run("det_shuffled", deterministic=True, ordering=shuffled)
        run("det_reverse", deterministic=True, ordering=reverse)
        run("det_no_drop_shuffled", deterministic=True, no_drop=True, ordering=shuffled)
        run("det_no_drop_small_batch", deterministic=True, no_drop=True,
            bs=max(1, args.batch_size // 2))
        # All clue interventions use the identical deterministic no-drop reference.
        for target in ("audio", "visual", "both"):
            run("swap_" + target, deterministic=True, no_drop=True,
                perturb=("swap", target))
        run("blank_both", deterministic=True, no_drop=True, perturb=("blank", "both"))
    finally:
        audit.close()

    reference = predictions["det_no_drop"][0]
    ref_metrics = all_runs["det_no_drop"]["runs"][0]["metrics"]
    comparisons = {}
    for name, preds in predictions.items():
        delta = preds - reference[None, :]
        m = all_runs[name]["summary"]
        comparisons[name] = {
            "delta_MAE_vs_det_no_drop": m["MAE_exact"]["mean"] - ref_metrics["MAE_exact"],
            "mean_abs_prediction_change": float(np.abs(delta).mean()),
            "max_abs_prediction_change": float(np.abs(delta).max()),
            "polarity_flip_rate_vs_det_no_drop": float(((preds > 0) != (reference[None, :] > 0)).mean()),
        }
    stability = {}
    for name in ("original", "det_no_drop"):
        arr = predictions[name]
        sd = arr.std(axis=0)
        stability[name] = dict(mean_sample_prediction_std=float(sd.mean()),
                               max_sample_prediction_std=float(sd.max()),
                               fraction_samples_polarity_changes=float(
                                   ((arr > 0).any(0) & ~(arr > 0).all(0)).mean()))
    for name in ("det_shuffled", "det_reverse"):
        delta = predictions[name][0] - predictions["deterministic"][0]
        stability[name] = dict(mean_abs_change=float(np.abs(delta).mean()),
                               max_abs_change=float(np.abs(delta).max()))
    report = dict(protocol="valid-only frozen checkpoint; no training or test metrics",
                  config=vars(args), resolved_depth=depth,
                  checkpoint_sha256=sha256(args.checkpoint),
                  data_sha256=sha256(args.data),
                  checkpoint_epoch_field=saved_epoch,
                  checkpoint_epoch_note="Original save_model stores epoch+1",
                  n_valid=n, torch_version=str(torch.__version__),
                  device=str(device), results=all_runs, comparisons=comparisons,
                  stability=stability,
                  limitations=["Fixed order differs from author's shuffled validation.",
                               "Single checkpoint; interventions are diagnostic, not trained improvements.",
                               "Clue swaps and blanks measure sensitivity, not explanation correctness.",
                               "Changing batch size/order may have small numerical effects.",
                               "No-drop can change inference compute and may mismatch training."])
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    with open(out / "audit_report.json", "w", encoding="utf-8") as f:
        json.dump(clean(report), f, indent=2, ensure_ascii=False, allow_nan=False)
    np.savez_compressed(out / "audit_predictions.npz", labels=labels,
                        ids=np.asarray([str(x) for x in ds.ids]),
                        swap_donor_indices=donor, **predictions, **sample_arrays)
    lines = ["VALID ONLY | checkpoint frozen",
             f"dataset={args.dataset} n={n} checkpoint={args.checkpoint}",
             "condition                 MAE mean     MAE std      Non0 Acc2    Acc7        Corr"]
    for name, r in all_runs.items():
        s = r["summary"]
        lines.append(f"{name:25s} {s['MAE_exact']['mean']:11.6f} "
                     f"{s['MAE_exact']['std']:11.6f} {s['Non0_acc_2']['mean']:11.4f} "
                     f"{s['Mult_acc_7']['mean']:11.4f} {s['Corr']['mean']:11.4f}")
    lines.append("\nSTABILITY\n" + json.dumps(stability, indent=2))
    lines.append("\nCOMPARISONS (reference = det_no_drop)\n" + json.dumps(comparisons, indent=2))
    lines.append("\nROUTING (first repeat per condition)\n" + json.dumps(
        {k: v["runs"][0]["routing"] for k, v in all_runs.items()}, indent=2))
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines[:3+len(all_runs)]))
    print(f"\nAUDIT_COMPLETE: {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()

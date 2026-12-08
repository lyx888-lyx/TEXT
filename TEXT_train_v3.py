"""V3 train-only / validation-only TEXT experiments.

No test loader, no test metrics. Original train-time noisy MoE and capacity
are retained in every variant; all validation uses deterministic no-drop
routing. Only trusted local pickle files and BERT weights should be used.
"""
import argparse
import csv
import gc
import json
import math
import os
from contextlib import contextmanager
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from core.dataset import MMDataset
from core.metric import MetricsTop
from core.scheduler import get_scheduler
from model.TEXT import TEXT
from model.module_layer import Sample_SparseMoE
from TEXT_valid_audit import seed_all, deterministic_router, sha256, metric_dict


# All candidates are specified before running. Single-factor contrasts:
# v30 vs v31/v32/v33; v30 vs v34a; v34a vs v34; v34 vs v35.
VARIANTS = {
    "v30": ("original", "mse", 0.0),
    "v31": ("original", "mae", 0.0),
    "v32": ("original", "mse_mae", 0.0),
    "v33": ("original", "mse_mae_polarity", 0.0),
    "v34a": ("reverse", "mse", 0.0),
    "v34": ("residual", "mse", 0.0),
    "v35": ("residual", "mse", 0.15),
    "v36": ("residual", "mse_mae", 0.0),
    "v37": ("reverse", "mse_mae", 0.0),
}
INPUT_KEYS = ("text", "audio", "visual", "audio_clue", "visual_clue")


class EvidenceGate(nn.Module):
    """Per-channel gate in the RAW evidence query coordinate system."""
    def __init__(self, dim=128):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(3 * dim),
                                 nn.Linear(3 * dim, 64),
                                 nn.GELU(), nn.Linear(64, dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, math.log(0.95 / 0.05))

    def forward(self, raw, aligned, clue):
        delta = aligned - raw
        # The projected clue summary supplies context without treating its
        # token index as a corresponding raw audio/video frame.
        context = clue[:, :1, :].expand_as(raw)
        gate = torch.sigmoid(self.net(torch.cat([raw, delta, context], dim=-1)))
        return raw + gate * delta, gate


class TEXTV3(TEXT):
    def __init__(self, args, alignment):
        super().__init__(dataset=args.dataset, fusion_layer_depth=args.depth,
                         num_experts=args.num_experts, top_k=args.top_k,
                         capacity_factor=args.capacity_factor, dropout=0.0,
                         bert_pretrained=args.bert_path)
        self.alignment = alignment
        self.last_gate_stats = None
        if alignment == "residual":
            self.audio_gate = EvidenceGate()
            self.visual_gate = EvidenceGate()

    def forward(self, text, audio, visual, audio_clue, visual_clue):
        self.last_gate_stats = None
        if self.alignment == "original":
            return super().forward(text=text, audio=audio, visual=visual,
                                   audio_clue=audio_clue, visual_clue=visual_clue)
        text = self.proj_t(self.proj_t0(self.bertmodel(text)))
        a = self.proj_a_feat(self.proj_a0(audio))
        v = self.proj_v_feat(self.proj_v0(visual))
        ea = self.proj_a_clue(self.proj_a_clue0(self.bertmodel(audio_clue)))
        ev = self.proj_v_clue(self.proj_v_clue0(self.bertmodel(visual_clue)))
        # CrossTransformerEncoder updates TARGET, so the reversed call
        # produces an output indexed by raw evidence queries (not clue tokens).
        ca = self.corss_fusion_audio(source_x=ea, target_x=a)
        cv = self.corss_fusion_visual(source_x=ev, target_x=v)
        if self.alignment == "residual":
            ca, ga = self.audio_gate(a, ca, ea)
            cv, gv = self.visual_gate(v, cv, ev)
            if not self.training:
                self.last_gate_stats = torch.stack([
                    ga.mean(dim=(1, 2)), gv.mean(dim=(1, 2))
                ], dim=1).detach()
        av = self.cross_align_a_v(ca, cv)
        z = self.text_router_moe_trans(text, torch.cat((text, av), dim=1))
        return self.cls_head(z[:, 0, :], z[:, 51, :], z[:, 102, :])


@contextmanager
def validation_routing(model):
    """Same fixed inference policy for every candidate; restore on exit."""
    saved = []
    for m in model.modules():
        if isinstance(m, Sample_SparseMoE):
            saved.append((m, m.router.forward, m.capacity_factor))
            m.router.forward = MethodType(deterministic_router, m.router)
            m.capacity_factor = m.num_experts + 1.0
    if not saved:
        raise RuntimeError("No MoE layers found")
    try:
        yield
    finally:
        for m, forward, factor in saved:
            m.router.forward = forward
            m.capacity_factor = factor


def loss_value(pred, y, loss_name):
    mse = F.mse_loss(pred, y)
    mae = F.l1_loss(pred, y)
    if loss_name == "mse":
        return mse
    if loss_name == "mae":
        return mae
    if loss_name == "mse_mae":
        return mse + 0.5 * mae
    if loss_name == "mse_mae_polarity":
        nonzero = y != 0
        polarity = (F.binary_cross_entropy_with_logits(
            pred[nonzero], (y[nonzero] > 0).float()) if nonzero.any()
            else pred.sum() * 0.0)
        return mse + 0.5 * mae + 0.2 * polarity
    raise ValueError(loss_name)


def load_split(args, split):
    assert split in ("train", "valid")
    opt = SimpleNamespace(dataPath=args.data, datasetName=args.dataset,
                          use_bert=True, text_bert=args.text_bert,
                          train_mode="regression", need_data_aligned=True,
                          need_truncated=True, need_normalize=False,
                          seq_lens=[50, 50, 50])
    ds = MMDataset(opt, mode=split)
    t = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in
         dict(text=ds.text, audio=ds.audio, visual=ds.vision,
              audio_clue=ds.audio_clue_bert, visual_clue=ds.visual_clue_bert).items()}
    y = torch.as_tensor(ds.labels["M"], dtype=torch.float32).reshape(-1)
    ids = np.asarray([str(x) for x in ds.ids])
    n = len(y)
    a, v = {"mosi": (5, 20), "mosei": (74, 35)}[args.dataset]
    expected = dict(text=(n, 3, 50), audio=(n, 50, a), visual=(n, 50, v),
                    audio_clue=(n, 3, 50), visual_clue=(n, 3, 50))
    for k, val in t.items():
        if tuple(val.shape) != expected[k] or not torch.isfinite(val).all():
            raise RuntimeError(f"Invalid {split} {k}: {tuple(val.shape)}")
    if not torch.isfinite(y).all() or len(ids) != n or len(np.unique(ids)) != n:
        raise RuntimeError(f"Invalid {split} labels or IDs")
    if not all("$_$" in s for s in ids):
        raise RuntimeError("Unverified video ID format; cannot check group overlap")
    groups = np.asarray([s.split("$_$", 1)[0] for s in ids])
    print(f"{split}: {n} examples, {len(np.unique(groups))} video groups", flush=True)
    return t, y, ids, groups


def blank_token(model):
    tok = model.bertmodel.get_tokenizer()
    enc = tok("", max_length=50, truncation=True, padding="max_length",
              return_tensors="pt")
    return torch.stack([enc[k][0] for k in
                        ("input_ids", "attention_mask", "token_type_ids")]).float()


def make_batch(t, y, ix, device):
    return {k: t[k][ix].to(device) for k in INPUT_KEYS}, y[ix].to(device)


def train_epoch(model, optimizer, data, y, args, loss_name, drop, epoch, blank):
    model.train()
    # Explicit epoch permutation, identical across all variants and seeds.
    rng = np.random.default_rng(args.seed + 100000 + epoch)
    order = rng.permutation(len(y))
    # Separate RNG for clue masking so training order never depends on drop mode.
    aug = np.random.default_rng(args.seed + 200000 + epoch)
    total = 0.0
    for start in range(0, len(order), args.batch_size):
        ix = order[start:start + args.batch_size]
        b, target = make_batch(data, y, ix, args.device_obj)
        if drop:
            # Independently blank audio/visual explanations only, never raw modalities.
            for k in ("audio_clue", "visual_clue"):
                mask = torch.from_numpy(aug.random(len(ix)) < drop).to(args.device_obj)
                b[k] = torch.where(mask[:, None, None], blank[None], b[k])
        optimizer.zero_grad(set_to_none=True)
        pred = model(**b).reshape(-1)
        loss = loss_value(pred, target, loss_name)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at epoch {epoch}")
        loss.backward()
        optimizer.step()
        total += float(loss.detach()) * len(ix)
    return total / len(y)


def evaluate(model, data, y, args, metric):
    model.eval()
    predictions, gates = [], []
    # no_drop and fixed sample order make results independent of MoE capacity
    # truncation. Train-time noisy routing is restored before the next epoch.
    with validation_routing(model), torch.no_grad():
        for start in range(0, len(y), args.batch_size):
            ix = np.arange(start, min(start + args.batch_size, len(y)))
            b, _ = make_batch(data, y, ix, args.device_obj)
            pred = model(**b).reshape(-1)
            predictions.append(pred.cpu().numpy())
            if model.last_gate_stats is not None:
                gates.append(model.last_gate_stats.cpu().numpy())
    p = np.concatenate(predictions)
    if not np.isfinite(p).all():
        raise RuntimeError("Non-finite validation prediction")
    result = metric_dict(metric, p, y.numpy())
    if any(not math.isfinite(v) for v in result.values()):
        raise RuntimeError("Non-finite validation metric")
    g = np.concatenate(gates) if gates else None
    return result, p, g


def atomic_checkpoint(path, model, epoch, metrics, config):
    tmp = path.with_suffix(".tmp")
    # No optimizer state: this is an inference/analysis checkpoint, not a resume file.
    torch.save(dict(state_dict=model.state_dict(), epoch=epoch, metrics=metrics,
                    config=config, epoch_semantics="actual completed epoch"), tmp)
    os.replace(tmp, path)


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))
    os.replace(tmp, path)


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    alignment, loss_name, drop = VARIANTS[args.variant]
    config = {k: v for k, v in vars(args).items() if k != "device_obj"}
    config.update(alignment=alignment, loss=loss_name, clue_drop_probability=drop,
                  data_sha256=sha256(args.data),
                  bert_config_sha256=sha256(Path(args.bert_path) / "config.json"),
                  protocol="train only; validation only; no test scoring",
                  train_routing="original noisy capacity-limited",
                  valid_routing="deterministic no-drop, fixed sample order",
                  primary_selection="minimum unrounded Valid MAE; earliest tie",
                  secondary_selection="maximum Valid Has0 Acc-2; earliest tie",
                  scheduler_horizon=args.epochs, torch_version=str(torch.__version__))
    atomic_json(out / "config.json", config)
    seed_all(args.seed)
    train, ty, tids, tg = load_split(args, "train")
    valid, vy, vids, vg = load_split(args, "valid")
    if set(tg) & set(vg):
        raise RuntimeError("Train/valid video groups overlap")
    # Reset after data loading, before initializing original model parameters.
    seed_all(args.seed)
    model = TEXTV3(args, alignment).to(args.device_obj)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    config["trainable_parameters"] = params
    atomic_json(out / "config.json", config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = get_scheduler(optimizer, SimpleNamespace(n_epochs=args.epochs))
    metric = MetricsTop().getMetics(args.dataset)
    blank = blank_token(model).to(args.device_obj) if drop else None
    # Gate initialization consumes RNG; align the subsequent training RNG.
    seed_all(args.seed + 300000)
    best_mae, best_acc = None, None
    history = []
    fields = None
    print(f"VARIANT={args.variant} alignment={alignment} loss={loss_name} "
          f"drop={drop} params={params} device={args.device_obj}", flush=True)
    for epoch in range(1, args.epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        loss = train_epoch(model, optimizer, train, ty, args, loss_name, drop, epoch, blank)
        metrics, pred, gate = evaluate(model, valid, vy, args, metric)
        record = dict(epoch=epoch, lr=lr, train_loss=loss, **metrics)
        if gate is not None:
            record.update(audio_gate_mean=float(gate[:, 0].mean()),
                          visual_gate_mean=float(gate[:, 1].mean()))
        history.append(record)
        if fields is None:
            fields = list(record)
        with open(out / "history.csv", "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if epoch == 1: w.writeheader()
            w.writerow(record)
        if best_mae is None or metrics["MAE_exact"] < best_mae["MAE_exact"]:
            best_mae = dict(record)
            atomic_checkpoint(out / "best_mae.pth", model, epoch, metrics, config)
            arrays = dict(pred=pred, labels=vy.numpy(), ids=vids, groups=vg)
            if gate is not None: arrays["gate_means"] = gate
            np.savez_compressed(out / "best_mae_valid.npz", **arrays)
        if best_acc is None or metrics["Has0_acc_2"] > best_acc["Has0_acc_2"]:
            best_acc = dict(record)
            # This secondary selection is reported, not used for primary decisions.
            np.savez_compressed(out / "best_acc_valid.npz", pred=pred,
                                labels=vy.numpy(), ids=vids, groups=vg)
            if args.save_acc_checkpoint:
                atomic_checkpoint(out / "best_acc.pth", model, epoch, metrics, config)
        scheduler.step()
        atomic_json(out / "progress.json", dict(completed_epochs=epoch,
                                                best_mae=best_mae, best_acc=best_acc))
        print(f"{args.variant} seed={args.seed} ep={epoch}/{args.epochs} "
              f"loss={loss:.5f} valid_MAE={metrics['MAE_exact']:.6f} "
              f"acc2={metrics['Non0_acc_2']:.4f} corr={metrics['Corr']:.4f} "
              f"best={best_mae['MAE_exact']:.6f}@{best_mae['epoch']}", flush=True)
    report = dict(status="complete", config=config, n_train=len(ty), n_valid=len(vy),
                  n_train_groups=len(np.unique(tg)), n_valid_groups=len(np.unique(vg)),
                  best_mae=best_mae, best_acc=best_acc, last_epoch=history[-1],
                  notes=["No test predictions or metrics are produced.",
                         "Valid is a development split previously inspected in V1/V2.",
                         "Original pickle reader deserializes entire container; only train/valid accessed.",
                         "V34 uses reversed query direction; V34a isolates direction change.",
                         "Gate magnitude is not calibrated explanation correctness.",
                         "One seed is screening only; confirm on multiple prespecified seeds.",
                         "Checkpoints contain weights, not optimizer/RNG state; no resume."])
    atomic_json(out / "report.json", report)
    print(json.dumps(report, indent=2), flush=True)
    print("V3_TRAIN_COMPLETE", out.resolve(), flush=True)
    del model, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    p.add_argument("--dataset", choices=["mosi", "mosei"], default="mosi")
    p.add_argument("--data", required=True)
    p.add_argument("--bert-path", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--seed", type=int, default=18)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--depth", type=int)
    p.add_argument("--num-experts", type=int, default=5)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--capacity-factor", type=float, default=1.0)
    p.add_argument("--text-bert", default="text_residual_bert")
    p.add_argument("--save-acc-checkpoint", action="store_true")
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not 1 <= args.top_k <= args.num_experts:
        p.error("Invalid epoch, batch or expert parameters")
    if args.capacity_factor <= 0:
        p.error("Invalid capacity factor")
    args.depth = args.depth or {"mosi": 3, "mosei": 2}[args.dataset]
    args.device_obj = torch.device("cpu" if args.device < 0 else f"cuda:{args.device}")
    run(args)


if __name__ == "__main__":
    main()

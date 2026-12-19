"""V43 MOSI: frozen negative controls before a single conditional training experiment.
Run as an untracked file beside TEXT_probe_v38a.py at V28 HEAD. Train-only D/E.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
import argparse, csv, hashlib, pickle, subprocess, sys, tarfile, time
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
import TEXT_probe_v38a as prev
from TEXT_probe_v38a import read, atomic, sha256, require, save_npz, load_npz

ROOT = Path(__file__).resolve().parent
PRIOR = prev.PRIOR
FOLDS, SEEDS = prev.FOLDS, prev.SEEDS
JOBS = {j: dict(fold=f, ref=s, seed=SEEDS[s]) for j, (f, s) in prev.JOBS.items()}
HIST = ROOT / "audit_outputs"
WIN = HIST / "v42a_temporal_evidence/window_audit.npz"
WINDOW_SHA = "fe75d0128bc69d6c3e2fef8ece6c0759221c05b76f9cc2ac906f92e04b445ded"
if not WIN.is_file() or sha256(WIN) != WINDOW_SHA:
    WIN = next(
        (
            p
            for p in sorted(HIST.glob("v42a_temporal_evidence_*/window_audit.npz"))
            if p.is_file() and sha256(p) == WINDOW_SHA
        ),
        WIN,
    )
PINS = {
    "TEXT_probe_v38a.py": "ed7944511f670178f5f8b5642dc4a48bbc3478797ee20afcc2ab6f69a05a0d96",
    str(WIN.relative_to(ROOT)): WINDOW_SHA,
}
CASES = (
    "native",
    "shuffle_a",
    "shuffle_v",
    "early_keys",
    "shared_valid",
    "joint_keys",
    "shift_plus",
    "shift_minus",
    "overlap",
)
M = (
    "MAE_exact",
    "Corr",
    "Mult_acc_7",
    "Mult_acc_5",
    "Has0_acc_2",
    "Has0_F1_score",
    "Non0_acc_2",
    "Non0_F1_score",
)
METRICS = M + ("Has0_F1_standard_weighted", "Non0_F1_standard_weighted")
SPEC = dict(
    version="43.1",
    head=prev.HEAD,
    jobs=JOBS,
    pins=PINS,
    arms=list(CASES),
    hypothesis="normalized elapsed intervals for opposite AV gate logits only, uniform sampling and same boundaries assumed",
    support="both zero-start contiguous uncut 4..49 rows and count agrees with metadata, else exact native",
    controls="source-gate grid rotated +/- floor(source length/4) before identical projection; input shuffles separate",
    frozen="in each fold on Selection and Outer mean MAE better than native and average rotated control; >=2 positive pooled seeds vs native and rotated; sensitivity above 1e-6",
    training="V27 optimizer, initialization, order, PBR, Shared, 200 epochs, earliest min Selection MAE; all six locked and replayed first",
    promote="mean selection MAE not worse, pooled outer gain >=0.003, positive in each fold and >=2 seeds, other seven nondecrease, Acc5 or Acc7 up",
    original_valid_scored=False,
    original_test_scored=False,
)


def runtime():
    global old, v25, v15, dual, tr, det, strict, metric_dict, MetricsTop, EPOCHS
    import TEXT_train_v27 as old
    from TEXT_train_v27 import v25, v15, dual, tr, det, strict, metric_dict, MetricsTop, EPOCHS

    require(EPOCHS == 200 and old.CAP == 0.25 and old.LAMBDA == 1.0, "Original protocol mismatch")


def paths(tag):
    global OUT, LOG, ARCHIVE
    require(tag.isascii() and tag.replace("_", "").isalnum(), "Invalid run name")
    OUT = HIST / ("v43_" + tag)
    LOG = ROOT / "audit_logs" / ("v43_" + tag)
    ARCHIVE = ROOT / ("TEXT_v43_" + tag + "_results.tar.gz")


def eligible(w):
    n = len(w["ids"])
    ok = np.ones(n, bool)
    lengths = []
    for m in ("audio", "vision"):
        k = lambda name: w[m + "_" + name]
        v = k("nz_in")
        ok &= (
            (k("start") == 0)
            & (k("internal_zero") == 0)
            & (k("lost") == 0)
            & (v == k("reported_length"))
            & (v >= 4)
            & (v < 50)
        )
        lengths.append(v)
    return np.where(ok[:, None], np.stack(lengths, 1), 0).astype(np.int64)


def catalog():
    require(sha256(WIN) == PINS[str(WIN.relative_to(ROOT))], "V42A window archive mismatch")
    w = load_npz(WIN)
    lens = eligible(w)
    require(
        len(set(w["ids"])) == len(lens) == 1284 and int((lens[:, 0] > 0).sum()) == 758, "Support changed"
    )
    return w, lens


def raw_check(path):
    require(sha256(path) == v15.DATA_SHA, "Unknown MOSI pickle")
    w, lengths = catalog()
    with open(path, "rb") as src:
        x = pickle.load(src)["train"]
    require([str(i) for i in x["id"]] == w["ids"].tolist(), "Train ID order")
    info = dict(
        eligible=int((lengths[:, 0] > 0).sum()),
        timestamp_like_fields={
            str(k): list(np.shape(x[k])) if isinstance(x[k], np.ndarray) else type(x[k]).__name__
            for k in x
            if any(t in str(k).lower() for t in ("time", "stamp", "interval", "fps", "start", "end_time"))
        },
        physical_synchrony="unverified; no inferred sampling rate",
    )
    for m in ("audio", "vision"):
        a = np.asarray(x[m], dtype=np.float32).copy()
        a[np.isneginf(a)] = 0
        nz = np.any(a != 0, 2)
        r = np.asarray(x[m + "_lengths"]).reshape(-1)
        require(
            np.array_equal(r, w[m + "_reported_length"]) and np.array_equal(nz.sum(1), w[m + "_nz_total"]),
            "Raw metadata " + m,
        )
        i = lengths[:, 0] > 0
        require(
            np.array_equal(nz[i], np.arange(nz.shape[1])[None, :] < r[i, None]),
            "Support not contiguous " + m,
        )
        info[m] = dict(length_conflicts=int((nz.sum(1) != r).sum()), outside=int((nz[:, 50:].any(1)).sum()))
    for key in ("text_residual_bert", "audio_clue_bert", "visual_clue_bert"):
        tok = np.asarray(x[key])
        info[key] = dict(
            clipped=int(tok[:, 1, 50:].any(1).sum()),
            no_active_sep_first50=int((~((tok[:, 0, :50] == 102) & (tok[:, 1, :50] == 1)).any(1)).sum()),
        )
    return info


def attach(full):
    x, y, ids, g = full
    w, lens = catalog()
    require(np.array_equal(ids, w["ids"]), "Loader ID mismatch")
    ok = lens[:, 0] > 0
    for i, k in enumerate(("audio", "visual")):
        nz = np.any(x[k].cpu().numpy() != 0, axis=2)
        require(
            np.array_equal(nz[ok], np.arange(50)[None, :] < lens[ok, i, None]),
            "Loader window mismatch " + k,
        )
    return dict(x, v43_lengths=torch.from_numpy(lens)), y, ids, g


# Each target row is an average of source gate logits across its normalized interval.
# Intersection lengths are computed on an integer grid of width src*dst.
def transport(src, dst, shift=0):
    s, t = int(src), int(dst)
    mat = np.eye(51, dtype=np.float32)
    if not s and not t:
        return mat
    require(4 <= s < 50 and 4 <= t < 50 and shift in (-1, 0, 1), "Bad transport size")
    i = np.arange(t)[:, None]
    j = np.arange(s)[None, :]
    overlap = np.maximum(0, np.minimum((i + 1) * s, (j + 1) * t) - np.maximum(i * s, j * t))
    mat[1 : t + 1] = 0
    mat[1 : t + 1, 1 : s + 1] = np.roll(overlap, shift * (s // 4), axis=1) / s
    return mat


def remap(projected, weights):
    x, w = projected.chunk(2, -1)
    require(w.shape[1] == 51 and weights.shape == (len(w), 51, 51), "Gate shape")
    # Preserve untouched rows bit for bit, even with reduced precision matmul.
    identity = weights.diagonal(dim1=1, dim2=2).eq(1).unsqueeze(-1)
    return torch.cat((x, torch.where(identity, w, torch.bmm(weights, w))), dim=-1)


def permutation(ids, lengths, side):
    idx = np.tile(np.arange(50), (len(ids), 1))
    for row, (sample, n) in enumerate(zip(ids, lengths[:, side])):
        key = ("v43|" + str(side) + "|" + str(sample)).encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
        if n:
            idx[row, :n] = rng.permutation(n)
    return idx


@contextmanager
def intervention(model, mode, ids=None, lengths=None):
    """Set up per-batch state using the exact indices from V27. Restore on exit."""
    require(mode in CASES, "Unknown mode")
    if mode == "native":
        yield
        return
    original = tr.make_batch
    handles = []
    state = {}
    seen = {}
    cache = {}
    shift = {"shift_plus": 1, "shift_minus": -1, "overlap": 0}.get(mode)
    side = {"shuffle_a": 0, "shuffle_v": 1}.get(mode)
    if side is not None:
        order = permutation(ids, lengths, side)

    def batch(data, y, ix, device):
        b, target = original(data, y, ix, device)
        lens = data["v43_lengths"][ix].numpy()
        if side is not None:
            k = ("audio", "visual")[side]
            idx = torch.as_tensor(order[ix], device=device)
            b[k] = torch.gather(b[k], 1, idx[:, :, None].expand_as(b[k]))
        if shift is not None:
            for k in range(2):
                mats = []
                for l in lens:
                    a, c = int(l[k]), int(l[1 - k])
                    if (a, c) not in cache:
                        cache[a, c] = transport(a, c, shift)
                    mats.append(cache[a, c])
                state[k] = torch.as_tensor(np.stack(mats), device=device)
        elif side is None:
            ll = torch.as_tensor(lens, device=device)
            masks = [
                (torch.arange(51, device=device)[None, :] <= n[:, None]) | (n[:, None] == 0) for n in ll.T
            ]
            state.update({0: masks[0], 1: masks[1], 2: torch.cat((torch.ones_like(masks[0]), *masks), 1)})
        state["batches"] = state.get("batches", 0) + 1
        return b, target

    def hook(layer, k, kind):
        key = len(handles)
        seen[key] = 0

        def modify(mod, args, out):
            seen[key] += 1
            if kind == "gate":
                return remap(out, state[k])
            mask = state[k][:, 1:, None]
            # The downstream V25 patch takes the ordinary mean, so replace
            # excluded Q rows with the valid mean, leaving summary alone.
            tail = out[:, 1:]
            mean = (tail * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True)
            return torch.cat([out[:, :1], torch.where(mask, tail, mean)], 1)

        def before(mod, args):
            seen[key] += 1
            return (args[0].masked_fill(~state[k][:, None, None, :], float("-inf")),)

        handles.append(
            layer.register_forward_pre_hook(before)
            if kind == "keys"
            else layer.register_forward_hook(modify)
        )

    try:
        tr.make_batch = batch
        for i, m in enumerate(("audio", "visual")):
            if shift is not None:
                hook(getattr(model.cross_align_a_v, m + "_in_proj"), i, "gate")
            if mode == "early_keys":
                hook(
                    getattr(model, ("proj_a_feat", "proj_v_feat")[i]).encoder.layers[0][0].fn.attend,
                    i,
                    "keys",
                )
            if mode == "shared_valid":
                hook(
                    getattr(model, "corss_fusion_" + m).CrossTransformerEncoder.layers[0][0].norm_q,
                    i,
                    "mean",
                )
        if mode == "joint_keys":
            for att, _ in model.text_router_moe_trans.encoder.layers:
                hook(att.fn.attend, 2, "keys")
        require(handles or side is not None, "No intervention attached")
        yield
        require(
            state.get("batches", 0) > 0 and all(n == state["batches"] for n in seen.values()),
            "Hook count mismatch",
        )
    finally:
        tr.make_batch = original
        for h in handles:
            h.remove()


def context():
    for path, h in PINS.items():
        require((ROOT / path).is_file() and sha256(ROOT / path) == h, "Missing/changed dependency " + path)
    return prev.context()


def reference(job):
    return prev.reference(job, context())


def manifest_record():
    history = context()
    refs = {j: prev.reference(j, history)[3] for j in JOBS}
    require(
        not set(refs["D_s18a"]["fold"]["groups"]["outer"]) & set(refs["E_s18a"]["fold"]["groups"]["outer"]),
        "Outer overlap",
    )
    data = read(PRIOR / "D/locked_manifest.json")["data"]
    return dict(spec=SPEC, refs=refs, script_sha256=sha256(__file__), input_check=raw_check(data))


def get_lock():
    l = read(OUT / "locked_manifest.json")
    require(
        l["script_sha256"] == sha256(__file__) and l["spec"] == SPEC and set(l["refs"]) == set(JOBS),
        "Changed manifest",
    )
    return l


def setup(job, gpu):
    l, _, _, meta = reference(job)
    require(meta == get_lock()["refs"][job], "Reference changed")
    ma, full, ix, env = old.setup(l, JOBS[job]["ref"], gpu)
    require(ma.batch_size == 64 and ma.seed == JOBS[job]["seed"], "Batch/seed mismatch")
    return l, ma, attach(full), ix, env


def audit_file(job, stage):
    return OUT / "audit" / (job + "_" + stage + ".npz")


def audit(job, gpu, stage):
    if stage == "outer":
        check_selection()
    l, ma, full, ix, _ = setup(job, gpu)
    _, d, r, _ = reference(job)
    ref = JOBS[job]["ref"]
    h = det.lines(d / "epoch_trace.jsonl")
    b = r["best"]["single"]
    model = v25.load_weights(l, ref, ma, d, r, h, "single").requires_grad_(True)
    x, y, ids, g = prev.source_part(old, full, ix, l, stage)
    lens = x["v43_lengths"].numpy()
    z = load_npz(d / ("single_outer.npz" if stage == "outer" else "selection_epochs.npz"))
    dual.paired(z, dict(labels=y.numpy(), ids=ids, groups=g))
    expect = z["pred"] if stage == "outer" else z["pred"][b["epoch"] - 1]
    metric = MetricsTop().getMetics("mosi")
    outputs = {}
    with old.patch(model, "shared_pbr"):
        for mode in CASES + ("native",):
            with intervention(model, mode, ids, lens):
                _, p, _ = tr.evaluate(model, x, y, ma, metric)
            require(np.isfinite(p).all(), "Nonfinite " + mode)
            if mode == "native":
                require(np.array_equal(p, expect), "Historical native replay failed " + job)
            unchanged = lens[:, 0] == 0
            require(
                np.array_equal(p[unchanged], expect[unchanged]), "Ineligible prediction changed " + mode
            )
            outputs[mode] = p
            print(stage, job, mode, "MAE", float(np.mean(abs(p.astype(float) - y.numpy()))), flush=True)
    require(det.full_state(model) == h[b["epoch"] - 1]["full_state"], "Weights changed")
    path = audit_file(job, stage)
    require(not path.exists(), "Existing audit")
    save_npz(path, labels=y.numpy(), ids=ids, groups=g, lengths=lens, **outputs)
    atomic(
        path.with_suffix(".json"),
        dict(
            job=job,
            stage=stage,
            epoch=b["epoch"],
            native_max_abs=0.0,
            state_unchanged=True,
            manifest=sha256(OUT / "locked_manifest.json"),
            arrays=sha256(path),
            selection=sha256(OUT / "selection_lock.json") if stage == "outer" else None,
        ),
    )


def audit_set(stage):
    manifest = get_lock()
    out = {}
    for j in JOBS:
        path = audit_file(j, stage)
        r = read(path.with_suffix(".json"))
        require(
            r["job"] == j
            and r["stage"] == stage
            and r["manifest"] == sha256(OUT / "locked_manifest.json")
            and r["arrays"] == sha256(path)
            and r["state_unchanged"]
            and r["native_max_abs"] == 0.0,
            "Audit binding",
        )
        if stage == "outer":
            require(r["selection"] == sha256(OUT / "selection_lock.json"), "Selection changed")
        z = load_npz(path)
        for k in CASES:
            dual.check_array(dict(z, pred=z[k]), manifest["refs"][j], stage)
        out[j] = z
    for f in FOLDS:
        base = out[f + "_s18a"]
        for s in SEEDS:
            zz = out[f + "_" + s]
            dual.paired(base, zz)
            require(np.array_equal(base["lengths"], zz["lengths"]), "Different support")
    return out


def selection_record():
    return {j: sha256(audit_file(j, "selection").with_suffix(".json")) for j in JOBS}


def check_selection():
    require(read(OUT / "selection_lock.json") == selection_record(), "Selection lock")


def mean(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def write_csv(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def metrics(p, y):
    m = v15.both_metrics(p, y)
    return {k: float(m[k]) for k in METRICS}


def summarize(arr, arms, name):
    rows = []
    means = []
    values = {}
    for stage, byjob in arr.items():
        for f in ("D", "E", "DE"):
            for mode in arms:
                mm = []
                for s, seed in SEEDS.items():
                    if f == "DE" and stage == "selection":
                        m = mean([values[stage, fold, mode, seed] for fold in FOLDS])
                    else:

                        def vec(k):
                            return np.concatenate([byjob[fold + "_" + s][k] for fold in f])

                        m = metrics(vec(mode), vec("labels"))
                    values[stage, f, mode, seed] = m
                    mm.append(m)
                    rows.append(dict(split=stage, fold=f, variant=mode, seed=seed, **m))
                values[stage, f, mode, "mean"] = mean(mm)
                means.append(dict(split=stage, fold=f, variant=mode, **mean(mm)))
    write_csv(OUT / (name + "_per_seed.csv"), rows)
    write_csv(OUT / (name + "_mean.csv"), means)
    return values


def comparisons(scores, arm, name):
    # Use the existing locked development comparison. No formal Test arrays.
    path = WIN.with_name("comparison_per_seed.csv")
    if (
        not path.is_file()
        or sha256(path) != "5e3fc5eb82a7d461cfc55bf323f291c48ce547be728b24a6d4a74ce447514bbb"
    ):
        print("V42A CSV absent or different: omitting supplemental historical comparison", flush=True)
        return
    ref = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            ref[row["split"], row["fold"], row["variant"], int(row["seed"])] = {k: float(row[k]) for k in M}
    rows = []
    for stage in ("selection", "outer"):
        for fold in ("D", "E", "DE"):
            for model in ("base", "shared", "base_pbr", "shared_pbr", "ordered_add"):
                vals = []
                for seed in SEEDS.values():
                    oldm = ref[stage, fold, model, seed]
                    if model == "shared_pbr":
                        key = "native" if arm == "overlap" else "shared_pbr"
                        require(
                            abs(scores[stage, fold, key, seed]["MAE_exact"] - oldm["MAE_exact"]) < 1e-10,
                            "V42A native mismatch",
                        )
                    m = scores[stage, fold, arm, seed]
                    diff = {k: (m[k] - oldm[k]) * (-1 if k == "MAE_exact" else 1) for k in M}
                    vals.append(diff)
                    rows.append(
                        dict(stage=stage, fold=fold, seed=seed, candidate=arm, reference=model, **diff)
                    )
                rows.append(
                    dict(stage=stage, fold=fold, seed="mean", candidate=arm, reference=model, **mean(vals))
                )
    write_csv(OUT / (name + "_history_gain.csv"), rows)


def subgroups(arr, arm, name):
    rows = []
    for stage, jobs in arr.items():
        for fold in FOLDS:
            subset = [jobs[fold + "_" + s] for s in SEEDS]
            y = subset[0]["labels"].astype(float)
            p, q = [np.stack([z[k] for z in subset]).astype(float) for k in ("native", arm)]
            wrong = ((p > 0) != (y > 0)) & (y != 0)
            after = ((q > 0) != (y > 0)) & (y != 0)
            masks = dict(
                all=np.ones(len(y), bool),
                common_wrong=wrong.all(0),
                weak=(abs(y) <= 1) & (y != 0),
                medium=(abs(y) > 1) & (abs(y) <= 2),
                strong=abs(y) > 2,
                neutral=y == 0,
                supported=subset[0]["lengths"][:, 0] > 0,
                other=subset[0]["lengths"][:, 0] == 0,
            )
            for group, ix in masks.items():
                if not ix.any():
                    continue
                for i, seed in enumerate(SEEDS.values()):
                    rows.append(
                        dict(
                            stage=stage,
                            fold=fold,
                            seed=seed,
                            group=group,
                            n=int(ix.sum()),
                            mae_gain=float((abs(p[i] - y) - abs(q[i] - y))[ix].mean()),
                            fixes=int((wrong[i] & ~after[i] & ix).sum()),
                            new_errors=int((~wrong[i] & after[i] & ix).sum()),
                        )
                    )
    write_csv(OUT / (name + "_subgroups.csv"), rows)


def audit_merge():
    check_selection()
    arr = {stage: audit_set(stage) for stage in ("selection", "outer")}
    scores = summarize(arr, CASES, "audit")
    comparisons(scores, "overlap", "audit")
    subgroups(arr, "overlap", "audit")
    rows = []
    checks = {}
    positive = []
    for stage, byjob in arr.items():
        for job, z in byjob.items():
            ok = z["lengths"][:, 0] > 0
            require(ok.any(), "Empty eligible group")
            p = z["native"][ok].astype(float)
            y = z["labels"][ok].astype(float)
            for k in CASES:
                q = z[k][ok].astype(float)
                err = abs(p - y) - abs(q - y)
                rows.append(
                    dict(
                        stage=stage,
                        job=job,
                        mode=k,
                        eligible=int(ok.sum()),
                        total=len(ok),
                        mean_abs_shift=float(abs(q - p).mean()),
                        max_abs_shift=float(abs(q - p).max()),
                        mae_gain=float(err.mean()),
                        non0_flips=int((((q > 0) != (p > 0)) & (y != 0)).sum()),
                    )
                )
        for f in FOLDS:

            def val(k):
                return scores[stage, f, k, "mean"]["MAE_exact"]

            checks[stage + "_" + f + "_native"] = val("overlap") < val("native")
            checks[stage + "_" + f + "_shift"] = val("overlap") < 0.5 * (
                val("shift_plus") + val("shift_minus")
            )
            affected = [
                r["mean_abs_shift"]
                for r in rows
                if r["stage"] == stage and r["job"].startswith(f) and r["mode"] == "overlap"
            ]
            checks[stage + "_" + f + "_active"] = float(np.mean(affected)) > 1e-6
    for seed in SEEDS.values():

        def pool(k):
            return scores["outer", "DE", k, seed]["MAE_exact"]

        positive.append(
            pool("overlap") < min(pool("native"), 0.5 * (pool("shift_plus") + pool("shift_minus")))
        )
    checks["pooled_seeds"] = sum(positive) >= 2
    write_csv(OUT / "eligible_effects.csv", rows)
    result = dict(
        checks=checks,
        passed=all(checks.values()),
        manifest=sha256(OUT / "locked_manifest.json"),
        selection=sha256(OUT / "selection_lock.json"),
        outer={j: sha256(audit_file(j, "outer").with_suffix(".json")) for j in JOBS},
    )
    atomic(OUT / "audit_lock.json", result)
    print("V43_FROZEN_SCREEN", result["passed"], checks, flush=True)
    return result


def gate_audit():
    get_lock()
    check_selection()
    a = read(OUT / "audit_lock.json")
    require(
        a["passed"]
        and all(a["checks"].values())
        and a["manifest"] == sha256(OUT / "locked_manifest.json")
        and a["selection"] == sha256(OUT / "selection_lock.json")
        and a["outer"] == {j: sha256(audit_file(j, "outer").with_suffix(".json")) for j in JOBS},
        "No frozen pass",
    )
    for stage in ("selection", "outer"):
        for j in JOBS:
            p = audit_file(j, stage)
            require(read(p.with_suffix(".json"))["arrays"] == sha256(p), "Audit changed")


def smoke(job, gpu):
    gate_audit()
    l, ma, full, ix, _ = setup(job, gpu)
    fit, fy, _, _ = v15.subset(*full, ix["fit"])
    model, opt, _, init = v25.build(l, JOBS[job]["ref"], ma)
    model.train()
    order = np.random.default_rng(ma.seed + 100001).permutation(len(fy))[: ma.batch_size]
    require((fit["v43_lengths"][order, 0] > 0).any().item(), "Empty smoke support")
    with old.patch(model, "shared_pbr"), intervention(model, "overlap"):
        b, t = tr.make_batch(fit, fy, order, ma.device_obj)
        loss, _, _ = old.objective(model(**b).reshape(-1), t)
        require(torch.isfinite(loss), "Smoke loss")
        loss.backward()
        for proj in (model.cross_align_a_v.audio_in_proj, model.cross_align_a_v.visual_in_proj):
            g = proj.weight.grad.chunk(2, 0)[1]
            require(torch.isfinite(g).all() and g.abs().sum() > 0, "Missing gate gradient")
        opt.step()
    atomic(
        OUT / "smoke" / (job + ".json"),
        dict(
            status="pass",
            job=job,
            manifest_sha256=sha256(OUT / "locked_manifest.json"),
            audit_sha256=sha256(OUT / "audit_lock.json"),
            init=init,
            loss=float(loss.detach()),
        ),
    )
    print("V43_GRADIENT_CHECK_PASS", job, flush=True)


def train(job, gpu):
    gate_audit()
    c = JOBS[job]
    ref = c["ref"]
    d = OUT / "jobs" / job
    sm = read(OUT / "smoke" / (job + ".json"))
    require(
        sm["status"] == "pass"
        and sm["job"] == job
        and sm["manifest_sha256"] == sha256(OUT / "locked_manifest.json")
        and sm["audit_sha256"] == sha256(OUT / "audit_lock.json"),
        "Smoke binding",
    )
    l, ma, full, ix, env = setup(job, gpu)
    fit, fy, _, fg = v15.subset(*full, ix["fit"])
    sel, sy, si, sg = v15.subset(*full, ix["selection"])
    del full
    model, opt, sch, init = v25.build(l, ref, ma)
    require(init == sm["init"], "Train init mismatch")
    d.mkdir(exist_ok=False)
    cfg = dict(
        job=job,
        **c,
        spec=SPEC,
        parameters=v15.PARAMS,
        manifest_sha256=sha256(OUT / "locked_manifest.json"),
        group_params=init["group_params"]
    )
    for name, obj in (("config", cfg), ("initial", init), ("environment", env)):
        atomic(d / (name + ".json"), obj)
    best = None
    preds = []
    metric = MetricsTop().getMetics("mosi")
    with old.patch(model, "shared_pbr"), intervention(model, "overlap"):
        for e in range(1, EPOCHS + 1):
            bl, ol = v15.check_lr(opt, "v34a")
            require(
                all(
                    m.capacity_factor == 1.0 for m in model.modules() if isinstance(m, tr.Sample_SparseMoE)
                ),
                "Original capacity changed",
            )
            loss, mse, pen = old.train_epoch(model, opt, fit, fy, ma, e)
            mm, p, _ = tr.evaluate(model, sel, sy, ma, metric)
            preds.append(p.copy())
            val = mm["MAE_exact"]
            det.append(
                d / "epoch_trace.jsonl",
                dict(
                    epoch=e,
                    bert_lr=bl,
                    other_lr=ol,
                    train_loss=loss,
                    train_mse=mse,
                    train_pbr=pen,
                    capacity_factor=1.0,
                    metrics=mm,
                    selection_sha256=det.array_hash(p),
                    full_state=det.full_state(model),
                    rng=det.rng_state(ma.device_obj),
                ),
            )
            if best is None or val < best["criterion"]:
                best = dict(epoch=e, criterion=val, metrics=mm)
                tr.atomic_checkpoint(d / "single.pth", model, e, mm, cfg)
            sch.step()
            atomic(d / "progress.json", dict(completed_epochs=e, best=best))
            print("V43_EPOCH", job, e, val, "pbr", pen, "best", best["epoch"], flush=True)
    np.savez_compressed(
        d / "selection_epochs.npz", pred=np.stack(preds), labels=sy.numpy(), ids=si, groups=sg
    )
    best["checkpoint_sha256"] = sha256(d / "single.pth")
    files = {
        n: sha256(d / n)
        for n in (
            "config.json",
            "initial.json",
            "environment.json",
            "epoch_trace.jsonl",
            "selection_epochs.npz",
            "progress.json",
        )
    }
    atomic(
        d / "training_report.json", dict(status="complete", config=cfg, best={"single": best}, files=files)
    )
    print("V43_TRAIN_COMPLETE", job, flush=True)


def verify(job):
    c = JOBS[job]
    l, ref, rr, meta = reference(job)
    require(meta == get_lock()["refs"][job], "Reference metadata changed")
    d = OUT / "jobs" / job
    r = read(d / "training_report.json")
    cfg = read(d / "config.json")
    require(
        r["status"] == "complete"
        and cfg == r["config"]
        and cfg
        == dict(
            job=job,
            **c,
            spec=SPEC,
            parameters=v15.PARAMS,
            manifest_sha256=sha256(OUT / "locked_manifest.json"),
            group_params=read(d / "initial.json")["group_params"]
        ),
        "Training config",
    )
    require(
        set(r["files"])
        == {
            "config.json",
            "initial.json",
            "environment.json",
            "epoch_trace.jsonl",
            "selection_epochs.npz",
            "progress.json",
        },
        "File set",
    )
    for n, v in r["files"].items():
        require(sha256(d / n) == v, "Artifact changed")
    require(read(d / "initial.json") == read(ref / "initial.json"), "Init mismatch")
    en, be = read(d / "environment.json"), read(ref / "environment.json")
    require(all(en[k] == be[k] for k in strict.ENV_KEYS), "Environment mismatch")
    h = det.lines(d / "epoch_trace.jsonl")
    bh = det.lines(ref / "epoch_trace.jsonl")
    z = dual.load_npz(d / "selection_epochs.npz")
    require(
        len(h) == len(bh) == EPOCHS
        and [x["epoch"] for x in h] == list(range(1, EPOCHS + 1))
        and z["pred"].shape == (EPOCHS, l["fold"]["counts"]["selection"]),
        "Incomplete trajectory",
    )
    metric = MetricsTop().getMetics("mosi")
    for row, base, p in zip(h, bh, z["pred"]):
        require(
            all(row[k] == base[k] for k in ("epoch", "bert_lr", "other_lr"))
            and all(np.isfinite(row[k]) and row[k] >= 0 for k in ("train_loss", "train_mse", "train_pbr"))
            and abs(row["train_loss"] - row["train_mse"] - row["train_pbr"]) < 1e-5,
            "LR/loss mismatch",
        )
        require(row["capacity_factor"] == 1.0, "Training capacity invalid")

        dual.check_array(dict(z, pred=p), l, "selection")
        require(
            det.array_hash(p) == row["selection_sha256"]
            and metric_dict(metric, p, z["labels"]) == row["metrics"],
            "Selection metric",
        )
    b = r["best"]["single"]
    e = int(np.argmin([x["metrics"]["MAE_exact"] for x in h])) + 1
    require(
        b["epoch"] == e
        and b["criterion"] == h[e - 1]["metrics"]["MAE_exact"]
        and b["metrics"] == h[e - 1]["metrics"],
        "Selection",
    )
    require(
        read(d / "progress.json")
        == dict(completed_epochs=EPOCHS, best={k: b[k] for k in ("epoch", "criterion", "metrics")})
        and sha256(d / "single.pth") == b["checkpoint_sha256"],
        "Checkpoint binding",
    )
    return r, h, z


def lock_training():
    gate_audit()
    histories = {}
    for j in JOBS:
        r, h, z = verify(j)
        histories[j] = h
    # All six fixed jobs must verify before releasing any new Outer predictions.

    atomic(
        OUT / "training_lock.json",
        dict(
            manifest_sha256=sha256(OUT / "locked_manifest.json"),
            reports={j: sha256(OUT / "jobs" / j / "training_report.json") for j in JOBS},
        ),
    )
    print("V43_TRAINING_LOCK_COMPLETE", flush=True)


def locked():
    t = read(OUT / "training_lock.json")
    require(
        t["manifest_sha256"] == sha256(OUT / "locked_manifest.json") and set(t["reports"]) == set(JOBS),
        "Training lock",
    )
    for j, h in t["reports"].items():
        require(sha256(OUT / "jobs" / j / "training_report.json") == h, "Report changed")


def release_record():
    locked()
    hashes = {}
    for j in JOBS:
        d = OUT / "jobs" / j
        q = read(d / "replay.json")
        b = read(d / "training_report.json")["best"]["single"]
        require(
            q["job"] == j
            and q["choice"] == b
            and q["max_abs"] == 0.0
            and q["state_unchanged"] is True
            and q["lock_sha256"] == sha256(OUT / "training_lock.json"),
            "Replay binding",
        )
        hashes[j] = sha256(d / "replay.json")
    return dict(lock_sha256=sha256(OUT / "training_lock.json"), replays=hashes)


def score(job, gpu, outer):
    gate_audit()
    locked()
    if outer:
        require(read(OUT / "release.json") == release_record(), "Outer release mismatch")
    d = OUT / "jobs" / job
    filename = "outer_report.json" if outer else "replay.json"
    require(not (d / filename).exists(), "Already scored")
    r, h, z = verify(job)
    l, ma, full, ix, env = setup(job, gpu)
    sel, sy, si, sg = v15.subset(*full, ix["selection"])
    dual.paired(dict(ids=si, groups=sg, labels=sy.numpy()), z)
    b = r["best"]["single"]
    model = v25.load_weights(l, JOBS[job]["ref"], ma, d, r, h, "single").requires_grad_(True)
    metric = MetricsTop().getMetics("mosi")
    with old.patch(model, "shared_pbr"), intervention(model, "overlap"):
        mm, p, _ = tr.evaluate(model, sel, sy, ma, metric)
        require(np.array_equal(p, z["pred"][b["epoch"] - 1]) and mm == b["metrics"], "Strict replay")
        q = dict(
            job=job,
            choice=b,
            max_abs=0.0,
            lock_sha256=sha256(OUT / "training_lock.json"),
            state_unchanged=True,
        )
        if outer:
            x, y, i, g = v15.subset(*full, ix["outer"])
            _, p, _ = tr.evaluate(model, x, y, ma, metric)
            ar = dict(pred=p, labels=y.numpy(), ids=i, groups=g)
            dual.check_array(ar, l, "outer")
            path = d / "single_outer.npz"
            np.savez_compressed(path, **ar)
            q.update(
                metrics=v15.both_metrics(p, y.numpy()),
                predictions_sha256=sha256(path),
                release_sha256=sha256(OUT / "release.json"),
            )
    require(det.full_state(model) == h[b["epoch"] - 1]["full_state"], "State changed")
    atomic(d / filename, q)
    print("V43_OUTER_COMPLETE" if outer else "V43_REPLAY_PASS", job, flush=True)


def merge():
    gate_audit()
    require(read(OUT / "release.json") == release_record(), "Release changed")
    arr = {s: audit_set(s) for s in ("selection", "outer")}
    for j, c in JOBS.items():
        d = OUT / "jobs" / j
        r, h, z = verify(j)
        b = r["best"]["single"]
        q = read(d / "outer_report.json")
        require(
            q["choice"] == b
            and q["job"] == j
            and q["max_abs"] == 0
            and q["state_unchanged"]
            and q["predictions_sha256"] == sha256(d / "single_outer.npz")
            and q["release_sha256"] == sha256(OUT / "release.json"),
            "Outer binding",
        )
        l, _, _, _ = reference(j)
        outer = load_npz(d / "single_outer.npz")
        require(v15.both_metrics(outer["pred"], outer["labels"]) == q["metrics"], "Outer metrics")
        for part, record in (("selection", dict(z, pred=z["pred"][b["epoch"] - 1])), ("outer", outer)):
            dual.check_array(record, l, part)
            out = arr[part][j]
            dual.paired(out, record)
            out["shared_pbr"] = out["native"]
            out["v43"] = record["pred"]
        for method in ("base", "shared"):
            oo, ss, _ = old.control(l, c["ref"], method)["single"]
            for stage, a in (("outer", oo), ("selection", ss)):
                dual.paired(a, arr[stage][j])
                arr[stage][j][method] = a["pred"]
    values = summarize(arr, ("base", "shared", "shared_pbr", "v43"), "train")
    comparisons(values, "v43", "train")
    subgroups(arr, "v43", "train")
    gains = []
    for stage in arr:
        for f in ("D", "E", "DE"):
            for s in list(SEEDS.values()) + ["mean"]:
                for arm in ("base", "shared", "shared_pbr"):
                    v, w = values[stage, f, "v43", s], values[stage, f, arm, s]
                    gains.append(
                        dict(
                            stage=stage,
                            fold=f,
                            seed=s,
                            reference=arm,
                            **{k: (v[k] - w[k]) * (-1 if k == "MAE_exact" else 1) for k in METRICS}
                        )
                    )
    write_csv(OUT / "train_gain.csv", gains)

    def gain(stage="outer", fold="DE", seed="mean"):
        return next(
            r
            for r in gains
            if r["stage"] == stage
            and r["fold"] == fold
            and r["seed"] == seed
            and r["reference"] == "shared_pbr"
        )

    g = gain()
    checks = dict(
        selection=gain("selection")["MAE_exact"] >= 0,
        pooled=g["MAE_exact"] >= 0.003,
        both_folds=all(gain(fold=f)["MAE_exact"] > 0 for f in FOLDS),
        seeds=sum(gain(seed=s)["MAE_exact"] > 0 for s in SEEDS.values()) >= 2,
        preserve=all(g[k] >= -1e-12 for k in M[1:]),
        ordinal=max(g["Mult_acc_7"], g["Mult_acc_5"]) > 1e-12,
    )
    print("V43_SCREEN", checks, g, flush=True)
    return dict(checks=checks, passed=all(checks.values()), outer_gain=g)


def self_test():
    from model.module_layer import AV_Temporal_Attn

    for a, b in [(0, 0), (4, 4), (4, 49), (49, 4), (22, 26), (38, 46)]:
        k = transport(a, b)
        require(np.allclose(k.sum(1), 1) and np.all(k >= 0) and k[0, 0] == 1, "Normalization")
        if a == b:
            require(np.array_equal(k, np.eye(51)), "Identity")
        if a:
            v = k[1 : b + 1, 1 : a + 1]
            require(
                np.allclose(v.sum(0), b / a) and np.array_equal(k[b + 1 :], np.eye(51)[b + 1 :]), "Coverage"
            )
            require(np.allclose(v / b, transport(b, a)[1 : a + 1, 1 : b + 1].T / a), "Direction")
            require(not np.array_equal(k, transport(a, b, 1)), "Shift control")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(43)
        net = AV_Temporal_Attn(128, 256, 4)
        a, v = torch.randn(2, 51, 128), torch.randn(2, 51, 128)
        native = net(a, v)
        handles = []
        try:
            for layer, s, t in ((net.audio_in_proj, 22, 26), (net.visual_in_proj, 26, 22)):
                mat = torch.from_numpy(np.stack([transport(s, t), transport(0, 0)]))
                handles.append(layer.register_forward_hook(lambda m, i, o, w=mat: remap(o, w)))
            new = net(a, v)
            require(
                torch.equal(new[1], native[1])
                and torch.equal(new[:, [0, 51]], native[:, [0, 51]])
                and torch.equal(new[0, 23:51], native[0, 23:51])
                and torch.equal(new[0, 78:], native[0, 78:])
                and not torch.equal(new[0], native[0]),
                "AV branch invariant",
            )
            new.square().mean().backward()
            for layer in (net.audio_in_proj, net.visual_in_proj):
                grad = layer.weight.grad.chunk(2)[1]
                require(torch.isfinite(grad).all() and grad.abs().sum() > 0, "Gate backward")
        finally:
            for h in handles:
                h.remove()
        require(torch.equal(net(a, v), native), "Restore")
    print("V43_CPU_SELF_TEST_PASS", flush=True)


def phase(stage, gpus):
    jobs = list(JOBS)
    for start in range(0, len(jobs), len(gpus)):
        ps = []
        for j, gpu in zip(jobs[start : start + len(gpus)], gpus):
            path = LOG / (stage + "_" + j + ".log")
            with path.open("w") as f:
                p = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        str(Path(__file__).resolve()),
                        stage,
                        "--tag",
                        TAG,
                        "--job",
                        j,
                        "--device",
                        str(gpu),
                    ],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                )
            ps.append((p, path))
            print("START", stage, j, "GPU", gpu, flush=True)
        bad = []
        for p, path in ps:
            if p.wait() != 0:
                bad.append(path)
        for path in bad:
            print(
                "FAILED",
                path,
                "\n" + "\n".join(path.read_text(errors="replace").splitlines()[-60:]),
                flush=True,
            )
        require(not bad, "STOP_SAFE_V43_PHASE_FAILED " + stage)
        print("V43_FINISHED", stage, [p.stem for _, p in ps], flush=True)


def pack(path):
    tmp = Path(str(path) + ".tmp")
    require(not path.exists() and not tmp.exists(), "Archive exists")
    with tarfile.open(tmp, "w:gz") as t:
        for d in (OUT, LOG):
            if d.exists():
                t.add(
                    d,
                    arcname=str(d.relative_to(ROOT)),
                    filter=lambda i: None if i.name.endswith((".pth", ".tmp")) else i,
                )
        t.add(Path(__file__), arcname=Path(__file__).name)
    with tarfile.open(tmp, "r:gz") as t:
        if path == ARCHIVE:
            require(str((OUT / "report.json").relative_to(ROOT)) in t.getnames(), "Archive missing report")
    tmp.rename(path)


def run(gpus, allow_train):
    self_test()
    require(
        torch.cuda.is_available()
        and len(gpus) > 0
        and len(set(gpus)) == len(gpus)
        and all(0 <= i < torch.cuda.device_count() for i in gpus),
        "Invalid GPU list",
    )
    require(not any(p.exists() for p in (OUT, LOG, ARCHIVE)), "Existing output; use a new tag")
    OUT.mkdir(parents=True)
    LOG.mkdir(parents=True)
    print("V43_RUN", OUT, "LOGS", LOG, "RESULT", ARCHIVE, flush=True)
    for sub in ("audit", "jobs", "smoke"):
        (OUT / sub).mkdir()
    try:
        prev.preserve_check()
        manifest = manifest_record()
        atomic(OUT / "locked_manifest.json", dict(manifest, allow_train=allow_train))
        print("V43_INPUT_CHECK", manifest["input_check"], flush=True)
        phase("selection", gpus)
        audit_set("selection")
        atomic(OUT / "selection_lock.json", selection_record())
        phase("outer", gpus)
        frozen = audit_merge()
        trained = None
        decision = "STOP_SAFE_V43_FROZEN_SCREEN_FAILED"
        if frozen["passed"]:
            decision = "V43_FROZEN_PASS_AUDIT_ONLY"
            if allow_train:
                phase("smoke", gpus)
                phase("train", gpus)
                lock_training()
                phase("replay", gpus)
                atomic(OUT / "release.json", release_record())
                phase("score", gpus)
                trained = merge()
                decision = (
                    "V43_DE_PASS_REVIEW_ONLY" if trained["passed"] else "STOP_SAFE_V43_TRAIN_SCREEN_FAILED"
                )
        prev.preserve_check()
        require(manifest == manifest_record(), "Historical references changed")
        atomic(
            OUT / "report.json",
            dict(
                status="complete",
                decision=decision,
                spec=SPEC,
                frozen=frozen,
                training=trained,
                files={p.name: sha256(p) for p in OUT.glob("*.csv")},
                original_test_release=False,
            ),
        )
        pack(ARCHIVE)
        print(decision, ARCHIVE, flush=True)
    except Exception:
        import traceback

        (LOG / "failure.txt").write_text(traceback.format_exc())
        failed = ARCHIVE.with_name(ARCHIVE.name[:-7] + "_failed.tar.gz")
        try:
            pack(failed)
            print("V43_FAILURE_ARCHIVE", failed, flush=True)
        except Exception as exc:
            print("Failure packaging error", exc, flush=True)
        raise


def main():
    global TAG
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=(
            "self-test",
            "preflight",
            "run",
            "selection",
            "outer",
            "smoke",
            "train",
            "replay",
            "score",
        ),
    )
    p.add_argument("--tag", default=time.strftime("%Y%m%d_%H%M%S") + "_" + str(os.getpid()))
    p.add_argument("--job", choices=JOBS)
    p.add_argument("--device", type=int)
    p.add_argument("--gpus", default="1,2,3")
    p.add_argument("--train-if-pass", action="store_true")
    a = p.parse_args()
    TAG = a.tag
    paths(TAG)
    if a.stage == "self-test":
        self_test()
        return
    runtime()
    if a.stage == "preflight":
        self_test()
        prev.preserve_check()
        m = manifest_record()
        print(
            "V43_PREFLIGHT_PASS",
            m["input_check"],
            {j: v["choice"]["epoch"] for j, v in m["refs"].items()},
            flush=True,
        )
    elif a.stage == "run":
        run([int(i) for i in a.gpus.split(",")], a.train_if_pass)
    else:
        require(a.job and a.device is not None, "Worker must have job and device")
        if a.stage in ("selection", "outer"):
            audit(a.job, a.device, a.stage)
        else:
            require(get_lock()["allow_train"], "Audit-only run")
            if a.stage == "smoke":
                smoke(a.job, a.device)
            elif a.stage == "train":
                train(a.job, a.device)
            else:
                score(a.job, a.device, a.stage == "score")


if __name__ == "__main__":
    main()

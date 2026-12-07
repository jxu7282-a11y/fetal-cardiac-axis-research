#!/usr/bin/env python
"""Card Axis 2x2 ablation: trainable feature adaptation x regional aggregation.

Fold 0 only.  Frozen E0 checkpoint -> cached decoder-stage-3 features.
A: frozen features + global 4x4 head
B: frozen features + ID4/ID5 reliability fusion
C: trainable residual adapter + global 4x4 head
D: trainable residual adapter + ID4/ID5 reliability fusion

All four groups are retrained under one protocol because the earlier B/E
regional masks were resized from native image coordinates without accounting
for the 1024x1024 nnU-Net padding canvas.  Features and masks are cached on
that canvas, then both are mapped to one common 128x128 analysis grid.
"""
from __future__ import annotations
import argparse, json, math, random, sys, time
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cardiac_axis.angles import axial_abs_error, acute_angle_between_lines  # noqa: E402

PH0 = ROOT / "local/phase0"
FEAT_ROOT = ROOT / "local/card_axis_feature_adaptation_regional_aggregation_fold0"
OUT = ROOT / "local/card_axis_feature_adaptation_regional_aggregation_fold0"
EPS = 1e-6
PAD = 1024
GRID = 4

def seed_all(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def load_cases(fold):
    gt = pd.read_csv(PH0 / "fixed_gt_v1.csv", dtype={"uid": str})
    fd = pd.read_csv(PH0 / "fold_v2.csv", dtype={"uid": str})
    cm = pd.read_csv(PH0 / "nnunet_case_map.csv", dtype={"uid": str})
    d = fd.merge(gt[["uid", "manual_card_axis", "manual_ref_axis", "manual_full_angle"]],
                 on="uid", validate="one_to_one")
    d = d.merge(cm[["uid", "nnunet_key"]], on="uid", validate="one_to_one")
    d = d[d.cohort.eq("retrospective")].reset_index(drop=True)
    train, val = [], []
    for _, r in d.iterrows():
        c = {"uid": r.uid, "key": r.nnunet_key,
             "card_gt": float(r.manual_card_axis),
             "ref_gt": float(r.manual_ref_axis),
             "full_gt": float(r.manual_full_angle),
             "split": "val" if int(r.fold) == fold else "train"}
        (val if c["split"] == "val" else train).append(c)
    return train, val

def resize_feature(f, size=128):
    """Resize a CxHxW map channel-wise to a common spatial grid."""
    if f.shape[1:] == (size, size):
        return f
    t = torch.from_numpy(f[None])
    t = F.interpolate(t, size=(size, size), mode="bilinear",
                      align_corners=False, antialias=True)
    return t[0].numpy()


def load_all(cases, device):
    feats, masks, valid = [], [], []
    for c in cases:
        f = np.load(FEAT_ROOT / "features" / f"{c['key']}.npy").astype(np.float32)
        m = np.load(FEAT_ROOT / "masks" / f"{c['key']}.npy").astype(np.uint8)
        if f.shape[0] != 256 or f.shape[1] != f.shape[2]:
            raise RuntimeError(f"unexpected feature shape {f.shape} for {c['key']}")
        f = resize_feature(f, 128)
        if m.shape[-2:] == f.shape[-2:]:
            mp = m
        elif m.shape[0] % f.shape[1] == 0 and m.shape[1] % f.shape[2] == 0:
            mp = cv2.resize(m, (f.shape[2], f.shape[1]), interpolation=cv2.INTER_NEAREST)
        else:
            raise RuntimeError(f"mask/feature canvas mismatch {c['key']}: {m.shape} vs {f.shape}")
        feats.append(f); masks.append(mp)
        valid.append((int((mp == 4).sum()), int((mp == 5).sum())))
    return (torch.from_numpy(np.stack(feats)).to(device),
            torch.from_numpy(np.stack(masks)).to(device),
            np.asarray(valid))

def masked_pool(feat, mask, grid=GRID):
    """feat [B,C,H,W], mask [B,H,W] -> [B,C*grid*grid], present [B]."""
    m = mask[:, None].to(feat.dtype)
    area = m.sum((1, 2, 3))
    v = F.adaptive_avg_pool2d(feat * m, (grid, grid))
    d = F.adaptive_avg_pool2d(m, (grid, grid))
    v = v / d.clamp_min(EPS)
    present = area > 0
    v = v.flatten(1)
    v = v * present[:, None].to(v.dtype)
    return v, present

def global_pool(feat, grid=GRID):
    return F.adaptive_avg_pool2d(feat, (grid, grid)).flatten(1)

class Adapter(nn.Module):
    """1x1 bottleneck -> depthwise 3x3 -> 1x1 restore, zero-init residual."""
    def __init__(self, cin=256, cb=64):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cb, 1, bias=False)
        self.n1 = nn.GroupNorm(8, cb)
        self.dw = nn.Conv2d(cb, cb, 3, padding=1, groups=cb, bias=False)
        self.n2 = nn.GroupNorm(8, cb)
        self.c2 = nn.Conv2d(cb, cin, 1, bias=True)
        nn.init.zeros_(self.c2.weight); nn.init.zeros_(self.c2.bias)
    def forward(self, x):
        y = F.silu(self.n1(self.c1(x)))
        y = F.silu(self.n2(self.dw(y)))
        return x + self.c2(y)

class Head(nn.Module):
    def __init__(self, mode, cin=256):
        super().__init__()
        self.mode = mode
        self.drop = nn.Dropout(0.1)
        d = cin * GRID * GRID
        if mode in ("A", "C"):
            self.fc = nn.Linear(d, 2)
        else:
            self.dir = nn.Linear(2 * d, 4)
            self.rel = nn.Linear(2 * d, 2)
    def forward(self, fg, f4, f5, p4, p5):
        if self.mode in ("A", "C"):
            return self.fc(self.drop(fg)), None, None
        z = torch.cat([f4, f5], 1)
        u = F.normalize(self.dir(self.drop(z)).view(-1, 2, 2), dim=-1)
        logits = self.rel(self.drop(z)).clone()
        logits[:, 0] = logits[:, 0].masked_fill(~p4, -1e4)
        logits[:, 1] = logits[:, 1].masked_fill(~p5, -1e4)
        w = torch.softmax(logits, 1)
        w = w * torch.stack([p4, p5], 1).to(w.dtype)
        w = w / w.sum(1, keepdim=True).clamp_min(EPS)
        return (w[:, :, None] * u).sum(1), u, w

class Model(nn.Module):
    def __init__(self, mode, adapt, cin=256):
        super().__init__()
        self.mode = mode; self.adapt = adapt
        self.adapter = Adapter(cin) if adapt else None
        self.head = Head(mode, cin)
    def forward(self, x, m4, m5):
        if self.adapter is not None:
            x = self.adapter(x)
        fg = global_pool(x)
        f4, p4 = masked_pool(x, m4)
        f5, p5 = masked_pool(x, m5)
        if self.mode in ("A", "C"):
            v, u, w = self.head(fg, f4, f5, p4, p5)
            return v, u, w, p4, p5
        v, u, w = self.head(fg, f4, f5, p4, p5)
        return v, u, w, p4, p5

def angle_to_vec(a):
    r = math.radians(2 * a)
    return [math.cos(r), math.sin(r)]

def eval_model(model, x, m4, m5, gt, device, batch=64):
    model.eval()
    ps, us, ws, p4s, p5s = [], [], [], [], []
    with torch.inference_mode():
        for s in range(0, len(x), batch):
            v, u, w, p4, p5 = model(x[s:s + batch], m4[s:s + batch], m5[s:s + batch])
            ps.append(v.cpu())
            us.append(None if u is None else u.cpu())
            ws.append(None if w is None else w.cpu())
            p4s.append(p4.cpu()); p5s.append(p5.cpu())
    v = torch.cat(ps)
    u = None if us[0] is None else torch.cat(us)
    w = None if ws[0] is None else torch.cat(ws)
    p4 = torch.cat(p4s); p5 = torch.cat(p5s)
    pred = (0.5 * torch.atan2(v[:, 1], v[:, 0]).cpu().numpy() * 180 / math.pi) % 180
    ua = None if u is None else (0.5 * torch.atan2(u[:, :, 1], u[:, :, 0]).numpy() * 180 / math.pi) % 180
    ww = None if w is None else w.numpy()
    err = np.array([axial_abs_error(p, g) for p, g in zip(pred, gt)])
    return pred, ua, ww, err, p4.numpy(), p5.numpy()

def train_one(mode, adapt, tr_x, tr_m4, tr_m5, tr_gt, va_x, va_m4, va_m5, va_gt,
              device, seed, epochs, batch=16, lr=1e-3):
    seed_all(seed)
    net = Model(mode, adapt).to(device)
    # Give A/C and B/D the same head initialization regardless of whether an
    # adapter was inserted before the head.
    seed_all(seed + 10000)
    for m in net.head.modules():
        if isinstance(m, nn.Linear):
            m.reset_parameters()
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    n = len(tr_gt); best = None; hist = []
    tgt = torch.tensor([angle_to_vec(a) for a in tr_gt], dtype=torch.float32, device=device)
    for ep in range(epochs):
        net.train(); losses = []
        perm = torch.randperm(n, device=device)
        for s in range(0, n, batch):
            ix = perm[s:s + batch]
            if net.adapter is not None:
                net.adapter.train()
            v, u, w, p4, p5 = net(tr_x[ix], tr_m4[ix], tr_m5[ix])
            q = tgt[ix]
            loss = (1 - (F.normalize(v, dim=-1) * q).sum(1).clamp(-1, 1)).mean()
            if mode in ("B", "D") and w is not None:
                loss = loss - 1e-3 * (-(w * (w + 1e-8).log()).sum(1).mean())
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(params, 5.0); opt.step()
            losses.append(float(loss.detach()))
        sch.step()
        pred, _, _, err, _, _ = eval_model(net, va_x, va_m4, va_m5, va_gt, device)
        mae = float(err.mean())
        hist.append({"epoch": ep + 1, "train_loss": float(np.mean(losses)), "val_card_mae": mae})
        if best is None or mae < best["mae"]:
            best = {"mae": mae, "epoch": ep + 1,
                    "state": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}}
    net.load_state_dict(best["state"])
    return net, best, pd.DataFrame(hist)

def met(pred, gt, ref, full_gt):
    e = np.array([axial_abs_error(p, g) for p, g in zip(pred, gt)])
    full = np.array([acute_angle_between_lines(p, r) for p, r in zip(pred, ref)])
    fe = np.abs(full - full_gt)
    return {"n": int(len(e)), "valid": int(np.isfinite(pred).sum()),
            "mae": float(np.nanmean(e)), "medae": float(np.nanmedian(e)),
            "p95": float(np.nanpercentile(e, 95)),
            "acc5": float(np.nanmean(e <= 5)), "acc7": float(np.nanmean(e <= 7)),
            "severe10": float(np.nanmean(e > 10)),
            "full_mae": float(np.nanmean(fe)), "full_p95": float(np.nanpercentile(fe, 95))}

def boot_ci(a, b, n=10000, seed=42):
    rng = np.random.default_rng(seed)
    d = np.asarray(a) - np.asarray(b)
    vals = []
    for _ in range(n):
        ix = rng.integers(0, len(d), len(d))
        vals.append(float(d[ix].mean()))
    return float(np.mean(d)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def member_mae(pred, gt):
    return float(np.mean([axial_abs_error(p, g) for p, g in zip(pred, gt)]))


def region_conflict_rows(cases, models=("B", "D"), bins=(0, 5, 10, 180)):
    c = cases[cases.model.isin(models)].copy()
    c["conflict_bin"] = pd.cut(c.delta45, bins=bins, right=False,
                               labels=["<5", "5-10", ">10"])
    out = []
    for (model, label), g in c.groupby(["model", "conflict_bin"], observed=True):
        out.append({"model": model, "bin": str(label), "n": int(len(g)),
                    "mae": float(g.card_error.mean()),
                    "lambda4_mean": float(g.lambda4.mean()),
                    "lambda5_mean": float(g.lambda5.mean())})
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--device", default="cuda:3" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs-smoke", type=int, default=0)
    ap.add_argument("--groups", default="A,B,C,D",
                    help="comma-separated subset of A,B,C,D")
    ap.add_argument("--out-dir", default=str(OUT),
                    help="output directory; default preserves Seed-42 results")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fold = args.fold; dev = torch.device(args.device)
    tr, va = load_cases(fold)
    print(f"fold {fold}: train {len(tr)} val {len(va)} device {dev}")
    tr_x, tr_mask, tr_valid = load_all(tr, dev)
    va_x, va_mask, va_valid = load_all(va, dev)
    # Large images produce 160x160 features; both features and masks are
    # mapped to the same fixed 128x128 grid before any pooling.
    tr_m4 = (tr_mask == 4); tr_m5 = (tr_mask == 5)
    va_m4 = (va_mask == 4); va_m5 = (va_mask == 5)
    tr_gt = [c["card_gt"] for c in tr]; va_gt = [c["card_gt"] for c in va]
    # Reference axis from the authoritative E0 Fold-0 evaluation table.
    ev = pd.read_csv(PH0 / "eval_E0_fold0_cases.csv", dtype={"uid": str})
    ref_map = dict(zip(ev.uid, ev.pred_ref_axis))
    va_ref = [float(ref_map.get(c["uid"], float("nan"))) for c in va]
    # Geometry baselines on the identical 125 UIDs.
    geo = pd.read_csv(ROOT / "local/phase12/card_axis_latent_corridor_pred_validation/pred_geometry_frozen.csv",
                      dtype={"uid": str})
    geo = geo[["uid", "pred_obb_angle", "pred_skel_mid_angle"]].drop_duplicates("uid")
    geo = pd.DataFrame({"uid": [c["uid"] for c in va]}).merge(geo, on="uid", how="left")
    epochs = args.epochs_smoke if args.epochs_smoke > 0 else args.epochs
    all_groups = [("A", False), ("B", False), ("C", True), ("D", True)]
    requested = {x.strip().upper() for x in args.groups.split(",") if x.strip()}
    if not requested or requested - {"A", "B", "C", "D"}:
        raise ValueError(f"invalid --groups: {args.groups}")
    groups = [x for x in all_groups if x[0] in requested]
    results, rows, mech, histories = [], [], {}, {}
    for mode, adapt in groups:
        t0 = time.time()
        net, best, hist = train_one(mode, adapt, tr_x, tr_m4, tr_m5, tr_gt,
                                    va_x, va_m4, va_m5, va_gt, dev, args.seed, epochs)
        pred, ua, w, err, p4, p5 = eval_model(net, va_x, va_m4, va_m5, va_gt, dev)
        tr_pred, _, _, _, _, _ = eval_model(net, tr_x, tr_m4, tr_m5, tr_gt, dev)
        m = met(pred, va_gt, va_ref, [c["full_gt"] for c in va])
        nparams = sum(p.numel() for p in net.parameters() if p.requires_grad)
        m.update({"model": mode, "adapt": adapt, "params": nparams,
                  "best_epoch": best["epoch"], "seconds": time.time() - t0,
                  "train_mae_final": float(hist.val_card_mae.iloc[-1]),
                  "train_mae_refit": member_mae(tr_pred, tr_gt)})
        results.append(m); histories[mode] = hist
        if mode in ("B", "D"):
            mech[mode] = {
                "lambda4_mean": float(w[:, 0].mean()), "lambda5_mean": float(w[:, 1].mean()),
                "lambda4_median": float(np.median(w[:, 0])), "lambda5_median": float(np.median(w[:, 1])),
                "lambda4_p10": float(np.percentile(w[:, 0], 10)), "lambda4_p90": float(np.percentile(w[:, 0], 90)),
                "left_lt_0.05": int((w[:, 0] < 0.05).sum()), "right_lt_0.05": int((w[:, 1] < 0.05).sum()),
                "delta45_median": float(np.median([axial_abs_error(a, b) for a, b in zip(ua[:, 0], ua[:, 1])])),
                "delta45_p90": float(np.percentile([axial_abs_error(a, b) for a, b in zip(ua[:, 0], ua[:, 1])], 90)),
                "low_evidence": int(((np.linalg.norm(
                    w[:, 0:1] * np.stack([np.cos(np.radians(2 * ua[:, 0])),
                                          np.sin(np.radians(2 * ua[:, 0]))], 1) +
                    w[:, 1:2] * np.stack([np.cos(np.radians(2 * ua[:, 1])),
                                          np.sin(np.radians(2 * ua[:, 1]))], 1), axis=1)) < 0.1).sum()),
            }
            if mode == "D":
                zero4 = torch.zeros_like(va_m4); zero5 = torch.zeros_like(va_m5)
                p_no4, _, _, e_no4, _, _ = eval_model(net, va_x, zero4, va_m5, va_gt, dev)
                p_no5, _, _, e_no5, _, _ = eval_model(net, va_x, va_m4, zero5, va_gt, dev)
                mech[mode].update({
                    "remove_id4_mae": float(e_no4.mean()),
                    "remove_id5_mae": float(e_no5.mean()),
                    "remove_id4_valid": int(np.isfinite(p_no4).sum()),
                    "remove_id5_valid": int(np.isfinite(p_no5).sum()),
                })
        for i, c in enumerate(va):
            rows.append({"model": mode, "uid": c["uid"], "nnunet_key": c["key"],
                         "manual_card_axis": c["card_gt"], "pred_card_axis": float(pred[i]),
                         "card_error": axial_abs_error(pred[i], c["card_gt"]),
                         "alpha4": None if ua is None else float(ua[i, 0]),
                         "alpha5": None if ua is None else float(ua[i, 1]),
                         "delta45": None if ua is None else axial_abs_error(ua[i, 0], ua[i, 1]),
                         "lambda4": None if w is None else float(w[i, 0]),
                         "lambda5": None if w is None else float(w[i, 1]),
                         "id4_present": bool(p4[i]), "id5_present": bool(p5[i])})
        hist.to_csv(out / f"history_{mode}.csv", index=False)
        torch.save({"mode": mode, "adapt": adapt, "state": net.state_dict(),
                    "epoch": best["epoch"], "val_mae": best["mae"], "params": nparams},
                   out / f"model_{mode}.pt")
        print(f"{mode}: MAE {m['mae']:.4f} best_ep {best['epoch']} params {nparams} "
              f"time {time.time()-t0:.1f}s", flush=True)
    res = pd.DataFrame(results)
    res.to_csv(out / "summary.csv", index=False)
    cases = pd.DataFrame(rows)
    cases.to_csv(out / "case_predictions.csv", index=False)
    # Paired deltas.
    ct = cases.pivot(index="uid", columns="model", values="card_error")
    pairs = {}
    for name, a, b in [("C_minus_A", "C", "A"), ("D_minus_B", "D", "B"),
                       ("D_minus_C", "D", "C"), ("B_minus_A", "B", "A")]:
        if a in ct.columns and b in ct.columns:
            pairs[name] = boot_ci(ct[a].values, ct[b].values)
    obb_err = np.array([axial_abs_error(p, g) for p, g in zip(geo.pred_obb_angle.values, va_gt)])
    skel_err = np.array([axial_abs_error(p, g) for p, g in zip(geo.pred_skel_mid_angle.values, va_gt)])
    for model in requested:
        name = f"{model}_minus_OBB"
        pairs[name] = boot_ci(ct[model].values - obb_err, np.zeros_like(obb_err))
        if model in ("C", "D"):
            pairs[f"{model}_minus_Skeleton"] = boot_ci(
                ct[model].values - skel_err, np.zeros_like(skel_err))
    if {"A", "B", "C", "D"} <= set(requested):
        interaction = (ct["D"].values - ct["C"].values) - (ct["B"].values - ct["A"].values)
        pairs["interaction_DminusC_minus_BminusA"] = boot_ci(interaction, np.zeros_like(interaction))
    geo_summary = {
        "obb_mae": member_mae(geo.pred_obb_angle.values, va_gt),
        "skel_mae": member_mae(geo.pred_skel_mid_angle.values, va_gt),
        "n_geo": int(np.isfinite(geo.pred_obb_angle).sum()),
    }
    json.dump({"pairs": pairs, "mech": mech, "geometry": geo_summary,
               "conflicts": region_conflict_rows(cases),
               "n_train": len(tr), "n_val": len(va),
               "seed": args.seed, "epochs": epochs, "fold": fold,
               "feature_source": str(FEAT_ROOT / "features"),
               "mask_alignment": "cached canvas 1024 (or 1280) -> 128 feature grid; feature and mask use the same forward"},
              open(out / "analysis.json", "w"), indent=2)
    print(res[["model", "mae", "medae", "p95", "acc5", "valid", "params", "best_epoch"]].to_string(index=False))
    print(json.dumps(pairs, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

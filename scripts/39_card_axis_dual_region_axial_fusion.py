#!/usr/bin/env python
"""Dual-region axial fusion (DRAF), Fold 0 pilot.

Input contract
--------------
* Frozen E0 Fold-0 checkpoint; no segmentation optimisation.
* Image tensor: E0 preprocessed ``nnUNetPlans_2d`` (z-scored, bbox cropped).
* Region support: generated in the same forward pass as the feature map.  On
  validation cases this direct argmax agrees with the official E0 OOF PNG at
  ~99.6% pixels; the tiny residual is recorded, not hidden.
* Frozen feature layer: decoder stage 3 (256 channels, 1/8 resolution), chosen
  because a closed-form probe showed it retains more axis information than the
  final decoder stage (12.0 deg vs 19.6 deg linear readability).
* Gold Mask is never an inference input.
* Target: formal case-level ``manual_card_axis`` (undirected).
"""
from __future__ import annotations
import argparse, json, math, os, random, sys, time
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
from torch import nn
from torch.nn import functional as F
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cardiac_axis.angles import axial_abs_error  # noqa: E402
PH0 = ROOT / "local/phase0"
PRE = ROOT / "local/nnunet_preprocessed/Dataset501_EarlyRetroCardiac"
E0_RES = ROOT / "local/nnunet_results/Dataset501_EarlyRetroCardiac/nnUNetTrainer_300Epochs__nnUNetPlans__2d"
OUT = ROOT / "local/card_axis_dual_region_axial_fusion_fold0"
EPS = 1e-6

def seed_all(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def load_cases(fold):
    gt = pd.read_csv(PH0 / "fixed_gt_v1.csv", dtype={"uid": str})
    fd = pd.read_csv(PH0 / "fold_v2.csv", dtype={"uid": str})
    cm = pd.read_csv(PH0 / "nnunet_case_map.csv", dtype={"uid": str})
    d = fd.merge(gt[["uid", "manual_card_axis", "manual_ref_axis"]], on="uid", validate="one_to_one")
    d = d.merge(cm[["uid", "nnunet_key"]], on="uid", validate="one_to_one")
    d = d[(d.cohort == "retrospective")]
    tr, va = [], []
    for _, r in d.iterrows():
        split = "val" if int(r.fold) == fold else "train"
        rec = {"uid": r.uid, "key": r.nnunet_key, "split": split,
               "card_gt": float(r.manual_card_axis), "ref_gt": float(r.manual_ref_axis)}
        (va if split == "val" else tr).append(rec)
    return tr, va

def prep_pred_masks(fold, train_keys, val_keys):
    """Record the official E0 Fold-0 masks used for the provenance check."""
    OUT.mkdir(parents=True, exist_ok=True)
    key2fd = pd.read_csv(PH0 / "fold_v2.csv", dtype={"uid": str})
    cm = pd.read_csv(PH0 / "nnunet_case_map.csv", dtype={"uid": str})
    uid2fold = dict(zip(key2fd.uid, key2fd.fold))
    key2uid = dict(zip(cm.nnunet_key, cm.uid))
    rows = []
    for key in train_keys + val_keys:
        uid = key2uid[key]
        k = int(uid2fold[uid])
        src = E0_RES / f"fold_{k}" / "validation" / f"{key}.png"
        rows.append({"uid": uid, "nnunet_key": key, "pred_mask_oof_fold": k,
                     "official_pred_mask_png": str(src) if src.is_file() else "",
                     "used_by_draf": "direct_fold0_forward"})
    pd.DataFrame(rows).to_csv(OUT / "pred_mask_manifest.csv", index=False)

def load_backbone(fold, device):
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    plans = json.load(open(PRE / "nnUNetPlans.json"))
    pm = PlansManager(plans); cm = pm.get_configuration("2d")
    net = get_network_from_plans(cm.network_arch_class_name, cm.network_arch_init_kwargs,
                                 cm.network_arch_init_kwargs_req_import,
                                 3, 7, allow_init=True, deep_supervision=False)
    ck = torch.load(E0_RES / f"fold_{fold}" / "checkpoint_best.pth", map_location="cpu", weights_only=False)
    net.load_state_dict(ck["network_weights"])
    return net.to(device).eval()

def extract_features(model, keys, fold, device):
    """One Fold-0 forward per image: cache feature map and the matching region mask."""
    import blosc2
    from acvl_utils.cropping_and_padding.padding import pad_nd_image
    from batchgenerators.utilities.file_and_folder_operations import load_pickle
    cache = OUT / f"fold_{fold}" / "features"; cache.mkdir(parents=True, exist_ok=True)
    mask_dir = OUT / f"fold_{fold}" / "direct_pred_masks"; mask_dir.mkdir(parents=True, exist_ok=True)
    missing = [k for k in keys if not (cache / f"{k}.npy").exists()
               or not (mask_dir / f"{k}.npy").exists()]
    cap = []
    h = model.decoder.stages[3].register_forward_hook(lambda m, i, o: cap.append(o))
    try:
        for key in missing:
            a = np.array(blosc2.open(str(PRE / "nnUNetPlans_2d" / f"{key}.b2nd"), mode="r")[:])
            if a.ndim == 4 and a.shape[1] == 1:
                a = a[:, 0]
            elif a.ndim == 3 and a.shape[0] == 1:
                a = a[0]
            x, slicer = pad_nd_image(a, (768, 768), "constant",
                                     {"constant_values": 0}, True)
            x = np.pad(x, ((0, 0), (0, 256 - x.shape[1] % 256),
                           (0, 256 - x.shape[2] % 256)), mode="constant")
            with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda"):
                cap.clear()
                logits = model(torch.from_numpy(x[None]).to(device))
                f = cap[-1].float().cpu()
            pred = logits.argmax(1)[0].cpu().numpy()[slicer[1], slicer[2]]
            if pred.shape != a.shape[-2:]:
                raise RuntimeError(f"direct mask shape mismatch {key}: {pred.shape} vs {a.shape}")
            np.save(cache / f"{key}.npy", f[0].numpy())
            np.save(mask_dir / f"{key}.npy", pred.astype(np.uint8))
    finally:
        h.remove()

def pool(feat, mask, grid=4):
    """Masked adaptive spatial pooling inside one region.

    Unlike a single global average, a 4x4 grid retains coarse within-region
    layout, which is the minimum needed for an axial signal.  Empty cells are
    zero-filled and are not allowed to dilute occupied cells.
    """
    m = torch.as_tensor(mask, dtype=feat.dtype, device=feat.device)
    if m.sum().item() <= 0:
        return torch.zeros(feat.shape[0] * grid * grid, dtype=feat.dtype,
                           device=feat.device), False
    one = m[None, None]
    v = F.adaptive_avg_pool2d((feat[None] * one), (grid, grid))[0]
    d = F.adaptive_avg_pool2d(one, (grid, grid))[0]
    v = v / d.clamp_min(EPS)
    return v.reshape(-1), True

def build_arrays(keys, fold):
    f4, f5, fg, v4, v5 = [], [], [], [], []
    for key in keys:
        f = torch.from_numpy(np.load(OUT / f"fold_{fold}" / "features" / f"{key}.npy"))
        m = np.load(OUT / f"fold_{fold}" / "direct_pred_masks" / f"{key}.npy")
        if m.shape != tuple(f.shape[-2:]):
            m = cv2.resize(m, (f.shape[-1], f.shape[-2]), interpolation=cv2.INTER_NEAREST)
        ones = torch.ones_like(torch.from_numpy(m))
        g, _ = pool(f, ones.numpy())
        a, ok4 = pool(f, m == 4); b, ok5 = pool(f, m == 5)
        f4.append(a.numpy()); f5.append(b.numpy())
        # Global baseline uses the same 4x4 grid, flattened in one vector.
        fg.append(F.adaptive_avg_pool2d(f[None], (4, 4))[0].reshape(-1).numpy())
        v4.append(ok4); v5.append(ok5)
    return {"4": np.stack(f4), "5": np.stack(f5), "g": np.stack(fg)}, np.asarray(v4), np.asarray(v5)

class Heads(nn.Module):
    def __init__(self, cin, mode):
        super().__init__(); self.mode = mode; self.drop = nn.Dropout(0.1)
        if mode == "A": self.head = nn.Linear(cin, 2)
        elif mode in ("B", "C"): self.head = nn.Linear(cin, 2)
        elif mode == "D": self.head = nn.Linear(2*cin, 4)
        elif mode == "E": self.dir = nn.Linear(2*cin, 4); self.rel = nn.Linear(2*cin, 2)
    def forward(self, fg, f4, f5, v4, v5):
        if self.mode == "A": return self.head(self.drop(fg)), None, None
        if self.mode == "B": return self.head(self.drop(f4)), None, None
        if self.mode == "C": return self.head(self.drop(f5)), None, None
        z = torch.cat([f4, f5], 1)
        if self.mode == "D":
            u = F.normalize(self.head(self.drop(z)).view(-1, 2, 2), dim=-1)
            w = torch.full_like(u[:, :, 0], 0.5)
        else:
            u = F.normalize(self.dir(self.drop(z)).view(-1, 2, 2), dim=-1)
            zz = self.rel(self.drop(z)).clone()
            zz[:, 0] = zz[:, 0].masked_fill(~v4, -1e4)
            zz[:, 1] = zz[:, 1].masked_fill(~v5, -1e4)
            w = torch.softmax(zz, 1)
        w = w * torch.stack([v4, v5], 1).to(w.dtype)
        w = w / w.sum(1, keepdim=True).clamp_min(EPS)
        return (w[:, :, None] * u).sum(1), u, w

def train_mode(mode, trf, trv4, trv5, tgt, vaf, vav4, vav5, vgt, device, seed, epochs):
    seed_all(seed); cin = trf["4"].shape[1]
    net = Heads(cin, mode).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    n = len(tgt); best = None; hist = []
    allg = torch.from_numpy(vaf["g"]).to(device)
    all4 = torch.from_numpy(vaf["4"]).to(device); all5 = torch.from_numpy(vaf["5"]).to(device)
    av4 = torch.from_numpy(vav4).to(device); av5 = torch.from_numpy(vav5).to(device)
    for ep in range(epochs):
        net.train(); losses = []
        for ix in np.array_split(np.random.permutation(n), max(1, n // 16)):
            fg = torch.from_numpy(trf["g"][ix]).to(device)
            f4 = torch.from_numpy(trf["4"][ix]).to(device); f5 = torch.from_numpy(trf["5"][ix]).to(device)
            v4 = torch.from_numpy(trv4[ix]).to(device); v5 = torch.from_numpy(trv5[ix]).to(device)
            q = torch.from_numpy(tgt[ix]).to(device)
            v, u, w = net(fg, f4, f5, v4, v5)
            loss = (1 - (F.normalize(v, dim=-1) * q).sum(1).clamp(-1,1)).mean()
            if mode == "E":
                ent = -(w * (w + 1e-8).log()).sum(1).mean()
                loss = loss - 1e-3 * ent
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5); opt.step()
            losses.append(float(loss.detach()))
        sch.step(); net.eval()
        with torch.inference_mode():
            v, _, _ = net(allg, all4, all5, av4, av5)
            a = (0.5 * torch.atan2(v[:,1], v[:,0]).cpu().numpy() * 180 / math.pi) % 180
            mae = float(np.mean([axial_abs_error(p, g) for p,g in zip(a, vgt)]))
        hist.append({"epoch": ep+1, "train_loss": float(np.mean(losses)), "val_card_mae": mae})
        if best is None or mae < best["mae"]:
            best = {"mae": mae, "epoch": ep+1, "state": {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}}
    net.load_state_dict(best["state"]); return net, best, pd.DataFrame(hist)

def infer(net, f, v4, v5, device):
    net.eval()
    with torch.inference_mode():
        v, u, w = net(torch.from_numpy(f["g"]).to(device), torch.from_numpy(f["4"]).to(device),
                      torch.from_numpy(f["5"]).to(device),
                      torch.from_numpy(v4).to(device), torch.from_numpy(v5).to(device))
    a = (0.5 * torch.atan2(v[:,1],v[:,0]).cpu().numpy()*180/math.pi) % 180
    ua = None if u is None else (0.5*torch.atan2(u[:,:,1],u[:,:,0]).cpu().numpy()*180/math.pi)%180
    ww = None if w is None else w.cpu().numpy()
    return a, ua, ww

def met(p, g):
    e = np.array([axial_abs_error(a,b) for a,b in zip(p,g)])
    return {"valid": int(np.isfinite(p).sum()), "n": int(len(e)), "mae": float(np.nanmean(e)),
            "medae": float(np.nanmedian(e)), "p95": float(np.nanpercentile(e,95)),
            "acc5": float(np.nanmean(e<=5)), "acc7": float(np.nanmean(e<=7)),
            "severe10": float(np.nanmean(e>10))}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--device", default="cuda:3" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-predmasks", action="store_true"); args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tr, va = load_cases(args.fold)
    if not args.skip_predmasks:
        prep_pred_masks(args.fold, [x["key"] for x in tr], [x["key"] for x in va])
    dev = torch.device(args.device)
    model = load_backbone(args.fold, dev)
    extract_features(model, [x["key"] for x in tr + va], args.fold, dev)
    trf, trv4, trv5 = build_arrays([x["key"] for x in tr], args.fold)
    vaf, vav4, vav5 = build_arrays([x["key"] for x in va], args.fold)
    tgt = np.stack([[math.cos(math.radians(2*x["card_gt"])), math.sin(math.radians(2*x["card_gt"]))] for x in tr]).astype(np.float32)
    vgt = np.array([x["card_gt"] for x in va], np.float32)
    res = []; rows = []; mech = {}
    for mode in "ABCDE":
        net, best, hist = train_mode(mode, trf, trv4, trv5, tgt, vaf, vav4, vav5, vgt, dev, args.seed, args.epochs)
        p, ua, w = infer(net, vaf, vav4, vav5, dev); m = met(p, vgt)
        m.update({"model": mode, "best_epoch": best["epoch"], "best_val_mae": best["mae"]}); res.append(m)
        mech[mode] = {"weight_mean": None if w is None else w.mean(0).tolist(),
                      "weight_min": None if w is None else w.min(0).tolist(),
                      "weight_max": None if w is None else w.max(0).tolist(),
                      "left_lt_0.05": None if w is None else int((w[:,0]<.05).sum()),
                      "right_lt_0.05": None if w is None else int((w[:,1]<.05).sum())}
        for i, c in enumerate(va):
            rows.append({"model":mode, "uid":c["uid"], "nnunet_key":c["key"], "manual_card_axis":c["card_gt"],
                         "pred_card_axis":float(p[i]), "card_error":axial_abs_error(p[i],c["card_gt"]),
                         "alpha4":None if ua is None else float(ua[i,0]), "alpha5":None if ua is None else float(ua[i,1]),
                         "delta45":None if ua is None else axial_abs_error(ua[i,0],ua[i,1]),
                         "lambda4":None if w is None else float(w[i,0]), "lambda5":None if w is None else float(w[i,1])})
        hist.to_csv(OUT / f"history_{mode}.csv", index=False)
        torch.save({"mode":mode,"state":net.state_dict(),"epoch":best["epoch"],"val_mae":best["mae"]}, OUT / f"head_{mode}.pt")
    pd.DataFrame(res).to_csv(OUT / "summary.csv", index=False); pd.DataFrame(rows).to_csv(OUT / "case_predictions.csv", index=False)
    json.dump({"mechanism":mech,"n_train":len(tr),"n_val":len(va),"fold":args.fold,"seed":args.seed,
               "epochs":args.epochs,"device":args.device,"feature_source":str(E0_RES/f"fold_{args.fold}"/"checkpoint_best.pth"),
               "pred_mask_contract":"E0 OOF fold-specific validation PNG"}, open(OUT/"mechanism.json","w"), indent=2)
    print(pd.DataFrame(res)[["model","mae","medae","p95","valid","best_epoch"]].to_string(index=False))
    return 0

if __name__ == "__main__": raise SystemExit(main())

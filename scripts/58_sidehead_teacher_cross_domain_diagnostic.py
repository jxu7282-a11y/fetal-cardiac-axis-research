#!/usr/bin/env python
"""T1: cross-domain left/right heart side-head diagnostic on early-trimester Fold 0.

Teacher = complete mid-trimester W010 checkpoint (Encoder+Decoder+SideHead),
B / C = early-trimester trained side heads (random init / mid-weight init).
Only the 2-channel Side Head logits are used; the segmentation head is ignored.

All three models see the *identical* early-trimester preprocessed tensor
(``nnUNetPlans_2d/<key>.b2nd`` for Dataset501, i.e. early ZScore normalisation),
so the comparison is not confounded by normalisation statistics.

Pixel evaluation is restricted to GT ID4 (Left) / ID5 (Right).  Nothing is
saved except a per-case CSV; no logits / masks / checkpoints are written.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from acvl_utils.cropping_and_padding.padding import pad_nd_image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

EARLY_PP = os.path.join(ROOT, "local/nnunet_preprocessed/Dataset501_EarlyRetroCardiac")
MID_PP = os.path.join(ROOT, "local/mid_pretraining/preprocessed/"
                      "Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890")

TEACHER = os.path.join(
    ROOT, "local/het_merged_sideloss_sensitivity/results_nnunet/"
    "Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/"
    "nnUNetTrainer_HETMergedSideW010__nnUNetPlansFrom501__2d/fold_all/"
    "checkpoint_final.pth")
B_CKPT = os.path.join(
    ROOT, "local/het_merged_sidehead_transfer/S3_fold0_results/"
    "Dataset501_EarlyRetroCardiac/"
    "nnUNetTrainer_HETMergedSideHeadEarlyB__nnUNetPlans__2d/fold_0/"
    "checkpoint_best.pth")
C_CKPT = os.path.join(
    ROOT, "local/het_merged_sidehead_transfer/S3_fold0_results/"
    "Dataset501_EarlyRetroCardiac/"
    "nnUNetTrainer_HETMergedSideHeadEarlyC__nnUNetPlans__2d/fold_0/"
    "checkpoint_best.pth")

EXPECTED_SHA = {
    "teacher": "a5cf00307d36d95aae47e5b68131172ee7aeb5d6de98a40316bc420146c35d56",
    "B": "3b338e5fb4da96d366cc744f1b85ec12d3d7e0c5ae056f498b8962140ec637d4",
    "C": "a899b85b7f1f07df56a45089bd3fc669e90e01fd4d0eb9fc8c6ceaab86c9bb17",
}

PATCH = (768, 768)
DIVISIBLE = 128   # 2**7, matches the 8-stage network depth
LEFT_LABEL, RIGHT_LABEL = 4, 5   # early-trimester semantics, confirmed in code+docs
SIDE_CH_LEFT, SIDE_CH_RIGHT = 0, 1
BOOT_N, BOOT_SEED = 10000, 42


def sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_net(plans_json: str, num_out: int, ds: bool):
    """Construct the PlainConvUNet+SideHead from a plans file (CPU)."""
    import pydoc
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    from experiments.HET_PSM.het_psm_unet import HETPSMPlainConvUNet

    plans = json.load(open(plans_json))
    cm = PlansManager(plans).get_configuration("2d")
    kwargs = dict(cm.network_arch_init_kwargs)
    for key in cm.network_arch_init_kwargs_req_import:
        val = kwargs.get(key)
        if isinstance(val, str):
            kwargs[key] = pydoc.locate(val)
    net = HETPSMPlainConvUNet(input_channels=3, num_classes=num_out,
                              n_stages=kwargs["n_stages"],
                              features_per_stage=kwargs["features_per_stage"],
                              conv_op=kwargs["conv_op"],
                              kernel_sizes=kwargs["kernel_sizes"],
                              strides=kwargs["strides"],
                              n_conv_per_stage=kwargs["n_conv_per_stage"],
                              n_conv_per_stage_decoder=kwargs["n_conv_per_stage_decoder"],
                              conv_bias=kwargs["conv_bias"],
                              norm_op=kwargs["norm_op"],
                              norm_op_kwargs=kwargs["norm_op_kwargs"],
                              dropout_op=kwargs["dropout_op"],
                              dropout_op_kwargs=kwargs["dropout_op_kwargs"],
                              nonlin=kwargs["nonlin"],
                              nonlin_kwargs=kwargs["nonlin_kwargs"],
                              deep_supervision=ds)
    return net


def load_net(plans_json: str, num_out: int, ckpt: str, ds: bool):
    net = build_net(plans_json, num_out, ds)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["network_weights"]
    missing, unexpected = net.load_state_dict(sd, strict=False)
    missing = [m for m in missing if "side_head" not in m]
    unexpected = [u for u in unexpected if "side_head" not in u]
    if missing or unexpected:
        raise RuntimeError(f"{ckpt}: missing={missing[:5]} unexpected={unexpected[:5]}")
    net.eval()
    return net


def confusions(logits: torch.Tensor, gt: np.ndarray):
    """-> (cm2x2, score) on GT ID4/ID5 pixels only. channel0=Left, channel1=Right."""
    l_gt = gt == LEFT_LABEL
    r_gt = gt == RIGHT_LABEL
    keep = l_gt | r_gt
    if not keep.any():
        return None, None
    lg = logits[0].numpy()                       # (2, H, W)
    pred_left = (lg[SIDE_CH_LEFT] - lg[SIDE_CH_RIGHT]) > 0
    lp, rp = pred_left[keep], (~pred_left)[keep]
    gl, gr = l_gt[keep], r_gt[keep]
    tp_l = int((lp & gl).sum()); fn_l = int((rp & gl).sum())
    fp_l = int((lp & gr).sum()); tn_l = int((rp & gr).sum())
    cm = np.array([[tp_l, fn_l], [fp_l, tn_l]], dtype=np.int64)  # rows=GT(L,R) cols=pred(L,R)
    score = (lg[SIDE_CH_LEFT] - lg[SIDE_CH_RIGHT])[keep]
    y = gl.astype(np.int8)   # gl is already restricted to kept pixels
    return cm, (score, y)


def cm_metrics(cm: np.ndarray):
    (tp_l, fn_l), (fp_l, tn_l) = cm
    n_l, n_r = tp_l + fn_l, fp_l + tn_l
    lrec = tp_l / n_l if n_l else np.nan
    rrec = tn_l / n_r if n_r else np.nan
    ba = np.nanmean([lrec, rrec])
    err = (fn_l + fp_l) / max(n_l + n_r, 1)
    return dict(left_recall=lrec, right_recall=rrec, bal_acc=ba, error_rate=err,
                n_left=n_l, n_right=n_r)


def auroc(score: np.ndarray, y: np.ndarray) -> float:
    """Rank-based AUROC for Left (y=1) vs Right (y=0)."""
    pos = score[y == 1]; neg = score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))
    rp = r[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _pad_2d(arr: np.ndarray) -> np.ndarray:
    """Pad (H, W) to `patch` and round up to a multiple of 128 (8-stage depth)."""
    h, w = arr.shape[-2:]
    target = (max(PATCH[0], int(np.ceil(h / DIVISIBLE) * DIVISIBLE)),
              max(PATCH[1], int(np.ceil(w / DIVISIBLE) * DIVISIBLE)))
    out, _ = pad_nd_image(arr, target, 'constant', {'constant_values': 0}, True)
    return out


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(
        ROOT, "local/het_merged_sidehead_teacher_cross_domain/case_level.csv"))
    args = ap.parse_args()

    for name, path in (("teacher", TEACHER), ("B", B_CKPT), ("C", C_CKPT)):
        got = sha256(path)
        if got != EXPECTED_SHA[name]:
            raise RuntimeError(f"{name} SHA mismatch: {got} != {EXPECTED_SHA[name]}")
        print(f"[sha ok] {name} {got[:12]}…")

    split = json.load(open(os.path.join(EARLY_PP, "splits_final.json")))[0]
    keys = split["val"]
    if args.end:
        keys = keys[args.start:args.end]
    done = set()
    if os.path.isfile(args.out):
        try:
            prev = pd.read_csv(args.out, dtype={"uid": str})
            done = set(prev.loc[prev.model.eq("teacher"), "uid"])
            rows = prev.to_dict("records")
            print(f"[resume] {len(done)} uids already done", flush=True)
        except Exception:
            rows = []
    else:
        rows = []
    if len(split["val"]) != 125:
        raise RuntimeError(f"expected 125 Fold-0 val keys, got {len(keys)}")

    nets = {
        "teacher": load_net(os.path.join(MID_PP, "nnUNetPlansFrom501.json"), 9, TEACHER, True),
        "B": load_net(os.path.join(EARLY_PP, "nnUNetPlans.json"), 7, B_CKPT, True),
        "C": load_net(os.path.join(EARLY_PP, "nnUNetPlans.json"), 7, C_CKPT, True),
    }
    for k, n in nets.items():
        print(f"[loaded] {k}: side_head={tuple(n.side_head.conv.weight.shape)} "
              f"ch={n.side_feature_channels}")

    with torch.inference_mode():
        for i, key in enumerate(keys):
            if key in done:
                continue
            data = np.array(blosc2_open(os.path.join(EARLY_PP, "nnUNetPlans_2d", key + ".b2nd")))
            seg = np.array(blosc2_open(os.path.join(EARLY_PP, "nnUNetPlans_2d",
                                                   key + "_seg.b2nd")))[0, 0]
            # dataset stores (3, 1, H, W): drop the singleton depth axis
            img = np.ascontiguousarray(data[:, 0])
            # nnU-Net pads images smaller than the patch to patch_size with 0
            # (predict_from_raw_data.py: pad_nd_image(..., patch_size, 'constant', constant_values=0))
            # pad spatially to the patch (or to the nearest multiple of 128 if larger)
            img = _pad_2d(img)
            x = torch.from_numpy(img).float().unsqueeze(0)
            # GT padded identically (fill 0 = background) so pixels align
            seg = _pad_2d(seg)
            seg = seg.astype(np.int64)
            for name, net in nets.items():
                _, side = net.forward_with_side(x)
                cm, pair = confusions(side, seg)
                if cm is None:
                    rows.append(dict(uid=key, model=name, valid=False))
                    continue
                m = cm_metrics(cm)
                m["auroc"] = auroc(*pair) if pair is not None else np.nan
                m.update(dict(uid=key, model=name, valid=True,
                              n_pixels=int(m["n_left"] + m["n_right"])))
                rows.append(m)
            if True:
                os.makedirs(os.path.dirname(args.out), exist_ok=True)
                pd.DataFrame(rows).to_csv(args.out, index=False)
            print(f"  {i+1}/{len(keys)} {key}", flush=True)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}  rows={len(df)}")
    print(df.groupby("model")[["bal_acc", "auroc", "left_recall", "right_recall",
                               "error_rate"]].mean().round(4).to_string())


def blosc2_open(path):
    import blosc2
    return blosc2.open(path)[:]


if __name__ == "__main__":
    main()

"""P0 CPU audit: HET-Merged layerwise anatomy transfer to SEL-L.

The audit is deliberately read-only.  It compares the frozen HET-Merged
mid/early checkpoints with SEL-L, probes shallow encoder representations on a
small deterministic sample, and recomputes same-anchor Hull Reference geometry
from the existing Retrospective OOF masks.  No external cohort is read.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
from scipy.stats import spearmanr

from experiments.SEL_L_REFERENCE.features import (
    CONFIG_PATH,
    load_b2nd_image,
    load_config,
    resolve_root_path,
    sha256_file,
)
from src.cardiac_axis.angles import axial_abs_error
from src.cardiac_axis.masks import largest_component, load_label_mask

ROOT = Path(__file__).resolve().parents[2]
HET_MID_CHECKPOINT = (
    ROOT
    / "local/het_psm_merged/mid_pretraining/results_nnunet/"
    "Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/"
    "nnUNetTrainer_HETPSMMid__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth"
)
HET_EARLY_ROOT = (
    ROOT
    / "local/het_psm_merged/early_finetune/results_nnunet/"
    "Dataset501_EarlyRetroCardiac/nnUNetTrainer_HETPSMEarly__nnUNetPlans__2d"
)
HET_CASE_LEVEL = ROOT / "local/evaluation_merged/het_merged/internal_case_level.csv"
SEL_CASE_LEVEL = ROOT / "local/sel_enc_f2_f4/evaluation/fivefold_case_level.csv"
FIXED_GT = ROOT / "local/phase0/fixed_gt_v1.csv"
PREPROCESSED_DIR = ROOT / "local/nnunet_preprocessed/Dataset501_EarlyRetroCardiac/nnUNetPlans_2d"
DEFAULT_OUT = ROOT / "local/ref_axis_anatomy_transfer_v1/p0_audit_summary.json"


def _paired_delta(
    candidate: np.ndarray,
    baseline: np.ndarray,
    *,
    higher_is_better: bool,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict:
    candidate = np.asarray(candidate, dtype=np.float64)
    baseline = np.asarray(baseline, dtype=np.float64)
    valid = np.isfinite(candidate) & np.isfinite(baseline)
    difference = candidate[valid] - baseline[valid]
    n = int(difference.size)
    if n == 0:
        return {"n_pairs": 0, "delta": None, "ci95_low": None, "ci95_high": None}
    rng = np.random.default_rng(int(seed))
    draws = rng.integers(0, n, size=(int(n_boot), n))
    boot = difference[draws].mean(axis=1)
    improved = int((difference > 0).sum() if higher_is_better else (difference < 0).sum())
    worsened = int((difference < 0).sum() if higher_is_better else (difference > 0).sum())
    return {
        "n_pairs": n,
        "candidate_mean": float(candidate[valid].mean()),
        "baseline_mean": float(baseline[valid].mean()),
        "delta": float(difference.mean()),
        "ci95_low": float(np.percentile(boot, 2.5)),
        "ci95_high": float(np.percentile(boot, 97.5)),
        "improved_n": improved,
        "worsened_n": worsened,
        "ties_n": int((difference == 0).sum()),
        "bootstrap_n": int(n_boot),
        "bootstrap_seed": int(seed),
    }


def _summarise_errors(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    valid = values[np.isfinite(values)]
    return {
        "n_total": int(values.size),
        "n_valid": int(valid.size),
        "valid_rate": float(valid.size / max(values.size, 1)),
        "mae": float(valid.mean()) if valid.size else None,
        "medae": float(np.median(valid)) if valid.size else None,
        "p95": float(np.percentile(valid, 95)) if valid.size else None,
        "gt5_n": int((valid > 5.0).sum()),
        "gt10_n": int((valid > 10.0).sum()),
        "gt20_n": int((valid > 20.0).sum()),
    }


def hull_axis_from_mask(mask: np.ndarray) -> float:
    """ID6 hull centroid -> ID1 hull centroid, matching the frozen Hull anchor."""
    centers: list[tuple[float, float] | None] = []
    for label in (1, 6):
        component = largest_component(mask == label)
        if component is None:
            centers.append(None)
            continue
        ys, xs = np.nonzero(component > 0)
        if ys.size < 3:
            centers.append(None)
            continue
        hull = cv2.convexHull(np.stack([xs, ys], axis=1).astype(np.int32))
        moments = cv2.moments(hull)
        if moments["m00"] <= 0:
            centers.append(None)
        else:
            centers.append(
                (float(moments["m10"] / moments["m00"]), float(moments["m01"] / moments["m00"]))
            )
    c1, c6 = centers
    if c1 is None or c6 is None:
        return float("nan")
    dx, dy = c1[0] - c6[0], c1[1] - c6[1]
    if abs(dx) + abs(dy) < 1e-9:
        return float("nan")
    return float(math.degrees(math.atan2(dy, dx)) % 180.0)


def _stage_vectors(state_dict: dict, group: str, index: int) -> torch.Tensor | None:
    prefix = {
        "encoder": f"encoder.stages.{index}.",
        "decoder_stage": f"decoder.stages.{index}.",
        "transpconv": f"decoder.transpconvs.{index}.",
        "seg_head": f"decoder.seg_layers.{index}.",
    }.get(group)
    if group == "side_head":
        keys = sorted(k for k in state_dict if k.startswith("side_head.") and "all_modules" not in k)
    elif prefix is not None:
        keys = sorted(
            k for k in state_dict if k.startswith(prefix) and "all_modules" not in k
        )
    else:
        return None
    if not keys:
        return None
    return torch.cat([state_dict[k].detach().float().reshape(-1) for k in keys])


def _compare_vectors(a: torch.Tensor | None, b: torch.Tensor | None) -> dict:
    if a is None or b is None or a.numel() != b.numel():
        return {"available": False}
    cosine = float(functional.cosine_similarity(a, b, dim=0).item())
    relative = float((a - b).norm().item() / max(float(a.norm().item()), 1e-12))
    return {"available": True, "cosine": cosine, "relative_l2": relative}


def _load_weights(path: Path) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    weights = checkpoint.get("network_weights")
    if weights is None:
        raise RuntimeError(f"checkpoint has no network_weights: {path}")
    return weights


def audit_weights(sel_config: dict) -> dict:
    """Compare encoder/decoder weights across mid, HET-Merged early, and SEL-L."""
    mid = _load_weights(HET_MID_CHECKPOINT)
    mid_vectors = {i: _stage_vectors(mid, "encoder", i) for i in range(8)}
    mid_decoder = {i: _stage_vectors(mid, "decoder_stage", i) for i in range(7)}
    mid_transp = {i: _stage_vectors(mid, "transpconv", i) for i in range(7)}

    het_paths = [HET_EARLY_ROOT / f"fold_{i}" / "checkpoint_best.pth" for i in range(5)]
    sel_paths = [resolve_root_path(sel_config["sel_l_checkpoints"][str(i)]["path"]) for i in range(5)]

    het0 = _load_weights(het_paths[0])
    sel0 = _load_weights(sel_paths[0])
    het0_vectors = {i: _stage_vectors(het0, "encoder", i) for i in range(8)}
    sel0_vectors = {i: _stage_vectors(sel0, "encoder", i) for i in range(8)}

    fold_rows = {i: [] for i in range(8)}
    for fold, (het_path, sel_path) in enumerate(zip(het_paths, sel_paths)):
        het = _load_weights(het_path)
        sel = _load_weights(sel_path)
        for stage in range(8):
            het_vec = _stage_vectors(het, "encoder", stage)
            sel_vec = _stage_vectors(sel, "encoder", stage)
            fold_rows[stage].append(
                {
                    "fold": fold,
                    "mid_to_het": _compare_vectors(mid_vectors[stage], het_vec),
                    "mid_to_sel": _compare_vectors(mid_vectors[stage], sel_vec),
                    "het_to_sel": _compare_vectors(het_vec, sel_vec),
                    "het_to_fold0": _compare_vectors(het0_vectors[stage], het_vec),
                    "sel_to_fold0": _compare_vectors(sel0_vectors[stage], sel_vec),
                }
            )

    def mean_folds(values: list[float]) -> float:
        return float(np.mean(values)) if values else float("nan")

    encoder = {}
    for stage in range(8):
        rows = fold_rows[stage]
        first = rows[0]
        encoder[str(stage)] = {
            "parameters": int(mid_vectors[stage].numel()),
            "channels": int([32, 64, 128, 256, 512, 512, 512, 512][stage]),
            "mid_to_het_fold0": first["mid_to_het"],
            "mid_to_sel_fold0": first["mid_to_sel"],
            "het_to_sel_fold0": first["het_to_sel"],
            "mid_to_het_cos_mean": mean_folds(
                [row["mid_to_het"]["cosine"] for row in rows if row["mid_to_het"]["available"]]
            ),
            "mid_to_sel_cos_mean": mean_folds(
                [row["mid_to_sel"]["cosine"] for row in rows if row["mid_to_sel"]["available"]]
            ),
            "het_to_sel_cos_mean": mean_folds(
                [row["het_to_sel"]["cosine"] for row in rows if row["het_to_sel"]["available"]]
            ),
            "het_cross_fold_cos_mean": mean_folds(
                [row["het_to_fold0"]["cosine"] for row in rows[1:] if row["het_to_fold0"]["available"]]
            ),
            "sel_cross_fold_cos_mean": mean_folds(
                [row["sel_to_fold0"]["cosine"] for row in rows[1:] if row["sel_to_fold0"]["available"]]
            ),
        }

    decoder = {"stages": {}, "transpconvs": {}}
    for stage in range(7):
        het_vec = _stage_vectors(het0, "decoder_stage", stage)
        sel_vec = _stage_vectors(sel0, "decoder_stage", stage)
        decoder["stages"][str(stage)] = {
            "parameters": int(het_vec.numel()) if het_vec is not None else 0,
            "mid_to_het": _compare_vectors(mid_decoder[stage], het_vec),
            "het_to_sel": _compare_vectors(het_vec, sel_vec),
        }
        het_t = _stage_vectors(het0, "transpconv", stage)
        sel_t = _stage_vectors(sel0, "transpconv", stage)
        decoder["transpconvs"][str(stage)] = {
            "parameters": int(het_t.numel()) if het_t is not None else 0,
            "mid_to_het": _compare_vectors(mid_transp[stage], het_t),
            "het_to_sel": _compare_vectors(het_t, sel_t),
        }
    decoder["seg_heads"] = {
        "mid_parameters": int(
            sum(v.numel() for k, v in mid.items() if k.startswith("decoder.seg_layers.") and "all_modules" not in k)
        ),
        "early_parameters": int(
            sum(v.numel() for k, v in het0.items() if k.startswith("decoder.seg_layers.") and "all_modules" not in k)
        ),
        "transfer_allowed": False,
    }
    decoder["side_head_mid_parameters"] = int(
        sum(v.numel() for k, v in mid.items() if k.startswith("side_head.") and "all_modules" not in k)
    )
    return {
        "checkpoints": {
            "mid": str(HET_MID_CHECKPOINT),
            "mid_sha256": sha256_file(HET_MID_CHECKPOINT),
            "het_early_fold0_sha256": sha256_file(het_paths[0]),
            "sel_l_fold0_sha256": sha256_file(sel_paths[0]),
        },
        "encoder_stages": encoder,
        "decoder": decoder,
    }


def _build_network(path: Path, num_classes: int) -> torch.nn.Module:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    plans = checkpoint["init_args"]["plans"]
    configuration = checkpoint["init_args"]["configuration"]
    plans_manager = PlansManager(plans)
    config_manager = plans_manager.get_configuration(configuration)
    network = get_network_from_plans(
        config_manager.network_arch_class_name,
        config_manager.network_arch_init_kwargs,
        config_manager.network_arch_init_kwargs_req_import,
        3,
        num_classes,
        allow_init=True,
        deep_supervision=True,
    )
    state_dict = {
        key: value
        for key, value in checkpoint["network_weights"].items()
        if not key.startswith("side_head.")
    }
    missing, unexpected = network.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"network state mismatch for {path}: missing={missing[:3]}, unexpected={unexpected[:3]}"
        )
    network.eval()
    return network


def _linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    xx = float(((x.T @ x) ** 2).sum())
    yy = float(((y.T @ y) ** 2).sum())
    xy = float(((x.T @ y) ** 2).sum())
    return float(xy / math.sqrt(max(xx * yy, 1e-30)))


def audit_activation_cka(sel_config: dict) -> dict:
    """Per-case spatial CKA on 4 Ne + 4 Po Fold-0 validation cases."""
    table = pd.read_csv(SEL_CASE_LEVEL, dtype={"uid": str})
    table = table[table["arm"].eq("SELL") & table["fold"].eq(0)].sort_values("uid")
    chosen = pd.concat(
        [table[table["class"].eq("Ne")].head(4), table[table["class"].eq("Po")].head(4)],
        ignore_index=True,
    ).sort_values("uid")
    images = [
        load_b2nd_image(PREPROCESSED_DIR / f"{Path(path).stem}.b2nd")
        for path in chosen["pred_path"]
    ]
    models = {
        "mid": (_build_network(HET_MID_CHECKPOINT, 9), 0.0),
        "het": (_build_network(HET_EARLY_ROOT / "fold_0/checkpoint_best.pth", 7), 0.0),
        "sel": (
            _build_network(
                resolve_root_path(sel_config["sel_l_checkpoints"]["0"]["path"]), 7
            ),
            0.0,
        ),
    }
    activations: dict[str, dict[int, list[np.ndarray]]] = {}
    with torch.inference_mode():
        for name, (network, _) in models.items():
            per_stage = {stage: [] for stage in range(8)}
            for image in images:
                skips = network.encoder(torch.from_numpy(image).unsqueeze(0))
                for stage, feature_map in enumerate(skips):
                    pooled = functional.adaptive_avg_pool2d(feature_map, (8, 8))[0].numpy()
                    # Treat the 64 spatial bins as samples for a within-case CKA.
                    per_stage[stage].append(pooled.reshape(pooled.shape[0], -1).T)
            activations[name] = per_stage
            del network

    comparisons = {}
    for left, right in (("mid", "het"), ("mid", "sel"), ("het", "sel")):
        rows = {}
        for stage in range(8):
            values = [
                _linear_cka(x, y)
                for x, y in zip(activations[left][stage], activations[right][stage])
            ]
            rows[str(stage)] = {
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            }
        comparisons[f"{left}_vs_{right}"] = rows
    return {
        "n_cases": int(len(chosen)),
        "class_counts": {k: int(v) for k, v in chosen["class"].value_counts().items()},
        "sampling": "first 4 sorted UID per class from Fold 0 validation",
        "within_case_spatial_bins": 64,
        "comparisons": comparisons,
    }


def audit_anatomy_and_hull() -> dict:
    sel = pd.read_csv(SEL_CASE_LEVEL, dtype={"uid": str})
    sel = sel[sel["arm"].eq("SELL") & sel["cohort"].eq("retrospective")].copy()
    het = pd.read_csv(HET_CASE_LEVEL, dtype={"uid": str})
    het = het[["uid", "fold"] + [f"dice_id{i}" for i in range(1, 7)]]
    gt = pd.read_csv(FIXED_GT, dtype={"uid": str})[["uid", "manual_ref_axis"]].rename(
        columns={"manual_ref_axis": "manual_ref_axis_gt"}
    )
    if len(sel) != 621 or len(het) != 621:
        raise RuntimeError(f"expected 621 SEL/HET rows, got {len(sel)}/{len(het)}")
    merged = sel.merge(het, on="uid", suffixes=("_sel", "_het"), validate="one_to_one")
    merged = merged.merge(gt, on="uid", validate="one_to_one")
    if not (merged["fold_sel"].astype(int) == merged["fold_het"].astype(int)).all():
        raise RuntimeError("SEL-L and HET-Merged fold assignments differ")

    dice_rows = {}
    for label in range(1, 7):
        key = f"dice_id{label}"
        delta = _paired_delta(
            merged[f"{key}_het"].to_numpy(),
            merged[f"{key}_sel"].to_numpy(),
            higher_is_better=True,
        )
        dice_rows[key] = {
            "het_mean": float(merged[f"{key}_het"].mean()),
            "sel_l_mean": float(merged[f"{key}_sel"].mean()),
            **delta,
        }

    sel_axes: list[float] = []
    het_axes: list[float] = []
    for row in merged.itertuples(index=False):
        sel_axes.append(hull_axis_from_mask(load_label_mask(str(row.pred_path))))
        stem = Path(row.pred_path).stem
        het_path = HET_EARLY_ROOT / f"fold_{int(row.fold_sel)}" / "validation" / f"{stem}.png"
        if not het_path.is_file():
            raise FileNotFoundError(f"missing HET-Merged validation prediction: {het_path}")
        het_axes.append(hull_axis_from_mask(load_label_mask(str(het_path))))

    sel_errors = np.asarray(
        [axial_abs_error(pred, gt_axis) for pred, gt_axis in zip(sel_axes, merged["manual_ref_axis_gt"])],
        dtype=np.float64,
    )
    het_errors = np.asarray(
        [axial_abs_error(pred, gt_axis) for pred, gt_axis in zip(het_axes, merged["manual_ref_axis_gt"])],
        dtype=np.float64,
    )
    paired = _paired_delta(het_errors, sel_errors, higher_is_better=False)
    per_fold = {}
    for fold in range(5):
        mask = merged["fold_sel"].eq(fold).to_numpy()
        per_fold[str(fold)] = {
            "n": int(mask.sum()),
            "het_hull": _summarise_errors(het_errors[mask]),
            "sel_l_hull": _summarise_errors(sel_errors[mask]),
            "paired_het_minus_sel": _paired_delta(
                het_errors[mask], sel_errors[mask], higher_is_better=False
            ),
        }

    correlations = {}
    for model_name, errors in (("het", het_errors), ("sel_l", sel_errors)):
        for key in ("dice_id1_het", "dice_id6_het", "dice_id1_sel", "dice_id6_sel"):
            if not key.endswith(model_name if model_name == "het" else "sel"):
                continue
            finite = np.isfinite(errors) & merged[key].notna().to_numpy()
            rho, p_value = spearmanr(merged.loc[finite, key], errors[finite])
            correlations[f"{key}_vs_hull_error"] = {
                "n": int(finite.sum()),
                "spearman_rho": float(rho),
                "p_value": float(p_value),
            }

    return {
        "n_cases": int(len(merged)),
        "dice": dice_rows,
        "same_anchor_hull_reference": {
            "definition": "ID6 largest-component convex-hull centroid -> ID1 convex-hull centroid",
            "het": _summarise_errors(het_errors),
            "sel_l": _summarise_errors(sel_errors),
            "paired_het_minus_sel": paired,
            "fold_improved_count": int(
                sum(per_fold[str(f)]["paired_het_minus_sel"]["delta"] < 0.0 for f in range(5))
            ),
            "per_fold": per_fold,
        },
        "dice_vs_hull_reference_error": correlations,
    }


def decide_p0(summary: dict) -> dict:
    encoder = summary["weights"]["encoder_stages"]
    ref = summary["anatomy"]["same_anchor_hull_reference"]
    stage2 = encoder["2"]
    checks = {
        "same_anchor_hull_delta_negative": ref["paired_het_minus_sel"]["delta"] < 0.0,
        "same_anchor_hull_improved_folds_ge_4": ref["fold_improved_count"] >= 4,
        "id1_dice_positive": summary["anatomy"]["dice"]["dice_id1"]["delta"] > 0.0,
        "id6_dice_positive": summary["anatomy"]["dice"]["dice_id6"]["delta"] > 0.0,
        "stage2_mid_to_het_weight_cosine_ge_0.60": stage2["mid_to_het_cos_mean"] >= 0.60,
        "stage2_het_to_sel_weight_cosine_ge_0.50": stage2["het_to_sel_cos_mean"] >= 0.50,
    }
    go = all(checks.values())
    return {
        "checks": checks,
        "verdict": "CONDITIONAL_GO_TO_P1_SINGLE_FOLD_PILOT" if go else "NO_GO_STOP",
        "allowed_teacher": "HET-Merged early encoder stage 2 only",
        "forbidden_transfer": [
            "mid/early decoder",
            "segmentation heads",
            "mid side membership head",
            "encoder stages 3-7",
            "Card-axis output or Card labels as Reference targets",
        ],
        "rationale": (
            "Shallow encoder stage 2 is the strongest shared mid/early/SEL-L layer, "
            "while HET-Merged shows a small same-anchor Hull Reference advantage; "
            "deep/decoder layers and stage 3-4 transfer show negative or Card-specific evidence."
        ),
    }


def run_audit() -> dict:
    started = time.time()
    sel_config = load_config(CONFIG_PATH)
    weights = audit_weights(sel_config)
    cka = audit_activation_cka(sel_config)
    anatomy = audit_anatomy_and_hull()
    summary = {
        "version": "REF_AXIS_ANATOMY_TRANSFER_P0_V1",
        "scope": "retrospective_621_internal_oof_only",
        "external_cohorts_accessed": False,
        "weights": weights,
        "activation_cka": cka,
        "anatomy": anatomy,
        "elapsed_s": round(time.time() - started, 2),
    }
    summary["p0_decision"] = decide_p0(summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    summary = run_audit()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps({"out": str(out_path), "p0_decision": summary["p0_decision"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Frozen SEL-L decoder-feature extraction for Reference-axis learning.

The module never modifies SEL-L weights. Each case is represented using the
checkpoint that did not see that case during training (the case's OOF fold
checkpoint), and the predicted mask is aligned to the preprocessed image only
by the verified nonzero-bounding-box crop.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import blosc2
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional

from experiments.SEL_L_REFERENCE.geometry import (
    align_prediction_mask,
    b0_reference_axis,
    component_geometry_vector,
    component_or_none,
    point_geometry_features,
    sample_mask_points,
    sel_l_card_axis_from_row,
)
from src.cardiac_axis.masks import load_label_mask

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = Path(__file__).resolve().parent / "config_v1.json"


def load_config(path: str | Path | None = None) -> dict:
    target = Path(path) if path is not None else CONFIG_PATH
    with target.open(encoding="utf-8") as handle:
        return json.load(handle)


def resolve_root_path(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checkpoint_hashes(config: dict) -> dict[int, dict]:
    verified: dict[int, dict] = {}
    for fold_text, item in config["sel_l_checkpoints"].items():
        fold = int(fold_text)
        path = resolve_root_path(item["path"])
        if not path.is_file():
            raise FileNotFoundError(f"missing SEL-L checkpoint for fold {fold}: {path}")
        actual = sha256_file(path)
        expected = item["sha256"]
        if actual != expected:
            raise RuntimeError(
                f"SEL-L checkpoint SHA mismatch for fold {fold}: "
                f"expected {expected}, got {actual}")
        verified[fold] = {
            "path": str(path),
            "sha256": actual,
            "verified": True,
        }
    return verified


def load_sell_network(config: dict, fold: int, device: str = "cpu"):
    """Build and strict-load the frozen SEL-L network for one fold."""
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    ckpt_item = config["sel_l_checkpoints"][str(fold)]
    ckpt_path = resolve_root_path(ckpt_item["path"])
    actual_sha = sha256_file(ckpt_path)
    if actual_sha != ckpt_item["sha256"]:
        raise RuntimeError(
            f"SEL-L checkpoint SHA mismatch for fold {fold}: "
            f"expected {ckpt_item['sha256']}, got {actual_sha}")

    plans_path = resolve_root_path(config["data"]["plans_json"])
    with plans_path.open(encoding="utf-8") as handle:
        plans = json.load(handle)
    plan_manager = PlansManager(plans)
    configuration = plan_manager.get_configuration("2d")
    network = get_network_from_plans(
        configuration.network_arch_class_name,
        configuration.network_arch_init_kwargs,
        configuration.network_arch_init_kwargs_req_import,
        3,
        7,
        allow_init=True,
        deep_supervision=True,
    )
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    network.load_state_dict(checkpoint["network_weights"], strict=True)
    del checkpoint
    network.to(device)
    network.eval()
    return network


def load_b2nd_image(path: str | Path) -> np.ndarray:
    data = np.asarray(blosc2.open(str(path), mode="r")[:], dtype=np.float32)
    if data.ndim == 4 and data.shape[1] == 1:
        data = data[:, 0]
    if data.ndim != 3 or data.shape[0] != 3:
        raise RuntimeError(f"unexpected preprocessed image shape: {data.shape} ({path})")
    return data


def _padded_shape(height: int, width: int, multiple: int = 128) -> tuple[int, int]:
    return (
        int(math.ceil(height / multiple) * multiple),
        int(math.ceil(width / multiple) * multiple),
    )


def extract_decoder_stage_features(
    network: torch.nn.Module,
    image: np.ndarray,
    stages: tuple[int, ...],
    device: str,
) -> tuple[dict[int, torch.Tensor], tuple[int, int]]:
    """Run frozen SEL-L encoder/decoder and return selected decoder stages."""
    height, width = image.shape[1:]
    padded_height, padded_width = _padded_shape(height, width, 128)
    tensor = torch.zeros((1, 3, padded_height, padded_width), dtype=torch.float32, device=device)
    tensor[0, :, :height, :width] = torch.from_numpy(image).to(device)
    with torch.inference_mode():
        skips = network.encoder(tensor)
        current = skips[-1]
        selected: dict[int, torch.Tensor] = {}
        for stage_index, block in enumerate(network.decoder.stages):
            upsampled = network.decoder.transpconvs[stage_index](current)
            current = torch.cat((upsampled, skips[-(stage_index + 2)]), dim=1)
            current = block(current)
            if stage_index in stages:
                selected[stage_index] = current
    return selected, (padded_height, padded_width)


def sample_stage_features(
    feature_map: torch.Tensor,
    points_xy: np.ndarray,
    padded_hw: tuple[int, int],
) -> torch.Tensor:
    """Bilinearly sample one feature map at point coordinates."""
    padded_height, padded_width = padded_hw
    point_tensor = torch.as_tensor(points_xy, dtype=feature_map.dtype, device=feature_map.device)
    grid_x = 2.0 * (point_tensor[:, 0] + 0.5) / max(padded_width, 1) - 1.0
    grid_y = 2.0 * (point_tensor[:, 1] + 0.5) / max(padded_height, 1) - 1.0
    grid = torch.stack([grid_x, grid_y], dim=-1).reshape(1, 1, -1, 2)
    sampled = functional.grid_sample(
        feature_map,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    # [1, C, 1, K] -> [K, C]
    return sampled[0, :, 0, :].transpose(0, 1).contiguous()


def _sample_multiscale_features(
    selected_stages: dict[int, torch.Tensor],
    stage_indices: tuple[int, ...],
    points_xy: np.ndarray,
    padded_hw: tuple[int, int],
) -> np.ndarray:
    parts = []
    for stage_index in stage_indices:
        sampled = sample_stage_features(selected_stages[stage_index], points_xy, padded_hw)
        parts.append(sampled.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(parts, axis=1)


def build_case_record(
    config: dict,
    row: pd.Series,
    manifest_row: pd.Series,
    network: torch.nn.Module,
    device: str,
) -> dict:
    """Extract one case's geometry, mask points, and frozen decoder features."""
    feature_config = config["feature_extraction"]
    stage_indices = tuple(int(value) for value in feature_config["decoder_stages"])
    n_points = int(feature_config["n_points_per_structure"])
    seed = int(config["seed"])
    predicted_path = resolve_root_path(row["pred_path"])
    image_path = resolve_root_path(manifest_row["img_path"])
    key = predicted_path.stem
    preprocessed_path = resolve_root_path(config["data"]["preprocessed_dir"]) / f"{key}.b2nd"
    if not preprocessed_path.is_file():
        raise FileNotFoundError(f"missing preprocessed image: {preprocessed_path}")

    image = load_b2nd_image(preprocessed_path)
    original = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    predicted_mask = load_label_mask(str(predicted_path))
    if original is None:
        raise FileNotFoundError(f"unreadable original image: {image_path}")
    mask = align_prediction_mask(predicted_mask, original, tuple(image.shape[1:]))
    image_hw = tuple(int(value) for value in image.shape[1:])

    component1 = component_or_none(mask, 1)
    component6 = component_or_none(mask, 6)
    points1, valid1 = sample_mask_points(component1, n_points, seed, key, 1)
    points6, valid6 = sample_mask_points(component6, n_points, seed, key, 6)
    point_geo1 = point_geometry_features(points1, valid1, component1, image_hw)
    point_geo6 = point_geometry_features(points6, valid6, component6, image_hw)
    struct_geo1 = component_geometry_vector(component1, image_hw)
    struct_geo6 = component_geometry_vector(component6, image_hw)

    selected_stages, padded_hw = extract_decoder_stage_features(
        network, image, stage_indices, device
    )
    features1 = _sample_multiscale_features(selected_stages, stage_indices, points1, padded_hw)
    features6 = _sample_multiscale_features(selected_stages, stage_indices, points6, padded_hw)
    if features1.shape[1] != int(feature_config["feature_dim"]):
        raise RuntimeError(
            f"sampled feature dim {features1.shape[1]} != configured {feature_config['feature_dim']}")

    return {
        "uid": str(row["uid"]),
        "fold": int(row["fold"]),
        "key": key,
        "image_hw": np.asarray(image_hw, dtype=np.int32),
        "points_id1": points1,
        "points_id6": points6,
        "valid_id1": valid1,
        "valid_id6": valid6,
        "point_geo_id1": point_geo1,
        "point_geo_id6": point_geo6,
        "struct_geo_id1": struct_geo1,
        "struct_geo_id6": struct_geo6,
        "features_id1": features1,
        "features_id6": features6,
        "b0_axis": float(b0_reference_axis(mask)),
        "card_axis_sel_l": float(sel_l_card_axis_from_row(row)),
        "manual_ref_axis": float(row["manual_ref_axis"]),
        "manual_full_angle": float(row["manual_full_angle"]),
    }


def _prepare_case_table(config: dict) -> pd.DataFrame:
    case_table = pd.read_csv(resolve_root_path(config["data"]["case_level_csv"]), dtype={"uid": str})
    case_table = case_table[case_table["arm"].eq("SELL")].copy()
    case_table = case_table[case_table["cohort"].eq(config["cohort"])].copy()
    if len(case_table) != 621 or case_table["uid"].duplicated().any():
        raise RuntimeError(
            f"expected 621 unique retrospective SEL-L cases, got {len(case_table)} "
            f"(duplicates={int(case_table['uid'].duplicated().sum())})")

    fixed_gt = pd.read_csv(resolve_root_path(config["data"]["fixed_gt_csv"]), dtype={"uid": str})
    fixed_gt = fixed_gt[fixed_gt["cohort"].eq(config["cohort"])].set_index("uid")
    fold_table = pd.read_csv(resolve_root_path(config["data"]["fold_csv"]), dtype={"uid": str})
    fold_table = fold_table[fold_table["cohort"].eq(config["cohort"])].set_index("uid")
    manifest = pd.read_csv(resolve_root_path(config["data"]["manifest_csv"]), dtype={"uid": str})
    manifest = manifest.set_index("uid")

    missing_gt = sorted(set(case_table["uid"]) - set(fixed_gt.index))
    missing_manifest = sorted(set(case_table["uid"]) - set(manifest.index))
    if missing_gt or missing_manifest:
        raise RuntimeError(
            f"missing fixed GT={len(missing_gt)}, manifest={len(missing_manifest)}")

    case_table = case_table.join(fixed_gt[["manual_ref_axis", "manual_full_angle"]], on="uid")
    case_table = case_table.join(fold_table[["fold"]].rename(columns={"fold": "fold_v2"}), on="uid")
    if not (case_table["fold"].astype(int) == case_table["fold_v2"].astype(int)).all():
        raise RuntimeError("fold mismatch between SEL-L case table and formal fold_v2")
    case_table = case_table.drop(columns=["fold_v2"])
    case_table = case_table.join(manifest[["img_path"]], on="uid")
    if case_table["manual_ref_axis"].isna().any():
        raise RuntimeError("missing manual_ref_axis supervision")
    if case_table["manual_full_angle"].isna().sum() > 0:
        # Full Angle can be invalid; it is only used for evaluation, never as input.
        pass
    return case_table


def build_feature_cache(
    config: dict,
    output_dir: str | Path | None = None,
    limit_per_fold: int = 0,
    folds: tuple[int, ...] = (0, 1, 2, 3, 4),
    device: str = "cpu",
    overwrite: bool = False,
) -> Path:
    feature_config = config["feature_extraction"]
    out_dir = (
        resolve_root_path(output_dir)
        if output_dir is not None
        else resolve_root_path(feature_config["cache_dir"])
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    records_dir = out_dir / "records"
    records_dir.mkdir(parents=True, exist_ok=True)
    case_table = _prepare_case_table(config)
    splits_path = resolve_root_path(config["data"]["splits_json"])
    with splits_path.open(encoding="utf-8") as handle:
        splits = json.load(handle)
    index_rows = []
    started = time.time()

    for fold in folds:
        fold_table = case_table[case_table["fold"].astype(int).eq(int(fold))].copy()
        if limit_per_fold and len(fold_table) > limit_per_fold:
            fold_table = fold_table.head(limit_per_fold)
        if fold_table.empty:
            continue
        network = load_sell_network(config, int(fold), device=device)
        official_val_keys = set(splits[int(fold)]["val"])
        for row_index, (_, row) in enumerate(fold_table.iterrows(), start=1):
            predicted_key = Path(row["pred_path"]).stem
            if predicted_key not in official_val_keys:
                raise RuntimeError(
                    f"predicted key {predicted_key} is not in official val split for fold {fold}")
            record_path = records_dir / f"fold_{fold}" / f"{predicted_key}.npz"
            record_path.parent.mkdir(parents=True, exist_ok=True)
            if record_path.is_file() and not overwrite:
                index_rows.append(
                    {
                        "uid": row["uid"],
                        "fold": int(fold),
                        "key": predicted_key,
                        "record_path": str(record_path),
                    }
                )
                continue
            record = build_case_record(config, row, row, network, device)
            np.savez_compressed(
                record_path,
                uid=np.asarray(record["uid"]),
                fold=np.asarray(record["fold"], dtype=np.int32),
                key=np.asarray(record["key"]),
                image_hw=record["image_hw"],
                points_id1=record["points_id1"],
                points_id6=record["points_id6"],
                valid_id1=record["valid_id1"],
                valid_id6=record["valid_id6"],
                point_geo_id1=record["point_geo_id1"],
                point_geo_id6=record["point_geo_id6"],
                struct_geo_id1=record["struct_geo_id1"],
                struct_geo_id6=record["struct_geo_id6"],
                features_id1=record["features_id1"],
                features_id6=record["features_id6"],
                b0_axis=np.asarray(record["b0_axis"], dtype=np.float32),
                card_axis_sel_l=np.asarray(record["card_axis_sel_l"], dtype=np.float32),
                manual_ref_axis=np.asarray(record["manual_ref_axis"], dtype=np.float32),
                manual_full_angle=np.asarray(record["manual_full_angle"], dtype=np.float32),
            )
            index_rows.append(
                {
                    "uid": row["uid"],
                    "fold": int(fold),
                    "key": predicted_key,
                    "record_path": str(record_path),
                }
            )
            if row_index % 25 == 0:
                print(
                    f"fold {fold}: {row_index}/{len(fold_table)} "
                    f"elapsed={time.time() - started:.1f}s",
                    flush=True,
                )
        del network
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    index = pd.DataFrame(index_rows)
    if not index.empty:
        index = index.drop_duplicates("uid", keep="first")
        index.to_csv(out_dir / "index.csv", index=False)
    audit = {
        "version": config["version"],
        "n_records": int(len(index)),
        "folds": sorted(int(value) for value in index["fold"].unique()) if len(index) else [],
        "stage_indices": feature_config["decoder_stages"],
        "stage_dims": feature_config["stage_dims"],
        "feature_dim": feature_config["feature_dim"],
        "n_points_per_structure": feature_config["n_points_per_structure"],
        "device": device,
        "checkpoints": verify_checkpoint_hashes(config),
        "elapsed_s": round(time.time() - started, 2),
    }
    with (out_dir / "audit.json").open("w", encoding="utf-8") as handle:
        json.dump(audit, handle, ensure_ascii=False, indent=2)
    return out_dir


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--limit-per-fold", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    fold_tuple = tuple(int(value) for value in args.folds.split(",") if value.strip())
    out_dir = build_feature_cache(
        config,
        output_dir=args.out_dir,
        limit_per_fold=args.limit_per_fold,
        folds=fold_tuple,
        device=args.device,
        overwrite=args.overwrite,
    )
    print(json.dumps({"out_dir": str(out_dir)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


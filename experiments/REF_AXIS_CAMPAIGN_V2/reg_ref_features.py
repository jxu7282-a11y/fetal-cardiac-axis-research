"""Dense square-grid feature cache for V14 REG-Ref.

For each Retrospective case: align the frozen SEL-L predicted mask to the
preprocessed image, take a square ROI covering ID1 and ID6, and sample an
S x S grid of (448-dim decoder features, 7-dim mask one-hot, 2-dim normalised
grid coordinates). The grid is square so that 90-degree rotations map it onto
itself exactly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from experiments.SEL_L_REFERENCE.features import (
    _prepare_case_table,
    _sample_multiscale_features,
    extract_decoder_stage_features,
    load_b2nd_image,
    load_config,
    load_sell_network,
    resolve_root_path,
)
from experiments.SEL_L_REFERENCE.geometry import (
    align_prediction_mask,
    b0_reference_axis,
    component_or_none,
    sel_l_card_axis_from_row,
)
from src.cardiac_axis.masks import load_label_mask

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "local/ref_axis_campaign_v2/reg_ref_features_v1"
GRID = 16
MARGIN_FRAC = 0.15
NUM_CLASSES = 7


def square_roi(component1: np.ndarray | None, component6: np.ndarray | None) -> tuple[float, float, float] | None:
    ys = []
    xs = []
    for component in (component1, component6):
        if component is None:
            continue
        yy, xx = np.nonzero(component)
        if yy.size:
            ys.append(yy)
            xs.append(xx)
    if not ys:
        return None
    y0 = float(np.concatenate(ys).min())
    y1 = float(np.concatenate(ys).max())
    x0 = float(np.concatenate(xs).min())
    x1 = float(np.concatenate(xs).max())
    side = max(y1 - y0 + 1.0, x1 - x0 + 1.0)
    side = side * (1.0 + 2.0 * MARGIN_FRAC)
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    return cx - side / 2.0, cy - side / 2.0, side


def grid_points(x0: float, y0: float, side: float, grid: int) -> np.ndarray:
    offsets = (np.arange(grid) + 0.5) / grid
    gx = x0 + offsets * side
    gy = y0 + offsets * side
    mesh_y, mesh_x = np.meshgrid(gy, gx, indexing="ij")
    return np.stack([mesh_x.ravel(), mesh_y.ravel()], axis=1)


def sample_mask_onehot(mask: np.ndarray, points: np.ndarray) -> np.ndarray:
    height, width = mask.shape
    xs = np.clip(np.floor(points[:, 0]).astype(np.int64), 0, width - 1)
    ys = np.clip(np.floor(points[:, 1]).astype(np.int64), 0, height - 1)
    labels = np.clip(mask[ys, xs], 0, NUM_CLASSES - 1).astype(np.int64)
    onehot = np.zeros((len(points), NUM_CLASSES), dtype=np.float32)
    onehot[np.arange(len(points)), labels] = 1.0
    return onehot


def build_record(row: pd.Series, network, device: str, grid: int = GRID) -> dict:
    image_path = resolve_root_path(row["img_path"])
    predicted_path = resolve_root_path(row["pred_path"])
    key = predicted_path.stem
    preprocessed_path = resolve_root_path(
        load_config()["data"]["preprocessed_dir"]
    ) / f"{key}.b2nd"
    image = load_b2nd_image(preprocessed_path)
    original = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if original is None:
        raise FileNotFoundError(f"unreadable original image: {image_path}")
    predicted_mask = load_label_mask(str(predicted_path))
    mask = align_prediction_mask(predicted_mask, original, tuple(image.shape[1:]))
    component1 = component_or_none(mask, 1)
    component6 = component_or_none(mask, 6)
    roi = square_roi(component1, component6)
    if component1 is None or component6 is None or roi is None:
        return {"valid": False, "uid": str(row["uid"]), "fold": int(row["fold"]), "key": key}

    x0, y0, side = roi
    points = grid_points(x0, y0, side, grid)
    selected_stages, padded_hw = extract_decoder_stage_features(
        network, image, tuple(int(v) for v in load_config()["feature_extraction"]["decoder_stages"]), device
    )
    sampled = _sample_multiscale_features(
        selected_stages,
        tuple(int(v) for v in load_config()["feature_extraction"]["decoder_stages"]),
        points,
        padded_hw,
    )
    mask_onehot = sample_mask_onehot(mask, points)
    coords = (points - np.array([[x0 + side / 2.0, y0 + side / 2.0]])) / (side / 2.0)
    coords = np.clip(coords, -1.0, 1.0).astype(np.float32)

    channels = np.concatenate(
        [sampled.astype(np.float32), mask_onehot, coords], axis=1
    )  # (grid*grid, C)
    tensor = channels.reshape(grid, grid, -1).transpose(2, 0, 1).astype(np.float16)
    return {
        "valid": True,
        "uid": str(row["uid"]),
        "fold": int(row["fold"]),
        "key": key,
        "grid": tensor,
        "b0_axis": float(b0_reference_axis(mask)),
        "card_axis_sel_l": float(sel_l_card_axis_from_row(row)),
        "manual_ref_axis": float(row["manual_ref_axis"]),
        "manual_full_angle": float(row["manual_full_angle"]),
        "roi": np.asarray([x0, y0, side], dtype=np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--folds", default="all")
    args = parser.parse_args()

    config = load_config()
    table = _prepare_case_table(config)
    if args.folds != "all":
        wanted = {int(v) for v in args.folds.split(",")}
        table = table[table["fold"].isin(wanted)].reset_index(drop=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index_rows = []
    networks = {}
    for fold in sorted(table["fold"].unique()):
        networks[int(fold)] = load_sell_network(config, int(fold), args.device)
    for _, row in table.iterrows():
        fold = int(row["fold"])
        record = build_record(row, networks[fold], args.device)
        path = out / f"fold_{fold}" / f"{record['key']}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        if record["valid"]:
            np.savez_compressed(
                path,
                uid=record["uid"], fold=record["fold"], key=record["key"],
                grid=record["grid"], b0_axis=record["b0_axis"],
                card_axis_sel_l=record["card_axis_sel_l"],
                manual_ref_axis=record["manual_ref_axis"],
                manual_full_angle=record["manual_full_angle"], roi=record["roi"],
            )
        else:
            np.savez_compressed(
                path, uid=record["uid"], fold=record["fold"], key=record["key"],
                valid=np.array(False),
            )
        index_rows.append({"uid": record["uid"], "fold": fold, "key": record["key"],
                           "record_path": str(path), "valid": bool(record["valid"])})
        if len(index_rows) % 50 == 0:
            print(f"processed {len(index_rows)}/{len(table)}", flush=True)
    pd.DataFrame(index_rows).to_csv(out / "index.csv", index=False)
    (out / "meta.json").write_text(json.dumps(
        {"grid": GRID, "margin_frac": MARGIN_FRAC, "n_records": len(index_rows),
         "n_valid": int(sum(r["valid"] for r in index_rows))}, indent=2))
    print("done", len(index_rows))


if __name__ == "__main__":
    main()

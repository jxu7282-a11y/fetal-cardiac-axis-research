"""Build frozen SEL-L Stage 3/4/5 2x2 anatomical region-token cache.

Uses only existing frozen SEL-L predicted masks and decoder feature grids.
No GT mask is read for token construction or inference.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from experiments.SEL_L_REFERENCE.geometry import component_geometry_vector
from src.cardiac_axis.masks import largest_component

from .common import load_case_table, sha256_file, write_json
from .config import (
    FEATURE_CACHE,
    FEATURE_INDEX_SHA256,
    GRID,
    OUT_ROOT,
    REGION_AUDIT,
    REGION_CACHE,
    STAGE_DIMS,
    STRUCTURES,
)


def _bbox_2x2(weights: np.ndarray) -> tuple[list[tuple[int, int, int, int]], bool]:
    mask = weights > 1e-4
    if not mask.any():
        return [(0, 0, 0, 0)] * 4, False
    ys, xs = np.nonzero(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y_edges = np.linspace(y0, y1, 3).astype(int)
    x_edges = np.linspace(x0, x1, 3).astype(int)
    cells = []
    for iy in range(2):
        for ix in range(2):
            cells.append((int(y_edges[iy]), int(y_edges[iy + 1]),
                          int(x_edges[ix]), int(x_edges[ix + 1])))
    return cells, True


def build_region_tokens(
    output_path: Path = REGION_CACHE,
    audit_path: Path = REGION_AUDIT,
) -> dict:
    index_path = FEATURE_CACHE / "index.csv"
    actual_sha = sha256_file(index_path)
    if actual_sha != FEATURE_INDEX_SHA256:
        raise RuntimeError(
            f"feature cache index SHA mismatch: {actual_sha} != {FEATURE_INDEX_SHA256}"
        )
    index = pd.read_csv(index_path, dtype={"uid": str})
    frame = load_case_table(index)
    n = len(frame)
    structure_count = len(STRUCTURES)

    tokens = {
        stage: np.zeros((n, structure_count, 4, dim), dtype=np.float32)
        for stage, dim in STAGE_DIMS.items()
    }
    token_geometry = np.zeros((n, structure_count, 4, 6), dtype=np.float32)
    token_valid = np.zeros((n, structure_count, 4), dtype=bool)
    structure_geometry = np.zeros((n, structure_count, 10), dtype=np.float32)
    structure_valid = np.zeros((n, structure_count), dtype=bool)

    grid = np.arange(GRID, dtype=np.float32)
    norm_x = (grid + 0.5) / GRID - 0.5
    mesh_x, mesh_y = np.meshgrid(norm_x, norm_x)

    started = time.time()
    for row_index, row in frame.iterrows():
        with np.load(row["record_path"], allow_pickle=False) as record:
            pred_mask = record["sell_mask"].astype(np.int32)
            h, w = pred_mask.shape
            if tuple(record["shape"].astype(np.int32)) != (h, w):
                raise RuntimeError(f"mask shape mismatch for {row['uid']}")
            feature_maps = {
                stage: record[f"sell_f{stage}"].astype(np.float32)
                for stage in STAGE_DIMS
            }
        for stage, dim in STAGE_DIMS.items():
            if feature_maps[stage].shape != (dim, GRID, GRID):
                raise RuntimeError(
                    f"feature shape mismatch for {row['uid']} stage {stage}: "
                    f"{feature_maps[stage].shape}"
                )

        for structure_index, class_id in enumerate(STRUCTURES):
            component = largest_component(pred_mask == int(class_id))
            if component is None:
                continue
            structure_valid[row_index, structure_index] = True
            structure_geometry[row_index, structure_index] = component_geometry_vector(
                component, (h, w)
            )
            weights = cv2.resize(
                component.astype(np.float32), (GRID, GRID), interpolation=cv2.INTER_AREA
            )
            weights = np.clip(weights, 0.0, None).astype(np.float32)
            total = float(weights.sum())
            if total <= 1e-8:
                continue
            weights /= total
            centroid_x = float((weights * mesh_x).sum())
            centroid_y = float((weights * mesh_y).sum())
            cells, ok = _bbox_2x2(weights)
            if not ok:
                continue
            for cell_index, (y0, y1, x0, x1) in enumerate(cells):
                if y1 <= y0 or x1 <= x0:
                    continue
                local_weights = weights[y0:y1, x0:x1]
                weight_sum = float(local_weights.sum())
                if weight_sum <= 1e-8:
                    continue
                token_valid[row_index, structure_index, cell_index] = True
                for stage in STAGE_DIMS:
                    patch = feature_maps[stage][:, y0:y1, x0:x1]
                    pooled = np.tensordot(local_weights, patch, axes=([0, 1], [1, 2]))
                    tokens[stage][row_index, structure_index, cell_index] = (
                        pooled / weight_sum
                    ).astype(np.float32)
                cell_x = float((x0 + x1) * 0.5 / GRID - 0.5)
                cell_y = float((y0 + y1) * 0.5 / GRID - 0.5)
                dx = cell_x - centroid_x
                dy = cell_y - centroid_y
                token_geometry[row_index, structure_index, cell_index] = np.asarray(
                    [cell_x, cell_y, dx, dy, weight_sum, float(np.hypot(dx, dy))],
                    dtype=np.float32,
                )
        if (row_index + 1) % 50 == 0 or row_index + 1 == n:
            print(
                f"DARL region tokens {row_index + 1}/{n} elapsed={time.time() - started:.1f}s",
                flush=True,
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        uid=frame["uid"].astype(str).to_numpy(dtype="U64"),
        fold=frame["fold"].astype(np.int32).to_numpy(),
        key=frame["key"].astype(str).to_numpy(dtype="U16"),
        tokens_s3=tokens[3],
        tokens_s4=tokens[4],
        tokens_s5=tokens[5],
        token_geometry=token_geometry,
        token_valid=token_valid,
        structure_geometry=structure_geometry,
        structure_valid=structure_valid,
        manual_card_axis=frame["manual_card_axis"].astype(np.float32).to_numpy(),
        manual_ref_axis=frame["manual_ref_axis"].astype(np.float32).to_numpy(),
        manual_full_angle=frame["manual_full_angle"].astype(np.float32).to_numpy(),
        card_axis_sel_l=frame["card_axis_sel_l"].astype(np.float32).to_numpy(),
        hull_axis=frame["hull_axis"].astype(np.float32).to_numpy(),
        b0_axis=frame["b0_axis"].astype(np.float32).to_numpy(),
    )

    valid_token_count = token_valid.sum(axis=2)
    audit = {
        "version": "DARL_REGION_TOKENS_V1",
        "n_cases": int(n),
        "fold_counts": {
            str(int(k)): int(v) for k, v in frame["fold"].value_counts().sort_index().items()
        },
        "structures": list(STRUCTURES),
        "grid": GRID,
        "stages": sorted(STAGE_DIMS),
        "stage_dims": STAGE_DIMS,
        "tokens_per_structure_per_stage": 4,
        "source_cache": str(FEATURE_CACHE),
        "source_index_sha256": actual_sha,
        "uses_gt_mask_for_inference": False,
        "structure_valid_counts": {
            str(class_id): int(structure_valid[:, i].sum())
            for i, class_id in enumerate(STRUCTURES)
        },
        "valid_tokens_per_case": {
            str(class_id): {
                "mean": float(valid_token_count[:, i].mean()),
                "min": int(valid_token_count[:, i].min()),
                "max": int(valid_token_count[:, i].max()),
            }
            for i, class_id in enumerate(STRUCTURES)
        },
        "card_baseline_valid_n": int(np.isfinite(frame["card_axis_sel_l"].to_numpy(float)).sum()),
        "hull_baseline_valid_n": int(np.isfinite(frame["hull_axis"].to_numpy(float)).sum()),
        "elapsed_s": round(time.time() - started, 2),
        "npz_sha256": sha256_file(output_path),
    }
    write_json(audit_path, audit)
    return audit


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=REGION_CACHE)
    parser.add_argument("--audit", type=Path, default=REGION_AUDIT)
    args = parser.parse_args()
    audit = build_region_tokens(args.out, args.audit)
    print(f"built {audit['n_cases']} cases -> {args.out} elapsed={audit['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

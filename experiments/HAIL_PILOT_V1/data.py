"""OOF-isolated data assembly and local image-evidence extraction for HAIL."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.cardiac_axis.masks import largest_component, load_label_mask

from .config import (
    CASE_LEVEL_CSV,
    EXPECTED_PRED_DIRS,
    FIXED_GT_CSV,
    FOLD_CSV,
    MANIFEST_CSV,
    SEL_L_CONFIG_JSON,
    SPLITS_JSON,
)

PATCH_SIZE = 32
NUM_WINDOWS = 7
GEOMETRY_DIM = 9


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else Path(__file__).resolve().parents[2] / path


def checkpoint_hashes() -> dict[int, dict]:
    config = json.loads(SEL_L_CONFIG_JSON.read_text(encoding="utf-8"))
    verified: dict[int, dict] = {}
    for fold_text, item in config["sel_l_checkpoints"].items():
        fold = int(fold_text)
        path = resolve_path(item["path"])
        if not path.is_file():
            raise FileNotFoundError(f"missing SEL-L checkpoint for fold {fold}: {path}")
        actual = sha256_file(path)
        expected = str(item["sha256"])
        if actual != expected:
            raise RuntimeError(
                f"SEL-L checkpoint SHA mismatch for fold {fold}: {actual} != {expected}"
            )
        verified[fold] = {"path": str(path), "sha256": actual, "expected_sha256": expected}
    return verified


def load_oof_case_table() -> tuple[pd.DataFrame, dict]:
    """Assemble the 621-case SEL-L OOF table and enforce isolation checks."""
    case_level = pd.read_csv(CASE_LEVEL_CSV, dtype={"uid": str})
    table = case_level[
        case_level["arm"].eq("SELL") & case_level["cohort"].eq("retrospective")
    ].copy()
    if len(table) != 621 or table["uid"].nunique() != 621:
        raise RuntimeError(
            f"expected 621 unique SELL retrospective cases, got {len(table)} rows / "
            f"{table['uid'].nunique()} unique"
        )

    fixed_gt = pd.read_csv(FIXED_GT_CSV, dtype={"uid": str})
    fixed_gt = fixed_gt[fixed_gt["cohort"].eq("retrospective")].copy()
    if fixed_gt["uid"].duplicated().any():
        raise RuntimeError("duplicate UID in fixed_gt_v1.csv")

    fold_table = pd.read_csv(FOLD_CSV, dtype={"uid": str})
    fold_table = fold_table[fold_table["cohort"].eq("retrospective")].copy()
    if fold_table["uid"].duplicated().any():
        raise RuntimeError("duplicate UID in fold_v2.csv")

    manifest = pd.read_csv(MANIFEST_CSV, dtype={"uid": str})
    manifest = manifest[manifest["cohort"].eq("retrospective")].copy()
    if manifest["uid"].duplicated().any():
        raise RuntimeError("duplicate UID in manifest_local_v1.csv")

    table = table.merge(
        fixed_gt[["uid", "manual_card_axis", "manual_ref_axis", "manual_full_angle"]],
        on="uid",
        how="left",
        validate="one_to_one",
    )
    table = table.merge(
        fold_table[["uid", "fold"]].rename(columns={"fold": "fold_v2"}),
        on="uid",
        how="left",
        validate="one_to_one",
    )
    table = table.merge(
        manifest[["uid", "img_path"]],
        on="uid",
        how="left",
        validate="one_to_one",
    )
    if table["fold"].astype(int).ne(table["fold_v2"].astype(int)).any():
        raise RuntimeError("fold mismatch between SEL-L OOF table and fold_v2.csv")
    table = table.drop(columns=["fold_v2"])
    if table["manual_ref_axis"].isna().any():
        raise RuntimeError("missing manual_ref_axis supervision")
    if table["manual_card_axis"].isna().any():
        raise RuntimeError("missing manual_card_axis for Card evaluation")
    if table["img_path"].isna().any():
        raise RuntimeError("missing img_path for raw B-mode image")

    table["pred_path"] = table["pred_path"].map(lambda value: str(resolve_path(value)))
    table["img_path"] = table["img_path"].map(lambda value: str(resolve_path(value)))
    for row in table.itertuples(index=False):
        pred_path = Path(row.pred_path)
        if not pred_path.is_file():
            raise FileNotFoundError(f"missing SEL-L OOF prediction: {pred_path}")
        expected_dir = EXPECTED_PRED_DIRS[int(row.fold)].resolve()
        if pred_path.resolve().parent != expected_dir:
            raise RuntimeError(
                f"prediction {pred_path} is not from expected fold-{row.fold} SELL dir {expected_dir}"
            )
        if not Path(row.img_path).is_file():
            raise FileNotFoundError(f"missing raw image: {row.img_path}")

    splits = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
    split_audit: dict[int, dict] = {}
    for fold in range(5):
        fold_keys = {Path(value).stem for value in table.loc[table["fold"].eq(fold), "pred_path"]}
        official_val = set(splits[fold]["val"])
        if fold_keys != official_val:
            raise RuntimeError(
                f"fold {fold} prediction keys do not match official validation split: "
                f"missing={len(official_val - fold_keys)}, extra={len(fold_keys - official_val)}"
            )
        split_audit[fold] = {
            "n_cases": int(len(fold_keys)),
            "official_val_n": int(len(official_val)),
            "keys_equal_official_val": True,
        }

    ckpt_audit = checkpoint_hashes()
    audit = {
        "n_cases": int(len(table)),
        "fold_counts": {str(k): int(v) for k, v in table["fold"].value_counts().sort_index().items()},
        "official_split_checks": {str(k): v for k, v in split_audit.items()},
        "checkpoint_hashes": {str(k): v for k, v in ckpt_audit.items()},
        "oof_rule": "each case uses the checkpoint for its own fold, which did not train on that case",
        "base_model_dependency_note": (
            "frozen standard five-fold OOF masks; base models trained on other folds, "
            "including outer Fold 1, as documented in the preregistration"
        ),
    }
    return table.reset_index(drop=True), audit


def _cross2(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _ray_convex_hull_intersection(
    origin: np.ndarray, direction: np.ndarray, hull: np.ndarray
) -> np.ndarray | None:
    direction = np.asarray(direction, dtype=np.float64)
    origin = np.asarray(origin, dtype=np.float64)
    norm = float(np.hypot(direction[0], direction[1]))
    if not math.isfinite(norm) or norm < 1e-12:
        return None
    direction = direction / norm
    candidates: list[tuple[float, np.ndarray]] = []
    count = len(hull)
    for index in range(count):
        a = hull[index]
        b = hull[(index + 1) % count]
        edge = b - a
        denom = _cross2(direction, edge)
        if abs(denom) < 1e-12:
            continue
        q = a - origin
        t = _cross2(q, edge) / denom
        u = _cross2(q, direction) / denom
        if t > 1e-8 and -1e-8 <= u <= 1.0 + 1e-8:
            candidates.append((float(t), origin + t * direction))
    if not candidates:
        return None
    return min(candidates, key=lambda item: item[0])[1]


def _rotate_vector(vector: np.ndarray, degrees: float) -> np.ndarray:
    radians = math.radians(float(degrees))
    cos_a, sin_a = math.cos(radians), math.sin(radians)
    return np.asarray(
        [
            cos_a * vector[0] - sin_a * vector[1],
            sin_a * vector[0] + cos_a * vector[1],
        ],
        dtype=np.float64,
    )


def _hull_from_component(component: np.ndarray | None) -> dict | None:
    if component is None:
        return None
    ys, xs = np.nonzero(component > 0)
    if ys.size < 3:
        return None
    points = np.stack([xs, ys], axis=1).astype(np.int32)
    hull_contour = cv2.convexHull(points)
    hull_int = hull_contour.reshape(-1, 2)
    if hull_int.shape[0] < 3:
        return None
    moments = cv2.moments(hull_contour)
    area = float(moments["m00"])
    if area <= 0.0:
        return None
    center = np.asarray(
        [moments["m10"] / area, moments["m01"] / area], dtype=np.float64
    )
    radius = math.sqrt(area / math.pi)
    return {
        "hull": hull_int.astype(np.float64),
        "center": center,
        "area": area,
        "radius": float(radius),
    }


def compute_hull_geometry(mask: np.ndarray) -> dict:
    """Compute the frozen Hull-centroid geometry and seven-window anchors."""
    component1 = largest_component(mask == 1)
    component6 = largest_component(mask == 6)
    hull1 = _hull_from_component(component1)
    hull6 = _hull_from_component(component6)
    if hull1 is None or hull6 is None:
        return {"valid": False, "reason": "missing_or_degenerate_id1_or_id6_hull"}

    c1 = hull1["center"]
    c6 = hull6["center"]
    delta = c1 - c6
    norm = float(np.hypot(delta[0], delta[1]))
    if not math.isfinite(norm) or norm < 1e-9:
        return {"valid": False, "reason": "degenerate_hull_axis"}
    u_h = delta / norm
    v_h = np.asarray([-u_h[1], u_h[0]], dtype=np.float64)
    theta_h = float(math.degrees(math.atan2(u_h[1], u_h[0])) % 180.0)

    p0 = _ray_convex_hull_intersection(c6, u_h, hull6["hull"])
    p_minus = _ray_convex_hull_intersection(c6, _rotate_vector(u_h, -30.0), hull6["hull"])
    p_plus = _ray_convex_hull_intersection(c6, _rotate_vector(u_h, 30.0), hull6["hull"])
    return {
        "valid": True,
        "reason": "ok",
        "c1": c1,
        "c6": c6,
        "R1": hull1["radius"],
        "R6": hull6["radius"],
        "theta_H": theta_h,
        "u_H": u_h,
        "v_H": v_h,
        "hull1": hull1["hull"],
        "hull6": hull6["hull"],
        "p0": p0,
        "p_minus": p_minus,
        "p_plus": p_plus,
    }


def _anchor_in_image(anchor: np.ndarray | None, image_hw: tuple[int, int]) -> tuple[bool, np.ndarray | None]:
    if anchor is None or not np.isfinite(anchor).all():
        return False, None
    height, width = image_hw
    x, y = float(anchor[0]), float(anchor[1])
    eps = 1e-6
    if x < -eps or x > width - 1.0 + eps or y < -eps or y > height - 1.0 + eps:
        return False, None
    return True, np.asarray(
        [min(max(x, 0.0), width - 1.0), min(max(y, 0.0), height - 1.0)],
        dtype=np.float64,
    )


def build_window_specs(geometry: dict, image_hw: tuple[int, int]) -> dict:
    """Return anchors, half widths, validity and 9-D geometry tokens."""
    anchors = np.zeros((NUM_WINDOWS, 2), dtype=np.float64)
    half_widths = np.zeros(NUM_WINDOWS, dtype=np.float64)
    sites = np.zeros(NUM_WINDOWS, dtype=np.int64)
    valid = np.zeros(NUM_WINDOWS, dtype=bool)
    tokens = np.zeros((NUM_WINDOWS, GEOMETRY_DIM), dtype=np.float32)
    if not geometry.get("valid", False):
        return {
            "anchors": anchors,
            "half_widths": half_widths,
            "sites": sites,
            "valid": valid,
            "geometry": tokens,
        }

    c1 = geometry["c1"]
    c6 = geometry["c6"]
    r1 = float(geometry["R1"])
    r6 = float(geometry["R6"])
    theta_h = float(geometry["theta_H"])
    u_h = geometry["u_H"]
    v_h = geometry["v_H"]
    p0 = geometry["p0"]
    p_minus = geometry["p_minus"]
    p_plus = geometry["p_plus"]

    raw_specs = [
        (c1, 1.0 * r1, 0),
        (c1, 2.0 * r1, 0),
        (p0, 0.30 * r6, 1),
        (p0, 0.60 * r6, 1),
        ((c1 + c6) / 2.0, 0.40 * r6, 2),
        (p_minus, 0.45 * r6, 3),
        (p_plus, 0.45 * r6, 3),
    ]
    safe_r6 = max(r6, 1e-6)
    cos2 = math.cos(math.radians(2.0 * theta_h))
    sin2 = math.sin(math.radians(2.0 * theta_h))
    for index, (anchor, half_width, site) in enumerate(raw_specs):
        sites[index] = site
        half_widths[index] = float(half_width)
        ok, clipped = _anchor_in_image(anchor, image_hw)
        valid[index] = bool(ok and half_width > 1e-9)
        if not valid[index] or clipped is None:
            continue
        anchors[index] = clipped
        offset = clipped - c6
        token = np.zeros(GEOMETRY_DIM, dtype=np.float32)
        token[site] = 1.0
        token[4] = float(half_width / safe_r6)
        token[5] = float(np.dot(offset, u_h) / safe_r6)
        token[6] = float(np.dot(offset, v_h) / safe_r6)
        token[7] = float(cos2)
        token[8] = float(sin2)
        tokens[index] = token
    return {
        "anchors": anchors,
        "half_widths": half_widths,
        "sites": sites,
        "valid": valid,
        "geometry": tokens,
    }


def normalize_bmode(image_path: str | Path) -> tuple[np.ndarray, dict]:
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"unreadable raw B-mode image: {image_path}")
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 1:
        gray = image[..., 0]
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError(f"unsupported raw image shape {image.shape}: {image_path}")
    gray = gray.astype(np.float32)
    p1, p99 = np.percentile(gray, [1.0, 99.0])
    if float(p99 - p1) < 1e-6:
        normalized = np.zeros_like(gray, dtype=np.float32)
    else:
        normalized = np.clip((gray - float(p1)) / float(p99 - p1), 0.0, 1.0).astype(
            np.float32
        )
    return normalized, {
        "shape": [int(gray.shape[0]), int(gray.shape[1])],
        "p1": float(p1),
        "p99": float(p99),
    }


def extract_patch(
    normalized_image: np.ndarray,
    anchor: np.ndarray,
    half_width: float,
    patch_size: int = PATCH_SIZE,
) -> np.ndarray:
    if not np.isfinite(anchor).all() or not math.isfinite(float(half_width)) or half_width <= 0:
        return np.zeros((patch_size, patch_size), dtype=np.float32)
    x_coords = np.linspace(
        float(anchor[0] - half_width),
        float(anchor[0] + half_width),
        patch_size,
        dtype=np.float32,
    )
    y_coords = np.linspace(
        float(anchor[1] - half_width),
        float(anchor[1] + half_width),
        patch_size,
        dtype=np.float32,
    )
    map_x, map_y = np.meshgrid(x_coords, y_coords, indexing="xy")
    patch = cv2.remap(
        normalized_image,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return np.asarray(patch, dtype=np.float32)


def extract_case_features(image_path: str | Path, pred_path: str | Path) -> dict:
    """Extract frozen HAIL inputs using only raw image and predicted mask."""
    normalized, image_stats = normalize_bmode(image_path)
    mask = load_label_mask(str(pred_path))
    if mask.shape != normalized.shape:
        raise RuntimeError(
            f"predicted mask shape {mask.shape} != raw image shape {normalized.shape}"
        )
    geometry = compute_hull_geometry(mask)
    specs = build_window_specs(geometry, normalized.shape)
    patches = np.zeros((NUM_WINDOWS, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
    for index in range(NUM_WINDOWS):
        if specs["valid"][index]:
            patches[index] = extract_patch(
                normalized, specs["anchors"][index], specs["half_widths"][index]
            )
    hull_axis = float(geometry["theta_H"]) if geometry.get("valid", False) else float("nan")
    n_valid = int(specs["valid"].sum())
    fallback = (not math.isfinite(hull_axis)) or (n_valid < 3)
    return {
        "patches": patches,
        "geometry": specs["geometry"],
        "valid_tokens": specs["valid"].astype(bool),
        "hull_axis": hull_axis,
        "hull_valid": bool(math.isfinite(hull_axis)),
        "n_valid_tokens": n_valid,
        "fallback": bool(fallback),
        "R1": float(geometry.get("R1", float("nan"))),
        "R6": float(geometry.get("R6", float("nan"))),
        "image_stats": image_stats,
    }


def prepare_feature_cache(out_dir: str | Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table, oof_audit = load_oof_case_table()
    checkpoints_before = checkpoint_hashes()

    patches = []
    geometry = []
    valid_tokens = []
    hull_axis = []
    hull_valid = []
    n_valid_tokens = []
    fallback = []
    index_rows = []
    for count, row in enumerate(table.itertuples(index=False), start=1):
        # Deliberately pass only image and predicted-mask paths; no GT mask or manual axis.
        record = extract_case_features(row.img_path, row.pred_path)
        patches.append(record["patches"])
        geometry.append(record["geometry"])
        valid_tokens.append(record["valid_tokens"])
        hull_axis.append(record["hull_axis"])
        hull_valid.append(record["hull_valid"])
        n_valid_tokens.append(record["n_valid_tokens"])
        fallback.append(record["fallback"])
        index_rows.append(
            {
                "uid": row.uid,
                "fold": int(row.fold),
                "pred_path": row.pred_path,
                "img_path": row.img_path,
                "hull_axis": record["hull_axis"],
                "hull_valid": record["hull_valid"],
                "n_valid_tokens": record["n_valid_tokens"],
                "fallback": record["fallback"],
            }
        )
        if count % 100 == 0:
            print(f"prepared {count}/{len(table)}", flush=True)

    arrays = {
        "uid": np.asarray(table["uid"].astype(str).tolist()),
        "fold": table["fold"].to_numpy(dtype=np.int32),
        "patches": np.stack(patches).astype(np.float32),
        "geometry": np.stack(geometry).astype(np.float32),
        "valid_tokens": np.stack(valid_tokens).astype(bool),
        "hull_axis": np.asarray(hull_axis, dtype=np.float64),
        "hull_valid": np.asarray(hull_valid, dtype=bool),
        "n_valid_tokens": np.asarray(n_valid_tokens, dtype=np.int16),
        "fallback": np.asarray(fallback, dtype=bool),
    }
    feature_path = out_dir / "features.npz"
    np.savez_compressed(feature_path, **arrays)
    index_path = out_dir / "index.csv"
    pd.DataFrame(index_rows).to_csv(index_path, index=False)
    checkpoints_after = checkpoint_hashes()
    if checkpoints_before != checkpoints_after:
        raise RuntimeError("SEL-L checkpoints changed during feature preparation")

    audit = {
        "n_cases": int(len(table)),
        "fold_counts": {str(k): int(v) for k, v in table["fold"].value_counts().sort_index().items()},
        "feature_file": str(feature_path),
        "feature_sha256": sha256_file(feature_path),
        "index_file": str(index_path),
        "index_sha256": sha256_file(index_path),
        "patch_shape": list(arrays["patches"].shape),
        "geometry_shape": list(arrays["geometry"].shape),
        "hull_invalid_n": int((~arrays["hull_valid"]).sum()),
        "fallback_n": int(arrays["fallback"].sum()),
        "n_valid_tokens_histogram": {
            str(k): int(v) for k, v in pd.Series(n_valid_tokens).value_counts().sort_index().items()
        },
        "uses_label_gold_for_features": False,
        "uses_manual_axis_for_features": False,
        "sel_l_checkpoints_unchanged": True,
        "sel_l_checkpoint_hashes": {str(k): v["sha256"] for k, v in checkpoints_after.items()},
        "oof_audit": oof_audit,
    }
    audit_path = out_dir / "audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return audit


def load_feature_cache(cache_dir: str | Path, table: pd.DataFrame) -> dict:
    cache_dir = Path(cache_dir)
    with np.load(cache_dir / "features.npz", allow_pickle=False) as data:
        uids = data["uid"].astype(str).tolist()
        position = {uid: index for index, uid in enumerate(uids)}
        wanted = table["uid"].astype(str).tolist()
        if set(wanted) != set(position):
            raise RuntimeError("feature cache UID set does not match case table")
        order = np.asarray([position[uid] for uid in wanted], dtype=np.int64)
        cached = {
            "patches": data["patches"][order].astype(np.float32),
            "geometry": data["geometry"][order].astype(np.float32),
            "valid_tokens": data["valid_tokens"][order].astype(bool),
            "hull_axis": data["hull_axis"][order].astype(np.float64),
            "hull_valid": data["hull_valid"][order].astype(bool),
            "n_valid_tokens": data["n_valid_tokens"][order].astype(np.int16),
            "fallback": data["fallback"][order].astype(bool),
        }
    if not np.array_equal(cached["valid_tokens"].sum(axis=1), cached["n_valid_tokens"]):
        raise RuntimeError("cached token count mismatch")
    return cached


__all__ = [
    "PATCH_SIZE",
    "NUM_WINDOWS",
    "GEOMETRY_DIM",
    "sha256_file",
    "resolve_path",
    "checkpoint_hashes",
    "load_oof_case_table",
    "compute_hull_geometry",
    "build_window_specs",
    "normalize_bmode",
    "extract_patch",
    "extract_case_features",
    "prepare_feature_cache",
    "load_feature_cache",
]

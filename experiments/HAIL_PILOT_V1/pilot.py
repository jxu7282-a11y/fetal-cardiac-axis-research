"""Train and evaluate the preregistered HAIL single-fold pilot."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.SEL_L_REFERENCE.metrics import paired_bootstrap
from experiments.SEL_L_REFERENCE.geometry import sel_l_card_axis_from_row
from src.cardiac_axis.angles import acute_angle_between_lines, axial_abs_error
from src.cardiac_axis.masks import load_label_mask
from src.cardiac_axis.midline_tls import midpoint_tls_from_mask
from src.cardiac_axis.skeleton_mid import skeleton_mid_from_mask

from .config import (
    DEFAULT_CACHE_DIR,
    DEFAULT_OUT_DIR,
    EXISTING_CARD_CASE_CSV,
    FROZEN_CONFIG,
)
from .data import (
    checkpoint_hashes,
    load_feature_cache,
    load_oof_case_table,
    prepare_feature_cache,
    sha256_file,
)
from .model import HAILNet, count_parameters, hail_loss, target_t_from_axes

ARMS = ("hail", "hail_g")


def _json_dump(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def _uids_sha256(uids) -> str:
    import hashlib

    return hashlib.sha256("\n".join(map(str, uids)).encode("utf-8")).hexdigest()


def _device_metadata(device: torch.device) -> dict:
    info = {
        "device": str(device),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info.update(
            {
                "gpu_index_visible": int(device.index or 0),
                "gpu_name": str(props.name),
                "gpu_uuid": str(props.uuid),
                "gpu_memory_total": int(props.total_memory),
            }
        )
    return info


def _summarise(values) -> dict:
    array = np.asarray(values, dtype=np.float64)
    valid = array[np.isfinite(array)]
    n_total = int(array.size)
    if valid.size == 0:
        return {
            "n_total": n_total,
            "n_valid": 0,
            "n_invalid": n_total,
            "valid_rate": 0.0,
            "mae": None,
            "sd": None,
            "medae": None,
            "q1": None,
            "q3": None,
            "p90": None,
            "p95": None,
            "max": None,
            "gt5_n": 0,
            "gt5_rate": None,
            "gt10_n": 0,
            "gt10_rate": None,
            "gt20_n": 0,
            "gt20_rate": None,
        }
    return {
        "n_total": n_total,
        "n_valid": int(valid.size),
        "n_invalid": n_total - int(valid.size),
        "valid_rate": float(valid.size / n_total),
        "mae": float(valid.mean()),
        "sd": float(valid.std(ddof=1)) if valid.size > 1 else 0.0,
        "medae": float(np.median(valid)),
        "q1": float(np.percentile(valid, 25)),
        "q3": float(np.percentile(valid, 75)),
        "p90": float(np.percentile(valid, 90)),
        "p95": float(np.percentile(valid, 95)),
        "max": float(valid.max()),
        "gt5_n": int((valid > 5.0).sum()),
        "gt5_rate": float((valid > 5.0).mean()),
        "gt10_n": int((valid > 10.0).sum()),
        "gt10_rate": float((valid > 10.0).mean()),
        "gt20_n": int((valid > 20.0).sum()),
        "gt20_rate": float((valid > 20.0).mean()),
    }


def _predict_tensors(
    model: HAILNet,
    patches: torch.Tensor,
    geometry: torch.Tensor,
    valid_tokens: torch.Tensor,
    hull_axis: torch.Tensor,
    *,
    image_blind: bool,
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    model.eval()
    outputs = {
        "angle_deg": [],
        "t": [],
        "delta_deg": [],
        "weights": [],
        "evidence": [],
        "reliability_logits": [],
        "valid_count": [],
        "fallback": [],
        "valid": [],
    }
    with torch.inference_mode():
        for start in range(0, patches.shape[0], batch_size):
            end = min(start + batch_size, patches.shape[0])
            batch_patches = patches[start:end].to(device)
            if image_blind:
                batch_patches = torch.zeros_like(batch_patches)
            output = model(
                batch_patches,
                geometry[start:end].to(device),
                valid_tokens[start:end].to(device),
                hull_axis[start:end].to(device),
            )
            for key in outputs:
                outputs[key].append(output[key].detach().cpu().numpy())
    return {key: np.concatenate(value, axis=0) for key, value in outputs.items()}


def _slice_tensors(cache: dict, indices: np.ndarray) -> tuple[torch.Tensor, ...]:
    patches = torch.from_numpy(cache["patches"][indices]).unsqueeze(2)
    geometry = torch.from_numpy(cache["geometry"][indices])
    valid_tokens = torch.from_numpy(cache["valid_tokens"][indices])
    hull_axis = torch.from_numpy(cache["hull_axis"][indices].astype(np.float32))
    return patches, geometry, valid_tokens, hull_axis


def _split_development_indices(
    folds: np.ndarray,
    *,
    outer_fold: int | None = None,
    inner_fold: int | None = None,
    train_folds: list[int] | tuple[int, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return train/inner positions while proving the outer fold is absent."""
    folds = np.asarray(folds, dtype=np.int64)
    outer_fold = int(FROZEN_CONFIG["outer_fold"] if outer_fold is None else outer_fold)
    inner_fold = int(FROZEN_CONFIG["inner_val_fold"] if inner_fold is None else inner_fold)
    train_folds = [
        int(value)
        for value in (
            FROZEN_CONFIG["train_folds"] if train_folds is None else train_folds
        )
    ]
    if set(train_folds) | {outer_fold, inner_fold} != set(range(5)):
        raise RuntimeError("train/inner/outer folds do not partition 0..4")
    if np.any(folds == outer_fold):
        raise RuntimeError(f"outer Fold {outer_fold} leaked into development folds")
    train_positions = np.flatnonzero(np.isin(folds, train_folds))
    inner_positions = np.flatnonzero(folds == inner_fold)
    if np.intersect1d(train_positions, inner_positions).size:
        raise RuntimeError("train and inner positions overlap")
    return train_positions, inner_positions


def train_one_arm(
    arm: str,
    table: pd.DataFrame,
    cache: dict,
    output_dir: Path,
    device: torch.device,
    feature_audit: dict,
    *,
    fold_spec: dict | None = None,
    run_dir: Path | None = None,
) -> dict:
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    if fold_spec is None:
        fold_spec = {
            "outer_fold": int(FROZEN_CONFIG["outer_fold"]),
            "inner_val_fold": int(FROZEN_CONFIG["inner_val_fold"]),
            "train_folds": [int(value) for value in FROZEN_CONFIG["train_folds"]],
            "source": "FROZEN_CONFIG (Fold 1 pilot)",
        }
    outer_fold = int(fold_spec["outer_fold"])
    inner_fold = int(fold_spec["inner_val_fold"])
    train_folds = [int(value) for value in fold_spec["train_folds"]]
    if set(train_folds) | {outer_fold, inner_fold} != set(range(5)):
        raise RuntimeError("fold specification does not partition 0..4")
    config = dict(FROZEN_CONFIG)
    config["outer_fold"] = outer_fold
    config["inner_val_fold"] = inner_fold
    config["train_folds"] = train_folds
    config["selection_metric"] = f"inner Fold {inner_fold} Reference MAE only"
    config["fold_mapping_source"] = fold_spec.get("source", "explicit")
    seed = int(config["seed"])
    _seed_everything(seed)
    torch.set_num_threads(1)

    # Keep the outer fold completely outside the training/model-selection tensor.
    development_folds = sorted(set(range(5)) - {outer_fold})
    development_positions = np.flatnonzero(
        table["fold"].isin(development_folds).to_numpy()
    )
    dev_folds = table["fold"].to_numpy()[development_positions]
    train_local, inner_local = _split_development_indices(
        dev_folds,
        outer_fold=outer_fold,
        inner_fold=inner_fold,
        train_folds=train_folds,
    )
    expected_train = int(table["fold"].isin(train_folds).sum())
    expected_inner = int(table["fold"].eq(inner_fold).sum())
    if len(train_local) != expected_train or len(inner_local) != expected_inner:
        raise RuntimeError(
            f"unexpected split sizes: train={len(train_local)}/{expected_train}, "
            f"inner={len(inner_local)}/{expected_inner}"
        )
    if np.intersect1d(train_local, inner_local).size:
        raise RuntimeError("training and inner validation indices overlap")
    if table.iloc[development_positions]["fold"].eq(outer_fold).any():
        raise RuntimeError(f"outer Fold {outer_fold} leaked into development tensor")

    train_global = development_positions[train_local]
    inner_global = development_positions[inner_local]
    train_uids = table.iloc[train_global]["uid"].astype(str).tolist()
    inner_uids = table.iloc[inner_global]["uid"].astype(str).tolist()
    outer_uids = table.loc[table["fold"].eq(outer_fold), "uid"].astype(str).tolist()
    if set(train_uids) & set(inner_uids) or set(train_uids) & set(outer_uids):
        raise RuntimeError("train/inner/outer UID overlap detected")

    patches, geometry, valid_tokens, hull_axis = _slice_tensors(cache, development_positions)
    manual_ref = torch.from_numpy(
        table.iloc[development_positions]["manual_ref_axis"].to_numpy(dtype=np.float32)
    )
    train_tensors = tuple(item[train_local] for item in (patches, geometry, valid_tokens, hull_axis, manual_ref))
    inner_tensors = tuple(item[inner_local] for item in (patches, geometry, valid_tokens, hull_axis, manual_ref))

    model = HAILNet(
        effective_token_min=int(config["model"]["effective_token_min"]),
        bounded_correction_deg=float(config["model"]["bounded_correction_deg"]),
    ).to(device)
    parameter_count = count_parameters(model)
    if parameter_count != int(config["model"]["trainable_parameters"]):
        raise RuntimeError(
            f"HAIL parameter count {parameter_count} != frozen {config['model']['trainable_parameters']}"
        )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["lr"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(config["training"]["max_epochs"]),
        eta_min=float(config["training"]["cosine_eta_min"]),
    )

    run_dir = Path(run_dir) if run_dir is not None else output_dir / "runs" / arm
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "best.pt"
    batch_size = int(config["training"]["batch_size"])
    max_epochs = int(config["training"]["max_epochs"])
    patience = int(config["training"]["patience"])
    image_blind = arm == "hail_g"
    best_mae = float("inf")
    best_epoch = 0
    best_inner_summary = None
    stale_epochs = 0
    history = []
    started = time.time()

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm_generator = torch.Generator().manual_seed(seed + epoch)
        permutation = torch.randperm(len(train_local), generator=perm_generator)
        aug_generator = torch.Generator().manual_seed(seed + 1000 + epoch)
        losses = []
        for start in range(0, len(permutation), batch_size):
            batch_positions = permutation[start : start + batch_size]
            batch_patches = train_tensors[0][batch_positions].to(device)
            batch_geometry = train_tensors[1][batch_positions].to(device)
            batch_valid = train_tensors[2][batch_positions].to(device)
            batch_hull = train_tensors[3][batch_positions].to(device)
            batch_manual = train_tensors[4][batch_positions].to(device)

            count = int(batch_positions.numel())
            gain = 0.9 + 0.2 * torch.rand(count, generator=aug_generator, dtype=torch.float32)
            offset = -0.03 + 0.06 * torch.rand(count, generator=aug_generator, dtype=torch.float32)
            gain = gain.to(device).view(count, 1, 1, 1, 1)
            offset = offset.to(device).view(count, 1, 1, 1, 1)
            batch_patches = torch.clamp(batch_patches * gain + offset, 0.0, 1.0)
            if image_blind:
                batch_patches = torch.zeros_like(batch_patches)

            target_t = target_t_from_axes(
                batch_manual,
                batch_hull,
                float(config["model"]["bounded_correction_deg"]),
            )
            optimizer.zero_grad(set_to_none=True)
            output = model(batch_patches, batch_geometry, batch_valid, batch_hull)
            loss = hail_loss(output["t"], target_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=float(config["training"]["grad_clip"])
            )
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))
        scheduler.step()

        inner_pred = _predict_tensors(
            model,
            inner_tensors[0],
            inner_tensors[1],
            inner_tensors[2],
            inner_tensors[3],
            image_blind=image_blind,
            device=device,
        )
        inner_manual = inner_tensors[4].numpy()
        inner_errors = np.asarray(
            [axial_abs_error(pred, gt) for pred, gt in zip(inner_pred["angle_deg"], inner_manual)],
            dtype=np.float64,
        )
        inner_summary = _summarise(inner_errors)
        inner_summary["fallback_n"] = int(inner_pred["fallback"].sum())
        inner_mae = inner_summary["mae"] if inner_summary["mae"] is not None else float("inf")
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)) if losses else None,
                "inner_ref_mae": inner_summary["mae"],
                "inner_ref_medae": inner_summary["medae"],
                "inner_ref_p95": inner_summary["p95"],
                "inner_ref_valid_n": inner_summary["n_valid"],
                "inner_fallback_n": inner_summary["fallback_n"],
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )
        if inner_mae < best_mae - 1e-12:
            best_mae = inner_mae
            best_epoch = epoch
            best_inner_summary = inner_summary
            stale_epochs = 0
            torch.save(
                {
                    "format": "HAIL_PILOT_V1_CHECKPOINT",
                    "arm": arm,
                    "epoch": int(epoch),
                    "state_dict": model.state_dict(),
                    "config": config,
                    "fold_spec": fold_spec,
                    "parameter_count": parameter_count,
                    "selection_metrics": inner_summary,
                    "train_uids_sha256": _uids_sha256(train_uids),
                    "inner_uids_sha256": _uids_sha256(inner_uids),
                    "feature_sha256": feature_audit["feature_sha256"],
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            break

    if best_epoch == 0:
        raise RuntimeError(f"{arm} did not produce a finite inner Reference MAE")
    history_path = run_dir / "history.csv"
    pd.DataFrame(history).to_csv(history_path, index=False)
    summary = {
        "arm": arm,
        "image_blind": image_blind,
        "outer_fold": int(config["outer_fold"]),
        "inner_val_fold": int(config["inner_val_fold"]),
        "train_folds": config["train_folds"],
        "fold_spec": fold_spec,
        "train_n": len(train_local),
        "inner_n": len(inner_local),
        "train_uids_sha256": _uids_sha256(train_uids),
        "inner_uids_sha256": _uids_sha256(inner_uids),
        "outer_excluded_from_training": True,
        "parameter_count": parameter_count,
        "epochs_run": len(history),
        "best_epoch": int(best_epoch),
        "best_inner_selection": best_inner_summary,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "feature_sha256": feature_audit["feature_sha256"],
        "history_file": str(history_path),
        "elapsed_s": round(time.time() - started, 3),
        "device": _device_metadata(device),
    }
    _json_dump(run_dir / "summary.json", summary)
    return summary


def _load_model_from_checkpoint(path: Path, arm: str, device: torch.device) -> HAILNet:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "HAIL_PILOT_V1_CHECKPOINT" or checkpoint.get("arm") != arm:
        raise RuntimeError(f"checkpoint format/arm mismatch: {path}")
    model = HAILNet(
        effective_token_min=int(FROZEN_CONFIG["model"]["effective_token_min"]),
        bounded_correction_deg=float(FROZEN_CONFIG["model"]["bounded_correction_deg"]),
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device).eval()
    return model


def _compute_card_axes(outer_table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in outer_table.itertuples(index=False):
        mask = load_label_mask(str(row.pred_path))
        skeleton = skeleton_mid_from_mask(mask)
        tls = midpoint_tls_from_mask(
            mask, step_px=float(FROZEN_CONFIG["evaluation"]["midpoint_step_px"])
        )
        frozen_card = float(
            sel_l_card_axis_from_row(
                {"fold": row.fold, "B_card": row.B_card, "D_card": row.D_card}
            )
        )
        rows.append(
            {
                "uid": row.uid,
                "card_axis_frozen_sel_l": frozen_card,
                "card_valid_frozen_sel_l": bool(math.isfinite(frozen_card)),
                "card_axis_SkeletonMid": float(skeleton["card_axis"]),
                "card_valid_SkeletonMid": bool(skeleton["valid"]),
                "card_reason_SkeletonMid": str(skeleton["reason"]),
                "card_axis_MidpointTLS": float(tls["card_axis"]),
                "card_valid_MidpointTLS": bool(tls["valid"]),
                "card_reason_MidpointTLS": str(tls["reason"]),
            }
        )
    return pd.DataFrame(rows)


def _crosscheck_card_table(card_frame: pd.DataFrame) -> dict:
    if not EXISTING_CARD_CASE_CSV.is_file():
        return {"available": False}
    existing = pd.read_csv(EXISTING_CARD_CASE_CSV, dtype={"uid": str})
    existing = existing[(existing["model"].eq("SELL")) & (existing["fold"].eq(1))]
    merged = card_frame.merge(
        existing[["uid", "skel_card_axis", "tls_card_axis"]],
        on="uid",
        how="inner",
        validate="one_to_one",
    )
    skel_diff = np.abs(
        (merged["card_axis_SkeletonMid"] - merged["skel_card_axis"] + 90.0) % 180.0 - 90.0
    )
    tls_diff = np.abs(
        (merged["card_axis_MidpointTLS"] - merged["tls_card_axis"] + 90.0) % 180.0 - 90.0
    )
    return {
        "available": True,
        "n_matched": int(len(merged)),
        "skeleton_max_axial_diff_deg": float(skel_diff.max()),
        "tls_max_axial_diff_deg": float(tls_diff.max()),
        "matches": bool(skel_diff.max() < 1e-6 and tls_diff.max() < 1e-6),
    }


def _crosscheck_hull_table(outer_table: pd.DataFrame, hull_axis: np.ndarray) -> dict:
    path = Path(__file__).resolve().parents[2] / (
        "local/worktrees/ref_axis_campaign_v2_recovery/local/ref_axis_campaign_v2_recovery/"
        "cahe_ref/protocol_v1/cahe_ref_cases.csv"
    )
    if not path.is_file():
        return {"available": False}
    reference = pd.read_csv(path, dtype={"uid": str})
    reference = reference[reference["fold"].eq(1)].set_index("uid")
    frame = pd.DataFrame({"uid": outer_table["uid"].astype(str), "hull_axis": hull_axis})
    frame["reference_hull_axis"] = frame["uid"].map(reference["frozen_hull_axis"])
    diff = np.abs(
        (frame["hull_axis"] - frame["reference_hull_axis"] + 90.0) % 180.0 - 90.0
    )
    return {
        "available": True,
        "n_matched": int(diff.notna().sum()),
        "max_axial_diff_deg": float(diff.max()),
        "matches": bool(diff.max() < 1e-6),
    }


def evaluate_pilot(
    table: pd.DataFrame,
    cache: dict,
    output_dir: Path,
    device: torch.device,
    feature_audit: dict,
) -> dict:
    outer_positions = np.flatnonzero(table["fold"].eq(int(FROZEN_CONFIG["outer_fold"])).to_numpy())
    if len(outer_positions) != 124:
        raise RuntimeError(f"expected 124 outer Fold 1 cases, got {len(outer_positions)}")
    outer_table = table.iloc[outer_positions].reset_index(drop=True)
    hull_axis_exact = cache["hull_axis"][outer_positions].astype(np.float64)
    patches, geometry, valid_tokens, hull_axis_tensor = _slice_tensors(cache, outer_positions)
    manual_ref = outer_table["manual_ref_axis"].to_numpy(dtype=np.float64)
    manual_full = outer_table["manual_full_angle"].to_numpy(dtype=np.float64)
    manual_card = outer_table["manual_card_axis"].to_numpy(dtype=np.float64)

    predictions = {}
    for arm in ARMS:
        checkpoint_path = output_dir / "runs" / arm / "best.pt"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"missing trained checkpoint: {checkpoint_path}")
        model = _load_model_from_checkpoint(checkpoint_path, arm, device)
        predictions[arm] = _predict_tensors(
            model,
            patches,
            geometry,
            valid_tokens,
            hull_axis_tensor,
            image_blind=(arm == "hail_g"),
            device=device,
        )

    hull_axis = hull_axis_exact
    card_frame = _compute_card_axes(outer_table)
    card_crosscheck = _crosscheck_card_table(card_frame)
    if card_crosscheck.get("available") and not card_crosscheck.get("matches"):
        raise RuntimeError(f"card-axis recomputation mismatch: {card_crosscheck}")
    hull_crosscheck = _crosscheck_hull_table(outer_table, hull_axis)
    if hull_crosscheck.get("available") and not hull_crosscheck.get("matches"):
        raise RuntimeError(f"Hull-axis mismatch: {hull_crosscheck}")

    case = pd.DataFrame(
        {
            "uid": outer_table["uid"].astype(str),
            "class": outer_table["class"].astype(str),
            "fold": outer_table["fold"].astype(int),
            "pred_path": outer_table["pred_path"].astype(str),
            "manual_card_axis": manual_card,
            "manual_ref_axis": manual_ref,
            "manual_full_angle": manual_full,
            "hull_ref_axis": hull_axis,
            "hull_ref_error": [
                axial_abs_error(pred, gt) for pred, gt in zip(hull_axis, manual_ref)
            ],
        }
    )
    case = case.merge(card_frame, on="uid", how="left", validate="one_to_one")
    for arm in ARMS:
        prefix = arm
        case[f"{prefix}_ref_axis"] = predictions[arm]["angle_deg"]
        case[f"{prefix}_ref_error"] = [
            axial_abs_error(pred, gt)
            for pred, gt in zip(predictions[arm]["angle_deg"], manual_ref)
        ]
        case[f"{prefix}_t"] = predictions[arm]["t"]
        case[f"{prefix}_delta_deg"] = predictions[arm]["delta_deg"]
        case[f"{prefix}_fallback"] = predictions[arm]["fallback"]
        case[f"{prefix}_valid_token_count"] = predictions[arm]["valid_count"]
        for index in range(7):
            case[f"{prefix}_w{index}"] = predictions[arm]["weights"][:, index]
            case[f"{prefix}_s{index}"] = predictions[arm]["evidence"][:, index]
            case[f"{prefix}_g{index}"] = predictions[arm]["reliability_logits"][:, index]

    card_methods = {
        "frozen_sel_l_card": "card_axis_frozen_sel_l",
        "SkeletonMid": "card_axis_SkeletonMid",
        "MidpointTLS": "card_axis_MidpointTLS",
    }
    card_summary = {}
    for method, column in card_methods.items():
        errors = [
            axial_abs_error(pred, gt) if math.isfinite(float(pred)) else float("nan")
            for pred, gt in zip(case[column], manual_card)
        ]
        card_summary[method] = _summarise(errors)
        case[f"card_error_{method}"] = errors

    full_summary = {}
    for method, column in card_methods.items():
        card_axis = case[column].to_numpy(dtype=np.float64)
        method_summary = {}
        for ref_name, ref_axis in (
            ("H0_hull", hull_axis),
            ("H1_hail", predictions["hail"]["angle_deg"].astype(np.float64)),
            ("H1_hail_g", predictions["hail_g"]["angle_deg"].astype(np.float64)),
        ):
            full_angle = np.asarray(
                [acute_angle_between_lines(c, r) for c, r in zip(card_axis, ref_axis)],
                dtype=np.float64,
            )
            full_error = np.asarray(
                [
                    abs(value - gt) if math.isfinite(value) and math.isfinite(gt) else float("nan")
                    for value, gt in zip(full_angle, manual_full)
                ],
                dtype=np.float64,
            )
            case[f"full_angle_{method}__{ref_name}"] = full_angle
            case[f"full_error_{method}__{ref_name}"] = full_error
            method_summary[ref_name] = _summarise(full_error)
        full_summary[method] = method_summary

    bootstrap_rows = []
    for comparison, candidate, baseline, metric in (
        ("HAIL vs Hull", case["hail_ref_error"], case["hull_ref_error"], "reference_mae"),
        ("HAIL-G vs Hull", case["hail_g_ref_error"], case["hull_ref_error"], "reference_mae"),
        ("HAIL vs HAIL-G", case["hail_ref_error"], case["hail_g_ref_error"], "reference_mae"),
    ):
        result = paired_bootstrap(
            candidate.to_numpy(dtype=np.float64),
            baseline.to_numpy(dtype=np.float64),
            n_boot=int(FROZEN_CONFIG["evaluation"]["bootstrap_n"]),
            seed=int(FROZEN_CONFIG["evaluation"]["bootstrap_seed"]),
        )
        bootstrap_rows.append({"comparison": comparison, "metric": metric, **result})
    for method in card_methods:
        for comparison, candidate_col, baseline_col in (
            (
                "HAIL vs Hull",
                f"full_error_{method}__H1_hail",
                f"full_error_{method}__H0_hull",
            ),
            (
                "HAIL-G vs Hull",
                f"full_error_{method}__H1_hail_g",
                f"full_error_{method}__H0_hull",
            ),
            (
                "HAIL vs HAIL-G",
                f"full_error_{method}__H1_hail",
                f"full_error_{method}__H1_hail_g",
            ),
        ):
            result = paired_bootstrap(
                case[candidate_col].to_numpy(dtype=np.float64),
                case[baseline_col].to_numpy(dtype=np.float64),
                n_boot=int(FROZEN_CONFIG["evaluation"]["bootstrap_n"]),
                seed=int(FROZEN_CONFIG["evaluation"]["bootstrap_seed"]),
            )
            bootstrap_rows.append(
                {"comparison": comparison, "metric": f"full_angle_mae__{method}", **result}
            )
    bootstrap_frame = pd.DataFrame(bootstrap_rows)

    ref_boot = next(
        row for row in bootstrap_rows
        if row["comparison"] == "HAIL vs Hull" and row["metric"] == "reference_mae"
    )
    attr_boot = next(
        row for row in bootstrap_rows
        if row["comparison"] == "HAIL vs HAIL-G" and row["metric"] == "reference_mae"
    )
    full_gate_method = str(FROZEN_CONFIG["evaluation"]["primary_full_gate_method"])
    full_boot = next(
        row for row in bootstrap_rows
        if row["comparison"] == "HAIL vs Hull"
        and row["metric"] == f"full_angle_mae__{full_gate_method}"
    )
    common_full = np.isfinite(case[f"full_error_{full_gate_method}__H0_hull"].to_numpy(float)) & np.isfinite(
        case[f"full_error_{full_gate_method}__H1_hail"].to_numpy(float)
    )
    h0_full = case.loc[common_full, f"full_error_{full_gate_method}__H0_hull"].to_numpy(float)
    h1_full = case.loc[common_full, f"full_error_{full_gate_method}__H1_hail"].to_numpy(float)
    h0_gt10, h1_gt10 = int((h0_full > 10.0).sum()), int((h1_full > 10.0).sum())
    h0_gt20, h1_gt20 = int((h0_full > 20.0).sum()), int((h1_full > 20.0).sum())

    completeness = {
        "outer_n": int(len(case)),
        "outer_expected": 124,
        "hull_ref_valid_n": int(np.isfinite(case["hull_ref_error"]).sum()),
        "hail_ref_valid_n": int(np.isfinite(case["hail_ref_error"]).sum()),
        "hail_g_ref_valid_n": int(np.isfinite(case["hail_g_ref_error"]).sum()),
        "frozen_full_common_valid_n": int(common_full.sum()),
        "pass": bool(
            len(case) == 124
            and np.isfinite(case["hull_ref_error"]).sum() == 124
            and np.isfinite(case["hail_ref_error"]).sum() == 124
            and np.isfinite(case["hail_g_ref_error"]).sum() == 124
            and int(common_full.sum()) == 122
        ),
    }
    go_rule = FROZEN_CONFIG["go_rule"]
    gate = {
        "completeness": completeness,
        "reference": {
            "delta": ref_boot["delta"],
            "ci95_low": ref_boot["ci95_low"],
            "ci95_high": ref_boot["ci95_high"],
            "pass": bool(
                ref_boot["delta"] <= float(go_rule["reference_delta_max_deg"])
                and ref_boot["ci95_high"] < float(go_rule["reference_ci95_upper_lt_deg"])
            ),
        },
        "full_primary_frozen_sel_l_card": {
            "delta": full_boot["delta"],
            "ci95_low": full_boot["ci95_low"],
            "ci95_high": full_boot["ci95_high"],
            "h0_gt10": h0_gt10,
            "h1_gt10": h1_gt10,
            "h0_gt20": h0_gt20,
            "h1_gt20": h1_gt20,
            "pass": bool(
                full_boot["ci95_high"] < float(go_rule["full_ci95_upper_lt_deg"])
                and h1_gt10 <= h0_gt10
                and h1_gt20 <= h0_gt20
            ),
        },
        "image_attribution_hail_minus_hail_g": {
            "delta": attr_boot["delta"],
            "ci95_low": attr_boot["ci95_low"],
            "ci95_high": attr_boot["ci95_high"],
            "pass": bool(
                attr_boot["delta"] <= float(go_rule["hail_minus_image_blind_delta_max_deg"])
                and attr_boot["ci95_high"]
                < float(go_rule["hail_minus_image_blind_ci95_upper_lt_deg"])
            ),
        },
    }
    gate["go"] = bool(
        gate["completeness"]["pass"]
        and gate["reference"]["pass"]
        and gate["full_primary_frozen_sel_l_card"]["pass"]
        and gate["image_attribution_hail_minus_hail_g"]["pass"]
    )
    gate["verdict"] = "GO" if gate["go"] else "NO-GO"

    evaluation_dir = output_dir / "evaluation"
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    case.to_csv(evaluation_dir / "case_level_outer.csv", index=False)
    bootstrap_frame.to_csv(evaluation_dir / "paired_bootstrap.csv", index=False)

    training_summaries = {}
    for arm in ARMS:
        path = output_dir / "runs" / arm / "summary.json"
        training_summaries[arm] = json.loads(path.read_text(encoding="utf-8"))
    checkpoints_after = checkpoint_hashes()
    after_hashes = {str(k): v["sha256"] for k, v in checkpoints_after.items()}
    if after_hashes != feature_audit["sel_l_checkpoint_hashes"]:
        raise RuntimeError("SEL-L checkpoint hash changed during pilot")

    summary = {
        "version": FROZEN_CONFIG["version"],
        "config": FROZEN_CONFIG,
        "device": _device_metadata(device),
        "data_isolation": {
            "oof_audit": feature_audit["oof_audit"],
            "outer_fold": int(FROZEN_CONFIG["outer_fold"]),
            "inner_val_fold": int(FROZEN_CONFIG["inner_val_fold"]),
            "train_folds": FROZEN_CONFIG["train_folds"],
            "train_n": 373,
            "inner_n": 124,
            "outer_n": 124,
            "outer_excluded_from_training_and_selection": True,
            "uses_gt_mask_for_inference": False,
            "uses_doctor_input": False,
            "sel_l_checkpoints_unchanged": True,
            "sel_l_checkpoint_hashes": after_hashes,
            "frozen_oof_base_dependency_note": FROZEN_CONFIG.get(
                "base_oof_note",
                "standard frozen five-fold OOF base; no base retraining",
            ),
        },
        "feature_audit": feature_audit,
        "training": training_summaries,
        "consistency_checks": {
            "hull_axis_vs_cahe": hull_crosscheck,
            "card_axes_vs_existing_formal_evaluation": card_crosscheck,
        },
        "metrics": {
            "reference": {
                "H0_hull": _summarise(case["hull_ref_error"]),
                "H1_hail": _summarise(case["hail_ref_error"]),
                "H1_hail_g": _summarise(case["hail_g_ref_error"]),
            },
            "card": card_summary,
            "full_angle": full_summary,
        },
        "paired_bootstrap": bootstrap_rows,
        "go_gate": gate,
    }
    _json_dump(evaluation_dir / "summary.json", summary)
    return summary


def _write_config_snapshot(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    git_commit = ""
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(Path(__file__).resolve().parents[2]), text=True
        ).strip()
    except Exception:
        pass
    _json_dump(
        output_dir / "config_used.json",
        {"config": FROZEN_CONFIG, "git_commit": git_commit},
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "train", "evaluate", "run"])
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    output_dir = Path(args.out_dir)
    cache_dir = Path(args.cache_dir)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    _write_config_snapshot(output_dir)

    if args.command in ("prepare", "run"):
        audit = prepare_feature_cache(cache_dir)
        print(json.dumps({"prepared": audit}, ensure_ascii=False), flush=True)

    if args.command in ("train", "run"):
        table, _ = load_oof_case_table()
        cache = load_feature_cache(cache_dir, table)
        feature_audit = json.loads((cache_dir / "audit.json").read_text(encoding="utf-8"))
        for arm in ARMS:
            result = train_one_arm(
                arm, table, cache, output_dir, device, feature_audit
            )
            print(json.dumps({"trained": result}, ensure_ascii=False), flush=True)

    if args.command in ("evaluate", "run"):
        table, _ = load_oof_case_table()
        cache = load_feature_cache(cache_dir, table)
        feature_audit = json.loads((cache_dir / "audit.json").read_text(encoding="utf-8"))
        summary = evaluate_pilot(table, cache, output_dir, device, feature_audit)
        print(json.dumps({"evaluation": summary["go_gate"]}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

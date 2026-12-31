"""P2 single-fold pilot: SEL-L early-trimester seven-class anatomy tokens.

Two matched arms are trained with the same architecture, split, seed and loss:
  * p2_7: all seven early-trimester class tokens ID0-6 (0=background,
    1=vertebra, 2=left rib, 3=right rib, 4=left heart, 5=right heart,
    6=thorax);
  * p2_2: ID1 and ID6 only, with the other five tokens masked.

Class tokens use frozen SEL-L decoder stages 3-5 masked means, 10-d class
geometry, and learned class embeddings.  Features are held in memory only; no
intermediate token cache is written.  Card and segmentation outputs are frozen.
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
from torch import nn
from torch.utils.data import DataLoader, Dataset

from experiments.REF_AXIS_ANATOMY_TRANSFER_V1.p1_distill import ACRAN_FOLD1_CASE, HAIL_FOLD1_CASE
from experiments.SEL_L_REFERENCE.dataset import ReferenceFeatureDataset, validate_disjoint_folds
from experiments.SEL_L_REFERENCE.features import (
    CONFIG_PATH,
    _prepare_case_table,
    align_prediction_mask,
    extract_decoder_stage_features,
    load_b2nd_image,
    load_config,
    load_sell_network,
    resolve_root_path,
    sha256_file,
)
from experiments.SEL_L_REFERENCE.geometry import (
    component_geometry_vector,
    component_or_none,
)
from experiments.SEL_L_REFERENCE.metrics import (
    append_reference_metrics,
    paired_bootstrap,
    summarise_errors,
)
from experiments.SEL_L_REFERENCE.model import axial_vector_loss
from experiments.SEL_L_REFERENCE.train import seed_everything
from src.cardiac_axis.masks import load_label_mask, largest_component

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE = ROOT / "local/sel_l_reference_round_v1/features_v1"
DEFAULT_OUT = ROOT / "local/ref_axis_anatomy_transfer_v1/p2"
OUTER_FOLD = 1
INNER_FOLD = 2
TRAIN_FOLDS = (0, 3, 4)
FEATURE_STAGES = (3, 4, 5)
FEATURE_DIM = 448
GEOMETRY_DIM = 10
NUM_CLASSES = 7
ARMS = ("p2_7", "p2_2")
ACTIVE_MASKS = {
    "p2_7": torch.tensor([True] * 7, dtype=torch.bool),
    "p2_2": torch.tensor([False, True, False, False, False, False, True], dtype=torch.bool),
}


class AnatomyTokenNet(nn.Module):
    """Seven-slot anatomy-token Transformer with B0-anchored axis output."""

    def __init__(
        self,
        feature_dim: int = FEATURE_DIM,
        geometry_dim: int = GEOMETRY_DIM,
        num_classes: int = NUM_CLASSES,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.class_embedding = nn.Parameter(torch.zeros(int(num_classes), int(d_model)))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, int(d_model)))
        self.proj = nn.Sequential(
            nn.LayerNorm(int(feature_dim) + int(geometry_dim)),
            nn.Linear(int(feature_dim) + int(geometry_dim), int(d_model)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(d_model), int(d_model)),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=int(d_model),
            nhead=int(n_heads),
            dim_feedforward=2 * int(d_model),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=int(n_layers), enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(int(d_model))
        self.head = nn.Linear(int(d_model), 2)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(
        self,
        token_features: torch.Tensor,
        token_geometry: torch.Tensor,
        token_valid: torch.Tensor,
        b0_axis: torch.Tensor,
        active_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        batch = token_features.shape[0]
        tokens = self.proj(torch.cat([token_features, token_geometry], dim=-1))
        tokens = tokens + self.class_embedding.unsqueeze(0)
        valid = token_valid.to(dtype=torch.bool)
        if active_mask is not None:
            valid = valid & active_mask.to(dtype=torch.bool)
        tokens = tokens.masked_fill(~valid.unsqueeze(-1), 0.0)
        cls = self.cls_token.expand(batch, -1, -1)
        sequence = torch.cat([cls, tokens], dim=1)
        padding_mask = torch.cat(
            [torch.zeros((batch, 1), dtype=torch.bool, device=sequence.device), ~valid], dim=1
        )
        sequence = self.encoder(sequence, src_key_padding_mask=padding_mask)
        raw = self.head(self.norm(sequence[:, 0]))
        identity = torch.tensor([1.0, 0.0], dtype=raw.dtype, device=raw.device)
        deviation = functional.normalize(raw + identity, dim=-1, eps=1e-8)

        b0_valid = torch.isfinite(b0_axis)
        theta = torch.deg2rad(b0_axis.clamp(min=0.0, max=179.999))
        b0_vector = torch.stack([torch.cos(2.0 * theta), torch.sin(2.0 * theta)], dim=-1)
        vector = torch.stack(
            [
                b0_vector[:, 0] * deviation[:, 0] - b0_vector[:, 1] * deviation[:, 1],
                b0_vector[:, 0] * deviation[:, 1] + b0_vector[:, 1] * deviation[:, 0],
            ],
            dim=-1,
        )
        vector = vector * b0_valid.unsqueeze(-1).to(vector.dtype)
        angle = 0.5 * torch.rad2deg(torch.atan2(vector[:, 1], vector[:, 0])) % 180.0
        return {
            "vector": vector,
            "angle_deg": angle,
            "valid": b0_valid,
            "raw_deviation": raw,
        }


class TokenDataset(Dataset):
    """Match cached SEL-L geometry/supervision with in-memory class tokens."""

    def __init__(
        self,
        base: ReferenceFeatureDataset,
        tokens: dict[str, dict[str, np.ndarray]],
        active_mask: torch.Tensor,
    ):
        self.base = base
        self.tokens = tokens
        self.active_mask = active_mask.to(dtype=torch.bool)
        self.index = base.index
        missing = sorted(set(self.index["uid"]) - set(tokens))
        if missing:
            raise RuntimeError(f"missing P2 tokens for {len(missing)} cases")

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict:
        item = self.base[index]
        record = self.tokens[item["uid"]]
        item["token_features"] = torch.from_numpy(record["features"].astype(np.float32))
        item["token_geometry"] = torch.from_numpy(record["geometry"].astype(np.float32))
        item["token_valid"] = torch.from_numpy(record["valid"].astype(bool))
        item["active_mask"] = self.active_mask.clone()
        return item


def extract_tokens(
    config: dict,
    device: str,
) -> tuple[dict[str, dict[str, np.ndarray]], dict]:
    """Extract seven class tokens for all 621 OOF cases, in memory only."""
    table = _prepare_case_table(config)
    if len(table) != 621 or table["uid"].duplicated().any():
        raise RuntimeError(f"expected 621 unique case rows, got {len(table)}")
    preprocessed_dir = resolve_root_path(config["data"]["preprocessed_dir"])
    tokens: dict[str, dict[str, np.ndarray]] = {}
    presence = {str(label): 0 for label in range(NUM_CLASSES)}
    started = time.time()
    for fold in range(5):
        network = load_sell_network(config, fold, device=device)
        rows = table[table["fold"].eq(fold)]
        for row_number, row in enumerate(rows.itertuples(index=False), start=1):
            key = Path(row.pred_path).stem
            image = load_b2nd_image(preprocessed_dir / f"{key}.b2nd")
            original = cv2.imread(str(row.img_path), cv2.IMREAD_UNCHANGED)
            if original is None:
                raise FileNotFoundError(f"unreadable original image: {row.img_path}")
            predicted_mask = load_label_mask(str(row.pred_path))
            aligned = align_prediction_mask(predicted_mask, original, tuple(image.shape[1:]))
            image_hw = tuple(int(value) for value in image.shape[1:])
            selected, padded_hw = extract_decoder_stage_features(
                network, image, FEATURE_STAGES, device
            )
            padded_mask = np.zeros(padded_hw, dtype=np.int32)
            padded_mask[: image_hw[0], : image_hw[1]] = aligned
            valid_region = np.zeros(padded_hw, dtype=bool)
            valid_region[: image_hw[0], : image_hw[1]] = True

            class_features = np.zeros((NUM_CLASSES, FEATURE_DIM), dtype=np.float32)
            class_geometry = np.zeros((NUM_CLASSES, GEOMETRY_DIM), dtype=np.float32)
            class_valid = np.zeros(NUM_CLASSES, dtype=bool)
            for label in range(NUM_CLASSES):
                mask = (padded_mask == label)
                if label == 0:
                    mask = mask & valid_region
                present = bool(mask.any())
                class_valid[label] = present
                if present:
                    presence[str(label)] += 1
                parts = []
                mask_tensor = torch.from_numpy(mask.astype(np.float32)).to(device)[None, None]
                for stage in FEATURE_STAGES:
                    feature_map = selected[stage]
                    resized = functional.interpolate(
                        mask_tensor, size=feature_map.shape[-2:], mode="nearest"
                    )[0, 0].bool()
                    if resized.any():
                        mean = feature_map[0][:, resized].mean(dim=1).detach().cpu().numpy()
                    else:
                        mean = np.zeros(feature_map.shape[1], dtype=np.float32)
                    parts.append(mean.astype(np.float32))
                class_features[label] = np.concatenate(parts)

                component = largest_component(aligned == label)
                if component is not None:
                    class_geometry[label] = component_geometry_vector(component, image_hw)
            tokens[str(row.uid)] = {
                "features": class_features,
                "geometry": class_geometry,
                "valid": class_valid,
            }
            if row_number % 25 == 0:
                print(
                    f"P2 tokens fold {fold}: {row_number}/{len(rows)} "
                    f"total={len(tokens)}/621 elapsed={time.time() - started:.1f}s",
                    flush=True,
                )
        del network
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    if len(tokens) != 621:
        raise RuntimeError(f"P2 token extraction incomplete: {len(tokens)}/621")
    return tokens, {
        "n_cases": len(tokens),
        "feature_stages": list(FEATURE_STAGES),
        "feature_dim": FEATURE_DIM,
        "geometry_dim": GEOMETRY_DIM,
        "class_presence_counts": presence,
        "disk_cache_written": False,
    }


def build_model() -> AnatomyTokenNet:
    return AnatomyTokenNet()


def _inputs(batch: dict, device: str) -> tuple[torch.Tensor, ...]:
    keys = (
        "token_features",
        "token_geometry",
        "token_valid",
        "b0_axis",
        "active_mask",
    )
    return tuple(batch[key].to(device) for key in keys)


def evaluate(
    model: AnatomyTokenNet,
    dataset: TokenDataset,
    device: str,
    batch_size: int,
    *,
    active_mask_override: dict[int, bool] | None = None,
) -> tuple[pd.DataFrame, dict]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    rows = []
    with torch.inference_mode():
        for batch in loader:
            model_inputs = list(_inputs(batch, device))
            if active_mask_override is not None:
                override = torch.zeros(NUM_CLASSES, dtype=torch.bool, device=device)
                for label, active in active_mask_override.items():
                    override[int(label)] = bool(active)
                model_inputs[-1] = override.unsqueeze(0).expand(len(batch["uid"]), -1)
            output = model(*model_inputs)
            angles = output["angle_deg"].detach().cpu().numpy()
            valid = output["valid"].detach().cpu().numpy().astype(bool)
            angles = np.where(valid, angles, np.nan)
            for index in range(len(angles)):
                rows.append(
                    {
                        "uid": batch["uid"][index],
                        "fold": int(batch["fold"][index].item()),
                        "pred_ref_axis": float(angles[index]),
                        "pred_valid": bool(valid[index]),
                        "b0_axis": float(batch["b0_axis"][index].item()),
                        "card_axis_sel_l": float(batch["card_axis_sel_l"][index].item()),
                        "manual_ref_axis": float(batch["manual_ref_axis"][index].item()),
                        "manual_full_angle": float(batch["manual_full_angle"][index].item()),
                    }
                )
    frame = pd.DataFrame(rows)
    frame = append_reference_metrics(
        frame,
        "candidate",
        frame["pred_ref_axis"],
        frame["card_axis_sel_l"],
        frame["manual_ref_axis"],
        frame["manual_full_angle"],
    )
    frame = append_reference_metrics(
        frame,
        "b0",
        frame["b0_axis"],
        frame["card_axis_sel_l"],
        frame["manual_ref_axis"],
        frame["manual_full_angle"],
    )
    summary = {
        "n_cases": int(len(frame)),
        "candidate": {
            "reference": summarise_errors(frame["candidate_ref_error"]),
            "full_angle": summarise_errors(frame["candidate_full_error"]),
        },
        "b0": {
            "reference": summarise_errors(frame["b0_ref_error"]),
            "full_angle": summarise_errors(frame["b0_full_error"]),
        },
    }
    return frame, summary


def _severe_counts(candidate: np.ndarray, baseline: np.ndarray) -> dict:
    candidate = np.asarray(candidate, dtype=np.float64)
    baseline = np.asarray(baseline, dtype=np.float64)
    common = np.isfinite(candidate) & np.isfinite(baseline)
    c = candidate[common]
    b = baseline[common]
    return {
        "n_common": int(common.sum()),
        "candidate_gt10_n": int((c > 10.0).sum()),
        "baseline_gt10_n": int((b > 10.0).sum()),
        "candidate_gt20_n": int((c > 20.0).sum()),
        "baseline_gt20_n": int((b > 20.0).sum()),
    }


def _gate(
    p2_7_vs_p2_2: dict,
    p2_7_vs_acran: dict,
    p2_7_vs_b0: dict,
    full_vs_b0: dict,
    severe_full_vs_b0: dict,
    candidate_ref_valid_n: int,
    candidate_full_valid_n: int,
) -> dict:
    checks = {
        "reference_complete_124": candidate_ref_valid_n == 124,
        "full_valid_matches_frozen_card": candidate_full_valid_n == 122,
        "reference_vs_p2_2_delta_le_minus_0.05": bool(
            p2_7_vs_p2_2["delta"] is not None and p2_7_vs_p2_2["delta"] <= -0.05
        ),
        "reference_vs_p2_2_ci95_upper_lt_0": bool(
            p2_7_vs_p2_2["ci95_high"] is not None and p2_7_vs_p2_2["ci95_high"] < 0.0
        ),
        "reference_vs_acran_delta_le_minus_0.05": bool(
            p2_7_vs_acran["delta"] is not None and p2_7_vs_acran["delta"] <= -0.05
        ),
        "reference_vs_acran_ci95_upper_lt_0": bool(
            p2_7_vs_acran["ci95_high"] is not None and p2_7_vs_acran["ci95_high"] < 0.0
        ),
        "reference_vs_sel_l_b0_delta_le_minus_0.10": bool(
            p2_7_vs_b0["delta"] is not None and p2_7_vs_b0["delta"] <= -0.10
        ),
        "reference_vs_sel_l_b0_ci95_upper_lt_0": bool(
            p2_7_vs_b0["ci95_high"] is not None and p2_7_vs_b0["ci95_high"] < 0.0
        ),
        "full_vs_sel_l_b0_ci95_upper_lt_0.05": bool(
            full_vs_b0["ci95_high"] is not None and full_vs_b0["ci95_high"] < 0.05
        ),
        "severe_counts_not_increased_vs_sel_l_b0": bool(
            severe_full_vs_b0["candidate_gt10_n"] <= severe_full_vs_b0["baseline_gt10_n"]
            and severe_full_vs_b0["candidate_gt20_n"] <= severe_full_vs_b0["baseline_gt20_n"]
        ),
        "card_branch_unchanged": True,
    }
    go = all(checks.values())
    return {"checks": checks, "go": go, "verdict": "GO_TO_P3" if go else "NO_GO_STOP"}


def _merge_outer_baselines(frame: pd.DataFrame) -> pd.DataFrame:
    acran = pd.read_csv(ACRAN_FOLD1_CASE, dtype={"uid": str})[
        ["uid", "candidate_ref_error", "candidate_full_error"]
    ].rename(
        columns={
            "candidate_ref_error": "acran_ref_error",
            "candidate_full_error": "acran_full_error",
        }
    )
    hail = pd.read_csv(HAIL_FOLD1_CASE, dtype={"uid": str})[
        ["uid", "hull_ref_error", "full_error_frozen_sel_l_card__H0_hull"]
    ].rename(columns={"full_error_frozen_sel_l_card__H0_hull": "hull_full_error"})
    merged = frame.merge(acran, on="uid", how="left", validate="one_to_one")
    merged = merged.merge(hail, on="uid", how="left", validate="one_to_one")
    if len(merged) != 124 or merged["uid"].nunique() != 124:
        raise RuntimeError("outer Fold 1 baseline merge is not 124 unique cases")
    if int(merged["card_axis_sel_l"].notna().sum()) != 122:
        raise RuntimeError("frozen SEL-L Card validity changed for outer Fold 1")
    return merged


def _train_arm(
    arm: str,
    config: dict,
    cache_dir: Path,
    tokens: dict[str, dict[str, np.ndarray]],
    output_dir: Path,
    device: str,
    epochs_override: int | None = None,
) -> tuple[dict, pd.DataFrame, TokenDataset, TokenDataset, list[dict]]:
    seed = int(config["seed"])
    seed_everything(seed)
    params = config["acran"]
    epochs = int(epochs_override if epochs_override is not None else params["epochs"])
    batch_size = int(params["batch_size"])
    patience = int(params["patience"])
    active_mask = ACTIVE_MASKS[arm]

    train_base = ReferenceFeatureDataset(config, set(TRAIN_FOLDS), cache_dir=cache_dir)
    inner_base = ReferenceFeatureDataset(config, {INNER_FOLD}, cache_dir=cache_dir)
    outer_base = ReferenceFeatureDataset(config, {OUTER_FOLD}, cache_dir=cache_dir)
    validate_disjoint_folds(
        {"train": train_base, "inner": inner_base, "outer": outer_base}
    )
    train_dataset = TokenDataset(train_base, tokens, active_mask)
    inner_dataset = TokenDataset(inner_base, tokens, active_mask)
    outer_dataset = TokenDataset(outer_base, tokens, active_mask)

    model = build_model().to(device)
    parameter_count = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(params["learning_rate"]),
        weight_decay=float(params["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    checkpoint_path = output_dir / f"{arm}_fold_1_best.pt"
    best_ref = float("inf")
    best_epoch = 0
    best_inner = None
    history = []
    stale = 0
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            generator=torch.Generator().manual_seed(seed + epoch),
        )
        losses = []
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            output = model(*_inputs(batch, device))
            loss = axial_vector_loss(output["vector"], batch["manual_ref_axis"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))
        scheduler.step()
        _, inner_summary = evaluate(model, inner_dataset, device, batch_size)
        inner_ref = inner_summary["candidate"]["reference"]["mae"]
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "inner_ref_mae": inner_ref,
                "inner_ref_medae": inner_summary["candidate"]["reference"]["medae"],
                "inner_ref_p95": inner_summary["candidate"]["reference"]["p95"],
                "inner_full_mae": inner_summary["candidate"]["full_angle"]["mae"],
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )
        if inner_ref is not None and math.isfinite(inner_ref) and inner_ref < best_ref - 1e-12:
            best_ref = float(inner_ref)
            best_epoch = epoch
            best_inner = inner_summary
            stale = 0
            torch.save(
                {
                    "format": "ref_axis_anatomy_transfer_p2_checkpoint_v1",
                    "arm": arm,
                    "outer_fold": OUTER_FOLD,
                    "inner_val_fold": INNER_FOLD,
                    "train_folds": list(TRAIN_FOLDS),
                    "epoch": int(epoch),
                    "state_dict": model.state_dict(),
                    "selection_metrics": inner_summary,
                    "active_mask": active_mask.tolist(),
                    "feature_cache_index_sha256": train_base.index_sha256,
                },
                checkpoint_path,
            )
        else:
            stale += 1
        print(
            f"{arm} epoch {epoch:02d} loss={np.mean(losses):.5f} "
            f"inner_ref={inner_ref:.5f} best_epoch={best_epoch} stale={stale}",
            flush=True,
        )
        if stale >= patience:
            break
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    outer_frame, outer_summary = evaluate(model, outer_dataset, device, batch_size)
    outer = _merge_outer_baselines(outer_frame)
    summary = {
        "arm": arm,
        "parameter_count": parameter_count,
        "epochs_run": len(history),
        "best_epoch": int(best_epoch),
        "best_inner_selection": best_inner,
        "outer": outer_summary,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "elapsed_s": round(time.time() - started, 2),
    }
    return summary, outer, inner_dataset, outer_dataset, history


def run_pilot(
    config: dict,
    cache_dir: Path,
    output_dir: Path,
    device: str,
    epochs_override: int | None = None,
) -> dict:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(f"refusing to overwrite existing P2 output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print("extracting P2 in-memory seven-class tokens", flush=True)
    tokens, token_audit = extract_tokens(config, device)
    print(f"P2 tokens ready in {time.time() - started:.1f}s", flush=True)

    arm_results = {}
    outer_frames = {}
    inner_datasets = {}
    for arm in ARMS:
        result, outer, inner_dataset, _, history = _train_arm(
            arm,
            config,
            cache_dir,
            tokens,
            output_dir,
            device,
            epochs_override=epochs_override,
        )
        arm_results[arm] = result
        outer_frames[arm] = outer
        inner_datasets[arm] = inner_dataset
        pd.DataFrame(history).to_csv(output_dir / f"{arm}_fold_1_history.csv", index=False)
        outer.to_csv(output_dir / f"{arm}_fold_1_outer_case_level.csv", index=False)
    # Reload checkpoints for token diagnostics (P2-7) on inner Fold 2.
    p2_7_checkpoint = torch.load(arm_results["p2_7"]["checkpoint"], map_location="cpu", weights_only=False)
    p2_7_model = build_model().to(device)
    p2_7_model.load_state_dict(p2_7_checkpoint["state_dict"], strict=True)
    inner = inner_datasets["p2_7"]
    full_inner_frame, full_inner_summary = evaluate(p2_7_model, inner, device, int(config["acran"]["batch_size"]))
    full_inner_mae = full_inner_summary["candidate"]["reference"]["mae"]
    token_ablation = {}
    for label in range(NUM_CLASSES):
        active = {i: True for i in range(NUM_CLASSES)}
        active[label] = False
        _, masked_summary = evaluate(
            p2_7_model,
            inner,
            device,
            int(config["acran"]["batch_size"]),
            active_mask_override=active,
        )
        masked_mae = masked_summary["candidate"]["reference"]["mae"]
        token_ablation[str(label)] = {
            "inner_ref_mae_without_token": masked_mae,
            "delta_vs_full_inner_mae": float(masked_mae - full_inner_mae),
        }

    p2_7 = outer_frames["p2_7"]
    p2_2 = outer_frames["p2_2"]
    merged = p2_7.merge(
        p2_2[["uid", "candidate_ref_error", "candidate_full_error"]],
        on="uid",
        suffixes=("_p2_7", "_p2_2"),
        validate="one_to_one",
    )
    p2_7_vs_p2_2_ref = paired_bootstrap(
        merged["candidate_ref_error_p2_7"], merged["candidate_ref_error_p2_2"], n_boot=10000, seed=42
    )
    p2_7_vs_p2_2_full = paired_bootstrap(
        merged["candidate_full_error_p2_7"], merged["candidate_full_error_p2_2"], n_boot=10000, seed=42
    )
    p2_7_vs_b0_ref = paired_bootstrap(
        p2_7["candidate_ref_error"], p2_7["b0_ref_error"], n_boot=10000, seed=42
    )
    p2_7_vs_b0_full = paired_bootstrap(
        p2_7["candidate_full_error"], p2_7["b0_full_error"], n_boot=10000, seed=42
    )
    p2_7_vs_acran_ref = paired_bootstrap(
        p2_7["candidate_ref_error"], p2_7["acran_ref_error"], n_boot=10000, seed=42
    )
    p2_7_vs_acran_full = paired_bootstrap(
        p2_7["candidate_full_error"], p2_7["acran_full_error"], n_boot=10000, seed=42
    )
    p2_7_vs_hull_ref = paired_bootstrap(
        p2_7["candidate_ref_error"], p2_7["hull_ref_error"], n_boot=10000, seed=42
    )
    p2_7_vs_hull_full = paired_bootstrap(
        p2_7["candidate_full_error"], p2_7["hull_full_error"], n_boot=10000, seed=42
    )
    severe_full_vs_b0 = _severe_counts(
        p2_7["candidate_full_error"].to_numpy(), p2_7["b0_full_error"].to_numpy()
    )
    gate = _gate(
        p2_7_vs_p2_2_ref,
        p2_7_vs_acran_ref,
        p2_7_vs_b0_ref,
        p2_7_vs_b0_full,
        severe_full_vs_b0,
        int(p2_7["candidate_ref_error"].notna().sum()),
        int(p2_7["candidate_full_error"].notna().sum()),
    )
    summary = {
        "version": "REF_AXIS_ANATOMY_TRANSFER_P2_V1",
        "scope": "single_fold_pilot_outer_fold_1_inner_fold_2",
        "external_cohorts_accessed": False,
        "token_audit": token_audit,
        "arms": arm_results,
        "outer_comparisons": {
            "p2_7_vs_p2_2_reference": p2_7_vs_p2_2_ref,
            "p2_7_vs_p2_2_full": p2_7_vs_p2_2_full,
            "p2_7_vs_sel_l_b0_reference": p2_7_vs_b0_ref,
            "p2_7_vs_sel_l_b0_full": p2_7_vs_b0_full,
            "p2_7_vs_acran_reference": p2_7_vs_acran_ref,
            "p2_7_vs_acran_full": p2_7_vs_acran_full,
            "p2_7_vs_hull_reference": p2_7_vs_hull_ref,
            "p2_7_vs_hull_full": p2_7_vs_hull_full,
        },
        "token_ablation_inner_fold2": {
            "full_inner_ref_mae": full_inner_mae,
            "leave_one_out": token_ablation,
            "note": "diagnostic only; used after checkpoint selection and not for tuning",
        },
        "severe_full_vs_sel_l_b0": severe_full_vs_b0,
        "card_branch_unchanged": True,
        "gate": gate,
        "elapsed_s": round(time.time() - started, 2),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.dry_run:
        model = build_model()
        print(json.dumps({"parameter_count": int(sum(p.numel() for p in model.parameters()))}))
        return 0
    summary = run_pilot(
        config,
        Path(args.cache_dir),
        Path(args.out_dir),
        args.device,
        epochs_override=args.epochs,
    )
    print(json.dumps({"gate": summary["gate"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

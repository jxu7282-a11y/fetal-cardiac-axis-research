"""P1 single-fold relation-distillation pilot.

Teacher: frozen HET-Merged early encoder stage 2 (with each case's OOF fold
checkpoint), sampled at the same unchanged ID1/ID6 coordinates as the SEL-L
student feature cache.  No teacher decoder, segmentation head, side head, or
Card output is used.

Student: frozen SEL-L decoder stages 3-5 features -> ACRAN v1.1 correspondence
head, with two added relation projections supervised by teacher pointwise
cosine Gram matrices.  The SEL-L segmentation/Card branch is never modified.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional
from torch import nn
from torch.utils.data import DataLoader, Dataset

from experiments.REF_AXIS_ANATOMY_TRANSFER_V1.p0_audit import (
    HET_EARLY_ROOT,
    PREPROCESSED_DIR,
    _build_network,
)
from experiments.SEL_L_REFERENCE.dataset import (
    ReferenceFeatureDataset,
    validate_disjoint_folds,
)
from experiments.SEL_L_REFERENCE.features import (
    CONFIG_PATH,
    _padded_shape,
    load_b2nd_image,
    load_config,
    resolve_root_path,
    sample_stage_features,
    sha256_file,
)
from experiments.SEL_L_REFERENCE.metrics import (
    append_reference_metrics,
    paired_bootstrap,
    summarise_errors,
)
from experiments.SEL_L_REFERENCE.model import ACRAN, axial_vector_loss
from experiments.SEL_L_REFERENCE.train import MODEL_INPUT_KEYS, seed_everything

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE = ROOT / "local/sel_l_reference_round_v1/features_v1"
DEFAULT_OUT = ROOT / "local/ref_axis_anatomy_transfer_v1/p1"
ACRAN_FOLD1_CASE = (
    ROOT
    / "local/sel_l_reference_round_v1/runs_v1_1/acran/fold_1/"
    "fold_1_outer_case_level.csv"
)
HAIL_FOLD1_CASE = ROOT / "local/hail_pilot_v1/evaluation/case_level_outer.csv"
TEACHER_STAGE = 2
TEACHER_DIM = 128
RELATION_WEIGHT = 0.1
OUTER_FOLD = 1
INNER_FOLD = 2
TRAIN_FOLDS = (0, 3, 4)
DISTILL_INPUT_KEYS = MODEL_INPUT_KEYS + (
    "teacher_features_id1",
    "teacher_features_id6",
)


class RelationDistillACRAN(ACRAN):
    """ACRAN v1.1 plus lightweight structure-relation projections."""

    def __init__(
        self,
        *args,
        teacher_dim: int = TEACHER_DIM,
        relation_hidden_dim: int = 128,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        feature_dim = int(sum(kwargs.get("stage_dims", (256, 128, 64))))
        self.relation_id1 = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, relation_hidden_dim),
            nn.GELU(),
            nn.Linear(relation_hidden_dim, teacher_dim),
        )
        self.relation_id6 = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, relation_hidden_dim),
            nn.GELU(),
            nn.Linear(relation_hidden_dim, teacher_dim),
        )

    def forward(
        self,
        features_id1: torch.Tensor,
        features_id6: torch.Tensor,
        points_id1: torch.Tensor,
        points_id6: torch.Tensor,
        valid_id1: torch.Tensor,
        valid_id6: torch.Tensor,
        point_geo_id1: torch.Tensor,
        point_geo_id6: torch.Tensor,
        struct_geo_id1: torch.Tensor,
        struct_geo_id6: torch.Tensor,
        teacher_features_id1: torch.Tensor | None = None,
        teacher_features_id6: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del teacher_features_id1, teacher_features_id6
        output = super().forward(
            features_id1,
            features_id6,
            points_id1,
            points_id6,
            valid_id1,
            valid_id6,
            point_geo_id1,
            point_geo_id6,
            struct_geo_id1,
            struct_geo_id6,
        )
        output["relation_id1"] = self.relation_id1(features_id1)
        output["relation_id6"] = self.relation_id6(features_id6)
        return output

    @staticmethod
    def _masked_relation_mse(
        student: torch.Tensor,
        teacher: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        student_norm = functional.normalize(student, dim=-1, eps=1e-8)
        teacher_norm = functional.normalize(teacher, dim=-1, eps=1e-8)
        student_gram = torch.bmm(student_norm, student_norm.transpose(1, 2))
        teacher_gram = torch.bmm(teacher_norm, teacher_norm.transpose(1, 2))
        pair_mask = valid[:, :, None] & valid[:, None, :]
        denominator = pair_mask.sum()
        if int(denominator.item()) == 0:
            return (student_gram - teacher_gram).sum() * 0.0
        return ((student_gram - teacher_gram) ** 2 * pair_mask).sum() / denominator

    def relation_loss(
        self,
        output: dict[str, torch.Tensor],
        teacher_id1: torch.Tensor,
        teacher_id6: torch.Tensor,
        valid_id1: torch.Tensor,
        valid_id6: torch.Tensor,
    ) -> torch.Tensor:
        loss_id1 = self._masked_relation_mse(
            output["relation_id1"], teacher_id1, valid_id1.to(dtype=torch.bool)
        )
        loss_id6 = self._masked_relation_mse(
            output["relation_id6"], teacher_id6, valid_id6.to(dtype=torch.bool)
        )
        return 0.5 * (loss_id1 + loss_id6)


class DistillDataset(Dataset):
    """ReferenceFeatureDataset with in-memory HET-Merged teacher features."""

    def __init__(self, base: ReferenceFeatureDataset, teacher: dict[str, tuple[np.ndarray, np.ndarray]]):
        self.base = base
        self.teacher = teacher
        self.index = base.index
        missing = sorted(set(self.index["uid"]) - set(teacher))
        if missing:
            raise RuntimeError(f"missing teacher features for {len(missing)} cases")

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict:
        item = self.base[index]
        teacher_id1, teacher_id6 = self.teacher[item["uid"]]
        item["teacher_features_id1"] = torch.from_numpy(teacher_id1.astype(np.float32))
        item["teacher_features_id6"] = torch.from_numpy(teacher_id6.astype(np.float32))
        return item


def build_model(config: dict) -> RelationDistillACRAN:
    feature_config = config["feature_extraction"]
    params = config["acran"]
    return RelationDistillACRAN(
        stage_dims=tuple(int(value) for value in feature_config["stage_dims"]),
        point_geometry_dim=int(feature_config["point_geometry_dim"]),
        structure_geometry_dim=int(feature_config["structure_geometry_dim"]),
        d_model=int(params["d_model"]),
        n_heads=int(params["n_heads"]),
        n_layers=int(params["n_layers"]),
        dropout=float(params["dropout"]),
        teacher_dim=TEACHER_DIM,
        relation_hidden_dim=128,
    )


def _teacher_path(fold: int) -> Path:
    return HET_EARLY_ROOT / f"fold_{fold}" / "checkpoint_best.pth"


def extract_teacher_features(
    config: dict,
    cache_dir: Path,
    device: str,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict]:
    """Extract teacher point features in memory; no intermediate disk cache is written."""
    index = pd.read_csv(cache_dir / "index.csv", dtype={"uid": str})
    if len(index) != 621 or index["uid"].duplicated().any():
        raise RuntimeError(f"expected 621 unique feature-cache rows, got {len(index)}")
    teacher: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    checkpoint_audit = {}
    started = time.time()
    for fold in range(5):
        network = _build_network(_teacher_path(fold), 7).to(device).eval()
        checkpoint_audit[str(fold)] = {
            "path": str(_teacher_path(fold)),
            "sha256": sha256_file(_teacher_path(fold)),
        }
        rows = index[index["fold"].eq(fold)]
        with torch.inference_mode():
            for row_number, row in enumerate(rows.itertuples(index=False), start=1):
                with np.load(row.record_path, allow_pickle=False) as record:
                    points_id1 = record["points_id1"].astype(np.float64)
                    points_id6 = record["points_id6"].astype(np.float64)
                image = load_b2nd_image(PREPROCESSED_DIR / f"{row.key}.b2nd")
                height, width = image.shape[1:]
                padded_height, padded_width = _padded_shape(height, width, 128)
                padded = torch.zeros(
                    (1, 3, padded_height, padded_width),
                    dtype=torch.float32,
                    device=device,
                )
                padded[0, :, :height, :width] = torch.from_numpy(image).to(device)
                skips = network.encoder(padded)
                feature_map = skips[TEACHER_STAGE]
                feature_id1 = sample_stage_features(
                    feature_map, points_id1, (padded_height, padded_width)
                )
                feature_id6 = sample_stage_features(
                    feature_map, points_id6, (padded_height, padded_width)
                )
                if feature_id1.shape != (64, TEACHER_DIM) or feature_id6.shape != (64, TEACHER_DIM):
                    raise RuntimeError(
                        f"unexpected teacher feature shape for {row.uid}: "
                        f"{tuple(feature_id1.shape)} / {tuple(feature_id6.shape)}"
                    )
                teacher[str(row.uid)] = (
                    feature_id1.detach().cpu().numpy().astype(np.float32),
                    feature_id6.detach().cpu().numpy().astype(np.float32),
                )
                if row_number % 25 == 0:
                    print(
                        f"teacher fold {fold}: {row_number}/{len(rows)} "
                        f"total={len(teacher)}/621 elapsed={time.time() - started:.1f}s",
                        flush=True,
                    )
        del network
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    if len(teacher) != 621:
        raise RuntimeError(f"teacher extraction incomplete: {len(teacher)}/621")
    return teacher, {
        "stage": TEACHER_STAGE,
        "channels": TEACHER_DIM,
        "n_cases": len(teacher),
        "checkpoint_sha256": checkpoint_audit,
        "disk_cache_written": False,
    }


def _inputs(batch: dict, device: str) -> tuple[torch.Tensor, ...]:
    return tuple(batch[key].to(device) for key in DISTILL_INPUT_KEYS)


def evaluate(model, dataset: DistillDataset, device: str, batch_size: int) -> tuple[pd.DataFrame, dict]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    rows = []
    with torch.inference_mode():
        for batch in loader:
            output = model(*_inputs(batch, device))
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
    ref_vs_acran: dict,
    ref_vs_b0: dict,
    full_vs_b0: dict,
    full_vs_b0_severe: dict,
    candidate_valid_n: int,
    candidate_full_valid_n: int,
) -> dict:
    checks = {
        "reference_complete_124": candidate_valid_n == 124,
        "full_valid_matches_frozen_card": candidate_full_valid_n == 122,
        "reference_vs_acran_delta_le_minus_0.05": bool(
            ref_vs_acran["delta"] is not None and ref_vs_acran["delta"] <= -0.05
        ),
        "reference_vs_acran_ci95_upper_lt_0": bool(
            ref_vs_acran["ci95_high"] is not None and ref_vs_acran["ci95_high"] < 0.0
        ),
        "reference_vs_sel_l_b0_delta_le_minus_0.10": bool(
            ref_vs_b0["delta"] is not None and ref_vs_b0["delta"] <= -0.10
        ),
        "reference_vs_sel_l_b0_ci95_upper_lt_0": bool(
            ref_vs_b0["ci95_high"] is not None and ref_vs_b0["ci95_high"] < 0.0
        ),
        "full_vs_sel_l_b0_ci95_upper_lt_0.05": bool(
            full_vs_b0["ci95_high"] is not None and full_vs_b0["ci95_high"] < 0.05
        ),
        "severe_counts_not_increased_vs_sel_l_b0": bool(
            full_vs_b0_severe["candidate_gt10_n"] <= full_vs_b0_severe["baseline_gt10_n"]
            and full_vs_b0_severe["candidate_gt20_n"] <= full_vs_b0_severe["baseline_gt20_n"]
        ),
        "card_branch_unchanged": True,
    }
    go = all(checks.values())
    return {"checks": checks, "go": go, "verdict": "GO_TO_P2" if go else "NO_GO_STOP"}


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
    ].rename(
        columns={
            "full_error_frozen_sel_l_card__H0_hull": "hull_full_error",
        }
    )
    merged = frame.merge(acran, on="uid", how="left", validate="one_to_one")
    merged = merged.merge(hail, on="uid", how="left", validate="one_to_one")
    if len(merged) != 124 or merged["uid"].nunique() != 124:
        raise RuntimeError("outer Fold 1 baseline merge is not 124 unique cases")
    if int(merged["card_axis_sel_l"].notna().sum()) != 122:
        raise RuntimeError("frozen SEL-L Card validity changed for outer Fold 1")
    return merged


def run_pilot(
    config: dict,
    cache_dir: Path,
    output_dir: Path,
    device: str,
    epochs_override: int | None = None,
) -> dict:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(f"refusing to overwrite existing P1 output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config["seed"])
    seed_everything(seed)
    params = config["acran"]
    epochs = int(epochs_override if epochs_override is not None else params["epochs"])
    batch_size = int(params["batch_size"])
    patience = int(params["patience"])

    started = time.time()
    print("extracting frozen HET-Merged stage-2 teacher features", flush=True)
    teacher, teacher_audit = extract_teacher_features(config, cache_dir, device)
    print(f"teacher features ready in {time.time() - started:.1f}s", flush=True)

    train_base = ReferenceFeatureDataset(config, set(TRAIN_FOLDS), cache_dir=cache_dir)
    inner_base = ReferenceFeatureDataset(config, {INNER_FOLD}, cache_dir=cache_dir)
    outer_base = ReferenceFeatureDataset(config, {OUTER_FOLD}, cache_dir=cache_dir)
    validate_disjoint_folds(
        {"train": train_base, "inner": inner_base, "outer": outer_base}
    )
    train_dataset = DistillDataset(train_base, teacher)
    inner_dataset = DistillDataset(inner_base, teacher)
    outer_dataset = DistillDataset(outer_base, teacher)

    model = build_model(config).to(device)
    parameter_count = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(params["learning_rate"]),
        weight_decay=float(params["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    checkpoint_path = output_dir / "fold_1_best.pt"
    best_ref = float("inf")
    best_epoch = 0
    best_inner = None
    history = []
    stale = 0
    for epoch in range(1, epochs + 1):
        model.train()
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            generator=torch.Generator().manual_seed(seed + epoch),
        )
        axis_losses = []
        relation_losses = []
        total_losses = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            inputs = _inputs(batch, device)
            output = model(*inputs)
            axis_loss = axial_vector_loss(output["vector"], batch["manual_ref_axis"].to(device))
            relation_loss = model.relation_loss(
                output,
                batch["teacher_features_id1"].to(device),
                batch["teacher_features_id6"].to(device),
                batch["valid_id1"].to(device),
                batch["valid_id6"].to(device),
            )
            loss = axis_loss + RELATION_WEIGHT * relation_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            axis_losses.append(float(axis_loss.detach().cpu().item()))
            relation_losses.append(float(relation_loss.detach().cpu().item()))
            total_losses.append(float(loss.detach().cpu().item()))
        scheduler.step()

        _, inner_summary = evaluate(model, inner_dataset, device, batch_size)
        inner_ref = inner_summary["candidate"]["reference"]["mae"]
        history.append(
            {
                "epoch": epoch,
                "train_axis_loss": float(np.mean(axis_losses)),
                "train_relation_loss": float(np.mean(relation_losses)),
                "train_total_loss": float(np.mean(total_losses)),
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
                    "format": "ref_axis_anatomy_transfer_p1_checkpoint_v1",
                    "model_name": "relation_distill_acran",
                    "outer_fold": OUTER_FOLD,
                    "inner_val_fold": INNER_FOLD,
                    "train_folds": list(TRAIN_FOLDS),
                    "epoch": int(epoch),
                    "state_dict": model.state_dict(),
                    "selection_metrics": inner_summary,
                    "teacher_audit": teacher_audit,
                    "feature_cache_index_sha256": train_base.index_sha256,
                    "relation_weight": RELATION_WEIGHT,
                },
                checkpoint_path,
            )
        else:
            stale += 1
        print(
            f"epoch {epoch:02d} axis={np.mean(axis_losses):.5f} "
            f"rel={np.mean(relation_losses):.5f} inner_ref={inner_ref:.5f} "
            f"best_epoch={best_epoch} stale={stale}",
            flush=True,
        )
        if stale >= patience:
            break

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    outer_frame, outer_summary = evaluate(model, outer_dataset, device, batch_size)
    outer = _merge_outer_baselines(outer_frame)
    outer.to_csv(output_dir / "fold_1_outer_case_level.csv", index=False)
    pd.DataFrame(history).to_csv(output_dir / "fold_1_history.csv", index=False)

    ref_vs_b0 = paired_bootstrap(
        outer["candidate_ref_error"], outer["b0_ref_error"], n_boot=10000, seed=seed
    )
    full_vs_b0 = paired_bootstrap(
        outer["candidate_full_error"], outer["b0_full_error"], n_boot=10000, seed=seed
    )
    ref_vs_acran = paired_bootstrap(
        outer["candidate_ref_error"], outer["acran_ref_error"], n_boot=10000, seed=seed
    )
    full_vs_acran = paired_bootstrap(
        outer["candidate_full_error"], outer["acran_full_error"], n_boot=10000, seed=seed
    )
    ref_vs_hull = paired_bootstrap(
        outer["candidate_ref_error"], outer["hull_ref_error"], n_boot=10000, seed=seed
    )
    full_vs_hull = paired_bootstrap(
        outer["candidate_full_error"], outer["hull_full_error"], n_boot=10000, seed=seed
    )
    severe_full_vs_b0 = _severe_counts(
        outer["candidate_full_error"].to_numpy(), outer["b0_full_error"].to_numpy()
    )
    gate = _gate(
        ref_vs_acran,
        ref_vs_b0,
        full_vs_b0,
        severe_full_vs_b0,
        int(outer["candidate_ref_error"].notna().sum()),
        int(outer["candidate_full_error"].notna().sum()),
    )
    summary = {
        "version": "REF_AXIS_ANATOMY_TRANSFER_P1_V1",
        "scope": "single_fold_pilot_outer_fold_1_inner_fold_2",
        "external_cohorts_accessed": False,
        "teacher": teacher_audit,
        "student": {
            "model": "RelationDistillACRAN",
            "parameter_count": parameter_count,
            "relation_weight": RELATION_WEIGHT,
        },
        "splits": {
            "train_folds": list(TRAIN_FOLDS),
            "train_n": len(train_dataset),
            "inner_fold": INNER_FOLD,
            "inner_n": len(inner_dataset),
            "outer_fold": OUTER_FOLD,
            "outer_n": len(outer_dataset),
        },
        "feature_cache_index_sha256": train_base.index_sha256,
        "epochs_run": len(history),
        "best_epoch": int(best_epoch),
        "best_inner_selection": best_inner,
        "outer": {
            "summary": outer_summary,
            "reference_vs_sel_l_b0": ref_vs_b0,
            "reference_vs_acran": ref_vs_acran,
            "reference_vs_hull": ref_vs_hull,
            "full_vs_sel_l_b0": full_vs_b0,
            "full_vs_acran": full_vs_acran,
            "full_vs_hull": full_vs_hull,
            "severe_full_vs_sel_l_b0": severe_full_vs_b0,
            "card_branch_unchanged": True,
            "frozen_card_valid_n": int(outer["card_axis_sel_l"].notna().sum()),
        },
        "gate": gate,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "elapsed_s": round(time.time() - started, 2),
    }
    with (output_dir / "fold_1_summary.json").open("w", encoding="utf-8") as handle:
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
        model = build_model(config)
        print(json.dumps({"parameter_count": int(sum(p.numel() for p in model.parameters()))}))
        return 0
    summary = run_pilot(
        config,
        Path(args.cache_dir),
        Path(args.out_dir),
        args.device,
        epochs_override=args.epochs,
    )
    print(json.dumps({"gate": summary["gate"], "best_epoch": summary["best_epoch"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

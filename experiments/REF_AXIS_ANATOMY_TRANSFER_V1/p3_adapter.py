"""P3 single-fold pilot: Reference-specific residual adapter on frozen ACRAN.

The SEL-L feature cache, ACRAN v1.1 Fold-1 base, segmentation outputs, and Card
axis are frozen.  Only a shared low-rank residual adapter on the ID1/ID6 point
features is trained.  The adapter's final layer is zero-initialized, so the
initial model is exactly the no-adapter ACRAN base.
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
from torch.utils.data import DataLoader

from experiments.REF_AXIS_ANATOMY_TRANSFER_V1.p1_distill import ACRAN_FOLD1_CASE, HAIL_FOLD1_CASE
from experiments.SEL_L_REFERENCE.dataset import ReferenceFeatureDataset, validate_disjoint_folds
from experiments.SEL_L_REFERENCE.features import (
    CONFIG_PATH,
    load_config,
    resolve_root_path,
    sha256_file,
)
from experiments.SEL_L_REFERENCE.metrics import (
    append_reference_metrics,
    paired_bootstrap,
    summarise_errors,
)
from experiments.SEL_L_REFERENCE.model import ACRAN, axial_vector_loss
from experiments.SEL_L_REFERENCE.train import MODEL_INPUT_KEYS, build_model, seed_everything

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE = ROOT / "local/sel_l_reference_round_v1/features_v1"
DEFAULT_OUT = ROOT / "local/ref_axis_anatomy_transfer_v1/p3"
BASE_CHECKPOINT = (
    ROOT / "local/sel_l_reference_round_v1/runs_v1_1/acran/fold_1/fold_1_best.pt"
)
OUTER_FOLD = 1
INNER_FOLD = 2
TRAIN_FOLDS = (0, 3, 4)
ADAPTER_BOTTLENECK = 64
EXPECTED_BASE_SHA256 = "453d0cbafbe4a75a9ea0dd999a1490eca3eaf54872e437ac9d748a050017ce2e"


class AdapterACRAN(nn.Module):
    """Frozen ACRAN base plus identity-initialized residual feature adapter."""

    def __init__(self, base: ACRAN, bottleneck: int = ADAPTER_BOTTLENECK):
        super().__init__()
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        feature_dim = int(sum(self.base.encoder_id1.stage_dims))
        self.adapter = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, int(bottleneck)),
            nn.GELU(),
            nn.Linear(int(bottleneck), feature_dim),
        )
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.eval()
        self.adapter.train(mode)
        return self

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
    ) -> dict[str, torch.Tensor]:
        adapted_id1 = features_id1 + self.adapter(features_id1)
        adapted_id6 = features_id6 + self.adapter(features_id6)
        return self.base(
            adapted_id1,
            adapted_id6,
            points_id1,
            points_id6,
            valid_id1,
            valid_id6,
            point_geo_id1,
            point_geo_id6,
            struct_geo_id1,
            struct_geo_id6,
        )


def load_frozen_base(config: dict, device: str) -> tuple[ACRAN, dict]:
    if not BASE_CHECKPOINT.is_file():
        raise FileNotFoundError(f"missing ACRAN v1.1 Fold-1 checkpoint: {BASE_CHECKPOINT}")
    actual_sha = sha256_file(BASE_CHECKPOINT)
    if actual_sha != EXPECTED_BASE_SHA256:
        raise RuntimeError(
            f"ACRAN base checkpoint SHA mismatch: {actual_sha} != {EXPECTED_BASE_SHA256}"
        )
    checkpoint = torch.load(BASE_CHECKPOINT, map_location="cpu", weights_only=False)
    if (
        checkpoint.get("model_name") != "acran"
        or int(checkpoint.get("outer_fold", -1)) != OUTER_FOLD
        or int(checkpoint.get("inner_val_fold", -1)) != INNER_FOLD
        or checkpoint.get("train_folds") != list(TRAIN_FOLDS)
    ):
        raise RuntimeError("ACRAN base checkpoint split/model metadata mismatch")
    base = build_model(config, "acran")
    base.load_state_dict(checkpoint["state_dict"], strict=True)
    base.to(device).eval()
    audit = {
        "path": str(BASE_CHECKPOINT),
        "sha256": actual_sha,
        "epoch": int(checkpoint["epoch"]),
        "outer_fold": OUTER_FOLD,
        "inner_val_fold": INNER_FOLD,
        "train_folds": list(TRAIN_FOLDS),
    }
    return base, audit


def _inputs(batch: dict, device: str) -> tuple[torch.Tensor, ...]:
    return tuple(batch[key].to(device) for key in MODEL_INPUT_KEYS)


def evaluate(model, dataset: ReferenceFeatureDataset, device: str, batch_size: int):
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
    full_vs_acran: dict,
    severe_full_vs_b0: dict,
    candidate_ref_valid_n: int,
    candidate_full_valid_n: int,
) -> dict:
    checks = {
        "reference_complete_124": candidate_ref_valid_n == 124,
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
        "full_vs_acran_ci95_upper_lt_0.05": bool(
            full_vs_acran["ci95_high"] is not None and full_vs_acran["ci95_high"] < 0.05
        ),
        "severe_counts_not_increased_vs_sel_l_b0": bool(
            severe_full_vs_b0["candidate_gt10_n"] <= severe_full_vs_b0["baseline_gt10_n"]
            and severe_full_vs_b0["candidate_gt20_n"] <= severe_full_vs_b0["baseline_gt20_n"]
        ),
        "card_branch_unchanged": True,
    }
    go = all(checks.values())
    return {"checks": checks, "go": go, "verdict": "GO_TO_P4" if go else "NO_GO_STOP"}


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


def run_pilot(
    config: dict,
    cache_dir: Path,
    output_dir: Path,
    device: str,
    epochs_override: int | None = None,
) -> dict:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(f"refusing to overwrite existing P3 output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    seed = int(config["seed"])
    seed_everything(seed)
    params = config["acran"]
    epochs = int(epochs_override if epochs_override is not None else params["epochs"])
    batch_size = int(params["batch_size"])
    patience = int(params["patience"])

    base, base_audit = load_frozen_base(config, device)
    model = AdapterACRAN(base).to(device)
    adapter_parameters = [
        parameter for parameter in model.adapter.parameters() if parameter.requires_grad
    ]
    adapter_parameter_count = int(sum(parameter.numel() for parameter in adapter_parameters))
    trainable_names = [
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    if any(not name.startswith("adapter.") for name in trainable_names):
        raise RuntimeError("non-adapter parameters became trainable")

    train_dataset = ReferenceFeatureDataset(config, set(TRAIN_FOLDS), cache_dir=cache_dir)
    inner_dataset = ReferenceFeatureDataset(config, {INNER_FOLD}, cache_dir=cache_dir)
    outer_dataset = ReferenceFeatureDataset(config, {OUTER_FOLD}, cache_dir=cache_dir)
    validate_disjoint_folds(
        {"train": train_dataset, "inner": inner_dataset, "outer": outer_dataset}
    )
    optimizer = torch.optim.AdamW(
        adapter_parameters,
        lr=float(params["learning_rate"]),
        weight_decay=float(params["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    checkpoint_path = output_dir / "adapter_fold_1_best.pt"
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
        losses = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            output = model(*_inputs(batch, device))
            loss = axial_vector_loss(output["vector"], batch["manual_ref_axis"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter_parameters, max_norm=1.0)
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
                    "format": "ref_axis_anatomy_transfer_p3_adapter_v1",
                    "outer_fold": OUTER_FOLD,
                    "inner_val_fold": INNER_FOLD,
                    "train_folds": list(TRAIN_FOLDS),
                    "epoch": int(epoch),
                    "adapter_state_dict": model.adapter.state_dict(),
                    "selection_metrics": inner_summary,
                    "base_audit": base_audit,
                    "feature_cache_index_sha256": train_dataset.index_sha256,
                    "adapter_parameter_count": adapter_parameter_count,
                },
                checkpoint_path,
            )
        else:
            stale += 1
        print(
            f"P3 epoch {epoch:02d} loss={np.mean(losses):.5f} inner_ref={inner_ref:.5f} "
            f"best_epoch={best_epoch} stale={stale}",
            flush=True,
        )
        if stale >= patience:
            break

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.adapter.load_state_dict(checkpoint["adapter_state_dict"], strict=True)
    outer_frame, outer_summary = evaluate(model, outer_dataset, device, batch_size)
    outer = _merge_outer_baselines(outer_frame)
    outer.to_csv(output_dir / "adapter_fold_1_outer_case_level.csv", index=False)
    pd.DataFrame(history).to_csv(output_dir / "adapter_fold_1_history.csv", index=False)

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
        full_vs_acran,
        severe_full_vs_b0,
        int(outer["candidate_ref_error"].notna().sum()),
        int(outer["candidate_full_error"].notna().sum()),
    )
    summary = {
        "version": "REF_AXIS_ANATOMY_TRANSFER_P3_V1",
        "scope": "single_fold_pilot_outer_fold_1_inner_fold_2",
        "external_cohorts_accessed": False,
        "base": base_audit,
        "adapter": {
            "bottleneck": ADAPTER_BOTTLENECK,
            "parameter_count": adapter_parameter_count,
            "trainable_names": trainable_names,
            "identity_initialized": True,
        },
        "splits": {
            "train_folds": list(TRAIN_FOLDS),
            "train_n": len(train_dataset),
            "inner_fold": INNER_FOLD,
            "inner_n": len(inner_dataset),
            "outer_fold": OUTER_FOLD,
            "outer_n": len(outer_dataset),
        },
        "feature_cache_index_sha256": train_dataset.index_sha256,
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
    with (output_dir / "adapter_fold_1_summary.json").open("w", encoding="utf-8") as handle:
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
        base, audit = load_frozen_base(config, "cpu")
        model = AdapterACRAN(base)
        count = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        print(json.dumps({"adapter_parameter_count": count, "base_sha256": audit["sha256"]}))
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

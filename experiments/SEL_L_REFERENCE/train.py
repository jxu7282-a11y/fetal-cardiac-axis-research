"""Train ACRAN or its matched global baseline with strict nested validation.

For an outer fold f:
  * outer validation = fold f (never used for model selection);
  * inner validation = (f + offset) mod 5 (one of the four training folds);
  * inner training = the remaining three folds.

The inner validation fold is the only source for checkpoint selection. The
outer fold is evaluated once after training with the selected checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from experiments.SEL_L_REFERENCE.dataset import (
    ReferenceFeatureDataset,
    validate_disjoint_folds,
)
from experiments.SEL_L_REFERENCE.features import (
    CONFIG_PATH,
    load_config,
    resolve_root_path,
    sha256_file,
)
from experiments.SEL_L_REFERENCE.metrics import (
    append_reference_metrics,
    method_summary,
    summarise_errors,
)
from experiments.SEL_L_REFERENCE.model import (
    ACRAN,
    GlobalFeatureBaseline,
    axial_vector_loss,
)

ROOT = Path(__file__).resolve().parents[2]
MODEL_INPUT_KEYS = (
    "features_id1",
    "features_id6",
    "points_id1",
    "points_id6",
    "valid_id1",
    "valid_id6",
    "point_geo_id1",
    "point_geo_id6",
    "struct_geo_id1",
    "struct_geo_id6",
)


def seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def build_model(config: dict, model_name: str):
    feature_config = config["feature_extraction"]
    if model_name == "acran":
        params = config["acran"]
        return ACRAN(
            stage_dims=tuple(int(value) for value in feature_config["stage_dims"]),
            point_geometry_dim=int(feature_config["point_geometry_dim"]),
            structure_geometry_dim=int(feature_config["structure_geometry_dim"]),
            d_model=int(params["d_model"]),
            n_heads=int(params["n_heads"]),
            n_layers=int(params["n_layers"]),
            dropout=float(params["dropout"]),
        )
    if model_name == "global":
        params = config["global_baseline"]
        return GlobalFeatureBaseline(
            stage_dims=tuple(int(value) for value in feature_config["stage_dims"]),
            point_geometry_dim=int(feature_config["point_geometry_dim"]),
            structure_geometry_dim=int(feature_config["structure_geometry_dim"]),
            d_model=int(params.get("d_model", 128)),
            hidden_dim=int(params["hidden_dim"]),
            dropout=float(params["dropout"]),
        )
    raise ValueError(f"unknown model_name: {model_name}")


def _subset_dataset(dataset: ReferenceFeatureDataset, max_cases: int) -> ReferenceFeatureDataset:
    if max_cases <= 0 or len(dataset) <= max_cases:
        return dataset
    dataset.index = dataset.index.head(max_cases).reset_index(drop=True)
    return dataset


def _model_inputs(batch: dict, device: str) -> tuple[torch.Tensor, ...]:
    return tuple(batch[key].to(device) for key in MODEL_INPUT_KEYS)


def _evaluate(model, loader, device: str) -> tuple[pd.DataFrame, dict]:
    model.eval()
    rows = []
    with torch.inference_mode():
        for batch in loader:
            output = model(*_model_inputs(batch, device))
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
        "candidate": method_summary(frame, "candidate"),
        "b0": method_summary(frame, "b0"),
    }
    return frame, summary


def _selection_key(summary: dict) -> tuple[float, float]:
    reference = summary["candidate"]["reference"]["mae"]
    full = summary["candidate"]["full_angle"]["mae"]
    return (
        float(reference) if reference is not None and math.isfinite(reference) else float("inf"),
        float(full) if full is not None and math.isfinite(full) else float("inf"),
    )


def _save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def train_one_outer_fold(
    config: dict,
    model_name: str,
    outer_fold: int,
    output_dir: Path,
    cache_dir: Path | None,
    device: str,
    epochs_override: int | None = None,
    max_cases_per_split: int = 0,
    dry_run: bool = False,
) -> dict:
    seed = int(config["seed"])
    seed_everything(seed)
    params = config["acran"] if model_name == "acran" else config["global_baseline"]
    epochs = int(epochs_override if epochs_override is not None else params["epochs"])
    batch_size = int(params["batch_size"])
    num_workers = int(config["acran"].get("num_workers", 0)) if model_name == "acran" else 0
    inner_fold = int(
        (outer_fold + int(config["acran"].get("inner_val_fold_offset", 1))) % 5
    )
    if inner_fold == outer_fold:
        raise RuntimeError("inner validation fold must differ from outer validation fold")
    train_folds = sorted(set(range(5)) - {outer_fold, inner_fold})

    train_dataset = ReferenceFeatureDataset(config, set(train_folds), cache_dir=cache_dir)
    inner_dataset = ReferenceFeatureDataset(config, {inner_fold}, cache_dir=cache_dir)
    outer_dataset = ReferenceFeatureDataset(config, {outer_fold}, cache_dir=cache_dir)
    train_dataset = _subset_dataset(train_dataset, max_cases_per_split)
    inner_dataset = _subset_dataset(inner_dataset, max_cases_per_split)
    outer_dataset = _subset_dataset(outer_dataset, max_cases_per_split)
    validate_disjoint_folds(
        {"train": train_dataset, "inner_val": inner_dataset, "outer_val": outer_dataset}
    )
    if not all(torch.isfinite(item["manual_ref_axis"]).item() for item in train_dataset):
        raise RuntimeError("non-finite manual_ref_axis in training set")

    model = build_model(config, model_name).to(device)
    parameter_count = int(sum(parameter.numel() for parameter in model.parameters()))
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=torch.Generator().manual_seed(seed),
    )
    inner_loader = DataLoader(inner_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    outer_loader = DataLoader(outer_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    if dry_run:
        model.train()
        batch = next(iter(train_loader))
        output = model(*_model_inputs(batch, device))
        loss = axial_vector_loss(output["vector"], batch["manual_ref_axis"].to(device))
        loss.backward()
        return {
            "model": model_name,
            "outer_fold": outer_fold,
            "inner_val_fold": inner_fold,
            "train_folds": train_folds,
            "parameter_count": parameter_count,
            "batch_shapes": {
                "features_id1": list(batch["features_id1"].shape),
                "features_id6": list(batch["features_id6"].shape),
                "points_id1": list(batch["points_id1"].shape),
            },
            "dry_run_loss": float(loss.detach().cpu().item()),
            "n_train": len(train_dataset),
            "n_inner_val": len(inner_dataset),
            "n_outer_val": len(outer_dataset),
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / f"fold_{outer_fold}_best.pt"
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(params["learning_rate"]),
        weight_decay=float(params["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    patience = int(params.get("patience", 12))
    best_key = (float("inf"), float("inf"))
    best_epoch = 0
    best_inner_summary = None
    history = []
    stale_epochs = 0
    started = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            generator=torch.Generator().manual_seed(seed + epoch),
        )
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            output = model(*_model_inputs(batch, device))
            loss = axial_vector_loss(output["vector"], batch["manual_ref_axis"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))
        scheduler.step()

        _, inner_summary = _evaluate(model, inner_loader, device)
        current_key = _selection_key(inner_summary)
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)) if losses else None,
                "inner_ref_mae": inner_summary["candidate"]["reference"]["mae"],
                "inner_full_mae": inner_summary["candidate"]["full_angle"]["mae"],
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )
        if current_key < best_key:
            best_key = current_key
            best_epoch = epoch
            best_inner_summary = inner_summary
            stale_epochs = 0
            _save_checkpoint(
                checkpoint_path,
                {
                    "format": "sel_l_reference_checkpoint_v1",
                    "model_name": model_name,
                    "outer_fold": int(outer_fold),
                    "inner_val_fold": int(inner_fold),
                    "train_folds": train_folds,
                    "epoch": int(epoch),
                    "state_dict": model.state_dict(),
                    "selection_metrics": inner_summary,
                    "config": config,
                    "feature_cache_index_sha256": train_dataset.index_sha256,
                },
            )
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            break

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    outer_frame, outer_summary = _evaluate(model, outer_loader, device)
    outer_frame.to_csv(output_dir / f"fold_{outer_fold}_outer_case_level.csv", index=False)
    pd.DataFrame(history).to_csv(output_dir / f"fold_{outer_fold}_history.csv", index=False)
    result = {
        "model": model_name,
        "outer_fold": int(outer_fold),
        "inner_val_fold": int(inner_fold),
        "train_folds": train_folds,
        "parameter_count": parameter_count,
        "epochs_run": len(history),
        "best_epoch": int(best_epoch),
        "best_inner_selection": best_inner_summary,
        "outer_evaluation": outer_summary,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "feature_cache_index_sha256": train_dataset.index_sha256,
        "elapsed_s": round(time.time() - started, 2),
    }
    with (output_dir / f"fold_{outer_fold}_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--model", choices=["acran", "global"], default="acran")
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--all-folds", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--max-cases-per-split", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.all_folds:
        folds = list(range(5))
    elif args.fold is not None:
        folds = [int(args.fold)]
    else:
        parser.error("provide --fold or --all-folds")
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    base_out = (
        Path(args.out_dir)
        if args.out_dir
        else resolve_root_path(f"local/sel_l_reference_round_v1/runs/{args.model}")
    )
    results = []
    for fold in folds:
        fold_out = base_out if args.dry_run else base_out / f"fold_{fold}"
        result = train_one_outer_fold(
            config=config,
            model_name=args.model,
            outer_fold=int(fold),
            output_dir=fold_out,
            cache_dir=cache_dir,
            device=args.device,
            epochs_override=args.epochs,
            max_cases_per_split=int(args.max_cases_per_split),
            dry_run=bool(args.dry_run),
        )
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


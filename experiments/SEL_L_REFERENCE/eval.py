"""Five-fold OOF evaluation for ACRAN against frozen SEL-L + B0."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from experiments.SEL_L_REFERENCE.dataset import ReferenceFeatureDataset
from experiments.SEL_L_REFERENCE.features import (
    CONFIG_PATH,
    load_config,
    resolve_root_path,
    sha256_file,
)
from experiments.SEL_L_REFERENCE.metrics import (
    append_reference_metrics,
    method_summary,
    paired_bootstrap,
)
from experiments.SEL_L_REFERENCE.train import MODEL_INPUT_KEYS, build_model


def _resolve_checkpoint(checkpoint_dir: Path, fold: int) -> Path:
    candidates = [
        checkpoint_dir / f"fold_{fold}_best.pt",
        checkpoint_dir / f"fold_{fold}" / f"fold_{fold}_best.pt",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"missing checkpoint for fold {fold}; checked: "
        + ", ".join(str(path) for path in candidates)
    )


def _run_model(model, dataset: ReferenceFeatureDataset, device: str, batch_size: int) -> pd.DataFrame:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    rows = []
    with torch.inference_mode():
        for batch in loader:
            inputs = tuple(batch[key].to(device) for key in MODEL_INPUT_KEYS)
            output = model(*inputs)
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
    return pd.DataFrame(rows)


def _metric_row(frame: pd.DataFrame, prefix: str, label: str) -> dict:
    summary = method_summary(frame, prefix)
    reference = summary["reference"]
    full = summary["full_angle"]
    return {
        "method": label,
        "n_total": int(len(frame)),
        "reference_n_valid": reference["n_valid"],
        "reference_mae": reference["mae"],
        "reference_medae": reference["medae"],
        "reference_p95": reference["p95"],
        "reference_gt10_n": reference["gt10_n"],
        "reference_gt10_rate": reference["gt10_rate"],
        "reference_gt20_n": reference["gt20_n"],
        "reference_gt20_rate": reference["gt20_rate"],
        "full_n_valid": full["n_valid"],
        "full_mae": full["mae"],
        "full_medae": full["medae"],
        "full_p95": full["p95"],
        "full_gt10_n": full["gt10_n"],
        "full_gt10_rate": full["gt10_rate"],
        "full_gt20_n": full["gt20_n"],
        "full_gt20_rate": full["gt20_rate"],
        "reference_invalid_rate": 1.0 - reference["n_valid"] / max(len(frame), 1),
        "full_invalid_rate": 1.0 - full["n_valid"] / max(len(frame), 1),
    }


def evaluate_oof(
    config: dict,
    model_name: str,
    checkpoint_dir: Path,
    cache_dir: Path | None,
    out_dir: Path,
    device: str,
    bootstrap_n: int,
    bootstrap_seed: int,
) -> dict:
    model_params = config["acran"] if model_name == "acran" else config["global_baseline"]
    batch_size = int(model_params.get("batch_size", 16))
    frames = []
    checkpoint_audit = {}
    for fold in range(5):
        checkpoint_path = _resolve_checkpoint(checkpoint_dir, fold)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint.get("model_name") != model_name:
            raise RuntimeError(
                f"checkpoint model mismatch for fold {fold}: "
                f"expected {model_name}, got {checkpoint.get('model_name')}")
        if int(checkpoint["outer_fold"]) != fold:
            raise RuntimeError(f"checkpoint outer_fold mismatch for fold {fold}")
        model = build_model(config, model_name)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.to(device)
        dataset = ReferenceFeatureDataset(config, {fold}, cache_dir=cache_dir)
        frame = _run_model(model, dataset, device, batch_size)
        frames.append(frame)
        checkpoint_audit[str(fold)] = {
            "path": str(checkpoint_path),
            "sha256": sha256_file(checkpoint_path),
            "epoch": int(checkpoint["epoch"]),
            "inner_val_fold": int(checkpoint["inner_val_fold"]),
        }

    frame = pd.concat(frames, ignore_index=True)
    if frame["uid"].duplicated().any():
        raise RuntimeError("duplicate UID in OOF evaluation")
    if not frame["fold"].between(0, 4).all():
        raise RuntimeError("invalid fold values in OOF evaluation")
    if len(frame) != 621:
        raise RuntimeError(f"five-fold OOF must contain 621 cases, got {len(frame)}")

    # Join class labels and the historical formal SEL-L reference for context.
    case_table = pd.read_csv(
        resolve_root_path(config["data"]["case_level_csv"]), dtype={"uid": str}
    )
    case_table = case_table[case_table["arm"].eq("SELL")].copy()
    case_table = case_table[case_table["cohort"].eq(config["cohort"])].copy()
    case_table = case_table.set_index("uid")
    if set(frame["uid"]) != set(case_table.index):
        raise RuntimeError("OOF UID set does not match the frozen retrospective SEL-L cohort")
    frame["class"] = frame["uid"].map(case_table["class"])
    frame["formal_sel_l_ref_axis"] = frame["uid"].map(case_table["D_ref"])
    frame = append_reference_metrics(
        frame,
        "b0",
        frame["b0_axis"],
        frame["card_axis_sel_l"],
        frame["manual_ref_axis"],
        frame["manual_full_angle"],
    )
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
        "formal",
        frame["formal_sel_l_ref_axis"],
        frame["card_axis_sel_l"],
        frame["manual_ref_axis"],
        frame["manual_full_angle"],
    )

    metric_rows = []
    for scope_name, subset in [("combined", frame)] + [
        (f"fold{fold}", frame[frame["fold"].eq(fold)]) for fold in range(5)
    ]:
        for prefix, label in [
            ("b0", "SEL-L + B0"),
            ("formal", "SEL-L formal existing"),
            ("candidate", f"SEL-L + {model_name.upper()}"),
        ]:
            row = _metric_row(subset, prefix, label)
            row["scope"] = scope_name
            metric_rows.append(row)
    metrics_table = pd.DataFrame(metric_rows)

    bootstrap_rows = []
    for scope_name, subset in [("combined", frame)] + [
        (f"fold{fold}", frame[frame["fold"].eq(fold)]) for fold in range(5)
    ]:
        comparisons = [
            (
                "reference_mae",
                subset["candidate_ref_error"],
                subset["b0_ref_error"],
            ),
            (
                "full_angle_mae",
                subset["candidate_full_error"],
                subset["b0_full_error"],
            ),
            (
                "reference_gt10",
                (subset["candidate_ref_error"] > 10.0).astype(float).where(
                    subset["candidate_ref_error"].notna(), np.nan
                ),
                (subset["b0_ref_error"] > 10.0).astype(float).where(
                    subset["b0_ref_error"].notna(), np.nan
                ),
            ),
            (
                "reference_gt20",
                (subset["candidate_ref_error"] > 20.0).astype(float).where(
                    subset["candidate_ref_error"].notna(), np.nan
                ),
                (subset["b0_ref_error"] > 20.0).astype(float).where(
                    subset["b0_ref_error"].notna(), np.nan
                ),
            ),
            (
                "full_angle_gt10",
                (subset["candidate_full_error"] > 10.0).astype(float).where(
                    subset["candidate_full_error"].notna(), np.nan
                ),
                (subset["b0_full_error"] > 10.0).astype(float).where(
                    subset["b0_full_error"].notna(), np.nan
                ),
            ),
            (
                "full_angle_gt20",
                (subset["candidate_full_error"] > 20.0).astype(float).where(
                    subset["candidate_full_error"].notna(), np.nan
                ),
                (subset["b0_full_error"] > 20.0).astype(float).where(
                    subset["b0_full_error"].notna(), np.nan
                ),
            ),
        ]
        for metric_name, candidate_values, baseline_values in comparisons:
            result = paired_bootstrap(
                candidate_values,
                baseline_values,
                n_boot=bootstrap_n,
                seed=bootstrap_seed,
            )
            result.update(
                {
                    "scope": scope_name,
                    "comparison": f"{model_name.upper()} vs B0",
                    "metric": metric_name,
                }
            )
            bootstrap_rows.append(result)

    bootstrap_table = pd.DataFrame(bootstrap_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / "case_level.csv", index=False)
    metrics_table.to_csv(out_dir / "metrics_by_scope.csv", index=False)
    bootstrap_table.to_csv(out_dir / "paired_bootstrap.csv", index=False)

    summary = {
        "version": config["version"],
        "model": model_name,
        "n_cases": int(len(frame)),
        "n_unique_uids": int(frame["uid"].nunique()),
        "complete_five_fold_oof": bool(len(frame) == 621),
        "bootstrap_n": int(bootstrap_n),
        "bootstrap_seed": int(bootstrap_seed),
        "checkpoints": checkpoint_audit,
        "metrics": metrics_table.to_dict(orient="records"),
        "bootstrap": bootstrap_table.to_dict(orient="records"),
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--model", choices=["acran", "global"], default="acran")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bootstrap-n", type=int, default=None)
    parser.add_argument("--bootstrap-seed", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    evaluation_config = config["evaluation"]
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else resolve_root_path(evaluation_config["output_dir"]) / args.model
    )
    summary = evaluate_oof(
        config=config,
        model_name=args.model,
        checkpoint_dir=Path(args.checkpoint_dir),
        cache_dir=Path(args.cache_dir) if args.cache_dir else None,
        out_dir=out_dir,
        device=args.device,
        bootstrap_n=int(args.bootstrap_n or evaluation_config["bootstrap_n"]),
        bootstrap_seed=int(args.bootstrap_seed or evaluation_config["bootstrap_seed"]),
    )
    print(json.dumps({"out_dir": str(out_dir), "n_cases": summary["n_cases"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


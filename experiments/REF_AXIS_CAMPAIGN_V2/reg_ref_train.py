"""V14 REG-Ref Fold pilot trainer (outer fold + inner validation selection)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from experiments.REF_AXIS_CAMPAIGN_V2.reg_ref_model import REGRef, reg_ref_loss
from experiments.SEL_L_REFERENCE.metrics import (
    append_reference_metrics,
    method_summary,
    paired_bootstrap,
    summarise_errors,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE = ROOT / "local/ref_axis_campaign_v2/reg_ref_features_v1"
DEFAULT_OUT = ROOT / "local/ref_axis_campaign_v2/reg_ref_runs"
HULL_TABLE = ROOT / "local/sel_l_reference_round_v1/geometry_explore/hull_acran_combo.csv"

CONFIG = {
    "candidate": "V14-REG-Ref",
    "in_channels": 457,
    "base_channels": 48,
    "kernel_size": 3,
    "head_hidden": 64,
    "dropout": 0.1,
    "epochs": 80,
    "batch_size": 16,
    "learning_rate": 1e-3,
    "weight_decay": 1e-2,
    "patience": 12,
    "seed": 42,
    "inner_val_fold_offset": 1,
}


class GridDataset(Dataset):
    def __init__(self, index: pd.DataFrame, folds: set[int]):
        self.rows = index[index["fold"].isin(folds)].reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        row = self.rows.iloc[i]
        data = np.load(row["record_path"])
        if "grid" not in data.files:
            grid = np.zeros((CONFIG["in_channels"], 16, 16), dtype=np.float32)
            b0 = float("nan")
        else:
            grid = data["grid"].astype(np.float32)
            b0 = float(data["b0_axis"])
        return {
            "uid": str(data["uid"]),
            "fold": int(data["fold"]),
            "grid": torch.from_numpy(grid),
            "b0_axis": b0,
            "manual_ref_axis": float(data["manual_ref_axis"]) if "manual_ref_axis" in data.files else float("nan"),
            "manual_full_angle": float(data["manual_full_angle"]) if "manual_full_angle" in data.files else float("nan"),
            "card_axis_sel_l": float(data["card_axis_sel_l"]) if "card_axis_sel_l" in data.files else float("nan"),
            "row_index": i,
        }


def _collate(batch: list[dict]) -> dict:
    return {
        "uid": [b["uid"] for b in batch],
        "fold": torch.tensor([b["fold"] for b in batch]),
        "grid": torch.stack([b["grid"] for b in batch]),
        "b0_axis": torch.tensor([b["b0_axis"] for b in batch], dtype=torch.float32),
        "manual_ref_axis": torch.tensor([b["manual_ref_axis"] for b in batch], dtype=torch.float32),
        "manual_full_angle": torch.tensor([b["manual_full_angle"] for b in batch], dtype=torch.float32),
        "card_axis_sel_l": torch.tensor([b["card_axis_sel_l"] for b in batch], dtype=torch.float32),
    }


def evaluate(model: REGRef, loader: DataLoader, device: str) -> tuple[pd.DataFrame, dict]:
    model.eval()
    rows = []
    with torch.inference_mode():
        for batch in loader:
            out = model(batch["grid"].to(device), batch["b0_axis"].to(device))
            angles = out["angle_deg"].cpu().numpy()
            for i in range(len(angles)):
                rows.append({
                    "uid": batch["uid"][i],
                    "fold": int(batch["fold"][i]),
                    "pred_ref_axis": float(angles[i]),
                    "b0_axis": float(batch["b0_axis"][i]),
                    "card_axis_sel_l": float(batch["card_axis_sel_l"][i]),
                    "manual_ref_axis": float(batch["manual_ref_axis"][i]),
                    "manual_full_angle": float(batch["manual_full_angle"][i]),
                })
    frame = pd.DataFrame(rows)
    frame = append_reference_metrics(frame, "candidate", frame["pred_ref_axis"],
                                     frame["card_axis_sel_l"], frame["manual_ref_axis"],
                                     frame["manual_full_angle"])
    frame = append_reference_metrics(frame, "b0", frame["b0_axis"],
                                     frame["card_axis_sel_l"], frame["manual_ref_axis"],
                                     frame["manual_full_angle"])
    summary = {
        "n_cases": int(len(frame)),
        "candidate": method_summary(frame, "candidate"),
        "b0": method_summary(frame, "b0"),
    }
    return frame, summary


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer-fold", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--max-cases", type=int, default=0, help="smoke: cap train/val cases")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    torch.manual_seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])

    index = pd.read_csv(Path(args.cache_dir) / "index.csv")
    outer_fold = int(args.outer_fold)
    inner_fold = (outer_fold + CONFIG["inner_val_fold_offset"]) % 5
    train_folds = sorted(set(range(5)) - {outer_fold, inner_fold})
    train_ds = GridDataset(index, set(train_folds))
    inner_ds = GridDataset(index, {inner_fold})
    outer_ds = GridDataset(index, {outer_fold})
    if args.max_cases:
        train_ds.rows = train_ds.rows.head(args.max_cases)
        inner_ds.rows = inner_ds.rows.head(args.max_cases)
        outer_ds.rows = outer_ds.rows.head(args.max_cases)
    assert not (set(train_folds) & {inner_fold, outer_fold})

    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    model = REGRef(CONFIG["in_channels"], CONFIG["base_channels"], CONFIG["kernel_size"],
                   CONFIG["head_hidden"], CONFIG["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"],
                                  weight_decay=CONFIG["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    out_dir = Path(args.out_dir) / ("fold_" + str(outer_fold) + (args.tag and "_" + args.tag))
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"fold_{outer_fold}_best.pt"

    train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"], shuffle=True,
                              num_workers=0, collate_fn=_collate,
                              generator=torch.Generator().manual_seed(CONFIG["seed"]))
    inner_loader = DataLoader(inner_ds, batch_size=CONFIG["batch_size"], shuffle=False,
                              num_workers=0, collate_fn=_collate)
    outer_loader = DataLoader(outer_ds, batch_size=CONFIG["batch_size"], shuffle=False,
                              num_workers=0, collate_fn=_collate)

    best_key = float("inf")
    best_epoch = 0
    best_inner = None
    stale = 0
    history = []
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            out = model(batch["grid"].to(device), batch["b0_axis"].to(device))
            loss = reg_ref_loss(out, batch["manual_ref_axis"].to(device))
            if not math.isfinite(float(loss)):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        scheduler.step()
        _, inner_summary = evaluate(model, inner_loader, device)
        inner_mae = inner_summary["candidate"]["reference"]["mae"]
        key = float(inner_mae) if inner_mae is not None else float("inf")
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)) if losses else None,
                        "inner_ref_mae": inner_mae,
                        "inner_full_mae": inner_summary["candidate"]["full_angle"]["mae"],
                        "lr": float(optimizer.param_groups[0]["lr"])})
        if key < best_key:
            best_key, best_epoch, best_inner = key, epoch, inner_summary
            stale = 0
            torch.save({
                "format": "ref_axis_campaign_v2_reg_ref_v1",
                "candidate": "V14-REG-Ref",
                "outer_fold": outer_fold, "inner_val_fold": inner_fold,
                "train_folds": train_folds, "config": CONFIG, "epoch": epoch,
                "state_dict": model.state_dict(), "selection_metrics": inner_summary,
            }, ckpt_path)
        else:
            stale += 1
        if stale >= CONFIG["patience"]:
            break

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    outer_frame, outer_summary = evaluate(model, outer_loader, device)
    outer_frame.to_csv(out_dir / f"fold_{outer_fold}_outer_case_level.csv", index=False)
    pd.DataFrame(history).to_csv(out_dir / f"fold_{outer_fold}_history.csv", index=False)

    # Paired comparisons on the same outer-fold UID set using frozen tables.
    hull_table = pd.read_csv(HULL_TABLE, dtype={"uid": str}).set_index("uid")
    outer_frame = outer_frame.join(hull_table[["hull_axis", "acran_axis", "hull_ref_err", "acran_ref_err", "b0_ref_err"]], on="uid")
    comparisons = {}
    for name, err_col in (("b0", "b0_ref_err"), ("hull", "hull_ref_err"), ("acran", "acran_ref_err")):
        comparisons[f"candidate_vs_{name}"] = paired_bootstrap(
            outer_frame["candidate_ref_error"].to_numpy(float),
            outer_frame[err_col].to_numpy(float), n_boot=10000, seed=42)
    comparisons["frozen_hull_vs_b0"] = paired_bootstrap(
        outer_frame["hull_ref_err"].to_numpy(float), outer_frame["b0_ref_err"].to_numpy(float), n_boot=10000, seed=42)
    comparisons["acran_vs_b0"] = paired_bootstrap(
        outer_frame["acran_ref_err"].to_numpy(float), outer_frame["b0_ref_err"].to_numpy(float), n_boot=10000, seed=42)

    summary = {
        "candidate": "V14-REG-Ref", "outer_fold": outer_fold, "inner_val_fold": inner_fold,
        "train_folds": train_folds, "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "config": CONFIG, "epochs_run": len(history), "best_epoch": best_epoch,
        "elapsed_s": round(time.time() - started, 2),
        "best_inner_selection": best_inner, "outer_evaluation": outer_summary,
        "hull_on_same_outer": summarise_errors(outer_frame["hull_ref_err"]),
        "acran_on_same_outer": summarise_errors(outer_frame["acran_ref_err"]),
        "comparisons": comparisons,
        "checkpoint": str(ckpt_path.resolve().relative_to(ROOT)),
        "checkpoint_sha256": sha256_file(ckpt_path),
    }
    (out_dir / f"fold_{outer_fold}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("best_epoch", "epochs_run", "checkpoint_sha256")}, indent=2))
    print("outer candidate ref mae:", outer_summary["candidate"]["reference"]["mae"])
    print("outer b0 ref mae:", outer_summary["b0"]["reference"]["mae"])
    print("outer hull ref mae:", summary["hull_on_same_outer"]["mae"])
    print("outer acran ref mae:", summary["acran_on_same_outer"]["mae"])
    for name, comp in comparisons.items():
        print(name, "delta", round(comp["delta"], 4), "CI", [round(comp["ci95_low"], 4), round(comp["ci95_high"], 4)])


if __name__ == "__main__":
    main()

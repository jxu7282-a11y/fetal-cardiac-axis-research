"""Read-only verification of completed HAIL-G five-fold artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

MAIN_ROOT = Path("/data5/xjx/zaoyun/data/project1")
HAIL_G_ROOT = MAIN_ROOT / "local/hail_g_fivefold_v1"
HAIL_PILOT_ROOT = MAIN_ROOT / "local/hail_pilot_v1"
OUTPUT = MAIN_ROOT / "local/darl_failure_prob_v1/hail_g_audit.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _paired_delta(candidate: np.ndarray, baseline: np.ndarray, seed: int = 42, n_boot: int = 10000) -> dict:
    ok = np.isfinite(candidate) & np.isfinite(baseline)
    diff = candidate[ok] - baseline[ok]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot = diff[draws].mean(axis=1)
    return {
        "n": int(len(diff)),
        "candidate_mae": float(candidate[ok].mean()),
        "baseline_mae": float(baseline[ok].mean()),
        "delta": float(diff.mean()),
        "ci95_low": float(np.percentile(boot, 2.5)),
        "ci95_high": float(np.percentile(boot, 97.5)),
        "improved": int((diff < 0).sum()),
        "worsened": int((diff > 0).sum()),
    }


def run() -> dict:
    summary = json.loads((HAIL_G_ROOT / "evaluation/summary.json").read_text(encoding="utf-8"))
    oof = pd.read_csv(HAIL_G_ROOT / "evaluation/oof_case_level.csv", dtype={"uid": str})
    folds = pd.read_csv(MAIN_ROOT / "local/phase0/fold_v2.csv", dtype={"uid": str})
    folds = folds[folds["cohort"].eq("retrospective")][["uid", "fold"]]
    if len(oof) != 621 or oof["uid"].nunique() != 621:
        raise RuntimeError("HAIL-G OOF does not contain 621 unique cases")
    if set(oof["uid"]) != set(folds["uid"]):
        raise RuntimeError("HAIL-G OOF UID set differs from formal retrospective 621")
    merged_folds = oof[["uid", "fold"]].merge(folds, on="uid", suffixes=("", "_formal"), validate="one_to_one")
    if not merged_folds["fold"].astype(int).eq(merged_folds["fold_formal"].astype(int)).all():
        raise RuntimeError("HAIL-G OOF folds differ from formal fold_v2.csv")
    if oof["fold"].value_counts().sort_index().to_dict() != {0: 125, 1: 124, 2: 124, 3: 124, 4: 124}:
        raise RuntimeError("unexpected HAIL-G fold counts")

    checkpoint_audit = summary["checkpoint_audit"]
    expected_checkpoints = {
        0: HAIL_G_ROOT / "runs/fold_0/hail_g/best.pt",
        1: HAIL_PILOT_ROOT / "runs/hail_g/best.pt",
        2: HAIL_G_ROOT / "runs/fold_2/hail_g/best.pt",
        3: HAIL_G_ROOT / "runs/fold_3/hail_g/best.pt",
        4: HAIL_G_ROOT / "runs/fold_4/hail_g/best.pt",
    }
    fold_checks = {}
    for fold in range(5):
        entry = checkpoint_audit.get(f"fold_{fold}")
        if entry is None and fold == 1:
            entry = checkpoint_audit.get("fold_1_reused")
        if entry is None:
            raise RuntimeError(f"missing checkpoint audit for fold {fold}")
        path = expected_checkpoints[fold]
        actual = _sha256(path) if path.is_file() else None
        recorded = entry["checkpoint_sha256"]
        fold_checks[str(fold)] = {
            "outer_fold": int(entry["outer_fold"]),
            "inner_val_fold": int(entry["inner_val_fold"]),
            "train_folds": list(entry["train_folds"]),
            "checkpoint": str(path),
            "checkpoint_sha256": actual,
            "hash_matches_summary": bool(actual == recorded),
            "retrained": bool(entry.get("retrained", True)),
        }
    if not all(item["hash_matches_summary"] for item in fold_checks.values()):
        raise RuntimeError("HAIL-G checkpoint hash mismatch")

    fold_summary = pd.read_csv(HAIL_G_ROOT / "evaluation/fold_summary.csv")
    fold_rows = {}
    for row in fold_summary.itertuples(index=False):
        fold = int(row.fold)
        subset = oof[oof["fold"].astype(int).eq(fold)]
        ref_hull = subset["hull_ref_error"].to_numpy(float)
        ref_hail = subset["hail_g_ref_error"].to_numpy(float)
        full_hull = subset["full_error_frozen_sel_l_card__H0_hull"].to_numpy(float)
        full_hail = subset["full_error_frozen_sel_l_card__H1_hail_g"].to_numpy(float)
        ref_paired = _paired_delta(ref_hail, ref_hull)
        full_paired = _paired_delta(full_hail, full_hull)
        fold_rows[str(fold)] = {
            "n": int(len(subset)),
            "reference": ref_paired,
            "full_angle_frozen_card": {
                **full_paired,
                "hull_gt10_n": int((full_hull > 10).sum()),
                "hail_g_gt10_n": int((full_hail > 10).sum()),
                "hull_gt20_n": int((full_hull > 20).sum()),
                "hail_g_gt20_n": int((full_hail > 20).sum()),
            },
        }

    pilot = json.loads((HAIL_PILOT_ROOT / "evaluation/summary.json").read_text(encoding="utf-8"))
    pilot_case = pd.read_csv(HAIL_PILOT_ROOT / "evaluation/case_level_outer.csv", dtype={"uid": str})
    hail_g_fold1 = pilot["metrics"]["reference"]["H1_hail_g"]["mae"]
    hail_fold1 = pilot["metrics"]["reference"]["H1_hail"]["mae"]
    hull_fold1 = pilot["metrics"]["reference"]["H0_hull"]["mae"]
    hail_minus_g = _paired_delta(
        pilot_case["hail_ref_error"].to_numpy(float),
        pilot_case["hail_g_ref_error"].to_numpy(float),
    )
    full_hail = pilot_case["full_error_frozen_sel_l_card__H1_hail"].to_numpy(float)
    full_hail_g = pilot_case["full_error_frozen_sel_l_card__H1_hail_g"].to_numpy(float)
    full_hull = pilot_case["full_error_frozen_sel_l_card__H0_hull"].to_numpy(float)

    overall_ref = _paired_delta(oof["hail_g_ref_error"].to_numpy(float), oof["hull_ref_error"].to_numpy(float))
    overall_full = _paired_delta(
        oof["full_error_frozen_sel_l_card__H1_hail_g"].to_numpy(float),
        oof["full_error_frozen_sel_l_card__H0_hull"].to_numpy(float),
    )
    result = {
        "version": "HAIL_G_AUDIT_V1",
        "completed_folds_hail_g": 5,
        "completed_folds_hail_image": 1,
        "hail_image_only_fold": 1,
        "hail_g_fold_splits": fold_checks,
        "oof": {
            "n": int(len(oof)),
            "unique_uids": int(oof["uid"].nunique()),
            "fold_counts": {str(k): int(v) for k, v in oof["fold"].value_counts().sort_index().items()},
            "matches_formal_621_and_fold_v2": True,
            "external_853_accessed": bool(summary.get("external_853_accessed", False)),
        },
        "fold_results": fold_rows,
        "overall_reference": overall_ref,
        "overall_full_angle_frozen_card": {
            **overall_full,
            "hull_gt10_n": int((oof["full_error_frozen_sel_l_card__H0_hull"] > 10).sum()),
            "hail_g_gt10_n": int((oof["full_error_frozen_sel_l_card__H1_hail_g"] > 10).sum()),
            "hull_gt20_n": int((oof["full_error_frozen_sel_l_card__H0_hull"] > 20).sum()),
            "hail_g_gt20_n": int((oof["full_error_frozen_sel_l_card__H1_hail_g"] > 20).sum()),
        },
        "fold1_image_vs_image_blind": {
            "hull_ref_mae": float(hull_fold1),
            "hail_ref_mae": float(hail_fold1),
            "hail_g_ref_mae": float(hail_g_fold1),
            "hail_minus_hail_g": hail_minus_g,
            "full_frozen_card": {
                "hull_mae": float(np.nanmean(full_hull)),
                "hail_mae": float(np.nanmean(full_hail)),
                "hail_g_mae": float(np.nanmean(full_hail_g)),
                "hail_minus_hail_g_delta": float(np.nanmean(full_hail - full_hail_g)),
            },
        },
        "decision": "NO-GO_STOP",
        "interpretation": (
            "HAIL-G is complete for all 5 folds and is an image-blind control. "
            "It improves Reference slightly (point estimate 5/5 folds) but not Full Angle; "
            "HAIL with image evidence exists only for Fold 1 and is not better than HAIL-G. "
            "Thus the fivefold HAIL-G evidence cannot validate the raw-image evidence branch."
        ),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> int:
    result = run()
    print(json.dumps({
        "completed_folds_hail_g": result["completed_folds_hail_g"],
        "completed_folds_hail_image": result["completed_folds_hail_image"],
        "overall_reference": result["overall_reference"],
        "overall_full": result["overall_full_angle_frozen_card"],
        "fold1_image_vs_blind": result["fold1_image_vs_image_blind"],
        "decision": result["decision"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

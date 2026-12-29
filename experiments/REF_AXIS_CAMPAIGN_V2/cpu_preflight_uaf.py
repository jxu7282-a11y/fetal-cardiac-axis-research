"""CPU preflight for UAF-Ref (uncertainty-aware fusion) candidate.

Quantifies the headroom of a per-case reliability gate between the geometric
hull-centroid estimator and ACRAN v1.1's learned correspondence correction,
using the frozen Retrospective 621 five-fold OOF table.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.SEL_L_REFERENCE.metrics import paired_bootstrap, summarise_errors

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TABLE = ROOT / "local/sel_l_reference_round_v1/geometry_explore/hull_acran_combo.csv"
DEFAULT_OUT = ROOT / "local/ref_axis_campaign_v2/uaf_ref_preflight.json"


def axial_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = (np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) % 180.0
    return np.where(d > 90.0, d - 180.0, d)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", default=str(DEFAULT_TABLE))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    frame = pd.read_csv(args.table)
    b0 = frame["b0_ref_err"].to_numpy(float)
    hull = frame["hull_ref_err"].to_numpy(float)
    acran = frame["acran_ref_err"].to_numpy(float)
    n = int(len(frame))

    report = {
        "table": str(Path(args.table).resolve().relative_to(ROOT)),
        "n_cases": n,
        "metrics": {
            "b0": summarise_errors(b0),
            "hull": summarise_errors(hull),
            "acran": summarise_errors(acran),
        },
        "oracle_gate_hull_acran": summarise_errors(np.minimum(hull, acran)),
        "oracle_gate_b0_hull_acran": summarise_errors(np.minimum(np.minimum(b0, hull), acran)),
        "who_wins": {
            "acran_better_than_hull_n": int((acran < hull).sum()),
            "acran_better_than_hull_rate": float((acran < hull).mean()),
            "hull_better_than_acran_n": int((hull < acran).sum()),
            "hull_better_than_acran_rate": float((hull < acran).mean()),
            "ties": int((acran == hull).sum()),
        },
        "bootstrap": {
            "acran_vs_b0": paired_bootstrap(acran, b0, n_boot=10000, seed=42),
            "hull_vs_b0": paired_bootstrap(hull, b0, n_boot=10000, seed=42),
            "acran_vs_hull": paired_bootstrap(acran, hull, n_boot=10000, seed=42),
            "oracle_gate_vs_hull": paired_bootstrap(np.minimum(hull, acran), hull, n_boot=10000, seed=42),
        },
    }

    # Disagreement-conditioned diagnostic gate (no learned parameters):
    # prefer ACRAN when the two estimators agree, otherwise fall back to hull.
    disagreement = np.abs(axial_diff(frame["acran_axis"].to_numpy(float), frame["hull_axis"].to_numpy(float)))
    grid = {}
    for threshold in (1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0):
        choose_acran = disagreement < threshold
        gated = np.where(choose_acran, acran, hull)
        grid[str(threshold)] = {
            "acran_selected_n": int(choose_acran.sum()),
            "acran_selected_rate": float(choose_acran.mean()),
            "metrics": summarise_errors(gated),
            "oracle_upper_bound_metrics": summarise_errors(np.minimum(hull, acran)),
        }
    report["disagreement_gate_diagnostic"] = grid
    report["disagreement_deg"] = {
        "mean": float(disagreement.mean()),
        "median": float(np.median(disagreement)),
        "p90": float(np.percentile(disagreement, 90)),
    }

    report["crossfitted_logistic_gate"] = crossfit_learned_gate(frame)

    # How much error would an oracle-within-hull/ACRAN selector remove?
    report["headroom_deg"] = {
        "hull_mae": float(hull.mean()),
        "oracle_gate_mae": float(np.minimum(hull, acran).mean()),
        "headroom_vs_hull": float(hull.mean() - np.minimum(hull, acran).mean()),
        "acran_mae": float(acran.mean()),
        "headroom_vs_acran": float(acran.mean() - np.minimum(hull, acran).mean()),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    print(json.dumps({k: report[k] for k in ("n_cases", "who_wins", "headroom_deg", "disagreement_deg")}, indent=2))
    for name in ("b0", "hull", "acran"):
        m = report["metrics"][name]
        print(f"{name:>6s} mae={m['mae']:.4f} medae={m['medae']:.4f} p95={m['p95']:.4f} gt10={m['gt10_n']}")
    m = report["oracle_gate_hull_acran"]
    print(f"oracle mae={m['mae']:.4f} medae={m['medae']:.4f} p95={m['p95']:.4f} gt10={m['gt10_n']}")
    for t, item in report["disagreement_gate_diagnostic"].items():
        m = item["metrics"]
        print(
            f"gate T={t:>4s}: acran_sel={item['acran_selected_rate']:.3f} "
            f"mae={m['mae']:.4f} medae={m['medae']:.4f} p95={m['p95']:.4f} gt10={m['gt10_n']}"
        )
    print(f"wrote {out}")


def crossfit_learned_gate(frame: pd.DataFrame) -> dict:
    """Descriptive 5-fold cross-fitted logistic gate (diagnostic only).

    Features are inference-time geometry (no GT); target is the GT-derived
    branch label (acran better than hull). Note: features depend on OOF
    predictions, so this is a feasibility probe, not a formal result.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    acran_axis = frame["acran_axis"].to_numpy(float)
    hull_axis = frame["hull_axis"].to_numpy(float)
    b0_axis = frame["b0_axis"].to_numpy(float)
    card_axis = frame["card_axis_sel_l"].to_numpy(float)
    card_diff = np.abs(axial_diff(b0_axis, np.nan_to_num(card_axis, nan=0.0)))

    feats = np.column_stack([
        np.abs(axial_diff(acran_axis, hull_axis)),
        np.abs(axial_diff(acran_axis, b0_axis)),
        np.abs(axial_diff(hull_axis, b0_axis)),
        axial_diff(acran_axis, b0_axis),
        card_diff,
    ])
    y = (frame["acran_ref_err"].to_numpy(float) < frame["hull_ref_err"].to_numpy(float)).astype(int)
    folds = frame["fold"].to_numpy(int)
    gated = np.full(len(frame), np.nan)
    gate_prob = np.full(len(frame), np.nan)
    for fold in sorted(np.unique(folds)):
        test = folds == fold
        train = ~test
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(feats[train], y[train])
        prob = model.predict_proba(feats[test])[:, 1]
        gate_prob[test] = prob
        choose_acran = prob > 0.5
        gated[test] = np.where(choose_acran, frame["acran_ref_err"].to_numpy(float)[test], frame["hull_ref_err"].to_numpy(float)[test])
    return {
        "features": ["abs_diff_acran_hull", "abs_diff_acran_b0", "abs_diff_hull_b0", "signed_diff_acran_b0", "abs_diff_b0_card"],
        "acran_selected_n": int((gate_prob > 0.5).sum()),
        "acran_selected_rate": float((gate_prob > 0.5).mean()),
        "metrics": summarise_errors(gated),
        "vs_hull": paired_bootstrap(gated, frame["hull_ref_err"].to_numpy(float), n_boot=10000, seed=42),
        "note": "Descriptive cross-fitted logistic gate; features derive from OOF predictions (mild stacking leakage); not a formal result.",
    }

if __name__ == "__main__":
    main()

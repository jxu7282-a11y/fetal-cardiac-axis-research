#!/usr/bin/env python3
"""ID6-F1 mask-only field-level anomaly detection (CPU only, read-only).

The detector uses only seven geometric features computable from the predicted
ID6 mask.  GT is used only after scoring to define/describe the frozen R0/F0
severity labels.  No training, inference, mask editing, ID1 anchoring, or
component replacement is performed.

Protocol is written before any external/prospective score evaluation.  The
retrospective five folds are used cross-fitted; external and prospective
cohorts use the fixed all-621 retrospective threshold and never set it.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, f1_score, precision_score, recall_score, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
F0 = ROOT / "local/id6_f0"
OUT = ROOT / "local/id6_f1"
RETRO_N = 621
CONNECTIVITY = 8
Q_ALARM = 0.99

FEATURES = (
    "total_area_norm",
    "component_count",
    "largest_component_share",
    "top2_component_share",
    "top2_centroid_distance_norm",
    "spatial_dispersion_norm",
    "bbox_occupancy",
)


def log(message: str, handle) -> None:
    print(message, flush=True)
    handle.write(message + "\n")
    handle.flush()


def write_protocol(path: Path) -> None:
    protocol = {
        "experiment": "ID6-F1",
        "scope": "CPU-only, read-only; existing A/B/C prediction masks and F0 field tables",
        "question": "Can ID6-mask-only field geometry identify untrustworthy Reference Axis predictions?",
        "feature_inputs": list(FEATURES),
        "feature_definitions": {
            "total_area_norm": "predicted ID6 pixel count / (height*width)",
            "component_count": "number of 8-connected predicted ID6 components with area > 0",
            "largest_component_share": "largest predicted ID6 component area / total predicted ID6 area",
            "top2_component_share": "sum of two largest predicted ID6 component areas / total predicted ID6 area; equals 1 if fewer than two components",
            "top2_centroid_distance_norm": "Euclidean centroid distance between two largest predicted ID6 components / sqrt(height^2+width^2); 0 if fewer than two components",
            "spatial_dispersion_norm": "RMS radial distance of predicted ID6 pixels from their field centroid / sqrt(height^2+width^2)",
            "bbox_occupancy": "predicted ID6 pixel count / area of axis-aligned bounding box of the predicted ID6 field",
        },
        "forbidden_inputs": [
            "ID1 or any other structure mask/position",
            "ultrasound image intensity",
            "GT mask or GT-derived component rank/capture",
            "manual case labels as detector inputs",
        ],
        "score": "For each feature j and reference distribution R: L=(#{r<=x}+0.5)/(|R|+1), U=(#{r>=x}+0.5)/(|R|+1), p=min(1,2*min(L,U)), s_j=-log10(max(p,1/(|R|+1))). Combined score S=max_j s_j; driver=argmax_j s_j.",
        "threshold": "Q99 of the internal combined-score distribution. Calibration scores use leave-one-out references, so each calibration case is scored against the other reference cases only. Alarm = S > Q99. Retrospective uses leave-one-fold-out cross-fitting; external/prospective use the fixed threshold calibrated from all 621 retrospective cases.",
        "positive_label": "Frozen R0/F0 severity: maxcc_selection_wrong_id6 OR centroid_shift_id6 > 50 px. GT is used only post hoc for evaluation; no new GT threshold is created.",
        "known_cases": "F0 severe_cases.csv was used only to report known-case detection separately; UID identity across methods does not imply identical mechanism.",
        "decision_rules": [
            "Report all cohorts/methods; do not tune on Multicenter or Prospective.",
            "If ID6-only detection misses a known mechanism or has unacceptable external false alarms, report the limitation rather than changing features/thresholds.",
            "Detection is not repair; no component replacement or Reference Axis modification is performed.",
        ],
        "blinding_note": "F0 already inspected these external masks for mechanism. F1 therefore is not prospectively blinded; thresholds/features are fixed without using F1 external detection performance, but external results are not an untouched future test.",
        "connectivity": CONNECTIVITY,
        "bootstrap": None,
    }
    path.write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# ID6-F1 frozen protocol",
        "",
        "**Question:** Can ID6-mask-only field geometry identify untrustworthy Reference Axis predictions?",
        "",
        "**Allowed inputs:** seven ID6 predicted-mask geometry features only.",
        "",
    ]
    for name in FEATURES:
        lines.append(f"- `{name}`: {protocol['feature_definitions'][name]}")
    lines += [
        "",
        "**Forbidden inputs:** ID1/other masks, image intensity, GT, GT-derived rank/capture, manual labels.",
        "",
        "**Score:** per-feature two-sided empirical tail score, then maximum over the seven features.",
        "",
        "**Threshold:** Q99 of internal leave-one-out score; retrospective cross-fitted by five folds; fixed all-621 leave-one-out threshold for Multicenter and Prospective.",
        "",
        "**Positive label:** frozen R0/F0 severe label (`maxcc_selection_wrong_id6` OR `centroid_shift_id6 > 50 px`); GT is evaluation-only.",
        "",
        "**Limitation:** F0 already inspected the external masks, so F1 is not prospectively blinded.",
        "",
    ]
    path.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")


def load_and_build_features() -> pd.DataFrame:
    field = pd.read_csv(F0 / "field_metrics.csv", dtype={"uid": str})
    comps = pd.read_csv(F0 / "component_metrics.csv", dtype={"uid": str})
    if len(field) != 4422:
        raise RuntimeError(f"unexpected F0 field rows: {len(field)}")
    rows = []
    for (method, uid), d in comps.groupby(["method", "uid"], sort=False):
        d = d.sort_values("area_rank_by_area")
        top2 = d.head(2)
        if len(top2) >= 2:
            a, b = top2.iloc[0], top2.iloc[1]
            dx = float(a.centroid_x) - float(b.centroid_x)
            dy = float(a.centroid_y) - float(b.centroid_y)
            rows.append({"method": method, "uid": uid, "top2_centroid_distance_px": math.hypot(dx, dy)})
        else:
            rows.append({"method": method, "uid": uid, "top2_centroid_distance_px": 0.0})
    top2dist = pd.DataFrame(rows)
    field = field.merge(top2dist, on=["method", "uid"], how="left", validate="one_to_one")
    if field.top2_centroid_distance_px.isna().any():
        raise RuntimeError("missing top-2 component distance")
    diag = np.hypot(field.height.to_numpy(float), field.width.to_numpy(float))
    field["total_area_norm"] = field.pred_norm_area_id6.astype(float)
    field["component_count"] = field.pred_component_count.astype(float)
    field["largest_component_share"] = field.pred_max_component_share.astype(float)
    field["top2_component_share"] = field.pred_top2_area_share.astype(float)
    field["top2_centroid_distance_norm"] = field.top2_centroid_distance_px.astype(float) / diag
    field["spatial_dispersion_norm"] = field.pred_field_spread_px.astype(float) / diag
    field["bbox_occupancy"] = field.pred_total_area_id6.astype(float) / field.pred_bbox_area_px.astype(float)
    if not np.isfinite(field[list(FEATURES)].to_numpy(float)).all():
        bad = field[~np.isfinite(field[list(FEATURES)].to_numpy(float)).all(axis=1)]
        raise RuntimeError(f"non-finite features in {len(bad)} rows")
    return field


def tail_scores(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    ref = np.sort(np.asarray(reference, float))
    vals = np.asarray(values, float)
    n = ref.size
    left = (np.searchsorted(ref, vals, side="right") + 0.5) / (n + 1.0)
    right = (n - np.searchsorted(ref, vals, side="left") + 0.5) / (n + 1.0)
    p = np.minimum(1.0, 2.0 * np.minimum(left, right))
    return -np.log10(np.maximum(p, 1.0 / (n + 1.0)))


def tail_scores_loo(values: np.ndarray) -> np.ndarray:
    """Score each calibration value against the same set with that value removed."""
    ref = np.sort(np.asarray(values, float))
    vals = np.asarray(values, float)
    n = ref.size
    if n < 2:
        raise RuntimeError("leave-one-out scoring requires at least two reference rows")
    left_index = np.searchsorted(ref, vals, side="left")
    right_index = np.searchsorted(ref, vals, side="right")
    left = (right_index - 0.5) / n
    right = (n - left_index - 0.5) / n
    p = np.minimum(1.0, 2.0 * np.minimum(left, right))
    return -np.log10(np.maximum(p, 1.0 / n))


def score_frame(df: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    score_cols = []
    for feature in FEATURES:
        col = f"score_{feature}"
        out[col] = tail_scores(reference[feature].to_numpy(float), out[feature].to_numpy(float))
        score_cols.append(col)
    score_matrix = out[score_cols].to_numpy(float)
    out["anomaly_score"] = score_matrix.max(axis=1)
    drivers = np.array(FEATURES, dtype=object)[score_matrix.argmax(axis=1)]
    out["score_driver"] = drivers
    return out


def score_frame_loo(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    score_cols = []
    for feature in FEATURES:
        col = f"score_{feature}"
        out[col] = tail_scores_loo(out[feature].to_numpy(float))
        score_cols.append(col)
    score_matrix = out[score_cols].to_numpy(float)
    out["anomaly_score"] = score_matrix.max(axis=1)
    out["score_driver"] = np.array(FEATURES, dtype=object)[score_matrix.argmax(axis=1)]
    return out


def fit_thresholds(features: pd.DataFrame, handle) -> pd.DataFrame:
    rows = []
    audit_rows = []
    retro = features[features.cohort == "retrospective"].copy()
    for method in ("A", "B", "C"):
        d = retro[retro.method == method].copy()
        for fold in range(5):
            train = d[d.fold != fold]
            test = d[d.fold == fold]
            scored_train = score_frame_loo(train)
            scored_test = score_frame(test, train)
            threshold = float(np.quantile(scored_train.anomaly_score, Q_ALARM))
            in_sample_threshold = float(np.quantile(score_frame(train, train).anomaly_score, Q_ALARM))
            rows.append({
                "method": method, "fold": str(fold), "threshold_source": "retro_crossfit_other_4_folds",
                "n_reference": len(train), "n_scored": len(test),
                "q99": threshold,
                "train_alarm_count": int((scored_train.anomaly_score > threshold).sum()),
                "train_alarm_rate": float((scored_train.anomaly_score > threshold).mean()),
                "heldout_alarm_count": int((scored_test.anomaly_score > threshold).sum()),
                "heldout_alarm_rate": float((scored_test.anomaly_score > threshold).mean()),
            })
            audit_rows.append({"method": method, "fold": str(fold), "n": len(train),
                               "q99_insample": in_sample_threshold, "q99_loo": threshold,
                               "delta_loo_minus_insample": threshold - in_sample_threshold})
        scored_all = score_frame_loo(d)
        threshold_all = float(np.quantile(scored_all.anomaly_score, Q_ALARM))
        in_sample_all = float(np.quantile(score_frame(d, d).anomaly_score, Q_ALARM))
        rows.append({
            "method": method, "fold": "all621", "threshold_source": "retro_all621_fixed",
            "n_reference": len(d), "n_scored": len(d),
            "q99": threshold_all,
            "train_alarm_count": int((scored_all.anomaly_score > threshold_all).sum()),
            "train_alarm_rate": float((scored_all.anomaly_score > threshold_all).mean()),
            "heldout_alarm_count": int((scored_all.anomaly_score > threshold_all).sum()),
            "heldout_alarm_rate": float((scored_all.anomaly_score > threshold_all).mean()),
        })
        audit_rows.append({"method": method, "fold": "all621", "n": len(d),
                           "q99_insample": in_sample_all, "q99_loo": threshold_all,
                           "delta_loo_minus_insample": threshold_all - in_sample_all})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "thresholds.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(OUT / "calibration_audit.csv", index=False)
    for row in out.itertuples(index=False):
        log(f"threshold {row.method} {row.fold}: q99={row.q99:.6f} n={row.n_reference} alarm={row.heldout_alarm_count}/{row.n_scored}", handle)
    return out


def make_scores(features: pd.DataFrame, thresholds: pd.DataFrame, handle) -> pd.DataFrame:
    frames = []
    retro = features[features.cohort == "retrospective"].copy()
    for method in ("A", "B", "C"):
        d = retro[retro.method == method].copy()
        pieces = []
        for fold in range(5):
            train = d[d.fold != fold]
            test = d[d.fold == fold]
            scored = score_frame(test, train)
            scored["threshold"] = float(thresholds[(thresholds.method == method) & (thresholds.fold == str(fold))].q99.iloc[0])
            scored["threshold_source"] = f"retro_crossfit_other_4_folds_excluding_fold_{fold}"
            pieces.append(scored)
        scored = pd.concat(pieces, ignore_index=True)
        final_threshold = float(thresholds[(thresholds.method == method) & (thresholds.fold == "all621")].q99.iloc[0])
        scored["final_threshold"] = final_threshold
        scored["alarm_final_all621"] = scored.anomaly_score > final_threshold
        scored["evaluation_alarm"] = scored.anomaly_score > scored.threshold
        frames.append(scored)
    external = features[features.cohort != "retrospective"].copy()
    for method in ("A", "B", "C"):
        train = retro[retro.method == method]
        test = external[external.method == method]
        scored = score_frame(test, train)
        threshold = float(thresholds[(thresholds.method == method) & (thresholds.fold == "all621")].q99.iloc[0])
        scored["threshold"] = threshold
        scored["threshold_source"] = "retro_all621_fixed"
        scored["final_threshold"] = threshold
        scored["alarm_final_all621"] = scored.anomaly_score > threshold
        scored["evaluation_alarm"] = scored.evaluation_alarm if "evaluation_alarm" in scored else scored.anomaly_score > threshold
        frames.append(scored)
    out = pd.concat(frames, ignore_index=True)
    return out


def attach_labels(scores: pd.DataFrame) -> pd.DataFrame:
    flags = pd.read_csv(F0 / "frozen_r1_severity_flags.csv", dtype={"uid": str})
    flags = flags.rename(columns={
        "maxcc_selection_wrong_id6": "maxcc_wrong",
        "centroid_shift_id6": "largest_component_centroid_shift_id6",
    })
    flags = flags[["method", "uid", "maxcc_wrong", "largest_component_centroid_shift_id6"]].drop_duplicates(["method", "uid"])
    out = scores.merge(flags, on=["method", "uid"], how="left", validate="one_to_one")
    out["maxcc_wrong"] = out.maxcc_wrong.fillna(False).astype(bool)
    shift = pd.to_numeric(out.largest_component_centroid_shift_id6, errors="coerce")
    out["centroid_drift_gt50"] = (shift > 50) & (~out.maxcc_wrong)
    out["gt_severe_positive"] = out.maxcc_wrong | out.centroid_drift_gt50
    out["evaluation_alarm"] = out.evaluation_alarm.astype(bool)
    severe = pd.read_csv(F0 / "severe_cases.csv", dtype={"uid": str})
    severe = severe[["method", "uid", "severity_source", "area_ratio_pred_over_gt", "field_centroid_shift_px", "ref_error"]]
    out = out.merge(severe, on=["method", "uid"], how="left")
    out["known_f0_case"] = out.severity_source.notna()
    def group(row):
        if not row.known_f0_case:
            return ""
        if bool(row.maxcc_wrong):
            return "distal_fp_maxcc_hijack_or_ordering"
        if row.uid == "case_bda51e42d7|Ne|multicenter" and row.method in ("B", "C"):
            return "field_inflation_without_maxcc_flip"
        if row.cohort == "retrospective" and bool(row.centroid_drift_gt50):
            return "retro_local_centroid_drift"
        return "other_known_f0_case"
    out["known_f0_group"] = out.apply(group, axis=1)
    return out


def detection_metrics(d: pd.DataFrame, method: str, cohort: str) -> dict:
    y = d.gt_severe_positive.to_numpy(bool)
    pred = d.evaluation_alarm.to_numpy(bool)
    tp = int((y & pred).sum()); fp = int((~y & pred).sum())
    tn = int((~y & ~pred).sum()); fn = int((y & ~pred).sum())
    pos = int(y.sum()); neg = int((~y).sum())
    sens = tp / pos if pos else float("nan")
    spec = tn / neg if neg else float("nan")
    fpr = fp / neg if neg else float("nan")
    fnr = fn / pos if pos else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    f1 = 2 * prec * sens / (prec + sens) if (prec == prec and sens == sens and (prec + sens)) else float("nan")
    auc_val = float("nan")
    if pos and neg:
        auc_val = float(roc_auc_score(y, d.anomaly_score.to_numpy(float)))
    return {
        "cohort": cohort, "method": method, "N": len(d), "positive_N": pos, "negative_N": neg,
        "alarm_N": int(pred.sum()), "alarm_rate": float(pred.mean()),
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "sensitivity": sens, "specificity": spec, "false_positive_rate": fpr,
        "false_negative_rate": fnr, "precision": prec, "f1": f1, "roc_auc": auc_val,
        "threshold_source": str(d.threshold_source.iloc[0]),
        "median_score_positive": float(d.loc[y, "anomaly_score"].median()) if pos else float("nan"),
        "median_score_negative": float(d.loc[~y, "anomaly_score"].median()) if neg else float("nan"),
    }


def curve_rows(d: pd.DataFrame, method: str, cohort: str) -> tuple[list[dict], list[dict]]:
    y = d.gt_severe_positive.to_numpy(bool)
    score = d.anomaly_score.to_numpy(float)
    roc_rows, pr_rows = [], []
    if not (y.any() and (~y).any()):
        return roc_rows, pr_rows
    fpr, tpr, thresholds = roc_curve(y, score)
    for a, b, c in zip(fpr, tpr, thresholds):
        roc_rows.append({"cohort": cohort, "method": method, "fpr": float(a), "tpr": float(b), "threshold": float(c)})
    order = np.argsort(-score)
    ys = y[order]; ss = score[order]
    tp = np.cumsum(ys); fp = np.cumsum(~ys)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(int(ys.sum()), 1)
    for p, r, s in zip(precision, recall, ss):
        pr_rows.append({"cohort": cohort, "method": method, "precision": float(p), "recall": float(r), "threshold": float(s)})
    return roc_rows, pr_rows


def univariate_auc(scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cohort in ("retrospective", "multicenter", "prospective"):
        for method in ("A", "B", "C"):
            d = scores[(scores.cohort == cohort) & (scores.method == method)]
            y = d.gt_severe_positive.to_numpy(bool)
            for feature in FEATURES:
                if y.any() and (~y).any():
                    a = float(roc_auc_score(y, d[feature].to_numpy(float)))
                    sep = max(a, 1 - a)
                else:
                    a = sep = float("nan")
                rows.append({"cohort": cohort, "method": method, "feature": feature,
                             "roc_auc_raw": a, "orientation_adjusted_separation": sep,
                             "positive_N": int(y.sum()), "negative_N": int((~y).sum())})
            if y.any() and (~y).any():
                a = float(roc_auc_score(y, d.anomaly_score.to_numpy(float)))
                sep = max(a, 1 - a)
            else:
                a = sep = float("nan")
            rows.append({"cohort": cohort, "method": method, "feature": "combined_anomaly_score",
                         "roc_auc_raw": a, "orientation_adjusted_separation": sep,
                         "positive_N": int(y.sum()), "negative_N": int((~y).sum())})
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-protocol-write", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT / "analysis.log"
    with log_path.open("w", encoding="utf-8") as handle:
        log("ID6-F1 anomaly detection start", handle)
        features = load_and_build_features()
        (OUT / "features.csv").write_text(features.to_csv(index=False), encoding="utf-8")
        if not args.skip_protocol_write:
            write_protocol(OUT / "protocol_frozen.json")
            log("protocol frozen before external evaluation", handle)
        else:
            raise RuntimeError("protocol must be written on the evaluation run")
        thresholds = fit_thresholds(features, handle)
        scores = make_scores(features, thresholds, handle)
        scores = attach_labels(scores)
        scores.to_csv(OUT / "case_scores.csv", index=False)

        summary = []
        roc_all, pr_all = [], []
        for cohort in ("retrospective", "multicenter", "prospective"):
            for method in ("A", "B", "C"):
                d = scores[(scores.cohort == cohort) & (scores.method == method)]
                summary.append(detection_metrics(d, method, cohort))
                r, p = curve_rows(d, method, cohort)
                roc_all.extend(r); pr_all.extend(p)
        summ = pd.DataFrame(summary)
        summ.to_csv(OUT / "detection_summary.csv", index=False)
        pd.DataFrame(roc_all).to_csv(OUT / "roc_curves.csv", index=False)
        pd.DataFrame(pr_all).to_csv(OUT / "pr_curves.csv", index=False)
        univariate_auc(scores).to_csv(OUT / "univariate_auc.csv", index=False)

        scores = scores.rename(columns={
            "area_ratio_pred_over_gt_y": "area_ratio_pred_over_gt",
            "field_centroid_shift_px_y": "field_centroid_shift_px",
            "ref_error_y": "ref_error",
        })
        scores.to_csv(OUT / "case_scores.csv", index=False)

        known = scores[scores.known_f0_case].copy()
        known_cols = ["method", "uid", "cohort", "known_f0_group", "gt_severe_positive",
                      "maxcc_wrong", "largest_component_centroid_shift_id6",
                      "anomaly_score", "score_driver", "threshold", "evaluation_alarm",
                      "area_ratio_pred_over_gt", "field_centroid_shift_px", "ref_error", "severity_source"]
        known[[c for c in known_cols if c in known.columns]].to_csv(OUT / "known_severe_detection.csv", index=False)

        fn = scores[(scores.gt_severe_positive) & (~scores.evaluation_alarm)]
        fp = scores[(~scores.gt_severe_positive) & (scores.evaluation_alarm)]
        fn.to_csv(OUT / "false_negatives.csv", index=False)
        fp.to_csv(OUT / "false_positives.csv", index=False)
        scores[[
            "method", "uid", "cohort", "fold", *FEATURES, "anomaly_score", "score_driver",
            "threshold", "threshold_source", "evaluation_alarm", "gt_severe_positive",
            "known_f0_group", "area_ratio_pred_over_gt", "field_centroid_shift_px", "ref_error",
        ]].to_csv(OUT / "case_scores_compact.csv", index=False)

        metadata = {
            "features": list(FEATURES),
            "threshold_quantile": Q_ALARM,
            "connectivity": CONNECTIVITY,
            "rows": int(len(scores)),
            "retrospective_rows": int((scores.cohort == "retrospective").sum()),
            "multicenter_rows": int((scores.cohort == "multicenter").sum()),
            "prospective_rows": int((scores.cohort == "prospective").sum()),
            "positive_label": "maxcc_selection_wrong_id6 OR largest_component_centroid_shift_id6 > 50 px",
            "no_input_mutation": True,
        }
        (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        log("detection summary:", handle)
        for row in summ.itertuples(index=False):
            log(f"{row.cohort} {row.method}: N={row.N} pos={row.positive_N} alarm={row.alarm_N} "
                f"sens={row.sensitivity} spec={row.specificity} precision={row.precision} auc={row.roc_auc}", handle)
        log(f"known severe rows: {len(known)}", handle)
        log(f"false negatives: {len(fn)}; false positives: {len(fp)}", handle)
        log("ID6-F1 complete", handle)
    print(f"outputs: {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

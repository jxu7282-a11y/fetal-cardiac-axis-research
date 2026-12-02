#!/usr/bin/env python
"""Step 1: read-only audit of the formal 1474-case manifest + local path-fix manifest.

Data reading spec: CARDIAC_AXIS_DATA_READING_SPEC_v1.0
Method stage: data_audit (no measurement algorithm)

Writes (local/, git-ignored):
  local/phase0/manifest_local_v1.csv          corrected-path manifest (original untouched)
  local/phase0/audit_read_summary.json
  local/phase0/audit_read_cases.csv
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cardiac_axis.manifest import (  # noqa: E402
    FORMAL_MANIFEST, ContractError, load_formal_manifest, provenance, resolve_paths,
)

OUT = os.path.join(os.path.dirname(__file__), "..", "local", "phase0")


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    df = load_formal_manifest(FORMAL_MANIFEST)
    raw_missing = {r: int((~df[r].map(lambda p: isinstance(p, str) and os.path.isfile(p))).sum())
                   for r in ["img_path", "label_gold_path", "label_infer_path"]}
    df = resolve_paths(df)

    rows, problems = [], []
    for _, r in df.iterrows():
        row = {"uid": r.uid, "case_id": r.case_id, "class": r["class"],
               "cohort": r.cohort, "subgroup": r.subgroup,
               "paths_corrected": bool(r.paths_corrected)}
        try:
            img = cv2.imread(r.img_path, cv2.IMREAD_UNCHANGED)
            gold = cv2.imread(r.label_gold_path, cv2.IMREAD_UNCHANGED)
            infer = cv2.imread(r.label_infer_path, cv2.IMREAD_UNCHANGED)
            if img is None or gold is None or infer is None:
                raise ValueError("unreadable image/mask")
            row.update(img_shape=f"{img.shape}", img_dtype=str(img.dtype),
                       gold_shape=f"{gold.shape}", infer_shape=f"{infer.shape}")
            row["dims_match"] = (img.shape[:2] == gold.shape[:2] == infer.shape[:2])
            gvals = sorted(int(v) for v in np.unique(gold))
            ivals = sorted(int(v) for v in np.unique(infer))
            row["gold_ids"] = " ".join(map(str, gvals))
            row["infer_ids"] = " ".join(map(str, ivals))
            row["gold_ids_valid"] = gvals == [0, 1, 2, 3, 4, 5, 6]
            row["infer_ids_valid"] = set(ivals) <= {0, 1, 2, 3, 4, 5, 6}
            row["infer_missing_id2"] = 2 not in ivals
            if not row["dims_match"]:
                problems.append({"uid": r.uid, "reason": "dimension_mismatch"})
            if not row["gold_ids_valid"]:
                problems.append({"uid": r.uid, "reason": f"gold_ids={row['gold_ids']}"})
            if not row["infer_ids_valid"]:
                problems.append({"uid": r.uid, "reason": f"infer_ids={row['infer_ids']}"})
        except Exception as exc:  # pragma: no cover
            row["error"] = str(exc)
            problems.append({"uid": r.uid, "reason": f"read_error:{exc}"})
        row["manual_line_count"] = r.valid_manual_line_count
        row["axis_tar_ok"] = os.path.isfile(r.axis_label_path)
        row["axis_img_ok"] = os.path.isfile(r.axis_img_path)
        if str(r.valid_manual_line_count) not in ("2", "2.0"):
            problems.append({"uid": r.uid, "reason": f"manual_line_count={r.valid_manual_line_count}"})
        rows.append(row)

    case_df = pd.DataFrame(rows)
    case_df.to_csv(os.path.join(OUT, "audit_read_cases.csv"), index=False)

    counts = df.groupby(["cohort", "class"]).size().reset_index(name="n")
    summary = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "data_reading_spec_version": "CARDIAC_AXIS_DATA_READING_SPEC_v1.0",
        "source_manifest": provenance(FORMAL_MANIFEST),
        "n_rows": int(len(df)),
        "n_unique_uid": int(df.uid.nunique()),
        "counts_by_cohort_class": counts.to_dict("records"),
        "raw_missing_paths_before_fix": raw_missing,
        "n_cases_path_corrected": int(df.paths_corrected.sum()),
        "path_correction_rule": "prefix 阳性病例_旧的 -> 阳性病例, identical relative path, verified unique",
        "n_dims_match": int(case_df.dims_match.sum()),
        "n_gold_ids_valid": int(case_df.gold_ids_valid.sum()),
        "n_infer_ids_valid": int(case_df.infer_ids_valid.sum()),
        "n_infer_missing_id2": int(case_df.infer_missing_id2.sum()),
        "infer_missing_id2_uids": case_df.loc[case_df.infer_missing_id2, "uid"].tolist(),
        "n_manual_lines_2": int((case_df.manual_line_count.astype(float) == 2).sum()),
        "n_problems": len(problems),
        "problems": problems[:50],
        "note_cross_cohort_caseid": "duplicate case_id candidates NOT investigated/deduped this round",
        "note_patient_independence": "case_id grouping only; patient-level independence NOT verified",
    }
    with open(os.path.join(OUT, "audit_read_summary.json"), "w") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    # local corrected manifest: original columns + resolved paths + provenance columns
    df.to_csv(os.path.join(OUT, "manifest_local_v1.csv"), index=False)

    print(json.dumps({k: summary[k] for k in [
        "n_rows", "n_unique_uid", "counts_by_cohort_class", "raw_missing_paths_before_fix",
        "n_cases_path_corrected", "n_dims_match", "n_gold_ids_valid",
        "n_infer_ids_valid", "n_infer_missing_id2", "n_manual_lines_2", "n_problems"]},
        ensure_ascii=False, indent=2))
    return 0 if not problems else 0  # problems are reported, not silently dropped


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ContractError as exc:
        print(f"CONTRACT ERROR: {exc}", file=sys.stderr)
        sys.exit(2)

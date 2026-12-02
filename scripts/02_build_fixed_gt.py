#!/usr/bin/env python
"""Step 2: freeze manual GT + fixed-geometry axes for all formal cases.

Data reading spec: CARDIAC_AXIS_DATA_READING_SPEC_v1.0
Method stage: fixed_geometry
  - manual lines: TAR JSON, undirected angles, acute full angle
  - gold card: id4/id5 OBB long-axis, area*(aspect-1) weighted, double-angle mean
  - gold ref : id6 centroid -> id1 centroid
  - manual Card/Ref semantics: one fixed gold-assisted assignment per case
  - infer axes: same fixed geometry on label_infer (prediction, not GT)

No cross-image coordinate mapping is performed; comparison is angle-domain only.

Input : local/phase0/manifest_local_v1.csv
Output: local/phase0/fixed_gt_v1.csv
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cardiac_axis.angles import acute_angle_between_lines, axial_abs_error  # noqa: E402
from cardiac_axis.gt import assign_manual_semantics  # noqa: E402
from cardiac_axis.manual import manual_record  # noqa: E402
from cardiac_axis.masks import axes_from_mask, load_label_mask  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "local", "phase0")
IN = os.path.join(OUT, "manifest_local_v1.csv")


def main() -> int:
    df = pd.read_csv(IN, dtype={"uid": str, "case_id": str})
    rows, failures = [], []
    for i, r in df.iterrows():
        rec = {"uid": r.uid, "case_id": r.case_id, "class": r["class"],
               "cohort": r.cohort, "subgroup": r.subgroup}
        try:
            rec.update(manual_record(r.axis_label_path))
            gold = axes_from_mask(load_label_mask(r.label_gold_path))
            infer = axes_from_mask(load_label_mask(r.label_infer_path))
            for k, v in gold.items():
                rec[f"gold_{k}"] = v
            for k, v in infer.items():
                rec[f"infer_{k}"] = v
            assign = assign_manual_semantics(
                [rec["manual_line0_angle"], rec["manual_line1_angle"]],
                gold["card_axis"], gold["ref_axis"])
            rec.update(assign)
            rec["gold_full_angle"] = acute_angle_between_lines(gold["card_axis"], gold["ref_axis"])
            rec["infer_full_angle"] = acute_angle_between_lines(infer["card_axis"], infer["ref_axis"])
            rec["card_error_infer"] = axial_abs_error(infer["card_axis"], rec["manual_card_axis"])
            rec["ref_error_infer"] = axial_abs_error(infer["ref_axis"], rec["manual_ref_axis"])
            rec["full_error_infer"] = abs(rec["infer_full_angle"] - rec["manual_full_angle"]) \
                if pd.notna(rec["infer_full_angle"]) and pd.notna(rec["manual_full_angle"]) else float("nan")
        except Exception as exc:
            rec["error"] = str(exc)
            failures.append({"uid": r.uid, "error": str(exc)})
        rows.append(rec)
        if (i + 1) % 200 == 0:
            print(f"  processed {i + 1}/{len(df)}")

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "fixed_gt_v1.csv"), index=False)

    def nvalid(col):
        return int(pd.to_numeric(out[col], errors="coerce").notna().sum())

    summary = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "data_reading_spec_version": "CARDIAC_AXIS_DATA_READING_SPEC_v1.0",
        "method_stage": "fixed_geometry",
        "n_cases": int(len(out)),
        "n_failed_cases": len(failures),
        "failures": failures[:20],
        "N_valid_manual_card": nvalid("manual_card_axis"),
        "N_valid_manual_ref": nvalid("manual_ref_axis"),
        "N_valid_manual_full": nvalid("manual_full_angle"),
        "N_valid_gold_card": nvalid("gold_card_axis"),
        "N_valid_gold_ref": nvalid("gold_ref_axis"),
        "N_valid_infer_card": nvalid("infer_card_axis"),
        "N_valid_infer_ref": nvalid("infer_ref_axis"),
        "N_valid_infer_full": nvalid("infer_full_angle"),
        "assignment_counts": out["manual_assignment"].value_counts(dropna=False).to_dict(),
        "assignment_margin_median": float(pd.to_numeric(out["manual_assignment_margin"]).median()),
        "assignment_margin_lt_5deg": int((pd.to_numeric(out["manual_assignment_margin"]) < 5).sum()),
        "gold_card_reason_counts": out["gold_card_reason"].value_counts(dropna=False).to_dict(),
        "gold_ref_reason_counts": out["gold_ref_reason"].value_counts(dropna=False).to_dict(),
        "infer_card_reason_counts": out["infer_card_reason"].value_counts(dropna=False).to_dict(),
        "infer_ref_reason_counts": out["infer_ref_reason"].value_counts(dropna=False).to_dict(),
    }
    with open(os.path.join(OUT, "fixed_gt_summary.json"), "w") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

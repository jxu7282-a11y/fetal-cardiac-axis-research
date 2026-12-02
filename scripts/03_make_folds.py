#!/usr/bin/env python
"""Step 3: regenerate the retrospective 5-fold split (does NOT reuse old fold.csv).

Rules (user-specified):
  - retrospective 621 cases only; StratifiedKFold on class (Ne/Po)
  - shuffle=True, random_state=42
  - case-record level, no patient grouping, no cross-cohort dedup
  - each case is validation exactly once
  - multicenter/prospective stay external (fold=-1)

Old fold is backed up read-only (never overwritten). New fold is written to
local/phase0/ and only becomes authoritative after passing checks.

Input : local/phase0/manifest_local_v1.csv, formal fold.csv (for external labels)
Output: local/phase0/fold_v2.csv, local/phase0/fold_v2_summary.json,
        local/phase0/fold_v2_backup_old.json
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime

import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cardiac_axis.manifest import FORMAL_FOLD, load_formal_fold, provenance  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "local", "phase0")
IN = os.path.join(OUT, "manifest_local_v1.csv")
SEED = 42
N_SPLITS = 5


def main() -> int:
    df = pd.read_csv(IN, dtype={"uid": str, "case_id": str})
    retro = df[df.cohort == "retrospective"].reset_index(drop=True)
    assert len(retro) == 621, len(retro)

    fold_of = {}
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for k, (tr, va) in enumerate(skf.split(retro, retro["class"])):
        for idx in va:
            fold_of[retro.at[idx, "uid"]] = k

    old = load_formal_fold(FORMAL_FOLD)
    old_ext = old[old["fold"] == -1].set_index("uid")
    backup = {
        "source": provenance(FORMAL_FOLD),
        "old_retrospective_fold_assignment": {
            u: int(f) for u, f in zip(old["uid"], old["fold"])
            if int(f) != -1
        },
        "note": "backup only; original fold.csv NOT modified",
    }
    with open(os.path.join(OUT, "fold_v2_backup_old.json"), "w") as fh:
        json.dump(backup, fh, indent=2)

    rows = []
    for _, r in df.iterrows():
        if r.cohort == "retrospective":
            fold = fold_of[r.uid]
            role = "development_5fold"
        else:
            if r.uid not in old_ext.index:
                raise RuntimeError(f"external case {r.uid} absent from original fold.csv")
            fold = int(old_ext.at[r.uid, "fold"])
            role = str(old_ext.at[r.uid, "split_role"])
            if fold != -1:
                raise RuntimeError(f"external case {r.uid} has fold {fold}, expected -1")
        rows.append({"uid": r.uid, "case_id": r.case_id, "class": r["class"],
                     "cohort": r.cohort, "fold": fold, "split_role": role,
                     "fold_assignment_method":
                         f"StratifiedKFold(n_splits=5,shuffle=True,random_state={SEED})"
                         if r.cohort == "retrospective" else "not_applicable_external"})
    fold_df = pd.DataFrame(rows)

    # ---- validation ----
    checks = {}
    checks["total_rows_1474"] = bool(len(fold_df) == 1474)
    checks["uid_unique"] = bool(not fold_df.uid.duplicated().any())
    retro_f = fold_df[fold_df.cohort == "retrospective"]
    checks["retro_621"] = bool(len(retro_f) == 621)
    checks["retro_fold_in_0_4"] = bool(set(retro_f.fold) == {0, 1, 2, 3, 4})
    checks["each_case_once"] = bool(retro_f.uid.is_unique and len(retro_f) == 621)
    ext = fold_df[fold_df.cohort != "retrospective"]
    checks["external_fold_minus1"] = bool((ext.fold == -1).all())
    checks["external_853"] = bool(len(ext) == 853)
    # train/val isolation: per fold, val set disjoint from train set
    for k in range(5):
        val = set(retro_f.loc[retro_f.fold == k, "uid"])
        tr = set(retro_f.loc[retro_f.fold != k, "uid"])
        checks[f"fold{k}_val_{len(val)}_train_{len(tr)}_disjoint"] = bool(not (val & tr))
    # coverage: union of val == all 621
    allval = set()
    for k in range(5):
        allval |= set(retro_f.loc[retro_f.fold == k, "uid"])
    checks["val_union_covers_621"] = bool(allval == set(retro_f.uid))
    # no retro uid got external label
    checks["no_retro_external_label"] = bool(set(retro_f.uid).isdisjoint(set(ext.uid)))

    failed = [k for k, v in checks.items() if not v]
    if failed:
        raise RuntimeError(f"fold validation failed: {failed}")

    fold_df.to_csv(os.path.join(OUT, "fold_v2.csv"), index=False)

    stats = []
    for k in range(5):
        v = retro_f[retro_f.fold == k]
        t = retro_f[retro_f.fold != k]
        stats.append({
            "fold": k,
            "train_n": int(len(t)),
            "train_Ne": int((t["class"] == "Ne").sum()),
            "train_Po": int((t["class"] == "Po").sum()),
            "val_n": int(len(v)),
            "val_Ne": int((v["class"] == "Ne").sum()),
            "val_Po": int((v["class"] == "Po").sum()),
        })
    summary = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "random_state": SEED,
        "splitter": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
        "stratify_on": "class (Ne/Po)",
        "grouping": "case-record level; no patient grouping; no cross-cohort dedup",
        "fold_stats": stats,
        "external": {"multicenter": 442, "prospective": 411, "fold": -1},
        "checks": checks,
        "old_fold_backup": "fold_v2_backup_old.json (original fold.csv unmodified)",
        "manifest_provenance": provenance(IN),
    }
    with open(os.path.join(OUT, "fold_v2_summary.json"), "w") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

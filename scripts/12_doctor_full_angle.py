#!/usr/bin/env python
"""Compute doctor Full Angle from PNG-version TAR MeasureModel lines.

Rules (fixed by user, 2026-11-24):
  - PNG annotations only; every *_jpg_Label.tar is ignored.
  - 2 valid lines -> acute angle between the two undirected lines.
  - 3 valid lines -> drop the *shortest* line, use the remaining two.
    Ties / unparseable geometry -> needs_manual_review (never guess).
  - <2 valid lines -> invalid; >3 lines -> abnormal, needs manual confirmation.
  - No Card/Reference assignment, no Gold Mask, no JPG, no ranking.

Outputs (all under local/doctor_audit/):
  doctor_full_angle_png_only.csv
  doctor_line_removal_log.csv
  doctor_angle_quality_summary.csv
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
import tarfile

BASE = "/data5/xjx/zaoyun/data/xzjbz"
OUT = "local/doctor_audit"

# Experienced annotators are anonymized as D1..D9 (see doctors_map.csv).
# Sorted directory order, identical to local/doctor_audit/doctors_map.csv and to
# reports/doctor_annotation_audit.md (D1..D9).
DOCTOR_ORDER = ["中1", "中2", "中3", "低1", "低2", "低3", "高1", "高2", "高3"]


def doctor_id(dirname: str) -> str:
    return f"D{DOCTOR_ORDER.index(dirname) + 1}"


def case_hash(key: str) -> str:
    return hashlib.md5(key.encode("utf-8")).hexdigest()[:10]


def read_measure_model(tar_path: str):
    """Return (list of line dicts, json member names, error string or None)."""
    try:
        with tarfile.open(tar_path, "r:*") as tar:
            members = [m for m in tar.getmembers() if m.isfile()]
            if not members:
                return [], [], "tar_no_file_member"
            objs, names = [], []
            for member in members:
                raw = tar.extractfile(member).read()
                obj = None
                for enc in ("utf-8-sig", "utf-8", "gbk"):
                    try:
                        obj = json.loads(raw.decode(enc))
                        break
                    except Exception:
                        continue
                if obj is None:
                    return [], [], "json_decode_failed"
                objs.append(obj)
                names.append(member.name)
    except Exception as exc:  # corrupt tar
        return [], [], f"tar_open_failed:{type(exc).__name__}"

    lines = []
    for obj in objs:
        models = []
        stack = [obj]
        while stack:
            node = stack.pop()
            if isinstance(node, dict):
                for k, v in node.items():
                    if k == "MeasureModel" and isinstance(v, list):
                        models.extend(v)
                    else:
                        stack.append(v)
            elif isinstance(node, list):
                stack.extend(node)
        for item in models:
            if isinstance(item, dict):
                lines.append(item)
    return lines, names, None


def geometry(line):
    """Return (p1, p2, length) or (None, None, error)."""
    pos = line.get("Pos") if isinstance(line, dict) else None
    if not isinstance(pos, dict):
        return None, None, "no_Pos"
    p1, p2 = pos.get("p1"), pos.get("p2")
    if not (isinstance(p1, (list, tuple)) and isinstance(p2, (list, tuple))):
        return None, None, "points_missing"
    if len(p1) < 2 or len(p2) < 2:
        return None, None, "points_short"
    try:
        a = (float(p1[0]), float(p1[1]))
        b = (float(p2[0]), float(p2[1]))
    except Exception:
        return None, None, "points_not_numeric"
    if not all(math.isfinite(v) for v in a + b):
        return None, None, "points_not_finite"
    return a, b, math.hypot(b[0] - a[0], b[1] - a[1])


def line_angle(a, b) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return float("nan")
    return math.degrees(math.atan2(dy, dx)) % 180.0


def acute_between(ang_a, ang_b) -> float:
    return abs((ang_a - ang_b + 90.0) % 180.0 - 90.0)


def png_status(png_path: str) -> str:
    """'ok' when the PNG decodes, else 'corrupt' (measurement data may still be fine)."""
    try:
        from PIL import Image
        with Image.open(png_path) as im:
            im.verify()
        return "ok"
    except Exception:
        return "corrupt"


def main():
    if not os.path.isdir(OUT):
        os.makedirs(OUT, exist_ok=True)

    full_rows, removal_rows, summary = [], [], []

    for doctor in DOCTOR_ORDER:
        did = doctor_id(doctor)
        tars = sorted(
            p for p in _walk(f"{BASE}/{doctor}")
            if p.endswith("_png_Label.tar")
        )
        n_ok = n_invalid = n_three = n_png_bad = n_coord_bad = 0
        n_review = 0

        for tar_path in tars:
            key = os.path.basename(tar_path)[: -len("_png_Label.tar")]
            h = case_hash(key)
            png_path = os.path.join(os.path.dirname(tar_path), key + ".png")
            status = png_status(png_path) if os.path.exists(png_path) else "missing"

            lines, _names, err = read_measure_model(tar_path)
            geoms = [geometry(ln) for ln in lines]
            parsed = [(i, g[0], g[1], g[2]) for i, g in enumerate(geoms)
                      if g[0] is not None]

            line_count = len(lines)
            kept_ids = ""
            full_angle = ""
            angle_status = ""

            if err is not None:
                angle_status = f"invalid_{err}"
            elif line_count < 2:
                angle_status = f"invalid_line_count_{line_count}"
            elif line_count > 3:
                angle_status = f"abnormal_line_count_{line_count}"
            elif len(parsed) != line_count:
                angle_status = "invalid_unparseable_geometry"
            else:
                lengths = [g[3] for g in parsed]
                drop = None
                if line_count == 3:
                    ordered = sorted(range(3), key=lambda i: lengths[i])
                    if abs(lengths[ordered[0]] - lengths[ordered[1]]) < 1e-9:
                        angle_status = "needs_manual_review_length_tie"
                    else:
                        drop = ordered[0]
                        angle_status = "three_lines_shortest_removed"
                        n_three += 1
                        removal_rows.append({
                            "case_hash": h,
                            "doctor_id": did,
                            "line_1_length": f"{lengths[0]:.6f}",
                            "line_2_length": f"{lengths[1]:.6f}",
                            "line_3_length": f"{lengths[2]:.6f}",
                            "removed_line_no": drop + 1,
                            "removed_line_length": f"{lengths[drop]:.6f}",
                            "kept_line_nos": f"{ordered[1] + 1};{ordered[2] + 1}",
                            "full_angle": "",
                        })
                else:
                    angle_status = "two_lines"

                if drop is not None or line_count == 2:
                    use = [i for i in range(line_count) if i != drop]
                    angs = [line_angle(parsed[i][1], parsed[i][2]) for i in use]
                    if any(not math.isfinite(a) for a in angs):
                        angle_status = "invalid_degenerate_line"
                    else:
                        full_angle = f"{acute_between(angs[0], angs[1]):.6f}"
                        kept_ids = ";".join(str(i + 1) for i in use)
                        if angle_status.startswith("three_lines"):
                            removal_rows[-1]["full_angle"] = full_angle

            valid = full_angle != ""
            if valid:
                n_ok += 1
            elif angle_status.startswith("needs_manual_review") or \
                    angle_status.startswith("abnormal"):
                n_review += 1
            else:
                n_invalid += 1
            if status != "ok":
                n_png_bad += 1
            if angle_status == "invalid_unparseable_geometry" or \
                    angle_status in ("invalid_degenerate_line",):
                n_coord_bad += 1

            full_rows.append({
                "case_hash": h,
                "doctor_id": did,
                "full_angle": full_angle,
                "raw_line_count": line_count,
                "kept_line_nos": kept_ids,
                "png_status": status,
                "angle_status": angle_status,
            })

        summary.append({
            "doctor_id": did,
            "total_cases": len(tars),
            "valid_angles": n_ok,
            "invalid_angles": n_invalid,
            "needs_manual_review": n_review,
            "three_line_fixed": n_three,
            "png_corrupt": n_png_bad,
            "coordinate_anomaly": n_coord_bad,
        })
        print(f"{did}: cases={len(tars)} valid={n_ok} invalid={n_invalid} "
              f"review={n_review} three_line={n_three} png_corrupt={n_png_bad}")

    _write_csv(f"{OUT}/doctor_full_angle_png_only.csv", full_rows,
               ["case_hash", "doctor_id", "full_angle", "raw_line_count",
                "kept_line_nos", "png_status", "angle_status"])
    _write_csv(f"{OUT}/doctor_line_removal_log.csv", removal_rows,
               ["case_hash", "doctor_id", "line_1_length", "line_2_length",
                "line_3_length", "removed_line_no", "removed_line_length",
                "kept_line_nos", "full_angle"])
    _write_csv(f"{OUT}/doctor_angle_quality_summary.csv", summary,
               ["doctor_id", "total_cases", "valid_angles", "invalid_angles",
                "needs_manual_review", "three_line_fixed", "png_corrupt",
                "coordinate_anomaly"])
    return 0


def _walk(root):
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            yield os.path.join(dirpath, name)


def _write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


if __name__ == "__main__":
    sys.exit(main())

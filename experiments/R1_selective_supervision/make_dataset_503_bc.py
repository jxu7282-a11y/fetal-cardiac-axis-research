#!/usr/bin/env python3
"""Build Dataset504/505 from the frozen mid-trimester Dataset503 raw data.

The source dataset and its preprocessed arrays are read-only. Images are
copied byte-for-byte; masks are remapped with the mappings frozen for R1.
ID8 is merged into thorax in both variants, as required by the R1 protocol.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "local/mid_pretraining/dataset/Dataset503_MidPregnancyCardiac"
RAW_ROOT = ROOT / "local/r1_selective_supervision/raw"
RECORD_ROOT = ROOT / "local/r1_selective_supervision/build_records"

VARIANTS = {
    "B": {
        "dataset_id": 504,
        "dataset_name": "Dataset504_R1TargetOnly",
        "mapping": {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 1, 6: 2, 7: 0, 8: 2, 9: 0},
        "labels": {"background": 0, "target_vertebra": 1, "target_thorax": 2},
    },
    "C": {
        "dataset_id": 505,
        "dataset_name": "Dataset505_R1TargetContext",
        "mapping": {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 6, 9: 8},
        "labels": {
            "background": 0,
            "left_atrium": 1,
            "left_ventricle": 2,
            "right_atrium": 3,
            "right_ventricle": 4,
            "target_vertebra": 5,
            "target_thorax": 6,
            "endocardial_border": 7,
            "interventricular_septum": 8,
        },
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_cases() -> list[dict]:
    images = {p.name.removesuffix("_0000.png"): p for p in (SOURCE / "imagesTr").glob("*.png")}
    masks = {p.stem: p for p in (SOURCE / "labelsTr").glob("*.png")}
    if not images or set(images) != set(masks):
        raise RuntimeError("source image/mask case keys do not match")
    return [{"case_key": key, "image": images[key], "mask": masks[key]} for key in sorted(images)]


def remap_mask(mask: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    out = np.full(mask.shape, 255, dtype=np.uint8)
    for old, new in mapping.items():
        out[mask == old] = new
    if np.any(out == 255):
        bad = sorted(int(v) for v in np.unique(mask[out == 255]))
        raise RuntimeError(f"unmapped source labels: {bad}")
    return out


def ensure_empty_target(target: Path) -> None:
    if target.exists() and any(target.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty target: {target}")


def build_variant(key: str, cases: list[dict], force: bool = False) -> dict:
    spec = VARIANTS[key]
    target = RAW_ROOT / spec["dataset_name"]
    if force:
        shutil.rmtree(target, ignore_errors=True)
    ensure_empty_target(target)
    images_out = target / "imagesTr"
    masks_out = target / "labelsTr"
    images_out.mkdir(parents=True, exist_ok=True)
    masks_out.mkdir(parents=True, exist_ok=True)
    RECORD_ROOT.mkdir(parents=True, exist_ok=True)

    rows = []
    source_hashes = {}
    source_pixels = Counter()
    output_pixels = Counter()
    for index, case in enumerate(cases):
        image_name = f"mid_{index:04d}_0000.png"
        mask_name = f"mid_{index:04d}.png"
        image_out = images_out / image_name
        mask_out = masks_out / mask_name
        shutil.copyfile(case["image"], image_out)
        source_mask = cv2.imread(str(case["mask"]), cv2.IMREAD_UNCHANGED)
        if source_mask is None:
            raise RuntimeError(f"cannot read source mask: {case['mask']}")
        remapped = remap_mask(source_mask, spec["mapping"])
        if not cv2.imwrite(str(mask_out), remapped):
            raise RuntimeError(f"cannot write derived mask: {mask_out}")

        image_sha = sha256_file(image_out)
        source_image_sha = sha256_file(case["image"])
        if image_sha != source_image_sha:
            raise RuntimeError(f"image copy hash mismatch: {case['case_key']}")
        source_hashes[case["case_key"]] = {
            "source_mask_sha256": sha256_file(case["mask"]),
            "derived_mask_sha256": sha256_file(mask_out),
            "source_image_sha256": source_image_sha,
        }
        for value, count in zip(*np.unique(source_mask, return_counts=True)):
            source_pixels[int(value)] += int(count)
        for value, count in zip(*np.unique(remapped, return_counts=True)):
            output_pixels[int(value)] += int(count)
        rows.append({
            "case_key": case["case_key"],
            "image": image_name,
            "mask": mask_name,
        })

    assignments = {
        "train": [f"mid_{i:04d}" for i in range(len(cases))],
        "val": [f"mid_{i:04d}" for i in range(len(cases))],
    }
    (target / "splits_final.json").write_text(json.dumps([assignments], indent=2) + "\n")
    dataset_json = {
        "channel_names": {"0": "R", "1": "G", "2": "B"},
        "labels": spec["labels"],
        "numTraining": len(cases),
        "file_ending": ".png",
        "overwrite_image_reader_writer": "NaturalImage2DIO",
    }
    (target / "dataset.json").write_text(json.dumps(dataset_json, indent=2) + "\n")

    manifest_path = RECORD_ROOT / f"{spec['dataset_name']}_manifest.csv"
    with manifest_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["case_key", "image", "mask"])
        writer.writeheader()
    writer.writerows(rows)
    record = {
        "dataset_id": spec["dataset_id"],
        "dataset_name": spec["dataset_name"],
        "source_dataset": str(SOURCE),
        "raw_dataset": str(target),
        "mapping": {str(k): v for k, v in spec["mapping"].items()},
        "labels": spec["labels"],
        "n_cases": len(cases),
        "image_copy_sha256_matches": True,
        "source_mask_pixels": {str(k): v for k, v in sorted(source_pixels.items())},
        "derived_mask_pixels": {str(k): v for k, v in sorted(output_pixels.items())},
        "id8_merged_into_thorax": True,
        "has_ignore_label": False,
        "hashes": source_hashes,
    }
    (RECORD_ROOT / f"{spec['dataset_name']}_build_record.json").write_text(
        json.dumps(record, indent=2) + "\n")
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["B", "C", "both"], default="both")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    cases = source_cases()
    keys = list(VARIANTS) if args.variant == "both" else [args.variant]
    records = {}
    for key in keys:
        records[key] = build_variant(key, cases, force=args.force)
        print(f"{key}: {records[key]['n_cases']} cases -> {records[key]['raw_dataset']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

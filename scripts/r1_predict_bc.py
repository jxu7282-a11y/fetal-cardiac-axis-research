#!/usr/bin/env python3
"""R1 external inference with the frozen E3 evaluation protocol.

  * multicenter + prospective: fixed five-fold ensemble over imagesTs
  * checkpoint_best.pth only, mirroring E3 external inference
  * TTA disabled (mirroring_rules = [])
  * retrospective OOF is NOT inferred here: E3 protocol evaluates the
    validation masks written by each fold at epoch 300
  * all outputs under local/r1_selective_supervision/evaluation/<variant>/
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.paths import nnUNet_preprocessed, nnUNet_results
from nnunetv2.utilities.dataset_name_id_conversion import maybe_convert_to_dataset_name

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

DATASET = "Dataset501_EarlyRetroCardiac"
TRAINER = "nnUNetTrainer_R1EncoderOnly"
CONFIG = "2d"


def variant_root(variant: str) -> Path:
    return ROOT / "local/r1_selective_supervision" / f"results_early_{variant}" / DATASET / f"{TRAINER}__nnUNetPlans__{CONFIG}"


def build_predictor(variant: str, fold: int, device: torch.device) -> nnUNetPredictor:
    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=False,
        perform_everything_on_device=True,
        device=device,
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=False,
    )
    predictor.initialize_from_trained_model_folder(
        str(variant_root(variant)),
        use_folds=(fold,),
        checkpoint_name="checkpoint_best.pth",
    )
    assert predictor.use_mirroring is False
    return predictor


def predict_external(variant: str, device: torch.device, overwrite: bool) -> dict:
    out = ROOT / "local/r1_selective_supervision/evaluation" / variant / "external_ensemble"
    out.mkdir(parents=True, exist_ok=True)
    images_ts = ROOT / "local/nnunet_raw" / DATASET / "imagesTs"
    existing = sorted(out.glob("*.png"))
    if len(existing) == 853 and not overwrite:
        print(f"[{variant}] external ensemble already complete: 853", flush=True)
        return {"external": len(existing), "reused": True}
    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=False,
        perform_everything_on_device=True,
        device=device,
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=False,
    )
    predictor.initialize_from_trained_model_folder(
        str(variant_root(variant)), use_folds=(0, 1, 2, 3, 4),
        checkpoint_name="checkpoint_best.pth",
    )
    predictor.predict_from_files(
        str(images_ts), str(out), save_probabilities=False, overwrite=True,
        num_processes_preprocessing=4, num_processes_segmentation_export=4,
    )
    files = sorted(out.glob("*.png"))
    if len(files) != 853:
        raise RuntimeError(f"external prediction count {len(files)} != 853")
    print(f"[{variant}] external ensemble complete: 853", flush=True)
    return {"external": len(files), "reused": False}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", choices=["B", "C"])
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--smoke-image", help="predict one image to a temporary folder and exit")
    args = ap.parse_args()
    os.environ.setdefault("nnUNet_raw", str(ROOT / "local/nnunet_raw"))
    os.environ.setdefault("nnUNet_preprocessed", str(ROOT / "local/nnunet_preprocessed"))
    os.environ.setdefault("nnUNet_results", str(ROOT / "local/r1_selective_supervision" / f"results_early_{args.variant}"))
    os.environ.setdefault("nnUNet_extTrainer", str(ROOT / "src/nnunet_ext"))
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "local/r1_selective_supervision/mplcache"))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.smoke_image:
        predictor = build_predictor(args.variant, 0, device)
        out = ROOT / "local/r1_selective_supervision/evaluation" / args.variant / "smoke"
        predictor.predict_from_files(
            [[args.smoke_image]], str(out), save_probabilities=False, overwrite=True,
            num_processes_preprocessing=1, num_processes_segmentation_export=1,
        )
        written = sorted(out.glob("*.png"))
        print(json.dumps({"smoke_outputs": [str(p) for p in written]}, indent=2))
        return 0
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    result = {"variant": args.variant, "started_at": started, "device": str(device)}
    result.update(predict_external(args.variant, device, args.overwrite))
    result["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    status = ROOT / "local/r1_selective_supervision/evaluation" / args.variant / "inference_status.json"
    status.parent.mkdir(parents=True, exist_ok=True)
    status.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

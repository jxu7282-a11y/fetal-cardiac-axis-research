"""CPU-only preflight for the Fold-1 controlled transfer ablation."""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import io
import json
import os
from pathlib import Path

import pandas as pd
import torch

from .config import (
    ARM_SPECS,
    E0R_FOLD1_BEST_REL,
    E0R_FOLD1_BEST_SHA256,
    E0R_INIT_CONTENT_SHA256,
    E0R_INIT_REL,
    E0R_INIT_SHA256,
    FOLD,
    LEGACY_HET_MERGED_SOURCE,
    LEGACY_SELL_FOLD1_BEST_REL,
    LEGACY_SELL_FOLD1_BEST_SHA256,
    RESULTS_ROOT_REL,
    ROOT,
    SOURCE_SPECS,
    STAGE1_ARMS,
    STAGE3_STATUS,
    arm_result_fold_dir,
    resolve,
    source_path,
)

# Set nnU-Net path variables before importing nnU-Net modules.  They are read
# at import time by nnunetv2.paths.
os.environ.setdefault("nnUNet_raw", str(resolve("local/nnunet_raw")))
os.environ.setdefault(
    "nnUNet_preprocessed", str(resolve("local/nnunet_preprocessed")))
os.environ.setdefault("nnUNet_results", str(resolve(RESULTS_ROOT_REL)))

from experiments.SEL_ENC.init_snapshot import build_network  # noqa: E402
from experiments.SEL_ENC.stage_transfer import (  # noqa: E402
    load_network_weights,
    transfer_encoder_stages,
)
from nnunetv2.utilities.label_handling.label_handling import (  # noqa: E402
    determine_num_input_channels,
)
from nnunetv2.utilities.plans_handling.plans_handler import (  # noqa: E402
    PlansManager,
)

__all__ = ["run_preflight"]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def content_sha256(weights: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key, value in weights.items():
        digest.update(key.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def unique_weights(weights: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        key: value for key, value in weights.items()
        if not key.startswith("decoder.encoder.") and "all_modules" not in key
    }


def _stage_of_key(key: str) -> int | None:
    for prefix in ("encoder.stages.", "decoder.encoder.stages."):
        if key.startswith(prefix):
            head = key[len(prefix):].split(".", 1)[0]
            if head.isdigit():
                return int(head)
    return None


def _build_network():
    dataset_dir = resolve("local/nnunet_preprocessed/Dataset501_EarlyRetroCardiac")
    plans = json.loads((dataset_dir / "nnUNetPlans.json").read_text(encoding="utf-8"))
    dataset_json = json.loads((dataset_dir / "dataset.json").read_text(encoding="utf-8"))
    plans_manager = PlansManager(plans)
    config_manager = plans_manager.get_configuration("2d")
    num_input_channels = determine_num_input_channels(
        plans_manager, config_manager, dataset_json)
    label_manager = plans_manager.get_label_manager(dataset_json)
    return build_network(
        plans_manager, config_manager, num_input_channels,
        int(label_manager.num_segmentation_heads), True)


def verify_fold_isolation() -> dict:
    fold_path = resolve("local/phase0/fold_v2.csv")
    splits_path = resolve(
        "local/nnunet_preprocessed/Dataset501_EarlyRetroCardiac/splits_final.json")
    case_map_path = resolve("local/phase0/nnunet_case_map.csv")
    folds = pd.read_csv(fold_path, dtype={"uid": str})
    case_map = pd.read_csv(case_map_path, dtype={"uid": str, "nnunet_key": str})
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    split = splits[FOLD]
    val_uids = set(
        case_map.loc[case_map.nnunet_key.isin(split["val"]), "uid"])
    train_uids = set(
        case_map.loc[case_map.nnunet_key.isin(split["train"]), "uid"])
    expected_val = set(folds.loc[folds.fold.eq(FOLD), "uid"])
    expected_train = set(
        folds.loc[folds.fold.ne(FOLD) & folds.cohort.eq("retrospective"), "uid"])
    if val_uids != expected_val or train_uids != expected_train:
        raise RuntimeError("Fold-1 split does not match local/phase0/fold_v2.csv")
    if val_uids & train_uids:
        raise RuntimeError("Fold-1 train/validation overlap")
    if len(val_uids) != 124 or len(train_uids) != 497:
        raise RuntimeError(
            f"unexpected Fold-1 counts: train={len(train_uids)} val={len(val_uids)}")
    if int(folds.cohort.eq("multicenter").sum()) != 442:
        raise RuntimeError("unexpected Multicenter count")
    if int(folds.cohort.eq("prospective").sum()) != 411:
        raise RuntimeError("unexpected Prospective count")
    return {
        "fold": FOLD,
        "train": len(train_uids),
        "val": len(val_uids),
        "retrospective_total": len(val_uids) + len(train_uids),
        "external": 853,
        "split_matches_fold_v2": True,
        "no_train_val_overlap": True,
    }


def verify_baselines_and_no_duplicate() -> dict:
    e0_path = resolve(E0R_FOLD1_BEST_REL)
    legacy_path = resolve(LEGACY_SELL_FOLD1_BEST_REL)
    if file_sha256(e0_path) != E0R_FOLD1_BEST_SHA256:
        raise RuntimeError("E0-R Fold-1 baseline checkpoint SHA256 mismatch")
    if file_sha256(legacy_path) != LEGACY_SELL_FOLD1_BEST_SHA256:
        raise RuntimeError("legacy SEL-L Fold-1 checkpoint SHA256 mismatch")
    conflicts = []
    for arm_id in ARM_SPECS:
        fold_dir = arm_result_fold_dir(arm_id)
        for name in ("checkpoint_best.pth", "checkpoint_final.pth"):
            if (fold_dir / name).exists():
                conflicts.append(str(fold_dir / name))
    if conflicts:
        raise RuntimeError(f"refusing duplicate Fold-1 runs: {conflicts}")
    return {
        "e0r_fold1_best_exists": True,
        "legacy_sell_fold1_best_exists": True,
        "planned_arm_fold1_checkpoints_absent": True,
    }


def verify_legacy_source_compatibility() -> dict:
    path = resolve(LEGACY_HET_MERGED_SOURCE["relative_path"])
    if file_sha256(path) != LEGACY_HET_MERGED_SOURCE["sha256"]:
        raise RuntimeError("legacy HET-Merged source SHA256 mismatch")
    return {
        "key": LEGACY_HET_MERGED_SOURCE["key"],
        "sha256": LEGACY_HET_MERGED_SOURCE["sha256"],
        "used_as_training_arm": False,
    }


def audit_legacy_source_relationship() -> dict:
    """Quantify that W010 and the legacy SEL-L source are independent runs."""
    w010 = unique_weights(load_network_weights(str(source_path("W010"))))
    legacy = unique_weights(load_network_weights(
        str(resolve(LEGACY_HET_MERGED_SOURCE["relative_path"]))))
    stages = {}
    for stage in range(8):
        prefix = f"encoder.stages.{stage}."
        keys = sorted(key for key in w010 if key.startswith(prefix))
        if keys != sorted(key for key in legacy if key.startswith(prefix)):
            raise RuntimeError(f"legacy source stage-{stage} keys differ from W010")
        x = torch.cat([w010[key].float().flatten() for key in keys])
        y = torch.cat([legacy[key].float().flatten() for key in keys])
        diff = y - x
        stages[str(stage)] = {
            "relative_l2_legacy_vs_w010": float(
                torch.linalg.vector_norm(diff)
                / (torch.linalg.vector_norm(x) + 1e-12)),
            "cosine_legacy_vs_w010": float(
                torch.nn.functional.cosine_similarity(x, y, dim=0)),
        }
    rels = [value["relative_l2_legacy_vs_w010"] for value in stages.values()]
    coss = [value["cosine_legacy_vs_w010"] for value in stages.values()]
    return {
        "legacy_key": LEGACY_HET_MERGED_SOURCE["key"],
        "w010_key": "W010",
        "same_source_checkpoint": False,
        "relative_l2_range": [min(rels), max(rels)],
        "cosine_range": [min(coss), max(coss)],
        "stages": stages,
    }


def verify_trainer_wiring(expected_content: dict[str, str]) -> dict:
    """Run the real trainer initialize() path on CPU for every arm."""
    from experiments.SEL_L_STAGEWISE_TRANSFER_ABLATION_V1.trainer import (
        TRAINER_REGISTRY,
    )

    os.environ["SEL_E0R_INIT"] = str(resolve(E0R_INIT_REL))
    dataset_json = json.loads(
        resolve("local/nnunet_preprocessed/Dataset501_EarlyRetroCardiac/dataset.json")
        .read_text(encoding="utf-8"))
    plans = json.loads(
        resolve("local/nnunet_preprocessed/Dataset501_EarlyRetroCardiac/nnUNetPlans.json")
        .read_text(encoding="utf-8"))
    plans["continue_training"] = False
    result = {}
    for arm_id, expected_digest in expected_content.items():
        cls = TRAINER_REGISTRY[arm_id]
        trainer = cls(dict(plans), "2d", FOLD, dataset_json,
                      device=torch.device("cpu"))
        with contextlib.redirect_stdout(io.StringIO()):
            trainer.initialize()
        net = trainer.network
        state = net.state_dict()
        digest = content_sha256(state)
        if digest != expected_digest:
            raise RuntimeError(f"trainer wiring content mismatch: {arm_id}")
        if hasattr(net, "side_head") or any(
                key.startswith("side_head.") for key in state):
            raise RuntimeError(f"Side Head present after trainer init: {arm_id}")
        result[arm_id] = {
            "state_dict_entries": len(state),
            "unique_params": int(sum(
                value.numel() for key, value in unique_weights(state).items())),
            "content_sha256": digest,
            "matches_preflight_network": True,
        }
        del trainer, net, state
        gc.collect()
    return result


def _forward_backward_check(model: torch.nn.Module, size: int) -> dict:
    torch.manual_seed(0)
    x = torch.randn(1, 3, size, size)
    model.train()
    outputs = model(x)
    tensors = outputs if isinstance(outputs, (list, tuple)) else [outputs]
    loss = sum(tensor.float().pow(2).mean() for tensor in tensors)
    loss.backward()
    finite = True
    nonzero = 0
    total = 0
    for param in model.parameters():
        if param.grad is None:
            continue
        total += 1
        if not torch.isfinite(param.grad).all():
            finite = False
        if torch.any(param.grad != 0):
            nonzero += 1
    if not finite or nonzero == 0:
        raise RuntimeError("forward/backward preflight produced invalid gradients")
    return {
        "input_shape": [1, 3, size, size],
        "output_tensors": len(tensors),
        "loss": float(loss.detach()),
        "grads_finite": finite,
        "grad_tensors_total": total,
        "grad_tensors_nonzero": nonzero,
    }


def run_preflight(size: int = 256, run_backward: bool = True,
                  scope: str = "all") -> dict:
    if run_backward and size < 256:
        raise RuntimeError("training-mode forward/backward requires size >= 256")
    if scope not in ("all", "stage1"):
        raise RuntimeError(f"unsupported preflight scope: {scope}")
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    init_path = resolve(E0R_INIT_REL)
    if file_sha256(init_path) != E0R_INIT_SHA256:
        raise RuntimeError("E0-R initialization file SHA256 mismatch")
    payload = torch.load(init_path, map_location="cpu", weights_only=False)
    if payload.get("format") != "sel_enc_f0_init_v1" or payload.get("arm") != "E0R":
        raise RuntimeError("unexpected E0-R initialization payload")
    e0r = payload["network_weights"]
    if content_sha256(e0r) != E0R_INIT_CONTENT_SHA256:
        raise RuntimeError("E0-R initialization content SHA256 mismatch")
    e0r_unique = unique_weights(e0r)
    e0r_total_params = int(sum(value.numel() for value in e0r_unique.values()))
    e0r_encoder_params = int(sum(
        value.numel() for key, value in e0r_unique.items()
        if key.startswith("encoder.stages.")))

    source_audits = {}
    for key, spec in SOURCE_SPECS.items():
        path = source_path(key)
        if file_sha256(path) != spec.sha256:
            raise RuntimeError(f"source SHA256 mismatch: {key}")
        source_audits[key] = {
            "sha256": spec.sha256,
            "side_weight": spec.side_weight,
            "path": str(spec.relative_path),
        }

    selected_arm_ids = (
        tuple(ARM_SPECS) if scope == "all" else STAGE1_ARMS)
    arms = {}
    for arm_id in selected_arm_ids:
        spec = ARM_SPECS[arm_id]
        source = load_network_weights(str(source_path(spec.source_key)))
        model = _build_network()
        model.load_state_dict(e0r, strict=True)
        audit = transfer_encoder_stages(model, source, spec.stage_indices)
        final_weights = model.state_dict()
        if any(key.startswith("side_head.") for key in final_weights):
            raise RuntimeError("Side Head leaked into early network")

        selected = set(spec.stage_indices)
        for key, value in final_weights.items():
            stage = _stage_of_key(key)
            if stage is not None and stage in selected:
                if key not in source or not torch.equal(value, source[key].float()):
                    raise RuntimeError(f"transferred stage mismatch: {arm_id} {key}")
            elif not torch.equal(value, e0r[key]):
                raise RuntimeError(f"non-transferred tensor changed: {arm_id} {key}")

        final_unique = unique_weights(final_weights)
        stage_params = {}
        for stage in range(8):
            stage_params[str(stage)] = int(sum(
                value.numel() for key, value in final_unique.items()
                if key.startswith(f"encoder.stages.{stage}.")))
        transferred_params = int(sum(
            stage_params[str(stage)] for stage in spec.stage_indices))
        arm_result = {
            "arm_id": arm_id,
            "trainer_class": spec.trainer_class,
            "source_key": spec.source_key,
            "side_weight": SOURCE_SPECS[spec.source_key].side_weight,
            "stage_indices": list(spec.stage_indices),
            "ablations": list(spec.ablations),
            "transferred_params": transferred_params,
            "encoder_params": e0r_encoder_params,
            "full_unique_params": e0r_total_params,
            "transferred_pct_encoder": 100.0 * transferred_params / e0r_encoder_params,
            "transferred_pct_full": 100.0 * transferred_params / e0r_total_params,
            "content_sha256": content_sha256(final_weights),
            "side_head_absent": True,
            "e0r_non_transferred_exact": True,
            "source_selected_exact": True,
            "stage_params": stage_params,
            "transfer_audit": audit,
        }
        if run_backward:
            arm_result["forward_backward"] = _forward_backward_check(model, size)
        arms[arm_id] = arm_result
        del model, source, final_weights
        gc.collect()

    report = {
        "status": "PASS",
        "scope": scope,
        "gates": {
            "stage1_stagewise": {
                "status": "PREPARED_NOT_STARTED",
                "arms": list(STAGE1_ARMS),
                "reused_baseline": "E0R_FOLD1",
            },
            "stage2_sideloss": {
                "status": "LOCKED_WAITING_STAGE1",
                "new_training_arms": ["W000_S02", "W005_S02", "W020_S02"],
                "reused_arm": "W010_S02",
            },
            "stage3_sidehead": {"status": STAGE3_STATUS},
        },
        "fold_isolation": verify_fold_isolation(),
        "baselines_and_dedup": verify_baselines_and_no_duplicate(),
        "e0r_init": {
            "path": str(E0R_INIT_REL),
            "file_sha256": E0R_INIT_SHA256,
            "content_sha256": E0R_INIT_CONTENT_SHA256,
            "unique_params": e0r_total_params,
            "encoder_params": e0r_encoder_params,
        },
        "sources": source_audits,
        "legacy_source_audit": verify_legacy_source_compatibility(),
        "legacy_source_relationship": audit_legacy_source_relationship(),
        "arms": arms,
    }
    report["trainer_wiring"] = verify_trainer_wiring({
        arm_id: item["content_sha256"] for arm_id, item in arms.items()
    })
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--skip-backward", action="store_true")
    parser.add_argument("--scope", choices=("all", "stage1"), default="all")
    parser.add_argument(
        "--out",
        default=None,
    )
    args = parser.parse_args()
    if args.out is None:
        filename = ("preflight.json" if args.scope == "all"
                    else "stage1_reverify.json")
        args.out = str(resolve(
            "local/sel_l_stagewise_transfer_ablation_v1/cpu_preflight"
        ) / filename)
    report = run_preflight(args.size, not args.skip_backward, args.scope)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "scope": report["scope"],
        "gates": report["gates"],
        "fold_isolation": report["fold_isolation"],
        "arms": {
            arm: {
                "stages": item["stage_indices"],
                "source": item["source_key"],
                "transferred_params": item["transferred_params"],
                "pct_encoder": round(item["transferred_pct_encoder"], 3),
                "pct_full": round(item["transferred_pct_full"], 3),
                "forward_backward": item.get("forward_backward"),
            }
            for arm, item in report["arms"].items()
        },
        "out": str(out_path),
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Fast CPU preflight for the HET-Merged SideHead architecture ablation."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("nnUNet_preprocessed", str(ROOT / "local/mid_pretraining/preprocessed"))
os.environ.setdefault("nnUNet_results", str(ROOT / "local/het_merged_sidehead_arch_v1/preflight_results"))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/het_arch_mplcache")
os.makedirs("/tmp/het_arch_mplcache", exist_ok=True)

from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels  # noqa: E402
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager  # noqa: E402

from experiments.HET_MERGED_SIDEHEAD_ARCH_V1.config import (  # noqa: E402
    EARLY_DATASET,
    INIT_SHA256,
    INIT_SNAPSHOT,
    MID_DATASET,
    MID_PLANS,
    SIDE_WEIGHT,
    TRANSFER_STAGES,
)
from experiments.HET_MERGED_SIDEHEAD_ARCH_V1.side_heads import decoder_stage_channels  # noqa: E402
from experiments.HET_MERGED_SIDEHEAD_ARCH_V1.trainer import (  # noqa: E402
    nnUNetTrainer_HETArchSideMultiScale,
    nnUNetTrainer_HETArchSideSpatial,
)
from experiments.HET_PSM.mid_trainer import nnUNetTrainer_HETPSMMid  # noqa: E402
from experiments.HET_PSM.side_membership import masked_side_bce  # noqa: E402

OUT = ROOT / "local/het_merged_sidehead_arch_v1/preflight.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_plans(dataset_dir: Path, plans_name: str):
    plans = json.loads((dataset_dir / f"{plans_name}.json").read_text())
    plans["continue_training"] = False
    dataset_json = json.loads((dataset_dir / "dataset.json").read_text())
    plans_manager = PlansManager(plans)
    configuration_manager = plans_manager.get_configuration("2d")
    num_input = determine_num_input_channels(plans_manager, configuration_manager, dataset_json)
    label_manager = plans_manager.get_label_manager(dataset_json)
    return plans_manager, configuration_manager, num_input, label_manager, dataset_json


def main() -> int:
    torch.manual_seed(0)
    report: dict = {}

    mid_dir = ROOT / "local/mid_pretraining/preprocessed" / MID_DATASET
    pm, cm, n_in, lm, dj = _load_plans(mid_dir, MID_PLANS)
    report["mid_dataset_cases"] = int(dj.get("numTraining", -1))
    report["mid_labels"] = dj.get("labels")

    baseline = nnUNetTrainer_HETPSMMid.build_network_architecture(
        pm, cm, n_in, lm.num_segmentation_heads, True)
    report["baseline_params"] = int(sum(p.numel() for p in baseline.parameters()))
    report["baseline_side_head_params"] = int(
        sum(p.numel() for p in baseline.side_head.parameters()))
    base_keys = set(baseline.state_dict())
    decoder_channels = decoder_stage_channels(baseline.decoder)
    report["decoder_stage_channels"] = {str(k): int(v) for k, v in decoder_channels.items()}

    models = {}
    for label, trainer in (
        ("spatial", nnUNetTrainer_HETArchSideSpatial),
        ("multiscale", nnUNetTrainer_HETArchSideMultiScale),
    ):
        net = trainer.build_network_architecture(pm, cm, n_in, lm.num_segmentation_heads, True)
        keys = set(net.state_dict())
        backbone_equal = {k for k in keys if not k.startswith("side_head.")} == {
            k for k in base_keys if not k.startswith("side_head.")}
        side_params = int(sum(p.numel() for p in net.side_head.parameters()))
        models[label] = net
        report[label] = {
            "total_params": int(sum(p.numel() for p in net.parameters())),
            "side_head_params": side_params,
            "side_head_kind": net.side_head_kind,
            "encoder_decoder_keys_equal_to_baseline": bool(backbone_equal),
            "required_stages": list(net.side_head.required_stages),
        }

    # Determinism of the side-head initialisation.
    again = nnUNetTrainer_HETArchSideSpatial.build_network_architecture(
        pm, cm, n_in, lm.num_segmentation_heads, True)
    same = all(
        torch.equal(a, b) for a, b in zip(
            models["spatial"].side_head.state_dict().values(),
            again.side_head.state_dict().values()))
    report["spatial_side_head_init_deterministic"] = bool(same)

    # Snapshot compatibility: every non-side_head snapshot key must exist.
    payload = torch.load(INIT_SNAPSHOT, map_location="cpu", weights_only=False)
    report["init_snapshot_sha_ok"] = bool(_sha256(INIT_SNAPSHOT) == INIT_SHA256)
    snap_keys = set(payload["network_weights"])
    for label, net in models.items():
        cur = set(net.state_dict())
        report[f"{label}_snapshot_backbone_match"] = bool(
            {k for k in snap_keys if not k.startswith("side_head.")}
            == {k for k in cur if not k.startswith("side_head.")})

    # Forward / backward smoke at 128x128 with deep supervision.
    x = torch.randn(1, n_in, 256, 256)
    target = torch.randint(0, 9, (1, 1, 256, 256))
    for label, net in models.items():
        net.train()
        seg, side = net.forward_with_side(x)
        seg_plain = net(x)
        side_loss, stats = masked_side_bce(side, target)
        seg_loss = sum(o.float().mean() for o in (seg if isinstance(seg, list) else [seg]))
        loss = seg_loss + SIDE_WEIGHT * side_loss
        loss.backward()
        grad_ok = all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in net.side_head.parameters())
        enc_grad = any(
            p.grad is not None and torch.isfinite(p.grad).all()
            for n, p in net.named_parameters() if n.startswith("encoder."))
        report[label].update({
            "side_logits_shape": list(side.shape),
            "seg_output_matches_plain_forward": bool(
                torch.allclose(
                    (seg[0] if isinstance(seg, list) else seg),
                    (seg_plain[0] if isinstance(seg_plain, list) else seg_plain))),
            "side_loss_finite": bool(torch.isfinite(side_loss)),
            "side_valid_cases": int(stats["valid_cases"]),
            "side_head_grad_ok": bool(grad_ok),
            "encoder_grad_ok": bool(enc_grad),
        })
        net.zero_grad(set_to_none=True)

    # Stage 0-2 transfer sanity on the existing W010 checkpoint.
    from experiments.SEL_ENC.stage_transfer import load_network_weights, transfer_encoder_stages

    e0_dir = ROOT / "local/nnunet_preprocessed" / EARLY_DATASET
    epm, ecm, en_in, elm, edj = _load_plans(e0_dir, "nnUNetPlans")
    early = nnUNetTrainer_HETArchSideSpatial.build_network_architecture  # placeholder to avoid unused
    from experiments.HET_PSM.early_trainer import nnUNetTrainer_HETPSMEarly
    early_net = nnUNetTrainer_HETPSMEarly.build_network_architecture(
        epm, ecm, en_in, elm.num_segmentation_heads, True)
    report["early_network_has_side_head"] = bool(hasattr(early_net, "side_head"))
    report["early_num_classes"] = int(elm.num_segmentation_heads)
    w010 = ROOT / "local/het_merged_sideloss_sensitivity/results_nnunet" / MID_DATASET / (
        "nnUNetTrainer_HETMergedSideW010__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth")
    source = load_network_weights(str(w010))
    audit = transfer_encoder_stages(early_net, source, TRANSFER_STAGES)
    report["stage_transfer_w010_audit"] = {
        "transferred_parameters": int(audit["transferred_parameters"]),
        "stages": list(TRANSFER_STAGES),
        "early_keys_with_side_head": int(sum(1 for k in early_net.state_dict() if k.startswith("side_head."))),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    ok = (
        report["spatial"]["encoder_decoder_keys_equal_to_baseline"]
        and report["multiscale"]["encoder_decoder_keys_equal_to_baseline"]
        and report["spatial_side_head_init_deterministic"]
        and report["init_snapshot_sha_ok"]
        and report["spatial_snapshot_backbone_match"]
        and report["multiscale_snapshot_backbone_match"]
        and report["spatial"]["side_head_grad_ok"]
        and report["multiscale"]["side_head_grad_ok"]
        and report["spatial"]["seg_output_matches_plain_forward"]
        and report["multiscale"]["seg_output_matches_plain_forward"]
        and not report["early_network_has_side_head"]
    )
    print("PREFLIGHT_OK" if ok else "PREFLIGHT_FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

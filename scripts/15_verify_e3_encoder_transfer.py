"""Offline (CPU) verification of the E3 encoder-only transfer.

Builds the real E0 network from nnUNetPlans, loads the real mid-trimester
checkpoint, runs `transfer_encoder_weights` and asserts:

  * every encoder tensor equals the mid-trimester checkpoint (128 state_dict
    keys / 64 unique parameter objects);
  * decoder.encoder.* aliases reflect the same values;
  * every decoder tensor (incl. transpconvs) and every seg_layers tensor is
    byte-identical to its fresh random initialisation and therefore differs
    from the mid-trimester checkpoint.

Does not train, does not touch the GPU, does not write into E0/E2 directories.
Writes a JSON report to local/e3_encoder_only_transfer/encoder_transfer_cpu_check.json
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans

from nnunet_ext.nnUNetTrainer_E3EncoderOnly import (
    load_network_weights, transfer_encoder_weights, unwrap_network,
)

DATASET = "Dataset501_EarlyRetroCardiac"
PREP = os.path.join(ROOT, "local", "nnunet_preprocessed", DATASET)
MID = os.path.join(ROOT, "local", "mid_pretraining", "results", "checkpoint_final.pth")
OUT_DIR = os.path.join(ROOT, "local", "e3_encoder_only_transfer")
MID_SHA256 = "df94a1d9aac1557a50d63856d684ef236508b45731dbcfd3479c85493314cd9f"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    torch.manual_seed(0)
    plans = json.load(open(os.path.join(PREP, "nnUNetPlans.json")))
    dataset_json = json.load(open(os.path.join(PREP, "dataset.json")))
    pm = PlansManager(plans)
    cm = pm.get_configuration("2d")

    print(f"dataset={DATASET} configuration=2d")
    print(f"patch_size={cm.patch_size} batch_size={cm.batch_size}")
    print(f"architecture={cm.network_arch_class_name} stages={cm.network_arch_init_kwargs.get('n_stages')}")

    mid_sha = sha256_file(MID)
    print(f"mid checkpoint sha256={mid_sha}")
    if mid_sha != MID_SHA256:
        raise SystemExit("mid checkpoint SHA256 mismatch -- refusing to continue")

    mid = load_network_weights(MID)
    print(f"mid state_dict keys={len(mid)}")

    net = get_network_from_plans(
        cm.network_arch_class_name,
        cm.network_arch_init_kwargs,
        cm.network_arch_init_kwargs_req_import,
        3,
        7,
        allow_init=True,
        deep_supervision=True,
    )
    net = unwrap_network(net)

    # --- pre-transfer snapshot ------------------------------------------------
    fresh = {k: v.detach().clone() for k, v in net.state_dict().items()}
    print(f"state_dict entries={len(fresh)}")

    sd_keys = list(fresh.keys())
    print(f"state_dict entries={len(sd_keys)} "
          f"(encoder.*={sum(k.startswith('encoder.') for k in sd_keys)}, "
          f"decoder.encoder.*={sum(k.startswith('decoder.encoder.') for k in sd_keys)})")

    audit = transfer_encoder_weights(net, mid)
    after = net.state_dict()

    failures = []
    enc_sd = [k for k in after if k.startswith("encoder.") or k.startswith("decoder.encoder.")]
    dec_sd = [k for k in after if k not in set(enc_sd)]

    enc_all_mid = all(torch.equal(after[k], mid[k]) for k in enc_sd)
    if not enc_all_mid:
        failures.append("encoder state_dict entries != mid checkpoint")

    missing_enc = [k for k in enc_sd if k not in mid]
    if missing_enc:
        failures.append(f"encoder keys absent from mid checkpoint: {missing_enc[:5]}")

    uniq_enc = {id(p) for n, p in net.named_parameters()
                if n.startswith("encoder.") or n.startswith("decoder.encoder.")}

    dec_unchanged = all(torch.equal(fresh[k], after[k]) for k in dec_sd)
    if not dec_unchanged:
        failures.append("decoder/seg entries changed during transfer")

    dec_equal_mid = [k for k in dec_sd
                     if k in mid and tuple(mid[k].shape) == tuple(after[k].shape)
                     and torch.equal(after[k], mid[k].to(torch.float32))]
    if dec_equal_mid:
        failures.append(f"decoder entries still equal to mid: {dec_equal_mid[:5]}")

    seg_names = sorted(k for k in dec_sd if k.startswith("decoder.seg_layers."))
    transp_names = sorted(k for k in dec_sd if "transpconvs" in k)
    if not seg_names or not transp_names:
        failures.append("could not locate seg_layers / transpconvs for the guard")

    mid_enc_extras = sorted(k for k in mid
                            if (k.startswith("encoder.") or k.startswith("decoder.encoder."))
                            and k not in set(enc_sd))

    report = {
        "check": "E3 encoder-only transfer, CPU, real network + real checkpoint",
        "device": "cpu",
        "mid_checkpoint": MID,
        "mid_checkpoint_sha256": mid_sha,
        "mid_checkpoint_sha256_matches_contract": mid_sha == MID_SHA256,
        "network": cm.network_arch_class_name,
        "configuration": "2d",
        "network_parameters_total": sum(p.numel() for p in net.parameters()),
        "encoder_state_dict_entries": len(enc_sd),
        "encoder_unique_parameter_objects": len(uniq_enc),
        "decoder_and_seg_state_dict_entries": len(dec_sd),
        "unique_parameter_objects_total": len({id(p) for _, p in net.named_parameters()}),
        "seg_layer_tensors": len(seg_names),
        "transpconv_tensors": len(transp_names),
        "encoder_tensors_all_equal_mid": enc_all_mid,
        "decoder_and_seg_unchanged_from_fresh_init": dec_unchanged,
        "decoder_entries_equal_to_mid": dec_equal_mid,
        "mid_encoder_entries_not_in_net": mid_enc_extras,
        "transfer_audit": audit,
        "failures": failures,
        "status": "PASS" if not failures else "FAIL",
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "encoder_transfer_cpu_check.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    print(f"\nencoder entries equal mid : {enc_all_mid} ({len(enc_sd)} state_dict entries, "
          f"{len(uniq_enc)} unique tensors)")
    print(f"decoder/seg untouched     : {dec_unchanged} ({len(dec_sd)} entries, "
          f"seg_layers={len(seg_names)}, transpconvs={len(transp_names)})")
    print(f"decoder entries == mid    : {len(dec_equal_mid)}")
    print(f"status={report['status']} report={out}")
    if failures:
        for f in failures:
            print("  FAIL:", f)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""End-to-end smoke test of the E3 trainer through the nnU-Net entry points.

Two modes:
  --mode cpu   : build the real trainer via nnU-Net's own trainer lookup, run
                 initialize(), assert the encoder audit file was written and
                 that the weights match the mid-trimester checkpoint.
  --mode gpu   : same, then run a shortened epoch (2 train steps, 1 val step)
                 so dataloading, loss, backprop, validation and checkpointing
                 are exercised on a real GPU. Output goes to a dedicated
                 smoke folder, never to the results_nnunet/<trainer>/fold_X
                 tree used by the real E3 runs.

Never touches E0/E2 data, folds, plans, or results.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import torch

from nnunetv2.run.run_training import get_trainer_from_args

MID = os.path.join(ROOT, "local", "mid_pretraining", "results", "checkpoint_final.pth")
AUDIT = os.path.join(ROOT, "local", "e3_encoder_only_transfer")
SMOKE_OUT = os.path.join(ROOT, "local", "e3_encoder_only_transfer", "smoke")


def build(device: torch.device, run_name: str):
    os.environ["E3_MID_CHECKPOINT"] = MID
    os.environ["E3_AUDIT_DIR"] = AUDIT
    trainer = get_trainer_from_args(
        "Dataset501_EarlyRetroCardiac", "2d", 0, "nnUNetTrainer_E3EncoderOnly",
        "nnUNetPlans", continue_training=False, device=device)
    trainer.output_folder_base = os.path.join(SMOKE_OUT, run_name)
    trainer.output_folder = os.path.join(trainer.output_folder_base, "fold_0")
    os.makedirs(trainer.output_folder, exist_ok=True)
    trainer.initialize()
    return trainer


def check(trainer) -> dict:
    net = trainer.network
    for attr in ("_orig_mod", "module"):
        net = getattr(net, attr, net)
    mid = torch.load(MID, map_location="cpu", weights_only=False)["network_weights"]
    mid = {k.replace("module.", "", 1): v for k, v in mid.items()}
    sd = net.state_dict()
    enc = [k for k in sd if k.startswith("encoder.") or k.startswith("decoder.encoder.")]
    dec = [k for k in sd if k not in set(enc)]
    enc_ok = sum(torch.equal(sd[k].cpu(), mid[k].float()) for k in enc)
    dec_mid = sum(k in mid and tuple(mid[k].shape) == tuple(sd[k].shape)
                  and torch.equal(sd[k].cpu(), mid[k].float()) for k in dec)
    audit_path = os.path.join(AUDIT, "encoder_load_fold_0.json")
    return {
        "device": str(trainer.device),
        "num_epochs": trainer.num_epochs,
        "trainer_class": trainer.__class__.__name__,
        "patch_size": list(trainer.configuration_manager.patch_size),
        "batch_size": trainer.configuration_manager.batch_size,
        "encoder_entries": len(enc),
        "encoder_entries_equal_mid": enc_ok,
        "decoder_entries": len(dec),
        "decoder_entries_equal_mid": dec_mid,
        "audit_written": os.path.isfile(audit_path),
        "audit_path": audit_path,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cpu", "gpu"], required=True)
    ap.add_argument("--run_name", default="fresh_run")
    args = ap.parse_args()
    device = torch.device("cuda" if args.mode == "gpu" else "cpu")
    if args.mode == "gpu":
        print("torch.cuda.device_count()", torch.cuda.device_count(),
              "| device 0 =", torch.cuda.get_device_name(0),
              "| CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"))
    trainer = build(device, args.run_name)
    res = check(trainer)
    ok = (res["encoder_entries_equal_mid"] == res["encoder_entries"]
          and res["decoder_entries_equal_mid"] == 0 and res["audit_written"]
          and res["num_epochs"] == 300)
    print(json.dumps(res, indent=2))
    if not ok:
        print("SMOKE FAIL")
        return 1
    if args.mode == "cpu":
        print("SMOKE PASS (cpu, initialize only)")
        return 0

    trainer.num_epochs = 1
    trainer.num_iterations_per_epoch = 2
    trainer.num_val_iterations_per_epoch = 1
    trainer.on_train_start()
    trainer.on_epoch_start()
    trainer.on_train_epoch_start()
    outputs = [trainer.train_step(next(trainer.dataloader_train)) for _ in range(2)]
    trainer.on_train_epoch_end(outputs)
    with torch.no_grad():
        trainer.on_validation_epoch_start()
        vals = [trainer.validation_step(next(trainer.dataloader_val)) for _ in range(1)]
        trainer.on_validation_epoch_end(vals)
    trainer.on_epoch_end()
    res["smoke_epoch_completed"] = True
    res["checkpoints"] = sorted(f for f in os.listdir(trainer.output_folder) if f.endswith(".pth"))
    print(json.dumps(res, indent=2))
    print("SMOKE PASS (gpu, 1 shortened epoch)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

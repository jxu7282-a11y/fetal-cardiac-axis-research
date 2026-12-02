"""JT-C-SoftCentroid GPU smoke test (2 real updates + 1 early validation).

Exercises the real nnU-Net path for the SoftCentroid arm only:
  get_trainer_from_args -> initialize() [frozen init] -> on_train_start()
  -> 2 x (real batch -> forward -> L_early + 0.1*L_centroid -> step)
  -> 1 x validation epoch (stock early-only, model selection unchanged).

Writes only under local/phase0/jt_smoke_test/JT-C-SoftCentroid/.
"""
from __future__ import annotations

import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
SMOKE_ROOT = os.path.join(ROOT, "local", "phase0", "jt_smoke_test", "JT-C-SoftCentroid")
os.makedirs(SMOKE_ROOT, exist_ok=True)

os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "7"))
os.environ.setdefault("nnUNet_raw", os.path.join(ROOT, "local", "nnunet_raw"))
os.environ.setdefault("nnUNet_preprocessed", os.path.join(ROOT, "local", "nnunet_preprocessed"))
os.environ.setdefault("nnUNet_results", os.path.join(SMOKE_ROOT, "results_nnunet"))
os.environ.setdefault("nnUNet_extTrainer", os.path.join(ROOT, "experiments"))
os.environ.setdefault("nnUNet_compile", "0")
os.environ.setdefault("nnUNet_n_proc_DA", "0")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(ROOT, "local", "mplcache"))
os.environ.setdefault("JT_INIT_CHECKPOINT", os.path.join(
    ROOT, "local", "phase0", "jt_formal_init", "fold_0_init.pth"))
os.environ.setdefault("JT_AUDIT_DIR", os.path.join(SMOKE_ROOT, "audit"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
os.makedirs(os.environ["JT_AUDIT_DIR"], exist_ok=True)
sys.path.insert(0, ROOT)

import torch  # noqa: E402
from nnunetv2.run.run_training import get_trainer_from_args  # noqa: E402

DATASET = "Dataset501_EarlyRetroCardiac"
REPORT = os.path.join(SMOKE_ROOT, "smoke_report.json")


def main() -> int:
    torch.cuda.set_per_process_memory_fraction(0.20, 0)
    device = torch.device("cuda")
    trainer = get_trainer_from_args(DATASET, "2d", 0, "nnUNetTrainer_JTCSoftCentroid",
                                    "nnUNetPlans", continue_training=False, device=device)
    report = {"arm": "JT-C-SoftCentroid", "trainer": trainer.__class__.__name__,
              "lambda_centroid": trainer.lambda_centroid,
              "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
              "gpu": torch.cuda.get_device_name(0)}
    trainer.initialize()
    report["init_audit"] = {k: trainer._jt_audit[k] for k in
                            ("mode", "tensors_loaded", "parameter_digest", "arm")}
    trainer.on_train_start()
    report["trainer_num_epochs"] = trainer.num_epochs
    report["batch_size"] = trainer.batch_size
    report["patch_size"] = list(trainer.configuration_manager.patch_size)

    steps = []
    for i in range(2):
        batch = next(trainer.dataloader_train)
        t0 = time.time()
        out = trainer.train_step(batch)
        torch.cuda.synchronize()
        steps.append({"step": i + 1, "seconds": round(time.time() - t0, 2), **out})
        if i == 0:
            report["loss_centroid_diagnostics"] = trainer._jt_sc_last
        del batch, out
    report["steps"] = steps
    if not all(s["loss_centroid"] >= 0 for s in steps):
        raise RuntimeError(f"negative/NaN centroid loss: {steps}")

    # one real early validation step (stock selection path, unchanged)
    t0 = time.time()
    trainer.set_deep_supervision_enabled(True)
    trainer.network.eval()
    with torch.no_grad():
        vb = next(trainer.dataloader_val)
        vout = trainer.validation_step(vb)
    report["validation_seconds"] = round(time.time() - t0, 2)
    report["validation_loss"] = float(vout["loss"]) if "loss" in vout else None
    report["validation_tp_fp_fn_entries"] = len(vout.get("tp", []))
    report["ok"] = True
    with open(REPORT, "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

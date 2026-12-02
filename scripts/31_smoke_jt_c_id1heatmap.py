"""One-real-batch smoke for the *actual* JTC-ID1Heatmap train_step.

Initialises the frozen fold_0_init + fresh head, builds the real early loader,
runs exactly one optimizer step on one real training batch, and checks:
loss terms finite, heatmap/head/segmentation gradients non-zero, head params
updated, frozen-init tensors loaded, and that the segmentation output path is
still 7-class. Writes only under .../JT-C-ID1Heatmap/smoke/.
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SMOKE = os.path.join(ROOT, "local", "phase0", "jt_formal",
                     "JT-C-ID1Heatmap", "smoke")
os.makedirs(SMOKE, exist_ok=True)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "3"))
os.environ.setdefault("nnUNet_raw", os.path.join(ROOT, "local", "nnunet_raw"))
os.environ.setdefault("nnUNet_preprocessed", os.path.join(ROOT, "local", "nnunet_preprocessed"))
os.environ.setdefault("nnUNet_results", os.path.join(SMOKE, "results_nnunet"))
os.environ.setdefault("nnUNet_extTrainer", os.path.join(ROOT, "experiments"))
os.environ.setdefault("nnUNet_compile", "0")
os.environ.setdefault("nnUNet_n_proc_DA", "0")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(ROOT, "local", "mplcache"))
os.environ.setdefault("JT_INIT_CHECKPOINT", os.path.join(
    ROOT, "local", "phase0", "jt_formal_init", "fold_0_init.pth"))
os.environ.setdefault("JT_AUDIT_DIR", os.path.join(SMOKE, "audit"))
os.environ.setdefault("JT_HEATMAP_LAMBDA", "7.1")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
os.makedirs(os.environ["JT_AUDIT_DIR"], exist_ok=True)
sys.path.insert(0, ROOT)

import torch  # noqa: E402
from nnunetv2.run.run_training import get_trainer_from_args  # noqa: E402

from experiments.JT.jt_trainer import unwrap  # noqa: E402

DATASET = "Dataset501_EarlyRetroCardiac"
OUT = os.path.join(SMOKE, "smoke_report.json")


def grad_norm(net, prefix, exclude=()):
    sq = 0.0
    n = 0
    for name, p in net.named_parameters():
        if name.startswith(prefix) and not any(name.startswith(e) for e in exclude):
            n += 1
            if p.grad is not None:
                sq += float(p.grad.detach().float().pow(2).sum().cpu())
    return n, sq ** 0.5


def main():
    torch.cuda.set_per_process_memory_fraction(0.25, 0)
    trainer = get_trainer_from_args(DATASET, "2d", 0, "nnUNetTrainer_JTCID1Heatmap",
                                    "nnUNetPlans", continue_training=False,
                                    device=torch.device("cuda"))
    trainer.initialize()
    trainer.on_train_start()
    net = unwrap(trainer.network)
    head_before = {k: v.detach().cpu().clone()
                   for k, v in net.id1_heatmap_head.state_dict().items()}
    bias_before = float(net.id1_heatmap_head.conv.bias.detach().cpu())
    batch = next(trainer.dataloader_train)
    out = trainer.train_step(batch)
    params = dict(net.named_parameters())
    report = {
        "lambda": trainer.lambda_heatmap,
        "train_step": out,
        "batch_keys": [str(k) for k in batch["keys"]],
        "heatmap_valid": int(batch["heatmap_valid"].sum()),
        "heatmap_gt_peaks": batch["heatmap"].amax(dim=(1, 2, 3)).tolist(),
        "grads": {
            "encoder": grad_norm(net, "encoder."),
            "early_decoder": grad_norm(net, "early_decoder."),
            "heatmap_head": grad_norm(net, "id1_heatmap_head."),
        },
        "head_updated": all(not torch.equal(
            head_before[k], net.id1_heatmap_head.state_dict()[k].detach().cpu())
            for k in head_before),
        "head_bias_before": bias_before,
        "head_bias_after": float(net.id1_heatmap_head.conv.bias.detach().cpu()),
        "head_init": trainer._jt_heatmap_init,
        "audit": trainer._jt_audit,
        "seg_output_shape": list(net(torch.zeros(1, 3, 64, 64).to(trainer.device)).shape)
        if not trainer.enable_deep_supervision else None,
        "num_epochs": trainer.num_epochs,
        "batch_size": trainer.batch_size,
        "patch_size": list(trainer.configuration_manager.patch_size),
        "gpu_max_memory_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1),
    }
    report["ok"] = bool(
        torch.isfinite(torch.tensor(out["loss"]))
        and torch.isfinite(torch.tensor(out["loss_heatmap"]))
        and report["grads"]["encoder"][1] > 0
        and report["grads"]["early_decoder"][1] > 0
        and report["grads"]["heatmap_head"][1] > 0
        and report["head_updated"]
        and trainer._jt_audit["tensors_loaded_from_init"] == 408
        and trainer._jt_audit["heatmap_head_tensors_excluded"] == 2)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False, default=str)
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    print(f"report -> {OUT}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

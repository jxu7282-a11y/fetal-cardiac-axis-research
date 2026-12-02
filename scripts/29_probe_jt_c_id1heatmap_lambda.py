"""One-batch gradient-scale probe for the fixed heatmap weight lambda.

Reads ONE representative real early-training batch (no validation data, no
search) and measures, separately for L_JTC and L_heatmap:

  * loss values,
  * ||grad|| on the shared parameters (encoder / early-decoder body / seg head),
  * ||grad|| on the new head,
  * the cosine between the two gradients on shared parameters.

Prints a *single fixed* recommendation ``lambda`` that makes the heatmap term's
gradient on shared parameters ~10% of the segmentation term's. This is a scale
diagnostic, not hyper-parameter tuning: no validation case is touched.
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "local", "phase0", "jt_formal", "JT-C-ID1Heatmap", "probe")
os.makedirs(OUT, exist_ok=True)

os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "3"))
os.environ.setdefault("nnUNet_raw", os.path.join(ROOT, "local", "nnunet_raw"))
os.environ.setdefault("nnUNet_preprocessed", os.path.join(ROOT, "local", "nnunet_preprocessed"))
os.environ.setdefault("nnUNet_results", os.path.join(OUT, "results_nnunet"))
os.environ.setdefault("nnUNet_extTrainer", os.path.join(ROOT, "experiments"))
os.environ.setdefault("nnUNet_compile", "0")
os.environ.setdefault("nnUNet_n_proc_DA", "0")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(ROOT, "local", "mplcache"))
os.environ.setdefault("JT_INIT_CHECKPOINT", os.path.join(
    ROOT, "local", "phase0", "jt_formal_init", "fold_0_init.pth"))
os.environ.setdefault("JT_AUDIT_DIR", os.path.join(OUT, "audit"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
os.makedirs(os.environ["JT_AUDIT_DIR"], exist_ok=True)
sys.path.insert(0, ROOT)

import torch  # noqa: E402
from nnunetv2.run.run_training import get_trainer_from_args  # noqa: E402

from experiments.JT.jt_trainer import unwrap  # noqa: E402
from experiments.JT_ID1Heatmap.jt_id1_heatmap import heatmap_mse_loss  # noqa: E402

DATASET = "Dataset501_EarlyRetroCardiac"
REPORT = os.path.join(OUT, "gradient_scale_probe.json")
TARGET_GRAD_RATIO = 0.10


def flat_grad(net, prefixes, exclude=()):
    vec = []
    for n, p in net.named_parameters():
        if any(n.startswith(pre) for pre in prefixes) and p.grad is not None:
            if any(n.startswith(ex) for ex in exclude):
                continue
            vec.append(p.grad.detach().reshape(-1).float())
    return torch.cat(vec) if vec else torch.zeros(0)


def main() -> int:
    torch.cuda.set_per_process_memory_fraction(0.25, 0)
    device = torch.device("cuda")
    trainer = get_trainer_from_args(DATASET, "2d", 0, "nnUNetTrainer_JTCID1Heatmap",
                                    "nnUNetPlans", continue_training=False, device=device)
    trainer.initialize()
    trainer.on_train_start()
    net = unwrap(trainer.network)
    net.train()

    batch = next(trainer.dataloader_train)
    data, target = trainer._to_device(batch)
    heat_gt = batch["heatmap"].to(device).float()
    heat_valid = batch["heatmap_valid"].to(device)
    keys = batch["keys"]

    groups = ["encoder", "early_decoder_non_seg", "early_seg_head", "heatmap_head"]

    def grads():
        return {
            "encoder": flat_grad(net, ["encoder."]),
            "early_decoder_non_seg": flat_grad(net, ["early_decoder."],
                                               exclude=("early_decoder.seg_layers.",)),
            "early_seg_head": flat_grad(net, ["early_decoder.seg_layers."]),
            "heatmap_head": flat_grad(net, ["id1_heatmap_head."]),
        }

    # ---- L_JTC ----
    trainer.optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device.type, enabled=True):
        out, heat = net(data, branch="early", return_heatmap=True)
        l_e = trainer.loss_early(out, target)
    l_e.backward()
    ge = grads()

    # ---- L_heatmap ----
    trainer.optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device.type, enabled=True):
        out2, heat2 = net(data, branch="early", return_heatmap=True)
        l_h = heatmap_mse_loss(heat2, heat_gt, valid=heat_valid)
    l_h.backward()
    gh = grads()

    shared = ("encoder", "early_decoder_non_seg", "early_seg_head")
    norms = {}
    for g in groups:
        ne, nh = float(ge[g].norm()), float(gh[g].norm())
        cos = float("nan")
        if ne > 0 and nh > 0:
            a, b = ge[g], gh[g]
            m = min(a.numel(), b.numel())
            cos = float(torch.nn.functional.cosine_similarity(
                a[:m].unsqueeze(0), b[:m].unsqueeze(0)))
        norms[g] = {"grad_JTC": ne, "grad_heatmap": nh, "cosine": cos,
                    "ratio_heatmap_over_JTC": (nh / ne) if ne > 0 else float("inf")}

    # lambda so that, on SHARED parameters, the heatmap gradient is ~10% of JTC's
    sh_e = sum(norms[g]["grad_JTC"] ** 2 for g in shared) ** 0.5
    sh_h = sum(norms[g]["grad_heatmap"] ** 2 for g in shared) ** 0.5
    lam = TARGET_GRAD_RATIO * sh_e / sh_h if sh_h > 0 else float("nan")

    report = {
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_name": torch.cuda.get_device_name(0),
        "keys": [str(k) for k in keys],
        "batch_size": int(data.shape[0]),
        "patch_size": list(data.shape[-2:]),
        "heatmap_valid": int(heat_valid.sum()),
        "heatmap_gt_peak_per_sample": heat_gt.amax(dim=(1, 2, 3)).tolist(),
        "loss_JTC": float(l_e),
        "loss_heatmap": float(l_h),
        "groups": norms,
        "shared_grad_norm_JTC": sh_e,
        "shared_grad_norm_heatmap": sh_h,
        "target_grad_ratio": TARGET_GRAD_RATIO,
        "recommended_lambda": lam,
        "head_init": trainer._jt_heatmap_init,
        "lambda_used_by_trainer_class": trainer.lambda_heatmap,
        "gpu_max_memory_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1),
    }
    with open(REPORT, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nreport -> {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

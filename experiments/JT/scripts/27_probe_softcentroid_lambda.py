"""GPU probe: compare L_early vs L_centroid gradient scales on ONE real batch.

Purpose: choose a fixed, moderate ``lambda_centroid`` so the centroid term is a
gentle auxiliary signal, not a dominant one.  This is a *scale* diagnostic on a
single representative batch -- NOT a hyper-parameter search over validation.

It builds the real ``nnUNetTrainer_JTCSoftCentroid`` on the frozen
``fold_0_init.pth``, pulls one real early training batch, and measures, on the
shared encoder and the early decoder/head separately:

  * ||grad L_early||_2 and ||grad L_centroid||_2
  * the ratio ||grad L_centroid|| / ||grad L_early||
  * the cosine between the two gradients

Writes only under ``local/phase0/jt_formal/JT-C-SoftCentroid/probe/``.
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
PROBE_ROOT = os.path.join(ROOT, "local", "phase0", "jt_formal",
                          "JT-C-SoftCentroid", "probe")
os.makedirs(PROBE_ROOT, exist_ok=True)

os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "7"))
os.environ.setdefault("nnUNet_raw", os.path.join(ROOT, "local", "nnunet_raw"))
os.environ.setdefault("nnUNet_preprocessed", os.path.join(ROOT, "local", "nnunet_preprocessed"))
os.environ.setdefault("nnUNet_results", os.path.join(PROBE_ROOT, "results_nnunet"))
os.environ.setdefault("nnUNet_extTrainer", os.path.join(ROOT, "experiments"))
os.environ.setdefault("nnUNet_compile", "0")
os.environ.setdefault("nnUNet_n_proc_DA", "0")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(ROOT, "local", "mplcache"))
os.environ.setdefault("JT_INIT_CHECKPOINT", os.path.join(
    ROOT, "local", "phase0", "jt_formal_init", "fold_0_init.pth"))
os.environ.setdefault("JT_AUDIT_DIR", os.path.join(PROBE_ROOT, "audit"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
os.makedirs(os.environ["JT_AUDIT_DIR"], exist_ok=True)
sys.path.insert(0, ROOT)

import torch  # noqa: E402
from nnunetv2.run.run_training import get_trainer_from_args  # noqa: E402

DATASET = "Dataset501_EarlyRetroCardiac"
REPORT = os.path.join(PROBE_ROOT, "gradient_scale_probe.json")


def unwrap(net):
    from torch._dynamo import OptimizedModule
    from torch.nn.parallel import DistributedDataParallel as DDP
    if isinstance(net, DDP):
        net = net.module
    if isinstance(net, OptimizedModule):
        net = net._orig_mod
    return net


def flat_grad(net, prefixes):
    vec = []
    for n, p in net.named_parameters():
        if any(n.startswith(pre) for pre in prefixes) and p.grad is not None:
            vec.append(p.grad.detach().reshape(-1).float())
    if not vec:
        return torch.zeros(0)
    return torch.cat(vec)


def main() -> int:
    torch.cuda.set_per_process_memory_fraction(0.20, 0)
    device = torch.device("cuda")
    trainer = get_trainer_from_args(DATASET, "2d", 0, "nnUNetTrainer_JTCSoftCentroid",
                                    "nnUNetPlans", continue_training=False, device=device)
    trainer.initialize()
    trainer.on_train_start()
    net = unwrap(trainer.network)
    net.train()

    # Disjoint parameter groups (no overlap) so norms are not double counted.
    groups = {
        "encoder": ["encoder."],
        "early_decoder_non_seg": ["early_decoder."],
        "early_seg_head": ["early_decoder.seg_layers."],
    }

    def _flat_grad(net, prefixes, exclude=()):
        vec = []
        for n, p in net.named_parameters():
            if any(n.startswith(pre) for pre in prefixes) and p.grad is not None:
                if any(n.startswith(ex) for ex in exclude):
                    continue
                vec.append(p.grad.detach().reshape(-1).float())
        return torch.cat(vec) if vec else torch.zeros(0)

    def _grads(net):
        return {
            "encoder": _flat_grad(net, ["encoder."]),
            "early_decoder_non_seg": _flat_grad(net, ["early_decoder."],
                                                exclude=("early_decoder.seg_layers.",)),
            "early_seg_head": _flat_grad(net, ["early_decoder.seg_layers."]),
        }

    # average over a few representative batches for a stable scale estimate
    n_batches = 5
    acc = {g: {"early": [], "centroid": [], "cos": []} for g in groups}
    diag = []
    for i in range(n_batches):
        batch = next(trainer.dataloader_train)
        data, target = trainer._to_device(batch)
        # ---- L_early grads ----
        trainer.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=True):
            out = trainer._forward_early(data)
            l_e = trainer.loss_early(out, target)
        l_e.backward(retain_graph=False)
        ge = _grads(net)
        # ---- L_centroid grads ----
        trainer.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=True):
            out = trainer._forward_early(data)
            logits_full = out[0] if isinstance(out, (list, tuple)) else out
            tgt_full = target[0] if isinstance(target, (list, tuple)) else target
            l_c = trainer.softcentroid_loss(logits_full, tgt_full)
        l_c.backward()
        gc = _grads(net)
        diag.append({"batch": i, "loss_early": float(l_e.detach().cpu()),
                     "loss_centroid": float(l_c.detach().cpu()),
                     **{f"sc_diag_{k}": v for k, v in trainer.softcentroid_loss.last_diagnostics.items()
                        if k in ("n_valid", "mean_abs_dx_norm", "mean_abs_dy_norm")}})
        for g in groups:
            ne = float(ge[g].norm())
            nc = float(gc[g].norm())
            if ne > 0 and nc > 0:
                a, b = ge[g], gc[g]
                m = min(a.numel(), b.numel())
                cos = float(torch.nn.functional.cosine_similarity(
                    a[:m].unsqueeze(0), b[:m].unsqueeze(0)).item())
            else:
                cos = float("nan")
            acc[g]["early"].append(ne)
            acc[g]["centroid"].append(nc)
            acc[g]["cos"].append(cos)
        del batch, data, target, out, l_e, l_c

    import numpy as np
    summary = {}
    for g in groups:
        ne = np.array(acc[g]["early"]); nc = np.array(acc[g]["centroid"])
        ratio = nc / np.maximum(ne, 1e-12)
        summary[g] = {
            "grad_norm_early_mean": float(ne.mean()),
            "grad_norm_centroid_mean": float(nc.mean()),
            "ratio_centroid_over_early_mean": float(ratio.mean()),
            "ratio_centroid_over_early_median": float(np.median(ratio)),
            "cosine_mean": float(np.nanmean(acc[g]["cos"])),
        }
    report = {
        "n_batches": n_batches,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_name": torch.cuda.get_device_name(0),
        "groups": summary,
        "per_batch": diag,
    }
    with open(REPORT, "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

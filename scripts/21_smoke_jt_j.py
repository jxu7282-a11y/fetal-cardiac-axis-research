"""JT-J GPU smoke test: joint early+mid training, 2 paired updates.

Exercises the *real* nnU-Net path for the JT-J arm only:

  get_trainer_from_args -> __init__ -> initialize() [E1-pre init, same rule as JT-C]
  -> on_train_start()  [early loader + cycling mid loader, DS on]
  -> 2 x (early batch + mid batch -> two forwards -> L_e + L_m -> ONE step)
  -> mid label audit (ID8->255, ID9->8) on the actually sampled batches
  -> 1 x early validation_step + on_validation_epoch_end
  -> save_checkpoint / load_checkpoint round-trip

Never starts a real training run, never touches folds/GT/preprocessed data, and
writes only under local/phase0/jt_smoke_test/JT-J/.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SMOKE_ROOT = os.path.join(ROOT, "local", "phase0", "jt_smoke_test", "JT-J")
JTC_REPORT = os.path.join(ROOT, "local", "phase0", "jt_smoke_test", "JT-C",
                          "smoke_report.json")
os.makedirs(SMOKE_ROOT, exist_ok=True)

# env must be set BEFORE nnunetv2 import (nnUNet paths are read at import time)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")
os.environ.setdefault("nnUNet_raw", os.path.join(ROOT, "local", "nnunet_raw"))
os.environ.setdefault("nnUNet_preprocessed", os.path.join(ROOT, "local", "nnunet_preprocessed"))
os.environ.setdefault("nnUNet_results", os.path.join(SMOKE_ROOT, "nnUNet_results"))
os.environ.setdefault("nnUNet_extTrainer", os.path.join(ROOT, "experiments"))
os.environ.setdefault("nnUNet_compile", "0")
os.environ.setdefault("nnUNet_n_proc_DA", "0")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(SMOKE_ROOT, "mplcache"))
os.environ.setdefault("JT_AUDIT_DIR", os.path.join(SMOKE_ROOT, "audit"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
os.makedirs(os.environ["JT_AUDIT_DIR"], exist_ok=True)

sys.path.insert(0, ROOT)

import torch  # noqa: E402
from batchgenerators.utilities.file_and_folder_operations import join  # noqa: E402
from nnunetv2.run.run_training import get_trainer_from_args  # noqa: E402

E1_PRE = os.path.join(ROOT, "local", "mid_pretraining", "results", "checkpoint_final.pth")
DATASET = "Dataset501_EarlyRetroCardiac"
REPORT = os.path.join(SMOKE_ROOT, "smoke_report.json")
MEMORY_FRACTION = 0.20
MID_IGNORE = 255


def unwrap(net):
    from torch._dynamo import OptimizedModule
    from torch.nn.parallel import DistributedDataParallel as DDP
    if isinstance(net, DDP):
        net = net.module
    if isinstance(net, OptimizedModule):
        net = net._orig_mod
    return net


def digest(net) -> str:
    h = hashlib.sha256()
    for name, p in net.named_parameters():
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def group_grads(net, prefix, *, skip_zero_level=0):
    """Grad stats for params under ``prefix``; optionally ignore N trailing
    seg_layers entries (the coarsest DS levels carry weight 0 in nnU-Net)."""
    with_grad, total, sq, missing = 0, 0, 0.0, []
    for n, p in net.named_parameters():
        if not n.startswith(prefix):
            continue
        if ".seg_layers." in n:
            level = int(n.split(".seg_layers.")[1].split(".")[0])
            if level < skip_zero_level:
                continue
        total += 1
        if p.grad is not None:
            with_grad += 1
            sq += float(p.grad.detach().float().pow(2).sum().cpu())
        else:
            missing.append(n)
    return {"tensors": total, "tensors_with_grad": with_grad,
            "grad_l2": round(sq ** 0.5, 6), "without_grad": missing}


def label_audit(targets):
    """Uniques / counts of the mid target tensor(s)."""
    ids, counts, per_level = set(), {}, []
    for t in (targets if isinstance(targets, (list, tuple)) else [targets]):
        u, c = torch.unique(t, return_counts=True)
        lvl = {int(a): int(b) for a, b in zip(u.tolist(), c.tolist())}
        per_level.append(lvl)
        for a, b in lvl.items():
            ids.add(a)
            counts[a] = counts.get(a, 0) + b
    return {"per_level": per_level, "ids": sorted(ids), "counts": counts}


def main() -> int:
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION, 0)
    device = torch.device("cuda")
    report = {
        "arm": "JT-J",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_name": torch.cuda.get_device_name(0),
        "nnUNet_results": os.environ["nnUNet_results"],
    }

    t0 = time.time()
    trainer = get_trainer_from_args(
        DATASET, "2d", 0, "nnUNetTrainer_JTJ", "nnUNetPlans",
        continue_training=False, device=device)
    report["trainer_class"] = trainer.__class__.__name__
    report["trainer_found_by_name"] = True
    report["join_mid"] = bool(trainer.join_mid)
    report["num_epochs"] = trainer.num_epochs
    report["output_folder"] = trainer.output_folder
    if os.path.commonpath([os.path.abspath(trainer.output_folder),
                           os.path.abspath(SMOKE_ROOT)]) != os.path.abspath(SMOKE_ROOT):
        raise RuntimeError(f"output folder escapes {SMOKE_ROOT}: {trainer.output_folder}")

    # ---- 1. E1-pre init (must be identical to JT-C) ------------------------
    trainer.initialize()
    net = unwrap(trainer.network)
    report["init_seconds"] = round(time.time() - t0, 2)
    report["init_audit"] = trainer._jt_audit
    report["parameter_digest"] = digest(net)
    jtc = {}
    if os.path.isfile(JTC_REPORT):
        with open(JTC_REPORT, encoding="utf-8") as fh:
            jtc = json.load(fh)
    report["same_init_as_jtc"] = (
        jtc.get("parameter_digest") == report["parameter_digest"])
    report["jtc_parameter_digest"] = jtc.get("parameter_digest")

    # ---- 2. both dataloaders ---------------------------------------------
    trainer.on_train_start()
    report["dataloaders"] = {
        "early_train": type(trainer.dataloader_train).__name__,
        "early_val": type(trainer.dataloader_val).__name__,
        "mid_train": type(trainer.dataloader_mid).__name__,
        "mid_val": type(getattr(trainer, "_jt_mid_val_loader", None)).__name__
        if getattr(trainer, "_jt_mid_val_loader", None) is not None else None,
        "num_iterations_per_epoch": trainer.num_iterations_per_epoch,
        "num_val_iterations_per_epoch": trainer.num_val_iterations_per_epoch,
    }
    report["deep_supervision"] = {
        "enabled": trainer.enable_deep_supervision,
        "early_decoder": net.early_decoder.deep_supervision,
        "mid_decoder": net.mid_decoder.deep_supervision,
    }

    # ---- 3-9. two paired updates -----------------------------------------
    real_step = trainer.optimizer.step
    counter = {"n": 0}

    def counting_step(*a, **k):
        counter["n"] += 1
        return real_step(*a, **k)

    # Spy on the loader train_step itself pulls from, so the audited mid batch
    # is exactly the one used in the paired update.
    used_mid = {}

    class SpyLoader:
        def __init__(self, inner):
            self.inner = inner

        def __iter__(self):
            return self

        def __next__(self):
            b = next(self.inner)
            used_mid["batch"] = b
            return b

    trainer.dataloader_mid = SpyLoader(trainer.dataloader_mid)
    trainer.optimizer.step = counting_step
    steps, label_audits = [], []
    for i in range(2):
        t = time.time()
        before = counter["n"]
        early_batch = next(trainer.dataloader_train)
        used_mid.clear()
        out = trainer.train_step(early_batch)             # pairs internally
        torch.cuda.synchronize()
        mid_batch = used_mid.get("batch")
        la = label_audit(mid_batch["target"])
        label_audits.append(la)

        route = {
            "early_data": list(early_batch["data"].shape),
            "early_levels": len(early_batch["target"]),
            "mid_data": list(mid_batch["data"].shape),
            "mid_levels": len(mid_batch["target"]),
            "early_target_ids": sorted({int(v) for t in early_batch["target"]
                                        for v in torch.unique(t).tolist()}),
            "mid_target_ids": la["ids"],
            "mid_batch_was_pulled_by_train_step": mid_batch is not None,
        }
        steps.append({
            "step": i + 1,
            "seconds": round(time.time() - t, 2),
            "loss": out["loss"],
            "loss_early": out["loss_early"],
            "loss_mid": out["loss_mid"],
            "loss_is_sum": abs(out["loss"] - (out["loss_early"] + out["loss_mid"])) < 1e-5,
            "optimizer_steps": counter["n"] - before,
            "route": route,
            "grads_encoder": group_grads(net, "encoder."),
            "grads_early_decoder": group_grads(net, "early_decoder.", skip_zero_level=1),
            "grads_mid_decoder": group_grads(net, "mid_decoder.", skip_zero_level=1),
        })
        del early_batch, mid_batch, out
    trainer.optimizer.step = real_step
    report["train_steps"] = steps
    report["total_optimizer_steps"] = counter["n"]

    # ---- 5. label audit over extra sampled mid batches --------------------
    extra = []
    for _ in range(4):
        b = next(trainer.dataloader_mid)
        extra.append(label_audit(b["target"]))
        del b
    all_ids, all_counts = set(), {}
    for la in label_audits + extra:
        all_ids |= set(la["ids"])
        for k, v in la["counts"].items():
            all_counts[k] = all_counts.get(k, 0) + v
    report["mid_label_audit"] = {
        "batches_checked": len(label_audits) + len(extra),
        "ids_seen": sorted(all_ids),
        "counts": {str(k): v for k, v in sorted(all_counts.items())},
        "has_255": 255 in all_ids,
        "has_9": 9 in all_ids,
        "has_9_or_neg1": bool({9, -1} & all_ids),
        "total_255_voxels": all_counts.get(255, 0),
        "total_train_id8_voxels": all_counts.get(8, 0),
        "per_batch_ids": [la["ids"] for la in label_audits + extra],
    }

    # ---- 11. one early validation ----------------------------------------
    t = time.time()
    with torch.no_grad():
        trainer.on_validation_epoch_start()
        val_batch = next(trainer.dataloader_val)
        val_out = trainer.validation_step(val_batch)
        trainer.on_validation_epoch_end([val_out])
    torch.cuda.synchronize()
    report["validation"] = {
        "seconds": round(time.time() - t, 2),
        "val_loss": float(val_out["loss"]),
        "dice_per_class": [float(x) for x in
                           trainer.logger.get_value("dice_per_class_or_region", step=0)],
        "mean_fg_dice": float(trainer.logger.get_value("mean_fg_dice", step=0)),
        "ema_fg_dice": float(trainer.logger.get_value("ema_fg_dice", step=0)),
        "batch_data_shape": list(val_batch["data"].shape),
    }
    del val_batch, val_out

    # ---- 12. checkpoint round-trip ---------------------------------------
    ckpt_path = join(trainer.output_folder, "checkpoint_smoke_JT-J.pth")
    before_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    digest_before_save = digest(net)      # post-training, pre-save
    trainer.save_checkpoint(ckpt_path)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.5)
    trainer.load_checkpoint(ckpt_path)
    after_sd = net.state_dict()
    restored = all(torch.equal(before_sd[k], after_sd[k].cpu()) for k in before_sd)
    report["checkpoint"] = {
        "path": ckpt_path,
        "size_mb": round(os.path.getsize(ckpt_path) / 1e6, 1),
        "restored_bitwise": restored,
        "restored_keys": len(before_sd),
        "current_epoch_after_load": trainer.current_epoch,
        "digest_after_reload": digest(net),
        "digest_before_save": digest_before_save,
        "digest_matches_pre_save": digest(net) == digest_before_save,
        "digest_changed_by_training": digest_before_save != report["parameter_digest"],
    }

    report["gpu_memory"] = {
        "max_allocated_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1),
        "max_reserved_mb": round(torch.cuda.max_memory_reserved() / 2 ** 20, 1),
        "fraction_cap": MEMORY_FRACTION,
    }
    report["total_seconds"] = round(time.time() - t0, 1)

    enc_ok = all(s["grads_encoder"]["tensors_with_grad"] == s["grads_encoder"]["tensors"]
                 for s in steps)
    e_ok = all(s["grads_early_decoder"]["tensors_with_grad"] > 0 for s in steps)
    m_ok = all(s["grads_mid_decoder"]["tensors_with_grad"] > 0 for s in steps)
    report["checks"] = {
        "same_init_as_jtc": report["same_init_as_jtc"],
        "both_dataloaders": report["dataloaders"]["mid_train"] is not None,
        "one_step_per_pair": all(s["optimizer_steps"] == 1 for s in steps),
        "two_updates": len(steps) == 2 and counter["n"] == 2,
        "loss_is_early_plus_mid": all(s["loss_is_sum"] for s in steps),
        "encoder_full_grad": enc_ok,
        "early_decoder_grad": e_ok,
        "mid_decoder_grad": m_ok,
        "mid_has_255": report["mid_label_audit"]["has_255"],
        "mid_no_9_no_neg1": not report["mid_label_audit"]["has_9_or_neg1"],
        "validation_ran": report["validation"]["mean_fg_dice"] ==
        report["validation"]["mean_fg_dice"],
        "checkpoint_restored": restored,
        "checkpoint_digest_roundtrip": report["checkpoint"]["digest_matches_pre_save"],
        "training_changed_weights": report["checkpoint"]["digest_changed_by_training"],
    }
    report["ok"] = all(report["checks"].values())

    with open(REPORT, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False, default=str)
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    print(f"\nreport -> {REPORT}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())


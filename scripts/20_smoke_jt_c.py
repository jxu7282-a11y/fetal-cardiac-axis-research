"""JT-C GPU smoke test (2 updates, 1 early validation, checkpoint round-trip).

Exercises the *real* nnU-Net path for the JT-C arm only:

  get_trainer_from_args -> __init__ -> initialize() [E1-pre init]
  -> on_train_start() [real dataloaders, deep supervision on]
  -> 2 x (real batch -> forward -> nnU-Net loss -> backward -> optimizer.step())
  -> 1 x early validation_step + on_validation_epoch_end
  -> save_checkpoint / load_checkpoint round-trip

Never starts a real training run, never touches folds/GT/preprocessed data, and
writes only under local/phase0/jt_smoke_test/JT-C/.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SMOKE_ROOT = os.path.join(ROOT, "local", "phase0", "jt_smoke_test", "JT-C")
os.makedirs(SMOKE_ROOT, exist_ok=True)

# ---------------------------------------------------------------- env (must
# be set BEFORE nnunetv2 is imported: nnUNet paths are read at import time).
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")
os.environ.setdefault("nnUNet_raw", os.path.join(ROOT, "local", "nnunet_raw"))
os.environ.setdefault("nnUNet_preprocessed", os.path.join(ROOT, "local", "nnunet_preprocessed"))
os.environ.setdefault("nnUNet_results", os.path.join(SMOKE_ROOT, "nnUNet_results"))
os.environ.setdefault("nnUNet_extTrainer", os.path.join(ROOT, "experiments"))
os.environ.setdefault("nnUNet_compile", "0")          # no torch.compile for a smoke test
os.environ.setdefault("nnUNet_n_proc_DA", "0")        # single-process dataloading
os.environ.setdefault("MPLCONFIGDIR", os.path.join(SMOKE_ROOT, "mplcache"))
os.environ.setdefault("JT_AUDIT_DIR", os.path.join(SMOKE_ROOT, "audit"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
os.makedirs(os.environ["JT_AUDIT_DIR"], exist_ok=True)

sys.path.insert(0, ROOT)  # so `experiments.JT.*` absolute imports resolve

import torch  # noqa: E402
from batchgenerators.utilities.file_and_folder_operations import join  # noqa: E402
from nnunetv2.run.run_training import get_trainer_from_args  # noqa: E402

E1_PRE = os.path.join(ROOT, "local", "mid_pretraining", "results", "checkpoint_final.pth")
DATASET = "Dataset501_EarlyRetroCardiac"
REPORT = os.path.join(SMOKE_ROOT, "smoke_report.json")
MEMORY_FRACTION = 0.20  # <= ~29 GiB of 143.8 GiB: leaves room for the resident job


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


def group_grads(net, prefix):
    """(#tensors with grad, #tensors, total L2 grad norm)."""
    with_grad, total, sq = 0, 0, 0.0
    for n, p in net.named_parameters():
        if not n.startswith(prefix):
            continue
        total += 1
        if p.grad is not None:
            with_grad += 1
            sq += float(p.grad.detach().float().pow(2).sum().cpu())
    return {"tensors": total, "tensors_with_grad": with_grad,
            "grad_l2": sq ** 0.5}


def main() -> int:
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION, 0)
    device = torch.device("cuda")
    report = {
        "arm": "JT-C",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_name": torch.cuda.get_device_name(0),
        "nnUNet_results": os.environ["nnUNet_results"],
        "nnUNet_compile": os.environ["nnUNet_compile"],
        "nnUNet_n_proc_DA": os.environ["nnUNet_n_proc_DA"],
    }

    t0 = time.time()
    trainer = get_trainer_from_args(
        DATASET, "2d", 0, "nnUNetTrainer_JTC", "nnUNetPlans",
        continue_training=False, device=device)
    report["trainer_class"] = trainer.__class__.__name__
    report["trainer_found_by_name"] = True
    report["join_mid"] = bool(trainer.join_mid)
    report["num_epochs"] = trainer.num_epochs
    report["output_folder"] = trainer.output_folder
    if os.path.commonpath([os.path.abspath(trainer.output_folder),
                           os.path.abspath(SMOKE_ROOT)]) != os.path.abspath(SMOKE_ROOT):
        raise RuntimeError(
            f"refusing to run: output folder {trainer.output_folder} is outside {SMOKE_ROOT}")

    # ---- 1/2. E1-pre init + early decoder initialisation -------------------
    trainer.initialize()
    init_seconds = time.time() - t0
    net = unwrap(trainer.network)
    report["init_seconds"] = round(init_seconds, 2)
    report["init_audit"] = trainer._jt_audit
    report["parameter_digest"] = digest(net)
    report["device"] = str(trainer.device)
    report["batch_size"] = trainer.batch_size
    report["patch_size"] = list(trainer.configuration_manager.patch_size)

    sd = net.state_dict()
    ck = torch.load(E1_PRE, map_location="cpu", weights_only=False)["network_weights"]
    ck = {k.replace("module.", "", 1): v for k, v in ck.items()}
    enc_keys = [k for k in sd if k.startswith("encoder.")]
    mid_keys = [k for k in sd if k.startswith("mid_decoder.") and ".seg_layers." not in k]
    early_keys = [k for k in sd if k.startswith("early_decoder.")]
    report["weights"] = {
        "encoder_keys": len(enc_keys),
        "encoder_equal_e1pre": sum(
            torch.equal(sd[k].cpu(), ck[k].float().cpu()) for k in enc_keys),
        "mid_non_seg_keys": len(mid_keys),
        "mid_non_seg_equal_e1pre": sum(
            torch.equal(sd[k].cpu(),
                        ck["decoder." + k[len("mid_decoder."):]].float().cpu())
            for k in mid_keys),
        "early_decoder_keys": len(early_keys),
        "early_decoder_equal_e1pre": sum(
            k.replace("early_decoder.", "decoder.") in ck
            and tuple(ck[k.replace("early_decoder.", "decoder.")].shape) == tuple(sd[k].shape)
            and torch.equal(sd[k].cpu(),
                            ck[k.replace("early_decoder.", "decoder.")].float().cpu())
            for k in early_keys),
        "early_decoder_finite": all(torch.isfinite(p).all() for p in net.early_decoder.parameters()),
        "early_decoder_abs_mean": round(float(torch.cat([
            p.detach().abs().flatten() for p in net.early_decoder.parameters()]).mean()), 6),
        "seg_head_shapes": {
            "early": list(net.early_decoder.seg_layers[-1].weight.shape),
            "mid": list(net.mid_decoder.seg_layers[-1].weight.shape),
        },
        "encoder_params_unique": len(list(net.named_parameters())) ==
            len({id(p) for _, p in net.named_parameters()}),
        "encoder_state_dict_entries": len(enc_keys),
        "encoder_unique_parameters": len(list(net.encoder.parameters())),
    }

    # ---- 3a. real dataloaders ---------------------------------------------
    t1 = time.time()
    trainer.on_train_start()
    report["on_train_start_seconds"] = round(time.time() - t1, 2)
    report["dataloader_train_type"] = type(trainer.dataloader_train).__name__
    report["dataloader_val_type"] = type(trainer.dataloader_val).__name__
    report["dataloader_mid"] = type(trainer.dataloader_mid).__name__ if trainer.dataloader_mid else None
    report["deep_supervision"] = {
        "enabled": trainer.enable_deep_supervision,
        "early_decoder": net.early_decoder.deep_supervision,
        "mid_decoder": net.mid_decoder.deep_supervision,
    }

    # ---- 3-6. two real updates --------------------------------------------
    steps = []
    for i in range(2):
        t = time.time()
        batch = next(trainer.dataloader_train)
        if i == 0:
            report["batch"] = {
                "data_shape": list(batch["data"].shape),
                "target_levels": len(batch["target"]) if isinstance(batch["target"], list) else 1,
                "target_shapes": [list(x.shape) for x in batch["target"]][:3],
                "target_dtype": str(batch["target"][0].dtype),
                "target_id_min": int(batch["target"][0].min()),
                "target_id_max": int(batch["target"][0].max()),
            }
        out = trainer.train_step(batch)
        torch.cuda.synchronize()
        steps.append({
            "step": i + 1,
            "seconds": round(time.time() - t, 2),
            "loss": out["loss"],
            "loss_early": out["loss_early"],
            "loss_mid": out["loss_mid"],
            "grads_encoder": group_grads(net, "encoder."),
            "grads_early_decoder": group_grads(net, "early_decoder."),
            "grads_mid_decoder": group_grads(net, "mid_decoder."),
        })
        del batch, out
    report["train_steps"] = steps

    # count optimizer steps independently: patch a counter around the real one
    real_step = trainer.optimizer.step
    counter = {"n": 0}

    def counting_step(*a, **k):
        counter["n"] += 1
        return real_step(*a, **k)

    trainer.optimizer.step = counting_step
    b = next(trainer.dataloader_train)
    _ = trainer.train_step(b)
    trainer.optimizer.step = real_step
    report["optimizer_steps_per_early_batch"] = counter["n"]
    del b

    # ---- 7. one early validation ------------------------------------------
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

    # ---- 8. checkpoint round-trip -----------------------------------------
    ckpt_path = join(trainer.output_folder, "checkpoint_smoke_JT-C.pth")
    before = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    trainer.save_checkpoint(ckpt_path)
    saved_size = os.path.getsize(ckpt_path)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.5)
    trainer.load_checkpoint(ckpt_path)
    after = net.state_dict()
    restored = all(torch.equal(before[k], after[k].cpu()) for k in before)
    report["checkpoint"] = {
        "path": ckpt_path,
        "size_mb": round(saved_size / 1e6, 1),
        "restored_bitwise": restored,
        "restored_keys": len(before),
        "current_epoch_after_load": trainer.current_epoch,
        "digest_after_reload": digest(net),
    }

    report["gpu_memory"] = {
        "max_allocated_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1),
        "max_reserved_mb": round(torch.cuda.max_memory_reserved() / 2 ** 20, 1),
        "fraction_cap": MEMORY_FRACTION,
    }
    report["total_seconds"] = round(time.time() - t0, 1)
    report["ok"] = bool(
        report["weights"]["encoder_equal_e1pre"] == report["weights"]["encoder_keys"]
        and report["weights"]["mid_non_seg_equal_e1pre"] == report["weights"]["mid_non_seg_keys"]
        and report["weights"]["early_decoder_equal_e1pre"] == 0
        and report["optimizer_steps_per_early_batch"] == 1
        and restored
    )

    with open(REPORT, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False, default=str)
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    print(f"\nreport -> {REPORT}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())


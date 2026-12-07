"""HN1 Trainer: E0 baseline + one HN-Remote auxiliary loss.

The only training-path changes are:
  * the training loader also returns ``valid_mask``;
  * ``train_step`` adds ``0.01 * mean_{HN pixels}[-log p0]`` at level 0.

Original DC+CE+deep-supervision loss, network, optimizer, schedule, validation
and inference are inherited from E0.  HN-Local never contributes a loss.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import (
    NonDetMultiThreadedAugmenter,
)
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
from torch import autocast

try:
    from nnunet_ext.nnUNetTrainer_300Epochs import nnUNetTrainer_300Epochs
except ImportError:
    from src.nnunet_ext.nnUNetTrainer_300Epochs import nnUNetTrainer_300Epochs

from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
from nnunetv2.utilities.helpers import dummy_context

try:
    from .valid_mask_dataloader import ValidMaskDataLoader
except ImportError:
    from HN1.valid_mask_dataloader import ValidMaskDataLoader

__all__ = ["nnUNetTrainer_HN1Remote", "hn_remote_mask", "hn_loss"]

ID6 = 6
LAMBDA_HN = 0.01
REMOTE_RADIUS = 1.5
MIN_COMPONENT_FRACTION = 0.02


def _components(mask: np.ndarray):
    n, labels, stats, _ = __import__("cv2").connectedComponentsWithStats(
        mask.astype(np.uint8, copy=False), connectivity=8)
    return n, labels, stats


def hn_remote_mask(
    output0: torch.Tensor,
    target0: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    remote_radius: float = REMOTE_RADIUS,
    min_component_fraction: float = MIN_COMPONENT_FRACTION,
):
    """Return a detached boolean HN-Remote mask and diagnostic counts.

    A sample/patch is skipped when GT ID6 is absent, touches a patch edge, or
    has no valid pixels.  A candidate component is kept only when the full
    predicted component is inside valid pixels, does not touch a patch edge,
    is entirely GT background, is labelled ID6 by argmax, and has mean GT-ID6
    distance >= radius*sqrt(area/pi).
    """
    import cv2

    target0 = target0[:, 0]
    valid0 = valid_mask[:, 0].bool()
    pred = output0.argmax(1)
    gt6 = target0 == ID6
    gt_bg = target0 == 0
    h, w = target0.shape[-2:]
    keep_all = torch.zeros_like(gt_bg)
    n_kept = 0
    n_skipped = 0
    n_patch_skipped_gt6 = 0
    n_edge = 0
    n_invalid = 0
    n_area = 0
    n_near = 0
    n_gt_nonbg = 0
    n_candidate_components = 0

    for b in range(output0.shape[0]):
        v = valid0[b]
        g6 = gt6[b]
        if not bool(v.any()) or not bool((g6 & v).any()) or not bool(v[g6].all()):
            n_patch_skipped_gt6 += 1
            continue
        edge = torch.zeros_like(g6)
        edge[0, :] = edge[-1, :] = True
        edge[:, 0] = edge[:, -1] = True
        if bool((g6 & edge).any()):
            n_patch_skipped_gt6 += 1
            continue

        v_np = v.detach().cpu().numpy()
        g6_np = g6.detach().cpu().numpy()
        inv = np.logical_not(g6_np).astype(np.uint8)
        dist = cv2.distanceTransform(inv, cv2.DIST_L2, 5)
        radius = float(np.sqrt(max(int((g6_np & v_np).sum()), 1) / np.pi))
        pred_np = pred[b].detach().cpu().numpy()
        bg_np = gt_bg[b].detach().cpu().numpy()
        pred6 = pred_np == ID6
        pred_area = int((pred6 & v_np).sum())
        if pred_area == 0:
            n_skipped += 1
            continue
        n, labels, stats = _components(pred6)
        keep = np.zeros_like(pred6)
        for idx in range(1, n):
            comp = labels == idx
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if not bool(v_np[comp].all()):
                n_invalid += 1
                continue
            if not bool(bg_np[comp].all()):
                n_gt_nonbg += 1
                continue
            if area / pred_area < min_component_fraction:
                n_area += 1
                continue
            ys, xs = np.nonzero(comp)
            if ys.min() == 0 or xs.min() == 0 or ys.max() == h - 1 or xs.max() == w - 1:
                n_edge += 1
                continue
            if float(dist[comp].mean()) < remote_radius * radius:
                n_near += 1
                continue
            keep |= comp
            n_candidate_components += 1
        if keep.any():
            keep_all[b].copy_(torch.from_numpy(keep).to(keep_all.device))
            n_kept += 1
        else:
            n_skipped += 1

    return keep_all.detach(), {
        "hn_kept": n_kept,
        "hn_skipped": n_skipped,
        "hn_gt6_skipped": n_patch_skipped_gt6,
        "hn_edge_excluded": n_edge,
        "hn_invalid_excluded": n_invalid,
        "hn_area_excluded": n_area,
        "hn_near_excluded": n_near,
        "hn_gt_nonbg_excluded": n_gt_nonbg,
        "hn_components": n_candidate_components,
        "hn_batch_size": int(output0.shape[0]),
    }


def hn_loss(output0: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean -log(p0) over a boolean mask; exactly zero when empty."""
    mask = mask.bool()
    if not bool(mask.any()):
        return output0.sum() * 0.0
    logp0 = F.log_softmax(output0.float(), dim=1)[:, 0]
    return -logp0[mask].mean()


class nnUNetTrainer_HN1Remote(nnUNetTrainer_300Epochs):
    """E0 300-epoch trainer with one HN-Remote auxiliary term."""

    hn_lambda = LAMBDA_HN
    hn_remote_radius = REMOTE_RADIUS
    hn_min_component_fraction = MIN_COMPONENT_FRACTION

    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self._hn_last = {}
        self._hn_epoch_stats = []
        self._hn_data_wait_prev = None

    def get_dataloaders(self):
        if self.dataset_class is None:
            from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)

        patch_size = self.configuration_manager.patch_size
        ds_scales = self._get_deep_supervision_scales()
        (rotation_for_DA, do_dummy_2d, initial_patch_size, mirror_axes
         ) = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        tr_transforms = self.get_training_transforms(
            patch_size, rotation_for_DA, ds_scales, mirror_axes, do_dummy_2d,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
            is_cascaded=self.is_cascaded,
            foreground_labels=self.label_manager.foreground_labels,
            regions=self.label_manager.foreground_regions
            if self.label_manager.has_regions else None,
            ignore_label=self.label_manager.ignore_label)
        val_transforms = self.get_validation_transforms(
            ds_scales,
            is_cascaded=self.is_cascaded,
            foreground_labels=self.label_manager.foreground_labels,
            regions=self.label_manager.foreground_regions
            if self.label_manager.has_regions else None,
            ignore_label=self.label_manager.ignore_label)
        dataset_tr, dataset_val = self.get_tr_and_val_datasets()
        dl_tr = ValidMaskDataLoader(
            dataset_tr, self.batch_size, initial_patch_size,
            self.configuration_manager.patch_size, self.label_manager,
            oversample_foreground_percent=self.oversample_foreground_percent,
            sampling_probabilities=None, pad_sides=None,
            transforms=tr_transforms,
            probabilistic_oversampling=self.probabilistic_oversampling)
        dl_val = nnUNetDataLoader(
            dataset_val, self.batch_size, self.configuration_manager.patch_size,
            self.configuration_manager.patch_size, self.label_manager,
            oversample_foreground_percent=self.oversample_foreground_percent,
            sampling_probabilities=None, pad_sides=None,
            transforms=val_transforms,
            probabilistic_oversampling=self.probabilistic_oversampling)
        n = int(get_allowed_n_proc_DA())
        if n == 0:
            tr = SingleThreadedAugmenter(dl_tr, None)
            val = SingleThreadedAugmenter(dl_val, None)
        else:
            tr = NonDetMultiThreadedAugmenter(
                data_loader=dl_tr, transform=None, num_processes=n,
                num_cached=max(6, n // 2), seeds=None,
                pin_memory=self.device.type == "cuda", wait_time=0.002)
            val = NonDetMultiThreadedAugmenter(
                data_loader=dl_val, transform=None,
                num_processes=max(1, n // 2), num_cached=max(3, n // 4),
                seeds=None, pin_memory=self.device.type == "cuda",
                wait_time=0.002)
        _ = next(tr)
        _ = next(val)
        return tr, val

    def train_step(self, batch: dict) -> dict:
        data = batch["data"]
        target = batch["target"]
        valid = batch.get("valid_mask")
        data = data.to(self.device, non_blocking=True)
        target = [i.to(self.device, non_blocking=True) for i in target] \
            if isinstance(target, list) else target.to(self.device, non_blocking=True)
        if valid is not None:
            valid = valid.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)
        with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            output = self.network(data)
            l = self.loss(output, target)
            hn_value = None
            if valid is not None:
                with torch.no_grad():
                    t0 = target[0] if isinstance(target, list) else target
                    o0 = output[0] if isinstance(output, list) else output
                    mask, stats = hn_remote_mask(
                        o0, t0, valid,
                        remote_radius=self.hn_remote_radius,
                        min_component_fraction=self.hn_min_component_fraction)
                    self._hn_last = stats
                hn_value = hn_loss(o0, mask)
                if self.hn_lambda > 0:
                    l = l + self.hn_lambda * hn_value
            seg_value = l - self.hn_lambda * hn_value if hn_value is not None else l
        if self.grad_scaler is not None:
            self.grad_scaler.scale(l).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            l.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()
        if valid is not None and self.hn_lambda >= 0 and hasattr(self, "_hn_epoch_stats"):
            stats = dict(self._hn_last)
            stats["hn_pixels"] = int(mask.sum().item())
            stats["loss_e0"] = float(seg_value.detach().cpu())
            stats["loss_hn"] = float(hn_value.detach().cpu())
            stats["loss_hn_weighted"] = float(self.hn_lambda * hn_value.detach().cpu())
            stats["loss_total"] = float(l.detach().cpu())
            self._hn_epoch_stats.append(stats)
        return {"loss": l.detach().cpu().numpy()}

    def on_train_epoch_start(self):
        self._hn_epoch_stats = []
        self._hn_epoch_t0 = __import__("time").perf_counter()
        self._hn_wait_total = 0.0
        dl = getattr(self, "dataloader_train", None)
        if dl is not None and not getattr(dl, "_hn1_timed", False):
            original_next = dl.__next__
            def timed_next():
                import time
                t0 = time.perf_counter()
                out = original_next()
                self._hn_wait_total += time.perf_counter() - t0
                return out
            dl.__next__ = timed_next
            dl._hn1_timed = True
        super().on_train_epoch_start()

    def on_train_epoch_end(self, train_outputs):
        super().on_train_epoch_end(train_outputs)
        import json
        import os
        sess = self._hn_epoch_stats
        n_batches = len(sess)
        n_with = sum(1 for x in sess if x["hn_pixels"] > 0)
        n_comp = sum(x["hn_components"] for x in sess)
        n_pix = sum(x["hn_pixels"] for x in sess)
        n_gt6 = sum(x["hn_gt6_skipped"] for x in sess)
        n_edge = sum(x["hn_edge_excluded"] for x in sess)
        n_inv = sum(x["hn_invalid_excluded"] for x in sess)
        n_area = sum(x["hn_area_excluded"] for x in sess)
        n_near = sum(x["hn_near_excluded"] for x in sess)
        n_bg = sum(x["hn_gt_nonbg_excluded"] for x in sess)
        summary = {
            "epoch": int(self.current_epoch),
            "batches": n_batches,
            "batch_size": int(sess[0]["hn_batch_size"]) if sess else 0,
            "hn_candidate_pixels": n_pix,
            "hn_candidate_batches": n_with,
            "hn_pixel_coverage": n_pix / (n_batches * sum(x["hn_batch_size"] for x in sess) * int(np.prod(self.configuration_manager.patch_size))) if n_batches else 0.0,
            "hn_kept_batch_rate": n_with / n_batches if n_batches else 0.0,
            "hn_gt6_boundary_excluded": n_gt6,
            "hn_edge_components_excluded": n_edge,
            "hn_invalid_components_excluded": n_inv,
            "hn_area_components_excluded": n_area,
            "hn_near_components_excluded": n_near,
            "hn_gt_nonbg_components_excluded": n_bg,
            "hn_components": n_comp,
            "loss_e0_mean": float(np.mean([x["loss_e0"] for x in sess])) if sess else 0.0,
            "loss_hn_mean": float(np.mean([x["loss_hn"] for x in sess])) if sess else 0.0,
            "loss_hn_weighted_mean": float(np.mean([x["loss_hn_weighted"] for x in sess])) if sess else 0.0,
            "loss_total_mean": float(np.mean([x["loss_total"] for x in sess])) if sess else 0.0,
            "epoch_seconds": float(__import__("time").perf_counter() - self._hn_epoch_t0),
            "dataloader_wait_seconds": float(getattr(self, "_hn_wait_total", 0.0)),
        }
        od = os.environ.get("HN1_SMOKE_DIR")
        if od:
            os.makedirs(od, exist_ok=True)
            with open(os.path.join(od, "epoch_metrics.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(summary) + "\n")

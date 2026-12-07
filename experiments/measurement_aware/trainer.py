"""Single measurement-aware segmentation trainer.

E0's network, optimizer, LR schedule, augmentation, patch/batch size and
segmentation loss are unchanged.  The only training addition is a loss on the
deployed Card/Reference geometry, computed from a differentiable soft-mask
proxy.  ``network(x)`` still returns only segmentation logits, so nnU-Net
export and ``src/cardiac_axis/evaluate.py`` remain the deployment path.

Data split is frozen to ``local/phase0/fold_v2.csv`` (D-062).  This trainer
refuses to start if nnU-Net's selected fold disagrees with that file.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pandas as pd
import torch
from torch import autocast

from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
from nnunetv2.utilities.helpers import dummy_context

from .dataloader import MeasurementDataLoader, load_fixed_axis_targets
from .loss import measurement_loss
from .network import MeasurementAwareUNet

__all__ = ["nnUNetTrainer_MeasurementAware"]

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FOLD_PATH = os.path.join(ROOT, "local", "phase0", "fold_v2.csv")
GT_PATH = os.path.join(ROOT, "local", "phase0", "fixed_gt_v1.csv")
CASE_MAP_PATH = os.path.join(ROOT, "local", "phase0", "nnunet_case_map.csv")
FOLD_SHA256 = "88b29820a45fd12715d9c911d3c3b93f9d6569c1c837ea11400e59714409d414"
FOLD_COUNTS = {0: 125, 1: 124, 2: 124, 3: 124, 4: 124}


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _unwrap(net):
    from torch._dynamo import OptimizedModule
    from torch.nn.parallel import DistributedDataParallel as DDP
    if isinstance(net, DDP):
        net = net.module
    if isinstance(net, OptimizedModule):
        net = net._orig_mod
    return net


class nnUNetTrainer_MeasurementAware(nnUNetTrainer):
    """E0 300-epoch segmentation + differentiable Card/Reference/Full loss."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cpu")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 300
        self.measurement_weight = 0.05
        self.measurement_w_card = 1.0
        self.measurement_w_ref = 1.0
        self.measurement_w_full = 1.0
        self.measurement_w_consistency = 0.5
        self._axis_targets = None
        self._measured_batches = 0
        self._invalid_measurement_batches = 0

    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager,
                                   num_input_channels: int, num_output_channels: int,
                                   enable_deep_supervision: bool = True):
        backbone = get_network_from_plans(
            configuration_manager.network_arch_class_name,
            configuration_manager.network_arch_init_kwargs,
            configuration_manager.network_arch_init_kwargs_req_import,
            num_input_channels,
            num_output_channels,
            allow_init=True,
            deep_supervision=enable_deep_supervision)
        return MeasurementAwareUNet(backbone)

    # ------------------------------------------------------------------ split/GT
    def _validate_frozen_split(self, train_keys, val_keys):
        if not os.path.isfile(FOLD_PATH):
            raise RuntimeError(f"frozen fold file missing: {FOLD_PATH}")
        got_sha = _sha256(FOLD_PATH)
        if got_sha != FOLD_SHA256:
            raise RuntimeError(f"fold_v2 SHA256 mismatch: {got_sha}")

        fold = pd.read_csv(FOLD_PATH, dtype={"uid": str})
        cmap = pd.read_csv(CASE_MAP_PATH, dtype={"uid": str})
        if len(fold) != 1474 or not fold.uid.is_unique:
            raise RuntimeError("fold_v2 is not the frozen 1474-case split")
        retro = fold[fold.cohort.eq("retrospective")]
        counts = retro.fold.value_counts().sort_index().to_dict()
        if counts != FOLD_COUNTS:
            raise RuntimeError(f"unexpected retrospective fold counts: {counts}")
        external = fold[~fold.cohort.eq("retrospective")]
        if len(external) != 853 or set(external.fold.astype(int)) != {-1}:
            raise RuntimeError("external cohorts must remain fold=-1")

        key_to_uid = dict(zip(cmap.nnunet_key, cmap.uid, strict=True))
        if len(key_to_uid) != 1474:
            raise RuntimeError("nnunet_case_map is not a one-to-one 1474-case map")
        want_val = set(fold.loc[fold.fold == int(self.fold), "uid"])
        want_train = set(retro.loc[retro.fold != int(self.fold), "uid"])
        got_val = {key_to_uid[k] for k in val_keys}
        got_train = {key_to_uid[k] for k in train_keys}
        if got_val != want_val or got_train != want_train:
            raise RuntimeError(
                "nnU-Net split does not match fold_v2: "
                f"val={len(got_val)}/{len(want_val)}, train={len(got_train)}/{len(want_train)}")
        if got_val & got_train:
            raise RuntimeError("train/validation overlap detected")
        self.print_to_log_file(
            f"Frozen split verified: fold={self.fold}, "
            f"train={len(got_train)}, val={len(got_val)}, sha256={got_sha}")

    def _axis_map(self):
        if self._axis_targets is None:
            self._axis_targets = load_fixed_axis_targets(GT_PATH, CASE_MAP_PATH)
        return self._axis_targets

    # ---------------------------------------------------------------- data path
    def get_dataloaders(self):
        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)

        patch_size = self.configuration_manager.patch_size
        ds_scales = self._get_deep_supervision_scales()
        (rotation, dummy2d, initial_patch, mirror_axes
         ) = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()

        tr_transforms = self.get_training_transforms(
            patch_size, rotation, ds_scales, mirror_axes, dummy2d,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
            is_cascaded=self.is_cascaded,
            foreground_labels=self.label_manager.foreground_labels,
            regions=(self.label_manager.foreground_regions
                     if self.label_manager.has_regions else None),
            ignore_label=self.label_manager.ignore_label)
        val_transforms = self.get_validation_transforms(
            ds_scales, is_cascaded=self.is_cascaded,
            foreground_labels=self.label_manager.foreground_labels,
            regions=(self.label_manager.foreground_regions
                     if self.label_manager.has_regions else None),
            ignore_label=self.label_manager.ignore_label)

        train_keys, val_keys = self.do_split()
        self._validate_frozen_split(train_keys, val_keys)
        dataset_tr, dataset_val = self.get_tr_and_val_datasets()

        axis_map = self._axis_map()
        expected = {str(k) for k in train_keys} | {str(k) for k in val_keys}
        missing = sorted(expected - set(axis_map))
        if missing:
            raise RuntimeError(
                f"{len(missing)} retrospective cases have no fixed manual axis: {missing[:5]}")

        dl_tr = MeasurementDataLoader(
            dataset_tr, self.batch_size, initial_patch,
            self.configuration_manager.patch_size, self.label_manager,
            oversample_foreground_percent=self.oversample_foreground_percent,
            sampling_probabilities=None, pad_sides=None,
            transforms=tr_transforms,
            probabilistic_oversampling=self.probabilistic_oversampling,
            axis_angle_by_key=axis_map, expected_keys=train_keys)
        dl_val = nnUNetDataLoader(
            dataset_val, self.batch_size, self.configuration_manager.patch_size,
            self.configuration_manager.patch_size, self.label_manager,
            oversample_foreground_percent=self.oversample_foreground_percent,
            sampling_probabilities=None, pad_sides=None,
            transforms=val_transforms,
            probabilistic_oversampling=self.probabilistic_oversampling)

        n = int(get_allowed_n_proc_DA())
        if n == 0:
            from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
            tr = SingleThreadedAugmenter(dl_tr, None)
            val = SingleThreadedAugmenter(dl_val, None)
        else:
            from batchgenerators.dataloading.nondet_multi_threaded_augmenter import (
                NonDetMultiThreadedAugmenter,
            )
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

    # ------------------------------------------------------------------ train
    def _to_device(self, batch):
        data = batch["data"].to(self.device, non_blocking=True)
        target = batch["target"]
        if isinstance(target, (list, tuple)):
            target = [t.to(self.device, non_blocking=True) for t in target]
        else:
            target = target.to(self.device, non_blocking=True)
        return data, target

    def train_step(self, batch: dict) -> dict:
        if "axis_targets" not in batch or "axis_valid" not in batch:
            raise RuntimeError("measurement targets are missing from the training batch")
        data, target = self._to_device(batch)
        axis_gt = batch["axis_targets"].to(self.device, non_blocking=True)
        axis_valid = batch["axis_valid"].to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)
        ctx = autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context()
        with ctx:
            output, card_pred, ref_pred, _, _ = _unwrap(self.network).forward_with_measurement(data)
            seg_loss = self.loss(output, target)

            valid_card = axis_valid[:, 0]
            valid_ref = axis_valid[:, 1]
            if not bool(valid_card.any()) and not bool(valid_ref.any()):
                self._invalid_measurement_batches += 1
                raise RuntimeError("no valid Card/Reference target in a training batch")

            logits = output[0] if isinstance(output, (list, tuple)) else output
            card_frozen, ref_frozen = self._frozen_axes_from_logits(logits)
            meas, info = measurement_loss(
                card_pred.float(), ref_pred.float(), card_frozen, ref_frozen,
                axis_gt[:, 0, :], axis_gt[:, 1, :],
                w_card=self.measurement_w_card,
                w_ref=self.measurement_w_ref,
                w_full=self.measurement_w_full,
                w_consistency=self.measurement_w_consistency)
            total = seg_loss + self.measurement_weight * meas
            self._measured_batches += 1

        if not bool(torch.isfinite(total)):
            raise RuntimeError(f"non-finite training loss: {float(total.detach().cpu())}")
        if self.grad_scaler is not None:
            self.grad_scaler.scale(total).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            total.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()

        return {
            "loss": total.detach().cpu().numpy(),
            "loss_seg": float(seg_loss.detach().cpu()),
            "loss_meas": float(meas.detach().cpu()),
            "loss_card": info["card"],
            "loss_ref": info["ref"],
            "loss_full": info["full"],
            "valid_card": int(valid_card.sum().item()),
            "valid_ref": int(valid_ref.sum().item()),
        }

    @staticmethod
    def _frozen_axes_from_logits(logits: torch.Tensor):
        """Detached official geometry of the current prediction.

        This is a consistency anchor only; gradients never pass through the
        discrete argmax / OpenCV geometry.  It also lets a smoke test assert
        that the deployed path is still reachable from the trained network.
        """
        import numpy as np
        import sys
        src = os.path.join(ROOT, "src")
        if src not in sys.path:
            sys.path.insert(0, src)
        from cardiac_axis.masks import axes_from_mask

        hard = torch.argmax(logits.detach().float(), dim=1).cpu().numpy()
        cards, refs = [], []
        for mask in hard:
            ax = axes_from_mask(mask.astype(np.int32, copy=False))
            cards.append(ax["card_axis"])
            refs.append(ax["ref_axis"])
        return (
            torch.tensor(cards, device=logits.device, dtype=torch.float32),
            torch.tensor(refs, device=logits.device, dtype=torch.float32),
        )

    def on_train_epoch_end(self, train_outputs):
        super().on_train_epoch_end(train_outputs)
        def mean(key):
            values = [float(o[key]) for o in train_outputs if key in o]
            return float(np.mean(values)) if values else float("nan")
        self.print_to_log_file(
            "measurement loss: "
            f"seg={mean('loss_seg'):.4f} meas={mean('loss_meas'):.4f} "
            f"card={mean('loss_card'):.4f} ref={mean('loss_ref'):.4f} "
            f"full={mean('loss_full'):.4f} "
            f"valid_card={mean('valid_card'):.1f} valid_ref={mean('valid_ref'):.1f}")

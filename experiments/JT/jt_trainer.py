"""JT-C / JT-J trainers: cross-gestational joint learning on one shared encoder.

Fixed design (do not change without a new experiment decision):

* shared ``JTPlainConvUNet`` encoder; ``early_decoder`` (7 classes) and
  ``mid_decoder`` (9 classes);
* E1-pre initialisation identical for both arms (``experiments/JT/jt_init.py``);
* ``L_total = L_early + L_mid`` -- no tunable weight, no auxiliary loss;
* early data decides the epoch length; JT-J attaches exactly one mid batch to
  every early batch and calls ``optimizer.step()`` exactly once per pair, so
  JT-C and JT-J have identical early batch counts, update counts, LR schedule
  and 300-epoch horizon;
* ``checkpoint_best`` follows the early-validation EMA pseudo Dice only.

JT-C is implemented as "the same network and the same data pipeline, but the
mid branch is never used": its mid decoder and mid loss exist (identical
initialisation, identical parameter count) yet receive no gradient and no
optimizer update timing change.
"""
from __future__ import annotations

import os

import numpy as np
import torch
from torch import autocast

from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.loss.dice import get_tp_fp_fn_tn
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.collate_outputs import collate_outputs
from nnunetv2.utilities.helpers import dummy_context
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

from experiments.JT.jt_dataloader import (
    CyclingLoader,
    MidLabelRemapLoader,
    make_single_loader,
    make_train_val_loaders,
)
from experiments.JT.jt_init import (
    initialisation_digest,
    initialise_jt_network,
    load_e1pre_state_dict,
)
from experiments.JT.jt_labels import MID_IGNORE_LABEL
from experiments.JT.jt_loss import build_early_loss, build_mid_loss
from experiments.JT.jt_softcentroid import ID1_INDEX, SoftCentroidLoss
from experiments.JT.jt_unet import JTPlainConvUNet

__all__ = [
    "JTTrainerBase",
    "nnUNetTrainer_JTC",
    "nnUNetTrainer_JTJ",
    "nnUNetTrainer_JTJBalanced",
    "nnUNetTrainer_JTCScaleAug",
    "nnUNetTrainer_JTCSoftCentroid",
    "EARLY_NUM_CLASSES",
    "MID_NUM_CLASSES",
]

EARLY_NUM_CLASSES = 7
MID_NUM_CLASSES = 9

DEFAULT_E1_PRE = os.path.join(
    "local", "mid_pretraining", "results", "checkpoint_final.pth")


def unwrap(net):
    """Strip torch.compile / DDP wrappers."""
    from torch._dynamo import OptimizedModule
    from torch.nn.parallel import DistributedDataParallel as DDP
    if isinstance(net, DDP):
        net = net.module
    if isinstance(net, OptimizedModule):
        net = net._orig_mod
    return net


class JTTrainerBase(nnUNetTrainer):
    """Shared machinery; ``join_mid`` selects JT-C (False) vs JT-J (True)."""

    join_mid = False
    # Fixed by the task: no tunable weight, no auxiliary loss.
    early_loss_weight = 1.0
    mid_loss_weight = 1.0

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        self.jt_continue_training = bool(plans.get("continue_training", False))
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 300
        self.jt_mid_preprocessed = os.environ.get(
            "JT_MID_PREPROCESSED",
            os.path.join("local", "mid_pretraining", "preprocessed",
                         "Dataset503_MidPregnancyCardiac"))
        self.jt_mid_data_identifier = os.environ.get(
            "JT_MID_DATA_IDENTIFIER", "nnUNetPlansFrom501_2d")
        self.jt_mid_fold = os.environ.get("JT_MID_FOLD", "all")
        self.jt_e1_checkpoint = os.environ.get("JT_E1_CHECKPOINT", DEFAULT_E1_PRE)
        self.jt_init_seed = int(os.environ.get("JT_INIT_SEED", "0"))
        # Frozen paired initialisation (encoder + both decoders + both seg
        # heads).  When set, it replaces the E1-pre transfer so JT-C and JT-J
        # provably start from the same file instead of re-running the
        # (seed-dependent) initialisation twice.
        self.jt_init_checkpoint = os.environ.get("JT_INIT_CHECKPOINT")
        self.jt_audit_dir = os.environ.get("JT_AUDIT_DIR")
        self.dataloader_mid = None
        self._jt_mid_loader = None
        self._jt_audit = None
        self._jt_batches_seen = 0

    # ------------------------------------------------------------- network
    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager,
                                   num_input_channels: int, num_output_channels: int,
                                   enable_deep_supervision: bool = True):
        if num_output_channels != EARLY_NUM_CLASSES:
            raise RuntimeError(
                f"early plans declare {num_output_channels} classes, expected "
                f"{EARLY_NUM_CLASSES}")
        # The early decoder and both seg heads are randomly initialised.  Seed
        # before construction so JT-C and JT-J receive the *same* random draw
        # for a given JT_INIT_SEED (identical updates / init is a hard
        # requirement for the comparison to be fair).
        seed = int(os.environ.get("JT_INIT_SEED", "0"))
        torch.manual_seed(seed)
        np.random.seed(seed)
        kwargs = dict(configuration_manager.network_arch_init_kwargs)
        import pydoc
        for key in configuration_manager.network_arch_init_kwargs_req_import:
            value = kwargs.get(key)
            if isinstance(value, str):
                kwargs[key] = pydoc.locate(value)
        if "deep_supervision" in kwargs:
            kwargs.pop("deep_supervision")
        net = JTPlainConvUNet(
            input_channels=num_input_channels,
            num_classes=EARLY_NUM_CLASSES,
            mid_num_classes=MID_NUM_CLASSES,
            deep_supervision=enable_deep_supervision,
            **kwargs)
        net.apply(net.initialize)
        return net

    def initialize(self):
        super().initialize()
        if self.jt_continue_training:
            self.print_to_log_file(
                "JT E1-pre initialisation skipped: resuming from checkpoint")
            return
        if self.jt_init_checkpoint:
            self.apply_frozen_initialisation()
            return
        ckpt = self.jt_e1_checkpoint
        if not os.path.isfile(ckpt):
            raise RuntimeError(f"JT_E1_CHECKPOINT does not exist: {ckpt}")
        net = unwrap(self.network)
        state = load_e1pre_state_dict(ckpt)
        audit = initialise_jt_network(net, state, seed=self.jt_init_seed)
        audit.update({
            "arm": "JT-J" if self.join_mid else "JT-C",
            "checkpoint": os.path.abspath(ckpt),
            "fold": self.fold,
            "seed": self.jt_init_seed,
        })
        self._jt_audit = audit
        self.print_to_log_file(
            f"JT initialisation OK ({audit['arm']}): encoder="
            f"{audit['encoder_parameters_loaded']} params, mid non-seg="
            f"{audit['mid_decoder_non_seg_parameters_loaded']} params, "
            f"aliases skipped={audit['encoder_alias_keys_skipped']}, digest="
            f"{audit['parameter_digest'][:12]}")
        if self.jt_audit_dir:
            self.write_audit(audit)

    def apply_frozen_initialisation(self):
        """Load a full JT ``state_dict`` saved by scripts/22_make_jt_formal_init.py."""
        path = self.jt_init_checkpoint
        if not os.path.isfile(path):
            raise RuntimeError(f"JT_INIT_CHECKPOINT does not exist: {path}")
        blob = torch.load(path, map_location="cpu", weights_only=False)
        state = blob["network_weights"]
        net = unwrap(self.network)
        current = net.state_dict()
        missing = sorted(set(current) - set(state))
        unexpected = sorted(set(state) - set(current))
        mismatched = [
            {"key": k, "net": list(current[k].shape), "file": list(state[k].shape)}
            for k in current if k in state
            and tuple(state[k].shape) != tuple(current[k].shape)]
        if missing or unexpected or mismatched:
            raise RuntimeError(
                "frozen JT initialisation rejected: "
                f"missing={missing[:5]} ({len(missing)}), "
                f"unexpected={unexpected[:5]} ({len(unexpected)}), "
                f"shape_mismatch={mismatched[:5]} ({len(mismatched)})")
        with torch.no_grad():
            for key, value in current.items():
                value.copy_(state[key].to(device=value.device, dtype=value.dtype))
        after = net.state_dict()
        bad = [k for k in current
               if not torch.equal(after[k].detach().cpu(),
                                  state[k].detach().to(torch.float32).cpu())]
        if bad:
            raise RuntimeError(
                f"{len(bad)} tensors differ from the frozen init file: {bad[:5]}")
        audit = {
            "mode": "frozen_init_checkpoint",
            "init_checkpoint": os.path.abspath(path),
            "init_sha256": blob.get("sha256"),
            "init_seed": blob.get("seed"),
            "init_created_utc": blob.get("created_utc"),
            "tensors_loaded": len(current),
            "parameter_digest": initialisation_digest(net),
            "arm": "JT-J" if self.join_mid else "JT-C",
            "fold": self.fold,
            "missing": missing,
            "unexpected": unexpected,
            "shape_mismatch": mismatched,
        }
        self._jt_audit = audit
        self.print_to_log_file(
            f"JT frozen initialisation OK ({audit['arm']}): "
            f"{len(current)} tensors, digest={audit['parameter_digest'][:12]}, "
            f"file_sha256={(audit['init_sha256'] or 'n/a')[:12]}")
        if self.jt_audit_dir:
            self.write_audit(audit)

    def write_audit(self, audit):
        import json
        os.makedirs(self.jt_audit_dir, exist_ok=True)
        path = os.path.join(
            self.jt_audit_dir,
            f"jt_init_{'jtj' if self.join_mid else 'jtc'}_fold_{self.fold}.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(audit, fh, indent=2, ensure_ascii=False)
        self.print_to_log_file(f"JT init audit -> {path}")

    # ---------------------------------------------------------------- loss
    def _build_loss(self):
        n_levels = len(self.configuration_manager.pool_op_kernel_sizes) - 1
        self.loss_early = build_early_loss(
            self.enable_deep_supervision, n_levels=n_levels)
        self.loss_mid = build_mid_loss(
            self.enable_deep_supervision, n_levels=n_levels)
        # ``self.loss`` is what the stock validation_step uses -> early branch.
        return self.loss_early

    # ------------------------------------------------------- deep supervision
    def set_deep_supervision_enabled(self, enabled: bool):
        mod = unwrap(self.network)
        mod.set_deep_supervision_enabled(enabled)

    # -------------------------------------------------------------- mid data
    def _mid_plans(self):
        mid_json = os.path.join(self.jt_mid_preprocessed, "nnUNetPlansFrom501.json")
        if not os.path.isfile(mid_json):
            mid_json = os.path.join(self.jt_mid_preprocessed, "nnUNetPlans.json")
        import json
        with open(mid_json, "r", encoding="utf-8") as fh:
            return PlansManager(json.load(fh))

    def get_mid_dataloaders(self):
        """Mid training loader (cycling) + mid monitoring loader."""
        import json
        from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class

        folder = os.path.join(self.jt_mid_preprocessed, self.jt_mid_data_identifier)
        if not os.path.isdir(folder):
            raise RuntimeError(f"mid preprocessed folder missing: {folder}")
        dataset_class = infer_dataset_class(folder)
        with open(os.path.join(self.jt_mid_preprocessed, "dataset.json"),
                  "r", encoding="utf-8") as fh:
            mid_dataset_json = json.load(fh)
        plans_manager = self._mid_plans()
        configuration_manager = plans_manager.get_configuration(self.configuration_name)
        label_manager = plans_manager.get_label_manager(mid_dataset_json)

        all_keys = sorted(dataset_class.get_identifiers(folder))
        splits_path = os.path.join(self.jt_mid_preprocessed, "splits_final.json")
        tr_keys, val_keys = all_keys, []
        if self.jt_mid_fold != "all" and os.path.isfile(splits_path):
            with open(splits_path, "r", encoding="utf-8") as fh:
                splits = json.load(fh)
            fold = int(self.jt_mid_fold)
            tr_keys = splits[fold]["train"]
            val_keys = splits[fold]["val"]
        self.print_to_log_file(
            f"JT mid data: {len(tr_keys)} train / {len(val_keys)} monitor cases "
            f"(fold={self.jt_mid_fold}, {self.jt_mid_data_identifier})")

        ds_tr = dataset_class(folder, tr_keys)
        patch_size = self.configuration_manager.patch_size
        ds_scales = self._get_deep_supervision_scales()
        (rotation_for_DA, do_dummy_2d, initial_patch_size, mirror_axes
         ) = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        tr_transforms = self.get_training_transforms(
            patch_size, rotation_for_DA, ds_scales, mirror_axes, do_dummy_2d,
            use_mask_for_norm=configuration_manager.use_mask_for_norm,
            is_cascaded=self.is_cascaded,
            foreground_labels=label_manager.foreground_labels,
            regions=label_manager.foreground_regions
            if label_manager.has_regions else None,
            ignore_label=label_manager.ignore_label)
        dl_tr = MidLabelRemapLoader(
            ds_tr, self.batch_size, initial_patch_size,
            self.configuration_manager.patch_size, label_manager,
            oversample_foreground_percent=self.oversample_foreground_percent,
            sampling_probabilities=None, pad_sides=None,
            transforms=tr_transforms,
            probabilistic_oversampling=self.probabilistic_oversampling)
        dl_tr = make_single_loader(dl_tr, num_processes=0,
                                   pin_memory=self.device.type == "cuda")

        dl_val = None
        if val_keys:
            val_transforms = self.get_validation_transforms(
                ds_scales, is_cascaded=self.is_cascaded,
                foreground_labels=label_manager.foreground_labels,
                regions=label_manager.foreground_regions
                if label_manager.has_regions else None,
                ignore_label=label_manager.ignore_label)
            ds_val = dataset_class(folder, val_keys)
            dl_val = MidLabelRemapLoader(
                ds_val, self.batch_size, self.configuration_manager.patch_size,
                self.configuration_manager.patch_size, label_manager,
                oversample_foreground_percent=self.oversample_foreground_percent,
                sampling_probabilities=None, pad_sides=None,
                transforms=val_transforms,
                probabilistic_oversampling=self.probabilistic_oversampling)
            dl_val = make_single_loader(dl_val, num_processes=0,
                                        pin_memory=self.device.type == "cuda")
        return CyclingLoader(dl_tr), dl_val

    # ------------------------------------------------------------ dataloaders
    def get_dataloaders(self):
        # ---- early side: stock nnU-Net pipeline, unchanged -----------------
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
            ds_scales, is_cascaded=self.is_cascaded,
            foreground_labels=self.label_manager.foreground_labels,
            regions=self.label_manager.foreground_regions
            if self.label_manager.has_regions else None,
            ignore_label=self.label_manager.ignore_label)

        dataset_tr, dataset_val = self.get_tr_and_val_datasets()
        dl_tr = nnUNetDataLoader(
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
        tr, val = make_train_val_loaders(
            dl_tr, dl_val, pin_memory=self.device.type == "cuda")

        # ---- mid side: only for JT-J ---------------------------------------
        if self.join_mid:
            mid_tr, mid_val = self.get_mid_dataloaders()
            self._jt_mid_val_loader = mid_val
        else:
            mid_tr, mid_val = None, None
            self._jt_mid_val_loader = None
        self.dataloader_mid = mid_tr
        return tr, val

    # -------------------------------------------------------------- train step
    def _to_device(self, batch):
        data = batch["data"].to(self.device, non_blocking=True)
        target = batch["target"]
        if isinstance(target, (list, tuple)):
            target = [t.to(self.device, non_blocking=True) for t in target]
        else:
            target = target.to(self.device, non_blocking=True)
        return data, target

    def _forward_early(self, data):
        # call the wrapped module so torch.compile / DDP are honoured
        return self.network(data, branch="early")

    def _forward_mid(self, data):
        return self.network(data, branch="mid")

    def _backward_step(self, loss):
        if self.grad_scaler is not None:
            self.grad_scaler.scale(loss).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()

    def train_step(self, batch: dict) -> dict:
        early_batch = batch
        mid_batch = next(self.dataloader_mid) if self.join_mid else None
        self._jt_batches_seen += 1

        data_e, target_e = self._to_device(early_batch)
        if mid_batch is not None:
            data_m, target_m = self._to_device(mid_batch)

        self.optimizer.zero_grad(set_to_none=True)
        ctx = (autocast(self.device.type, enabled=True)
               if self.device.type == "cuda" else dummy_context())
        with ctx:
            out_e = self._forward_early(data_e)
            l_e = self.loss_early(out_e, target_e)
            if mid_batch is not None:
                out_m = self._forward_mid(data_m)
                l_m = self.loss_mid(out_m, target_m)
                loss = self.early_loss_weight * l_e + self.mid_loss_weight * l_m
            else:
                l_m = torch.zeros((), device=l_e.device)
                loss = self.early_loss_weight * l_e
        # exactly one optimizer.step() per early batch, for both arms
        self._backward_step(loss)
        return {
            "loss": float(loss.detach().cpu()),
            "loss_early": float(l_e.detach().cpu()),
            "loss_mid": float(l_m.detach().cpu()),
        }

    # --------------------------------------------------------- epoch logging
    # ``LocalLogger`` only accepts the fixed keys in its
    # ``my_fantastic_logging`` dict and asserts ``key in ...`` on every log();
    # adding "jt_*" keys would crash at epoch end and break plot_progress_png
    # (which sizes the x-axis from the shortest logging list).  The extra JT
    # diagnostics are therefore printed, not logged.
    def on_train_epoch_end(self, train_outputs):
        outputs = collate_outputs(train_outputs)
        loss_here = float(np.mean(outputs["loss"]))
        early_here = float(np.mean(outputs["loss_early"]))
        mid_here = float(np.mean(outputs["loss_mid"]))
        self.logger.log("train_losses", loss_here, self.current_epoch)
        self.print_to_log_file(
            f"JT train loss: total={loss_here:.4f} early={early_here:.4f} "
            f"mid={mid_here:.4f}")

    def on_epoch_end(self):
        # stock behaviour, then the optional mid monitoring block
        super().on_epoch_end()
        if not self.join_mid or self._jt_mid_val_loader is None:
            return
        mid = self.validate_mid()
        # Monitoring only -- deliberately NOT passed to ``self.logger`` so it
        # can never influence ``ema_fg_dice`` / ``checkpoint_best`` selection.
        self.print_to_log_file(
            f"JT mid monitoring: loss={mid['jt_mid_val_loss']:.4f} "
            f"pseudo_dice={mid['jt_mid_val_pseudo_dice']:.4f}")

    @torch.no_grad()
    def validate_mid(self) -> dict:
        """Mid validation: monitoring only, never used for model selection."""
        was_training = self.network.training
        self.network.eval()
        self.set_deep_supervision_enabled(True)
        losses, tps, fps, fns = [], [], [], []
        n_batches = max(1, int(self.num_val_iterations_per_epoch))
        for _ in range(n_batches):
            try:
                batch = next(self._jt_mid_val_loader)
            except StopIteration:
                break
            data, target = self._to_device(batch)
            out = self._forward_mid(data)
            losses.append(float(self.loss_mid(out, target).detach().cpu()))
            full_out, full_tgt = out[0], target[0]
            pred = full_out.argmax(1)[:, None]
            onehot = torch.zeros(full_out.shape, device=full_out.device,
                                 dtype=torch.float16)
            onehot.scatter_(1, pred, 1)
            mask = (full_tgt != MID_IGNORE_LABEL).float()
            tgt = full_tgt.clone()
            tgt[tgt == MID_IGNORE_LABEL] = 0
            tp, fp, fn, _ = get_tp_fp_fn_tn(
                onehot, tgt, axes=[0] + list(range(2, onehot.ndim)), mask=mask)
            tps.append(tp.detach().cpu().numpy()[1:])
            fps.append(fp.detach().cpu().numpy()[1:])
            fns.append(fn.detach().cpu().numpy()[1:])
        self.set_deep_supervision_enabled(self.enable_deep_supervision)
        self.network.train(was_training)
        if not losses:
            return {"jt_mid_val_loss": float("nan"),
                    "jt_mid_val_pseudo_dice": float("nan")}
        tp = np.sum(tps, 0); fp = np.sum(fps, 0); fn = np.sum(fns, 0)
        dice = [2 * i / (2 * i + j + k) for i, j, k in zip(tp, fp, fn)]
        return {
            "jt_mid_val_loss": float(np.mean(losses)),
            "jt_mid_val_pseudo_dice": float(np.nanmean(dice)),
        }


class nnUNetTrainer_JTC(JTTrainerBase):
    """JT-C: early data only, one update per early batch."""

    join_mid = False


class nnUNetTrainer_JTJ(JTTrainerBase):
    """JT-J: early + mid, one paired update per early batch, L_e + L_m."""

    join_mid = True


class nnUNetTrainer_JTCScaleAug(JTTrainerBase):
    """JT-C reproduction with a single augmentation change: SpatialTransform
    scaling range (0.7, 1.4) -> (0.714, 2.222); ``p_scaling`` stays 0.2.

    Everything else (network, loss, optimizer, sampling, other augmentations,
    epochs, validation/model selection) is inherited unchanged from the stock
    nnU-Net pipeline used by ``nnUNetTrainer_JTC``.  Implemented by calling the
    stock ``get_training_transforms`` and replacing ONLY the ``scaling``
    attribute of the ``SpatialTransform`` it produced, so no other transform
    setting can drift.
    """

    join_mid = False
    # batchgeneratorsv2 scaling is a coordinate scale (larger = smaller
    # objects).  This interval corresponds to object-size factors
    # 1/2.222..1/0.714 = 0.45..1.40; it therefore extends compression down to
    # 0.45 while retaining the stock upper (magnification) end, 1.40.
    scaling_range = (0.714, 2.222)

    @staticmethod
    def get_training_transforms(
            patch_size, rotation_for_DA, deep_supervision_scales, mirror_axes,
            do_dummy_2d_data_aug, use_mask_for_norm=None, is_cascaded=False,
            foreground_labels=None, regions=None, ignore_label=None):
        from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
        from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform
        transforms = nnUNetTrainer.get_training_transforms(
            patch_size, rotation_for_DA, deep_supervision_scales, mirror_axes,
            do_dummy_2d_data_aug, use_mask_for_norm=use_mask_for_norm,
            is_cascaded=is_cascaded, foreground_labels=foreground_labels,
            regions=regions, ignore_label=ignore_label)
        n = 0
        for t in transforms.transforms:
            if isinstance(t, SpatialTransform):
                t.scaling = nnUNetTrainer_JTCScaleAug.scaling_range
                n += 1
        if n != 1:
            raise RuntimeError(
                f"expected exactly 1 SpatialTransform, found {n}; refusing to "
                "silently train with a different augmentation stack")
        return transforms

    def initialize(self):
        super().initialize()
        self.print_to_log_file(
            "JT-C-ScaleAug: SpatialTransform scaling="
            f"{self.scaling_range} (object-size 0.45..1.40), "
            "p_scaling=0.2, p_synchronize_scaling_across_axes=1")


class nnUNetTrainer_JTJBalanced(JTTrainerBase):
    """JT-J-Balanced: same as JT-J but L_total = L_early + 0.37 * L_mid.

    Sole difference from ``nnUNetTrainer_JTJ``: the fixed mid-loss scale.  It
    reuses the *existing* ``mid_loss_weight`` hook in ``train_step`` -- the
    network, decoders, data routing, labels and losses are untouched.
    """

    join_mid = True
    mid_loss_weight = 0.37


class nnUNetTrainer_JTCSoftCentroid(JTTrainerBase):
    """JT-C + differentiable ID1 (thoracic vertebra) centroid supervision.

    Identical to ``nnUNetTrainer_JTC`` in every respect -- same network, same
    frozen ``fold_0_init.pth``, same early-only data pipeline, same optimizer /
    LR / update count / 300-epoch horizon, same early-validation EMA pseudo-Dice
    model selection, Mid branch never updated -- except the early training loss
    gains one term:

        L_total = L_early + lambda_centroid * L_centroid

    where ``L_centroid`` is the per-case SmoothL1 distance between the
    differentiable ID1 softmax-probability centroid and the GT ID1-mask centroid
    at the highest-resolution early logits (``experiments/JT/jt_softcentroid.py``).

    ``lambda_centroid`` is a fixed, pre-registered constant (see
    ``experiments/JT/softcentroid_lambda_rationale.md``); it is NOT tuned on the
    validation set.  Validation, inference, post-processing, Dice/CE and the Mid
    branch are untouched.
    """

    join_mid = False
    # Fixed, pre-registered per experiments/JT/softcentroid_lambda_rationale.md
    lambda_centroid = 0.1

    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.softcentroid_loss = SoftCentroidLoss(class_index=ID1_INDEX)
        self._jt_sc_last = {}

    def train_step(self, batch: dict) -> dict:
        # Early-only path (identical to JT-C); add the centroid term.
        data_e, target_e = self._to_device(batch)
        self._jt_batches_seen += 1

        self.optimizer.zero_grad(set_to_none=True)
        ctx = (autocast(self.device.type, enabled=True)
               if self.device.type == "cuda" else dummy_context())
        with ctx:
            out_e = self._forward_early(data_e)
            l_e = self.loss_early(out_e, target_e)
            # highest-resolution early logits / labels (deep supervision level 0)
            logits_full = out_e[0] if isinstance(out_e, (list, tuple)) else out_e
            target_full = target_e[0] if isinstance(target_e, (list, tuple)) else target_e
            l_c = self.softcentroid_loss(logits_full, target_full)
            loss = self.early_loss_weight * l_e + self.lambda_centroid * l_c
        self._jt_sc_last = dict(self.softcentroid_loss.last_diagnostics)
        self._backward_step(loss)
        return {
            "loss": float(loss.detach().cpu()),
            "loss_early": float(l_e.detach().cpu()),
            "loss_mid": 0.0,
            "loss_centroid": float(l_c.detach().cpu()),
        }

    def on_train_epoch_end(self, train_outputs):
        outputs = collate_outputs(train_outputs)
        loss_here = float(np.mean(outputs["loss"]))
        early_here = float(np.mean(outputs["loss_early"]))
        cent_here = float(np.mean(outputs["loss_centroid"])) if "loss_centroid" in outputs else float("nan")
        self.logger.log("train_losses", loss_here, self.current_epoch)
        self.print_to_log_file(
            f"JT-SoftCentroid train loss: total={loss_here:.4f} "
            f"early={early_here:.4f} centroid={cent_here:.4f} "
            f"lambda={self.lambda_centroid}")

    def initialize(self):
        super().initialize()
        self.print_to_log_file(
            f"JT-C-SoftCentroid: lambda_centroid={self.lambda_centroid} "
            f"(fixed, pre-registered; early ID1 only; Mid branch unchanged)")

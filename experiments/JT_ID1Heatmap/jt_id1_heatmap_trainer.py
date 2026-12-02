"""JT-C-ID1Heatmap: JT-C + a 1x1-conv ID1 Gaussian-heatmap auxiliary head.

Baseline is JT-C (shared encoder + early/mid decoders, frozen
``fold_0_init.pth``, EARLY data only, 300 epochs, mid branch never updated).
The only change is one extra training-only term on the Early branch:

    L_total = L_JTC + lambda_heatmap * MSE(Sigmoid(head), GT heatmap)

The head reads the *highest-resolution* early-decoder feature
(``early_decoder.stages[-1]``, i.e. the level-0 feature that feeds the 7-class
segmentation head), is a single ``1x1 Conv(C -> 1)`` + Sigmoid, and its GT is a
peak-1 Gaussian (sigma = 5 px) at the centroid of the *spatially augmented* ID1
mask. Nothing changes at validation/inference: ``forward`` still returns the
7-class segmentation output only, and the geometry pipeline is untouched.

Unchanged relative to JT-C: network body, 7-class output, Dice+CE, optimizer,
LR schedule, seed, batch, iteration counts, 300-epoch horizon and the
early-validation EMA pseudo-Dice model-selection rule.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import torch
from torch import autocast

from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.utilities.collate_outputs import collate_outputs
from nnunetv2.utilities.helpers import dummy_context

from experiments.JT.jt_dataloader import make_train_val_loaders
from experiments.JT.jt_trainer import EARLY_NUM_CLASSES, MID_NUM_CLASSES, JTTrainerBase, unwrap
from experiments.JT.jt_unet import JTPlainConvUNet

from .jt_id1_heatmap import ID1HeatmapHead, heatmap_mse_loss
from .jt_id1_heatmap_dataloader import ID1HeatmapDataLoader

__all__ = ["JTCID1HeatmapUNet", "nnUNetTrainer_JTCID1Heatmap", "DEFAULT_LAMBDA"]

# Fixed, pre-registered weight (chosen from ONE representative batch's gradient
# scale: 0.10 x 1.577 / 0.02215 = 7.12, rounded to 7.1; see
# scripts/29_probe_jt_c_id1heatmap_lambda.py + probe/gradient_scale_probe.json).
# Never tuned on validation.
DEFAULT_LAMBDA = float(os.environ.get("JT_HEATMAP_LAMBDA", "7.1"))
HEATMAP_SEED = int(os.environ.get("JT_HEATMAP_SEED", "20261201"))
HEATMAP_BIAS_INIT = -4.6


class JTCID1HeatmapUNet(JTPlainConvUNet):
    """``JTPlainConvUNet`` + ``id1_heatmap_head`` on the level-0 decoder feature.

    All original parameters keep their original names/order; the only extra
    keys are ``id1_heatmap_head.*`` (excluded from the frozen init).
    """

    def __init__(self, *args, heatmap_in_channels: int | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        if heatmap_in_channels is None:
            heatmap_in_channels = int(self.early_decoder.stages[-1].convs[-1].conv.out_channels)
        self.heatmap_in_channels = int(heatmap_in_channels)
        self.id1_heatmap_head = ID1HeatmapHead(self.heatmap_in_channels)

    # --------------------------------------------------------------- forward
    def forward(self, x, branch: str = "early", return_heatmap: bool = False):
        skips = self.encoder(x)
        if branch != "early" or not return_heatmap:
            return self.branch_decoder(branch)(skips)
        return self._early_forward_with_heatmap(skips)

    def forward_with_heatmap(self, x):
        """``(early_seg_outputs, heatmap_probabilities)`` -- training only."""
        return self._early_forward_with_heatmap(self.encoder(x))

    def _early_forward_with_heatmap(self, skips):
        dec = self.early_decoder
        lres_input = skips[-1]
        seg_outputs = []
        features = None
        for s in range(len(dec.stages)):
            x = dec.transpconvs[s](lres_input)
            x = torch.cat((x, skips[-(s + 2)]), 1)
            x = dec.stages[s](x)
            if dec.deep_supervision:
                seg_outputs.append(dec.seg_layers[s](x))
            elif s == (len(dec.stages) - 1):
                seg_outputs.append(dec.seg_layers[-1](x))
            lres_input = x
            features = x                      # last stage == level 0 (768^2)
        seg_outputs = seg_outputs[::-1]       # highest resolution first
        seg = seg_outputs if dec.deep_supervision else seg_outputs[0]
        return seg, self.id1_heatmap_head(features)


class nnUNetTrainer_JTCID1Heatmap(JTTrainerBase):
    """JT-C + fixed-weight ID1 Gaussian-heatmap auxiliary supervision."""

    join_mid = False
    lambda_heatmap = DEFAULT_LAMBDA

    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self._jt_hm_last = {}
        self._jt_heatmap_init = None

    # ------------------------------------------------------------- network
    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager,
                                   num_input_channels: int, num_output_channels: int,
                                   enable_deep_supervision: bool = True):
        # Same construction/seed order as JTTrainerBase, only the subclass and
        # the extra head differ. Every original tensor is overwritten by the
        # frozen init afterwards, so the head constructor's RNG use cannot
        # perturb the JT-C starting point.
        if num_output_channels != EARLY_NUM_CLASSES:
            raise RuntimeError(
                f"early plans declare {num_output_channels} classes, expected "
                f"{EARLY_NUM_CLASSES}")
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
        net = JTCID1HeatmapUNet(
            input_channels=num_input_channels,
            num_classes=EARLY_NUM_CLASSES,
            mid_num_classes=MID_NUM_CLASSES,
            deep_supervision=enable_deep_supervision,
            **kwargs)
        net.apply(net.initialize)
        return net

    # ------------------------------------------------------------ frozen init
    HEAD_PREFIX = "id1_heatmap_head."

    def _head_keys(self, keys):
        return {k for k in keys if k.startswith(self.HEAD_PREFIX)}

    def _init_heatmap_head(self, net):
        """Deterministic, independent He init of the new head (never in the file)."""
        gen = torch.Generator(device="cpu").manual_seed(HEATMAP_SEED)
        module = net.id1_heatmap_head
        with torch.no_grad():
            w = torch.empty_like(module.conv.weight.detach(), device="cpu")
            torch.nn.init.kaiming_normal_(w, a=1e-2, generator=gen)
            module.conv.weight.copy_(w.to(module.conv.weight.device))
            if module.conv.bias is not None:
                # CenterNet-style prior: sigmoid(-4.6) ~= 0.01 background mass,
                # avoiding an initial "always foreground" heatmap. The head is
                # still independently and deterministically initialised.
                module.conv.bias.fill_(HEATMAP_BIAS_INIT)
        h = hashlib.sha256()
        for name, p in module.state_dict().items():
            h.update(name.encode())
            h.update(p.detach().cpu().contiguous().numpy().tobytes())
        self._jt_heatmap_init = {
            "seed": HEATMAP_SEED,
            "in_channels": int(net.heatmap_in_channels),
            "params": int(sum(p.numel() for p in module.parameters())),
            "state_digest": h.hexdigest(),
        }
        return self._jt_heatmap_init

    def apply_frozen_initialisation(self):
        """Load ``fold_0_init.pth`` into every ORIGINAL tensor, leave head fresh."""
        path = self.jt_init_checkpoint
        if not os.path.isfile(path):
            raise RuntimeError(f"JT_INIT_CHECKPOINT does not exist: {path}")
        blob = torch.load(path, map_location="cpu", weights_only=False)
        state = blob["network_weights"]
        net = unwrap(self.network)
        current = net.state_dict()
        head_keys = self._head_keys(current)
        if not head_keys:
            raise RuntimeError("heatmap head parameters missing from the network")
        if self._head_keys(state):
            raise RuntimeError(
                "frozen init unexpectedly contains heatmap-head tensors; refusing "
                "to silently reuse pre-trained head weights")

        expected = {k: v for k, v in current.items() if k not in head_keys}
        missing = sorted(set(expected) - set(state))
        unexpected = sorted(set(state) - set(expected))
        mismatched = [
            {"key": k, "net": list(expected[k].shape), "file": list(state[k].shape)}
            for k in expected if k in state and tuple(state[k].shape) != tuple(expected[k].shape)]
        if missing or unexpected or mismatched:
            raise RuntimeError(
                "frozen JT initialisation rejected: "
                f"missing={missing[:5]} ({len(missing)}), "
                f"unexpected={unexpected[:5]} ({len(unexpected)}), "
                f"shape_mismatch={mismatched[:5]} ({len(mismatched)})")

        self._init_heatmap_head(net)
        current = net.state_dict()
        head_before = {k: v.detach().cpu().clone() for k, v in current.items() if k in head_keys}

        with torch.no_grad():
            for key, value in expected.items():
                current[key].copy_(state[key].to(device=current[key].device,
                                                 dtype=current[key].dtype))
        after = net.state_dict()
        bad = [k for k in expected
               if not torch.equal(after[k].detach().cpu(),
                                  state[k].detach().to(torch.float32).cpu())]
        if bad:
            raise RuntimeError(
                f"{len(bad)} tensors differ from the frozen init file: {bad[:5]}")
        changed_head = [k for k in head_keys
                        if not torch.equal(after[k].detach().cpu(), head_before[k])]
        if changed_head:
            raise RuntimeError(
                f"heatmap head was modified by the frozen init: {changed_head[:5]}")

        audit = {
            "mode": "frozen_init_checkpoint_plus_fresh_heatmap_head",
            "init_checkpoint": os.path.abspath(path),
            "init_sha256": blob.get("sha256"),
            "init_seed": blob.get("seed"),
            "init_created_utc": blob.get("created_utc"),
            "tensors_loaded_from_init": len(expected),
            "heatmap_head_tensors_excluded": len(head_keys),
            "heatmap_head_keys": sorted(head_keys),
            "heatmap_head": self._jt_heatmap_init,
            "lambda_heatmap": self.lambda_heatmap,
            "parameter_digest": hashlib.sha256(
                b"".join(n.encode() + p.detach().cpu().contiguous().numpy().tobytes()
                         for n, p in net.named_parameters())).hexdigest(),
            "arm": "JT-C-ID1Heatmap",
            "fold": self.fold,
        }
        self._jt_audit = audit
        self.print_to_log_file(
            f"JT-C-ID1Heatmap frozen init OK: {len(expected)} tensors from file, "
            f"{len(head_keys)} head tensors fresh (seed={HEATMAP_SEED}, "
            f"lambda={self.lambda_heatmap}), file_sha256="
            f"{(audit['init_sha256'] or 'n/a')[:12]}")
        if self.jt_audit_dir:
            self.write_audit(audit)

    def write_audit(self, audit):
        import json
        os.makedirs(self.jt_audit_dir, exist_ok=True)
        path = os.path.join(self.jt_audit_dir, f"jt_init_id1heatmap_fold_{self.fold}.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(audit, fh, indent=2, ensure_ascii=False)
        self.print_to_log_file(f"JT init audit -> {path}")

    # ------------------------------------------------------------ dataloaders
    def get_dataloaders(self):
        """Identical to JT-C except the *training* loader also emits heatmaps."""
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
        dl_tr = ID1HeatmapDataLoader(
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
        self.dataloader_mid = None
        self._jt_mid_val_loader = None
        return tr, val

    # -------------------------------------------------------------- train step
    def train_step(self, batch: dict) -> dict:
        data_e, target_e = self._to_device(batch)
        heat_gt = batch["heatmap"].to(self.device, non_blocking=True).float()
        heat_valid = batch["heatmap_valid"].to(self.device, non_blocking=True)
        self._jt_batches_seen += 1

        self.optimizer.zero_grad(set_to_none=True)
        ctx = (autocast(self.device.type, enabled=True)
               if self.device.type == "cuda" else dummy_context())
        with ctx:
            out_e, heat_pred = self.network(data_e, branch="early", return_heatmap=True)
            l_e = self.loss_early(out_e, target_e)
            l_h = heatmap_mse_loss(heat_pred, heat_gt, valid=heat_valid)
            loss = self.early_loss_weight * l_e + self.lambda_heatmap * l_h
        self._jt_hm_last = {
            "n_valid": int(heat_valid.sum().detach().cpu()),
            "peak_mean": float(heat_pred.detach().amax(dim=(1, 2, 3)).mean().cpu()),
            "mse_unweighted": float(heatmap_mse_loss(
                heat_pred.detach(), heat_gt, valid=heat_valid).cpu()),
        }
        self._backward_step(loss)
        return {
            "loss": float(loss.detach().cpu()),
            "loss_early": float(l_e.detach().cpu()),
            "loss_mid": 0.0,
            "loss_heatmap": float(l_h.detach().cpu()),
        }

    def on_train_epoch_end(self, train_outputs):
        outputs = collate_outputs(train_outputs)
        loss_here = float(np.mean(outputs["loss"]))
        early_here = float(np.mean(outputs["loss_early"]))
        heat_here = float(np.mean(outputs["loss_heatmap"])) if "loss_heatmap" in outputs else float("nan")
        self.logger.log("train_losses", loss_here, self.current_epoch)
        self.print_to_log_file(
            f"JT-ID1Heatmap train loss: total={loss_here:.4f} "
            f"early={early_here:.4f} heatmap_mse={heat_here:.6f} "
            f"lambda={self.lambda_heatmap} valid_frac={self._jt_hm_last.get('n_valid', 0)}"
            f"/{self.batch_size} peak={self._jt_hm_last.get('peak_mean', float('nan')):.4f}")

    def initialize(self):
        super().initialize()
        net = unwrap(self.network)
        n_params = sum(p.numel() for p in net.id1_heatmap_head.parameters())
        self.print_to_log_file(
            f"JT-C-ID1Heatmap: head=1x1Conv({net.heatmap_in_channels}->1)+Sigmoid, "
            f"{n_params} params, sigma=5px, lambda_heatmap={self.lambda_heatmap} "
            f"(fixed; early ID1 only; segmentation output/inference unchanged)")

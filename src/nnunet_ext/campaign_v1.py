"""nnU-Net trainers for the protocol-matched next-round Fold-0 pilots."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch
from batchgenerators.dataloading.single_threaded_augmenter import (
    SingleThreadedAugmenter,
)
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.helpers import dummy_context
from torch import autocast

try:
    from experiments.NEXT_ROUND_CAMPAIGN_V1.modules import build_campaign_network
    from experiments.measurement_aware.torch_geometry import (
        double_angle,
        soft_card_axis,
        soft_region_axis,
    )
except ModuleNotFoundError:
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
    from experiments.NEXT_ROUND_CAMPAIGN_V1.modules import build_campaign_network
    from experiments.measurement_aware.torch_geometry import (
        double_angle,
        soft_card_axis,
        soft_region_axis,
    )

__all__ = [
    "nnUNetTrainer_CampaignBaseline",
    "nnUNetTrainer_CampaignRRG",
    "nnUNetTrainer_CampaignFiLM",
    "nnUNetTrainer_CampaignLAEA",
    "nnUNetTrainer_CampaignSTAG",
    "nnUNetTrainer_CampaignAHD",
    "nnUNetTrainer_CampaignFiLM_LAEA",
    "nnUNetTrainer_CampaignFiLM_AHD",
    "nnUNetTrainer_CampaignRRG_LAEA",
    "nnUNetTrainer_CampaignRRG_AHD",
]

_ROOT = Path(__file__).resolve().parents[2]
_CAMPAIGN_PREFIXES = ("rrg.", "film.", "stag.", "laea.", "ahd.")


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _set_determinism(seed: int) -> None:
    _seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True, warn_only=True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def _load_init_snapshot(network, init_path: str, mode: str) -> dict:
    """Load a frozen base-network snapshot while leaving new modules random.

    ``local/sel_enc_f0/init/e0r_init_v1.pth`` contains the 396-key
    PlainConvUNet state dict.  Campaign modules are added on top of that base
    network, so only exactly matching keys are copied.  Fail closed on an
    unexpected base-key mismatch; otherwise different arms would silently
    start from different backbones.
    """
    path = Path(init_path)
    if not path.is_absolute():
        path = _ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"CAMPAIGN_INIT snapshot not found: {path}")
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    source = checkpoint.get("network_weights", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    if not isinstance(source, dict):
        raise RuntimeError(f"CAMPAIGN_INIT does not contain a state dict: {path}")
    source = {
        (key[7:] if isinstance(key, str) and key.startswith("module.") else key): value
        for key, value in source.items()
    }
    destination = network.state_dict()
    matched = {
        key: value for key, value in source.items()
        if key in destination and tuple(destination[key].shape) == tuple(value.shape)
    }
    missing, unexpected = network.load_state_dict(matched, strict=False)
    unexpected = list(unexpected)
    base_missing = [key for key in missing if not key.startswith(_CAMPAIGN_PREFIXES)]
    if unexpected or base_missing:
        raise RuntimeError(
            f"CAMPAIGN_INIT mismatch mode={mode}: unexpected={unexpected[:8]} "
            f"base_missing={base_missing[:8]}"
        )
    return {
        "path": str(path),
        "loaded_base_keys": int(len(matched)),
        "new_module_keys": int(len(missing)),
    }


def _reseed_step(seed: int, epoch: int, iteration: int) -> None:
    step_seed = (int(seed) + 1_000_003 * int(epoch) + 9_176 * int(iteration)) % (2**63 - 1)
    random.seed(step_seed)
    np.random.seed(step_seed % (2**32))
    torch.manual_seed(step_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(step_seed)


class _CampaignBase(nnUNetTrainer):
    campaign_mode = "baseline"
    aux_weight = 0.0

    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device("cuda")):
        self.campaign_seed = int(os.environ.get("CAMPAIGN_SEED", "42"))
        self.campaign_epochs = int(os.environ.get("CAMPAIGN_EPOCHS", "60"))
        self.batch_seed = self.campaign_seed + 1000
        _set_determinism(self.campaign_seed)
        super().__init__(plans, configuration, fold, dataset_json, device=device)
        self.num_epochs = self.campaign_epochs
        self.disable_checkpointing = False
        self.print_to_log_file(
            f"CAMPAIGN-V1 mode={self.campaign_mode} seed={self.campaign_seed} "
            f"epochs={self.num_epochs} aux_weight={self.aux_weight} "
            f"init={os.environ.get('CAMPAIGN_INIT', '').strip() or 'scratch'}"
        )

    @classmethod
    def build_network_architecture(cls, plans_manager, configuration_manager,
                                   num_input_channels: int, num_output_channels: int,
                                   enable_deep_supervision: bool = True):
        return build_campaign_network(
            configuration_manager, num_input_channels, num_output_channels,
            enable_deep_supervision, cls.campaign_mode,
        )

    def _do_i_compile(self) -> bool:
        return False

    def initialize(self):
        _set_determinism(self.campaign_seed)
        super().initialize()
        init_path = os.environ.get("CAMPAIGN_INIT", "").strip()
        if init_path:
            info = _load_init_snapshot(self.network, init_path, self.campaign_mode)
            self.print_to_log_file(
                f"CAMPAIGN-V1 init={info['path']} base_keys={info['loaded_base_keys']} "
                f"new_module_keys={info['new_module_keys']}"
            )

    def get_dataloaders(self):
        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)
        patch_size = self.configuration_manager.patch_size
        ds_scales = self._get_deep_supervision_scales()
        rotation, dummy2d, initial_patch, mirror = (
            self.configure_rotation_dummyDA_mirroring_and_inital_patch_size())
        tr_transforms = self.get_training_transforms(
            patch_size, rotation, ds_scales, mirror, dummy2d,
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
        dataset_tr, dataset_val = self.get_tr_and_val_datasets()
        dl_tr = nnUNetDataLoader(
            dataset_tr, self.batch_size, initial_patch,
            self.configuration_manager.patch_size, self.label_manager,
            oversample_foreground_percent=self.oversample_foreground_percent,
            sampling_probabilities=None, pad_sides=None,
            transforms=tr_transforms,
            probabilistic_oversampling=self.probabilistic_oversampling)
        dl_val = nnUNetDataLoader(
            dataset_val, self.batch_size,
            self.configuration_manager.patch_size,
            self.configuration_manager.patch_size, self.label_manager,
            oversample_foreground_percent=self.oversample_foreground_percent,
            sampling_probabilities=None, pad_sides=None,
            transforms=val_transforms,
            probabilistic_oversampling=self.probabilistic_oversampling)
        dl_tr.rs = np.random.RandomState(self.batch_seed)
        dl_val.rs = np.random.RandomState(self.batch_seed + 1)
        return SingleThreadedAugmenter(dl_tr, None), SingleThreadedAugmenter(dl_val, None)

    def on_train_start(self):
        super().on_train_start()
        _set_determinism(self.campaign_seed)

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        _set_determinism(self.campaign_seed * 10000 + int(self.current_epoch))

    def run_training(self):
        _set_determinism(self.campaign_seed)
        self.on_train_start()
        for epoch in range(self.current_epoch, self.num_epochs):
            self.on_epoch_start()
            self.on_train_epoch_start()
            outputs = []
            for iteration in range(self.num_iterations_per_epoch):
                _reseed_step(self.batch_seed, epoch, iteration)
                outputs.append(self.train_step(next(self.dataloader_train)))
            self.on_train_epoch_end(outputs)
            with torch.no_grad():
                self.on_validation_epoch_start()
                val_outputs = []
                for _ in range(self.num_val_iterations_per_epoch):
                    val_outputs.append(self.validation_step(next(self.dataloader_val)))
                self.on_validation_epoch_end(val_outputs)
            self.on_epoch_end()
        self.on_train_end()


class nnUNetTrainer_CampaignBaseline(_CampaignBase):
    campaign_mode = "baseline"


class nnUNetTrainer_CampaignRRG(_CampaignBase):
    campaign_mode = "rrg"


class nnUNetTrainer_CampaignFiLM(_CampaignBase):
    campaign_mode = "film"


class nnUNetTrainer_CampaignSTAG(_CampaignBase):
    campaign_mode = "stag"


class nnUNetTrainer_CampaignLAEA(_CampaignBase):
    campaign_mode = "laea"
    aux_weight = 0.10

    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device=device)
        self.aux_weight = float(os.environ.get("CAMPAIGN_AUX_WEIGHT", str(self.aux_weight)))

    @staticmethod
    def _gt_axial_targets(target_full: torch.Tensor):
        target = target_full.detach().float()
        if target.ndim == 4:
            target = target[:, 0]
        target = torch.where(target < 0, torch.zeros_like(target), target)
        gt4 = (target == 4).float()
        gt5 = (target == 5).float()
        a4, m4, _ = soft_region_axis(gt4)
        a5, m5, _ = soft_region_axis(gt5)
        a_card, card_valid = soft_card_axis(gt4, gt5)
        q4 = double_angle(torch.where(torch.isfinite(a4), a4, torch.zeros_like(a4)))
        q5 = double_angle(torch.where(torch.isfinite(a5), a5, torch.zeros_like(a5)))
        q_card = double_angle(torch.where(torch.isfinite(a_card), a_card, torch.zeros_like(a_card)))
        return {
            "q4": q4, "q5": q5, "q_card": q_card,
            "v4": (m4 > 1e-6) & torch.isfinite(a4),
            "v5": (m5 > 1e-6) & torch.isfinite(a5),
            "v_card": card_valid,
            "heart": (gt4 + gt5).clamp_max(1.0),
        }

    def _aux_loss(self, aux: dict, target_full: torch.Tensor) -> tuple[torch.Tensor, dict]:
        tgt = self._gt_axial_targets(target_full)
        zero = aux["aggregate"].sum() * 0.0

        def cosine_loss(pred, target, valid):
            dot = (pred * target).sum(dim=-1)
            return ((1.0 - dot) * valid.float()).sum() / valid.float().sum().clamp_min(1.0)

        l_global = cosine_loss(aux["aggregate"], tgt["q_card"], tgt["v_card"])
        l4 = cosine_loss(aux["v4"], tgt["q4"], tgt["v4"])
        l5 = cosine_loss(aux["v5"], tgt["q5"], tgt["v5"])
        local_dot = (aux["q"] * tgt["q_card"][..., None, None]).sum(dim=1)
        den = tgt["heart"].sum().clamp_min(1.0)
        l_local = ((1.0 - local_dot) * tgt["heart"]).sum() / den
        # Keep the two-region gate from saturating; no target angle is used here.
        l_gate = torch.relu(aux["lambda"].max(dim=-1).values - 0.90).mean()
        loss = l_global + 0.25 * (l4 + l5) + 0.10 * l_local + 0.05 * l_gate
        if not torch.isfinite(loss):
            loss = zero
        return loss, {
            "laea_global": float(l_global.detach()),
            "laea_region": float((l4 + l5).detach()),
            "laea_local": float(l_local.detach()),
            "laea_lambda4": float(aux["lambda"][:, 0].mean().detach()),
            "laea_lambda5": float(aux["lambda"][:, 1].mean().detach()),
        }

    def train_step(self, batch):
        data = batch["data"]
        target = batch["target"]
        data = data.to(self.device, non_blocking=True)
        target = ([t.to(self.device, non_blocking=True) for t in target]
                  if isinstance(target, list) else target.to(self.device, non_blocking=True))
        target_full = target[0] if isinstance(target, list) else target

        self.optimizer.zero_grad(set_to_none=True)
        with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            output, aux = self.network.forward_with_aux(data)
            l_seg = self.loss(output, target)
            l_aux, aux_diag = self._aux_loss(aux, target_full)
            loss = l_seg + self.aux_weight * l_aux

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
        out = {"loss": loss.detach().cpu().numpy(),
               "loss_seg": float(l_seg.detach()),
               "loss_aux": float(l_aux.detach())}
        out.update(aux_diag)
        return out


class nnUNetTrainer_CampaignAHD(_CampaignBase):
    campaign_mode = "ahd"
    aux_weight = 0.10

    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device=device)
        self.aux_weight = float(os.environ.get("CAMPAIGN_AUX_WEIGHT", str(self.aux_weight)))

    def _aux_loss(self, aux: dict, target_full: torch.Tensor) -> tuple[torch.Tensor, dict]:
        tgt = nnUNetTrainer_CampaignLAEA._gt_axial_targets(target_full)

        def cosine_loss(pred, target, valid):
            dot = (pred * target).sum(dim=-1)
            return ((1.0 - dot) * valid.float()).sum() / valid.float().sum().clamp_min(1.0)

        l_global = cosine_loss(aux["q_global"], tgt["q_card"], tgt["v_card"])
        l4 = cosine_loss(aux["q4"], tgt["q4"], tgt["v4"])
        l5 = cosine_loss(aux["q5"], tgt["q5"], tgt["v5"])
        # Encourage non-degenerate hypotheses without prescribing a fixed entropy.
        entropy = -(aux["probs_global"] * torch.log(aux["probs_global"].clamp_min(1e-6))).sum(dim=-1).mean()
        max_entropy = torch.log(torch.tensor(float(aux["probs_global"].shape[-1]),
                                               device=aux["probs_global"].device))
        l_ent = torch.relu(entropy - 0.90 * max_entropy)
        loss = l_global + 0.25 * (l4 + l5) + 0.05 * l_ent
        if not torch.isfinite(loss):
            loss = aux["q_global"].sum() * 0.0
        return loss, {
            "ahd_global": float(l_global.detach()),
            "ahd_region": float((l4 + l5).detach()),
            "ahd_entropy": float(entropy.detach()),
            "ahd_concentration": float(aux["concentration"].mean().detach()),
        }

    def train_step(self, batch):
        data = batch["data"]
        target = batch["target"]
        data = data.to(self.device, non_blocking=True)
        target = ([t.to(self.device, non_blocking=True) for t in target]
                  if isinstance(target, list) else target.to(self.device, non_blocking=True))
        target_full = target[0] if isinstance(target, list) else target

        self.optimizer.zero_grad(set_to_none=True)
        with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            output, aux = self.network.forward_with_aux(data)
            l_seg = self.loss(output, target)
            l_aux, aux_diag = self._aux_loss(aux, target_full)
            loss = l_seg + self.aux_weight * l_aux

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
        out = {"loss": loss.detach().cpu().numpy(),
               "loss_seg": float(l_seg.detach()),
               "loss_aux": float(l_aux.detach())}
        out.update(aux_diag)
        return out


class nnUNetTrainer_CampaignFiLM_LAEA(nnUNetTrainer_CampaignLAEA):
    campaign_mode = "film_laea"


class nnUNetTrainer_CampaignFiLM_AHD(nnUNetTrainer_CampaignAHD):
    campaign_mode = "film_ahd"


class nnUNetTrainer_CampaignRRG_LAEA(nnUNetTrainer_CampaignLAEA):
    campaign_mode = "rrg_laea"


class nnUNetTrainer_CampaignRRG_AHD(nnUNetTrainer_CampaignAHD):
    campaign_mode = "rrg_ahd"


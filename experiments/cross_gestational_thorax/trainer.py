"""Four deterministic cross-gestational thorax routes.

Mid-trimester pretraining on Dataset507 (890 cases, 300 epochs):
  binary : internal ID6 (formal ID6+ID8 already merged) -> 2-class UNet.
  sdf    : binary + per-batch SDF SmoothL1 auxiliary loss (lambda=0.1).
  awcl   : binary + bounded pixel supervised contrastive loss (lambda=0.1),
           sampled using an independent NumPy RNG.

Early-trimester adaptation on Dataset501 (7 classes, 300 epochs):
  early_binary/sdf/awcl : encoder-only transfer from the route's trained mid
                          checkpoint, fresh decoder/7-class head.
  proto                  : encoder-only transfer from trained Binary encoder +
                          frozen Binary teacher prototype loss (lambda=0.1).
"""
from __future__ import annotations

import hashlib
import json
import os
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.dataloading.nnunet_dataset import (
    nnUNetBaseDataset, infer_dataset_class)
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter

from .losses import (
    FeatureQueue, balanced_contrastive_loss, prototype_cosine_loss, sdf_loss)
from .network import CrossGestationalPlainConvUNet

SEED_ENV = "CG_THORAX_SEED"
BATCH_SEED_ENV = "CG_THORAX_BATCH_SEED"
MID_CKPT_ENV = "CG_THORAX_MID_CHECKPOINT"
TEACHER_CKPT_ENV = "CG_THORAX_TEACHER_CHECKPOINT"
MID_DATA_DIR_ENV = "CG_THORAX_MID_DATA_DIR"
INIT_ENV = "CG_THORAX_INIT_SNAPSHOT"
DEFAULT_SEED = 42
POSITIVE_IDS = (6,)
AUX_LAMBDA = 0.1


def set_global_determinism(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True, warn_only=True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def reseed_for_step(batch_seed: int, epoch: int, iteration: int) -> None:
    seed = (int(batch_seed) + 1_000_003 * int(epoch) + 9_176 * int(iteration)) % (2**63 - 1)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def unwrap(net):
    from torch._dynamo import OptimizedModule
    from torch.nn.parallel import DistributedDataParallel as DDP
    if isinstance(net, DDP):
        net = net.module
    if isinstance(net, OptimizedModule):
        net = net._orig_mod
    return net


def load_weights_only(path: str) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    weights = ckpt.get("network_weights", ckpt)
    if not isinstance(weights, dict):
        raise RuntimeError(f"no network weights in {path}")
    out = {}
    for key, value in weights.items():
        for prefix in ("module.", "_orig_mod."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        out[key] = value.detach().cpu()
    return out


def transfer_encoder(net, source: dict) -> dict:
    sd = net.state_dict()
    enc_keys = sorted(k for k in sd if k.startswith("encoder."))
    if not enc_keys:
        raise RuntimeError("network has no encoder tensors")
    missing = [k for k in enc_keys if k not in source]
    bad_shapes = [k for k in enc_keys if k in source and tuple(source[k].shape) != tuple(sd[k].shape)]
    if missing or bad_shapes:
        raise RuntimeError(f"encoder transfer incompatible: missing={missing[:4]} mismatch={bad_shapes[:4]}")
    unique = {}
    for name, param in net.named_parameters():
        if name.startswith("encoder."):
            unique.setdefault(id(param), (name, param))
    for name, param in unique.values():
        if name not in source:
            raise RuntimeError(f"missing unique encoder parameter: {name}")
        with torch.no_grad():
            param.copy_(source[name].to(device=param.device, dtype=param.dtype))
    # Verify on unique parameters because decoder.encoder is an alias of encoder
    # and must change identically with it.
    after = net.state_dict()
    bad = []
    for name, param in unique.values():
        if not torch.equal(param.detach().cpu(), source[name].detach().cpu().to(param.dtype)):
            bad.append(name)
    if bad:
        raise RuntimeError(f"encoder transfer verification failed: {bad[:4]}")
    return {"encoder_entries": len(enc_keys), "encoder_unique_parameters": len(unique),
            "state_dict_encoder_keys_verified": len(enc_keys)}


def encoder_sha256(net) -> str:
    h = hashlib.sha256()
    for name, param in sorted(net.named_parameters()):
        if name.startswith("encoder."):
            h.update(name.encode("utf-8"))
            h.update(param.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def apply_init_snapshot(net, path: str) -> dict:
    source = load_weights_only(path)
    sd = net.state_dict()
    missing = [k for k in sd if k not in source]
    bad = [k for k in sd if k in source and tuple(sd[k].shape) != tuple(source[k].shape)]
    if missing or bad:
        raise RuntimeError(f"init snapshot incompatible: missing={missing[:4]} mismatch={bad[:4]}")
    with torch.no_grad():
        for k, v in sd.items():
            v.copy_(source[k].to(device=v.device, dtype=v.dtype))
    return {"snapshot": os.path.abspath(path), "snapshot_sha256": sha256_file(path),
            "encoder_sha256": encoder_sha256(net)}


class BinaryThoraxDataset(nnUNetBaseDataset):
    """Read-only Dataset507 wrapper: internal label 6 -> thorax positive (1).

    Dataset507 already merged formal ID8 (thorax wall) into internal ID6. Its
    internal ID8 is formal ID9 (septum), so only internal ID6 is positive.
    """

    def __init__(self, folder, identifiers=None, folder_with_segs_from_previous_stage=None):
        super().__init__(folder, identifiers, folder_with_segs_from_previous_stage)
        self.base = infer_dataset_class(folder)(folder, identifiers, folder_with_segs_from_previous_stage)

    @staticmethod
    def get_identifiers(folder):
        return infer_dataset_class(folder).get_identifiers(folder)

    @staticmethod
    def save_case(*args, **kwargs):
        raise RuntimeError("BinaryThoraxDataset is read-only")

    def load_case(self, identifier):
        data, seg, seg_prev, properties = self.base.load_case(identifier)
        seg_arr = np.asarray(seg)
        mapped = (seg_arr == 6).astype(np.uint8)
        props = dict(properties)
        old_cl = properties.get("class_locations", {}) or {}
        merged = np.asarray(old_cl[6]) if 6 in old_cl else np.zeros((0, len(seg_arr.shape)), dtype=np.int64)
        props["class_locations"] = {1: merged}
        return data, mapped, seg_prev, props


class CrossGestationalProtoTeacher(nn.Module):
    """Frozen mid-trimester feature extractor at 1/16 resolution (64-d)."""

    def __init__(self, network):
        super().__init__()
        self.network = network
        self.network.eval()
        for p in self.network.parameters():
            p.requires_grad = False

    def forward(self, x):
        out = self.network(x)
        feature = getattr(self.network, "last_feature", None)
        if feature is None:
            raise RuntimeError("teacher did not expose 1/16 encoder feature")
        return F.normalize(feature.float(), dim=1)


class _BaseTrainer(nnUNetTrainer):
    route = "binary"
    aux_lambda = AUX_LAMBDA
    is_early = False

    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        self.seed = int(os.environ.get(SEED_ENV, DEFAULT_SEED))
        self.batch_seed = int(os.environ.get(BATCH_SEED_ENV, self.seed + 1000))
        self.mid_checkpoint = os.environ.get(MID_CKPT_ENV, "")
        self.init_snapshot = os.environ.get(INIT_ENV, "")
        self._awcl_queue = FeatureQueue(capacity=256)
        self._last_aux_stats = {}
        os.environ["nnUNet_compile"] = "0"
        set_global_determinism(self.seed)
        super().__init__(dict(plans), configuration, fold, dataset_json, device=device)
        self.num_epochs = 300
        self.save_every = 5

    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager,
                                   num_input_channels: int, num_output_channels: int,
                                   enable_deep_supervision: bool = True):
        import pydoc
        kwargs = dict(configuration_manager.network_arch_init_kwargs)
        for key in configuration_manager.network_arch_init_kwargs_req_import:
            val = kwargs.get(key)
            if isinstance(val, str):
                kwargs[key] = pydoc.locate(val)
        net = CrossGestationalPlainConvUNet(
            input_channels=num_input_channels, num_classes=num_output_channels,
            deep_supervision=enable_deep_supervision, aux="none", **kwargs)
        net.apply(net.initialize)
        return net

    def initialize(self):
        set_global_determinism(self.seed)
        if not self.is_early:
            from nnunetv2.utilities.label_handling.label_handling import LabelManager
            self.label_manager = LabelManager({"background": 0, "thorax": 1}, None)
            self.dataset_json = dict(self.dataset_json)
            self.dataset_json["labels"] = {"background": 0, "thorax": 1}
        self._pending_route = self.route
        super().initialize()
        if not self.is_early:
            self.dataset_class = BinaryThoraxDataset
            if self.label_manager.num_segmentation_heads != 2:
                raise RuntimeError(f"mid binary route must have 2 classes, got {self.label_manager.num_segmentation_heads}")
            if self.init_snapshot:
                audit = apply_init_snapshot(unwrap(self.network), self.init_snapshot)
                self._init_snapshot_audit = audit
            if self.route in ("sdf", "awcl"):
                self._attach_aux()
                self.optimizer, self.lr_scheduler = self.configure_optimizers()
        else:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)
            if self.label_manager.num_segmentation_heads != 7:
                raise RuntimeError(f"early route must have 7 classes, got {self.label_manager.num_segmentation_heads}")
            if not self.mid_checkpoint or not os.path.isfile(self.mid_checkpoint):
                raise RuntimeError(f"early route requires trained checkpoint: {self.mid_checkpoint!r}")
            transfer_encoder(unwrap(self.network), load_weights_only(self.mid_checkpoint))
            if self.route == "proto":
                self._attach_aux()
                self._init_proto()
                self.optimizer, self.lr_scheduler = self.configure_optimizers()
        self._write_init_audit()

    def _attach_aux(self):
        net = unwrap(self.network)
        py_s = random.getstate(); np_s = np.random.get_state(); th_s = torch.random.get_rng_state()
        cuda_s = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            net.attach_aux("proto" if self.route == "proto" else self.route)
            ref = next(net.parameters())
            if net.aux == "sdf" and hasattr(net, "sdf_head"):
                net.sdf_head.to(device=ref.device, dtype=ref.dtype)
            if net.aux in ("awcl", "proto") and hasattr(net, "proj"):
                net.proj.to(device=ref.device, dtype=ref.dtype)
        finally:
            random.setstate(py_s); np.random.set_state(np_s); torch.random.set_rng_state(th_s)
            if cuda_s is not None: torch.cuda.set_rng_state_all(cuda_s)

    def _init_proto(self):
        ckpt = os.environ.get(TEACHER_CKPT_ENV, "") or self.mid_checkpoint
        if not ckpt or not os.path.isfile(ckpt):
            raise RuntimeError(f"proto requires trained Binary checkpoint: {ckpt}")
        source = load_weights_only(ckpt)
        py_s = random.getstate(); np_s = np.random.get_state(); th_s = torch.random.get_rng_state()
        cuda_s = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            tnet = CrossGestationalPlainConvUNet(
                input_channels=3, n_stages=8,
                features_per_stage=[32, 64, 128, 256, 512, 512, 512, 512],
                conv_op=torch.nn.Conv2d, kernel_sizes=[[3, 3]] * 8,
                strides=[[1, 1]] + [[2, 2]] * 7, n_conv_per_stage=2,
                num_classes=2, n_conv_per_stage_decoder=2, conv_bias=True,
                norm_op=torch.nn.InstanceNorm2d,
                norm_op_kwargs={"eps": 1e-5, "affine": True}, dropout_op=None,
                dropout_op_kwargs=None, nonlin=torch.nn.LeakyReLU,
                nonlin_kwargs={"inplace": True}, deep_supervision=True, aux="proto")
        finally:
            random.setstate(py_s); np.random.set_state(np_s); torch.random.set_rng_state(th_s)
            if cuda_s is not None: torch.cuda.set_rng_state_all(cuda_s)
        tsd = tnet.state_dict()
        for key, val in source.items():
            if key in tsd and tuple(tsd[key].shape) == tuple(val.shape):
                tsd[key].data.copy_(val.to(tsd[key].dtype))
        self.teacher = CrossGestationalProtoTeacher(tnet).to(self.device).eval()
        self._prepare_teacher_loader()

    def _prepare_teacher_loader(self):
        mid_data = os.environ.get(MID_DATA_DIR_ENV, "")
        if not mid_data:
            raise RuntimeError("proto requires CG_THORAX_MID_DATA_DIR")
        from nnunetv2.utilities.label_handling.label_handling import LabelManager
        lm = LabelManager({"background": 0, "thorax": 1}, None)
        ds = BinaryThoraxDataset(mid_data)
        patch = self.configuration_manager.patch_size
        dl = nnUNetDataLoader(ds, self.batch_size, patch, patch, lm,
                              oversample_foreground_percent=0.0,
                              transforms=None, probabilistic_oversampling=False)
        self.teacher_loader = dl
        self._teacher_iter = None

    def _write_init_audit(self):
        self._init_audit = {
            "route": self.route,
            "seed": self.seed,
            "batch_seed": self.batch_seed,
            "encoder_sha256": encoder_sha256(unwrap(self.network)),
            "num_epochs": self.num_epochs,
            "mid_checkpoint": self.mid_checkpoint,
        }
        if getattr(self, "_init_snapshot_audit", None):
            self._init_audit.update(self._init_snapshot_audit)

    def perform_actual_validation(self, save_probabilities: bool = False):
        # Output contract for this run: no prediction masks, per-case CSVs,
        # or intermediate validation directories.  Final evaluation is a
        # separate downstream task, so skip nnU-Net's automatic validation.
        self.print_to_log_file(
            "CGThorax: automatic post-training prediction/validation disabled "
            "to keep checkpoint-only outputs.")
        return None

    def get_dataloaders(self):
        if self.dataset_class is None:
            self.dataset_class = BinaryThoraxDataset if not self.is_early else infer_dataset_class(self.preprocessed_dataset_folder)
        if not self.is_early:
            self.dataset_class = BinaryThoraxDataset
        patch_size = self.configuration_manager.patch_size
        ds_scales = self._get_deep_supervision_scales()
        rotation, dummy2d, initial_patch, mirror = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        tr_transforms = self.get_training_transforms(
            patch_size, rotation, ds_scales, mirror, dummy2d,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
            is_cascaded=self.is_cascaded,
            foreground_labels=self.label_manager.foreground_labels,
            regions=(self.label_manager.foreground_regions if self.label_manager.has_regions else None),
            ignore_label=self.label_manager.ignore_label)
        val_transforms = self.get_validation_transforms(
            ds_scales, is_cascaded=self.is_cascaded,
            foreground_labels=self.label_manager.foreground_labels,
            regions=(self.label_manager.foreground_regions if self.label_manager.has_regions else None),
            ignore_label=self.label_manager.ignore_label)
        dataset_tr, dataset_val = self.get_tr_and_val_datasets()
        dl_tr = nnUNetDataLoader(dataset_tr, self.batch_size, initial_patch,
                                 patch_size, self.label_manager,
                                 oversample_foreground_percent=self.oversample_foreground_percent,
                                 sampling_probabilities=None, pad_sides=None,
                                 transforms=tr_transforms,
                                 probabilistic_oversampling=self.probabilistic_oversampling)
        dl_val = nnUNetDataLoader(dataset_val, self.batch_size,
                                  patch_size, patch_size, self.label_manager,
                                  oversample_foreground_percent=self.oversample_foreground_percent,
                                  sampling_probabilities=None, pad_sides=None,
                                  transforms=val_transforms,
                                  probabilistic_oversampling=self.probabilistic_oversampling)
        return SingleThreadedAugmenter(dl_tr, None), SingleThreadedAugmenter(dl_val, None)

    def _aux_rng(self, epoch, iteration):
        return np.random.RandomState((self.seed * 1000003 + int(epoch) * 9176 + int(iteration) + 7) % (2**32 - 1))

    def _force_determinism(self):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

    def _proto_term(self, net, target, epoch, iteration):
        if self.route != "proto" or getattr(self, "teacher", None) is None:
            return None
        if getattr(self, "_teacher_iter", None) is None:
            if getattr(self, "teacher_loader", None) is None:
                return None
            self._teacher_iter = iter(self.teacher_loader)
        py_state = random.getstate(); np_state = np.random.get_state()
        th_state = torch.random.get_rng_state()
        cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        tseed = (self.seed * 1000003 + int(epoch) * 9176 + int(iteration) + 17) % (2**32 - 1)
        np.random.seed(tseed); random.seed(tseed)
        try:
            batch = None
            for _ in range(8):
                try:
                    batch = next(self._teacher_iter)
                except StopIteration:
                    self._teacher_iter = iter(self.teacher_loader)
                    batch = next(self._teacher_iter)
                t = batch["target"]
                t = t[0] if isinstance(t, list) else t
                if int((t > 0.5).sum()) > 0:
                    break
            if batch is None:
                return None
        finally:
            random.setstate(py_state); np.random.set_state(np_state)
            torch.random.set_rng_state(th_state)
            if cuda_state is not None: torch.cuda.set_rng_state_all(cuda_state)
        x = batch["data"].to(self.device, non_blocking=True)
        t = batch["target"]
        t = t[0] if isinstance(t, list) else t
        t = t.to(device=self.device, non_blocking=True)
        with torch.no_grad():
            f = self.teacher(x)
            pos = (t[:, 0] > 0.5) if t.dim() == 4 else (t > 0.5)
            if pos.shape[-2:] != f.shape[-2:]:
                pos = F.interpolate(pos.float().unsqueeze(1), size=f.shape[-2:], mode="nearest")[:, 0] > 0.5
            if int(pos.sum()) == 0:
                return None
            tproto = f.permute(1, 0, 2, 3).reshape(f.shape[1], -1)[:, pos.reshape(-1)].mean(1)
        sf = getattr(net, "last_feature", None)
        if sf is None:
            return None
        st = target[0] if isinstance(target, list) else target
        sp = (st[:, 0] > 0.5) if st.dim() == 4 else (st > 0.5)
        if sp.shape[-2:] != sf.shape[-2:]:
            sp = F.interpolate(sp.float().unsqueeze(1), size=sf.shape[-2:], mode="nearest")[:, 0] > 0.5
        if int(sp.sum()) == 0:
            return None
        sf = F.normalize(sf.float(), dim=1)
        sproto = sf.permute(1, 0, 2, 3).reshape(sf.shape[1], -1)[:, sp.reshape(-1)].mean(1)
        return self.aux_lambda * prototype_cosine_loss(sproto, tproto)

    def _train_step_impl(self, batch, epoch, iteration):
        self._force_determinism()
        data = batch["data"].to(self.device, non_blocking=True)
        target = batch["target"]
        if isinstance(target, list):
            target = [t.to(self.device, non_blocking=True) for t in target]
        else:
            target = target.to(self.device, non_blocking=True)
        self.optimizer.zero_grad(set_to_none=True)
        from torch.cuda.amp import autocast
        from nnunetv2.utilities.helpers import dummy_context
        ctx = autocast(enabled=True) if self.device.type == "cuda" else dummy_context()
        with ctx:
            net = unwrap(self.network)
            out = net(data)
            l_seg = self.loss(out, target if isinstance(target, list) or not isinstance(out, list) else [target])
            l_aux = None
            if self.route == "sdf" and not self.is_early:
                sf = getattr(net, "last_sdf_pred", None)
                if sf is not None:
                    tgt = target[0] if isinstance(target, list) else target
                    # Compute the SDF from the augmented binary mask after
                    # downsampling to the 1/16 auxiliary resolution.  This
                    # keeps it spatially synchronized and avoids a full 768x768
                    # CPU EDT per batch.
                    tgt_f = tgt.float()
                    if tgt_f.dim() == 3:
                        tgt_f = tgt_f.unsqueeze(1)
                    if tgt_f.shape[1] != 1:
                        tgt_f = tgt_f[:, :1]
                    tgt_small = F.interpolate(tgt_f, size=sf.shape[-2:], mode="nearest")
                    l_aux = sdf_loss(sf, tgt_small, lam=self.aux_lambda)[0]
            elif self.route == "awcl" and not self.is_early:
                pf = getattr(net, "last_proj", None)
                if pf is not None:
                    tgt = target[0] if isinstance(target, list) else target
                    queue = self._awcl_queue if int(data.shape[0]) == 1 else None
                    l_aux = self.aux_lambda * balanced_contrastive_loss(
                        pf, tgt, self._aux_rng(epoch, iteration),
                        max_per_class=64, max_total=256, queue=queue)
            elif self.route == "proto" and self.is_early:
                l_aux = self._proto_term(net, target, epoch, iteration)
            loss = l_seg + (l_aux if l_aux is not None else 0.0)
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
        return {"loss": loss.detach().cpu().numpy(),
                "loss_seg": float(l_seg.detach().cpu()),
                "loss_aux": float(l_aux.detach().cpu()) if l_aux is not None else 0.0}

    def train_step(self, batch):
        return self._train_step_impl(batch, self.current_epoch, 0)

    def run_training(self):
        # nnU-Net's stock run_training enables cudnn.benchmark; keep the flags
        # isolated to each step via _train_step_impl and preserve epoch logging.
        self._force_determinism()
        self.on_train_start()
        for epoch in range(self.current_epoch, self.num_epochs):
            self.on_epoch_start(); self.on_train_epoch_start()
            outputs = []
            for iteration in range(self.num_iterations_per_epoch):
                reseed_for_step(self.batch_seed, epoch, iteration)
                outputs.append(self._train_step_impl(next(self.dataloader_train), epoch, iteration))
            self.on_train_epoch_end(outputs)
            with torch.no_grad():
                self.on_validation_epoch_start()
                vals = [self.validation_step(next(self.dataloader_val))
                        for _ in range(self.num_val_iterations_per_epoch)]
                self.on_validation_epoch_end(vals)
            self.on_epoch_end()
        self.on_train_end()
        self._prune_output_folder()

    def _prune_output_folder(self):
        for name in os.listdir(self.output_folder):
            path = os.path.join(self.output_folder, name)
            if not os.path.isfile(path):
                continue
            keep = name.startswith("checkpoint_") and name.endswith(".pth")
            keep = keep or (name.startswith("training_log") and name.endswith(".txt"))
            if not keep:
                try:
                    os.remove(path)
                except OSError:
                    pass


class nnUNetTrainer_CGThoraxBinary(_BaseTrainer):
    route = "binary"


class nnUNetTrainer_CGThoraxSDF(_BaseTrainer):
    route = "sdf"


class nnUNetTrainer_CGThoraxAWCL(_BaseTrainer):
    route = "awcl"


class nnUNetTrainer_CGThoraxEarlyBinary(_BaseTrainer):
    route = "early_binary"
    is_early = True


class nnUNetTrainer_CGThoraxEarlySDF(_BaseTrainer):
    route = "early_sdf"
    is_early = True


class nnUNetTrainer_CGThoraxEarlyAWCL(_BaseTrainer):
    route = "early_awcl"
    is_early = True


class nnUNetTrainer_CGThoraxProto(_BaseTrainer):
    route = "proto"
    is_early = True


__all__ = [
    "BinaryThoraxDataset", "nnUNetTrainer_CGThoraxBinary",
    "nnUNetTrainer_CGThoraxSDF", "nnUNetTrainer_CGThoraxAWCL",
    "nnUNetTrainer_CGThoraxProto", "nnUNetTrainer_CGThoraxEarlyBinary",
    "nnUNetTrainer_CGThoraxEarlySDF", "nnUNetTrainer_CGThoraxEarlyAWCL",
    "CrossGestationalProtoTeacher", "set_global_determinism",
    "reseed_for_step", "transfer_encoder", "load_weights_only",
]

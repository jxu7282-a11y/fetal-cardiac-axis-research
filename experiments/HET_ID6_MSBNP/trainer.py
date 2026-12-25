"""ID6-MSBNP Fold 0 trainer.

Implements the frozen configuration in
``reports/ID6_MSBNP_fold0_config_freeze_v1.md``:

    L_total = L_seg_DS + 1.0 * L_proto + 0.1 * L_bal + 0.5 * L_kd_ID1_5

Only ``decoder.stages[-1]`` and the training-only 16-d projection head are
trainable.  Prototypes are EMA-updated (m=0.99) outside the optimizer.  Teacher
is a frozen B2 copy used for Top-5% hard-negative mining and ID1-ID5 KL
distillation.  No training parameters are searched or tuned here.
"""
from __future__ import annotations

import hashlib
import os
import random

import numpy as np
import torch
from torch.nn import functional as F
from scipy import ndimage

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler

try:
    from .network import (
        build_network, ID6_CLASS_INDEX, PROJECTION_DIM, NUM_PROTOTYPES,
        SEED, ID6_FEATURE_CHANNELS, init_prototypes,
    )
except ModuleNotFoundError:  # script-style import fallback
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
    from experiments.HET_ID6_MSBNP.network import (
        build_network, ID6_CLASS_INDEX, PROJECTION_DIM, NUM_PROTOTYPES,
        SEED, ID6_FEATURE_CHANNELS, init_prototypes,
    )

__all__ = ["nnUNetTrainer_ID6MSBNP", "load_b2_into_network"]

B2_ENV = "MSBNP_B2_CKPT"
SEED_ENV = "MSBNP_SEED"
BATCH_SEED_ENV = "MSBNP_BATCH_SEED"
DEFAULT_SEED = 42
DEFAULT_NUM_EPOCHS = 50

# Frozen hyperparameters
LM_PROTO = 1.0
LM_BAL = 0.1
LM_KD = 0.5
TAU_PROTO = 0.1
TAU_ASSIGN = 0.1
T_KD = 2.0
PROTO_EMA = 0.99
MAX_NEG_BATCH = 4096
TOPK_FRACTION = 0.05
BOUNDARY_EXCLUDE_PX = 5
ID0_FRACTION = 0.60
ANATOMY_FRACTION = 0.40
MIN_PROTO_OBS = 2.0
CONN8 = np.ones((3, 3), dtype=bool)


def _env_int(name, default):
    raw = os.environ.get(name)
    return int(raw) if raw not in (None, "") else int(default)


def _reseed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sha256_state_dict(state: dict) -> str:
    h = hashlib.sha256()
    for key in sorted(state):
        t = state[key]
        if torch.is_tensor(t):
            h.update(key.encode())
            h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_b2_into_network(network, ckpt_path: str) -> dict:
    """Load B2 weights exactly; projection/prototypes stay at their own init."""
    if not os.path.isfile(ckpt_path):
        raise RuntimeError(f"B2 checkpoint does not exist: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    weights = ckpt.get("network_weights", ckpt)
    if not isinstance(weights, dict):
        raise RuntimeError("B2 checkpoint has no network_weights state dict")
    expected = network.state_dict()
    extra_prefixes = ("projection.", "prototypes")
    filtered = {k: v for k, v in weights.items() if k in expected and not k.startswith(extra_prefixes)}
    non_extra_missing = [k for k in expected if k not in filtered and not k.startswith(extra_prefixes)]
    if non_extra_missing:
        raise RuntimeError(f"B2 missing non-aux keys: {non_extra_missing[:8]}")
    unexpected = sorted(set(weights) - set(expected))
    if unexpected:
        raise RuntimeError(f"unexpected B2 keys: {unexpected[:8]}")
    network.load_state_dict(filtered, strict=False)
    state = network.state_dict()
    for key, value in weights.items():
        if key in state:
            if not torch.equal(state[key].detach().cpu(),
                               value.detach().cpu().to(state[key].dtype)):
                raise RuntimeError(f"B2 tensor mismatch after load: {key}")
    return {
        "checkpoint": os.path.abspath(ckpt_path),
        "b2_sha256": _sha256_state_dict(weights),
        "b2_num_tensors": len(weights),
    }


def _make_teacher(student, ckpt_path: str):
    """Build an independent frozen Teacher from the same B2 checkpoint."""
    teacher = build_network(
        input_channels=3,
        num_classes=7,
        enable_deep_supervision=True,
        n_stages=8,
        features_per_stage=[32, 64, 128, 256, 512, 512, 512, 512],
        conv_op=torch.nn.Conv2d,
        kernel_sizes=[[3, 3]] * 8,
        strides=[[1, 1]] + [[2, 2]] * 7,
        n_conv_per_stage=[2] * 8,
        n_conv_per_stage_decoder=[2] * 7,
        conv_bias=True,
        norm_op=torch.nn.InstanceNorm2d,
        norm_op_kwargs={"eps": 1e-5, "affine": True},
        dropout_op=None,
        dropout_op_kwargs=None,
        nonlin=torch.nn.LeakyReLU,
        nonlin_kwargs={"inplace": True},
    )
    load_b2_into_network(teacher, ckpt_path)
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()
    return teacher


class nnUNetTrainer_ID6MSBNP(nnUNetTrainer):
    """ID6-MSBNP Fold 0 single-arm trainer (50 epochs, seed 42)."""

    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device("cuda")):
        self.early_seed = _env_int(SEED_ENV, DEFAULT_SEED)
        self.batch_seed = _env_int(BATCH_SEED_ENV, self.early_seed + 1000)
        _reseed(self.early_seed)
        super().__init__(plans, configuration, fold, dataset_json, device=device)
        self.num_epochs = DEFAULT_NUM_EPOCHS
        self.disable_checkpointing = False
        self._sample_rng = np.random.RandomState(self.batch_seed + 7)
        self._teacher = None
        self._skip_stats = {}
        self._step_stats = {}

    @classmethod
    def build_network_architecture(cls, plans_manager, configuration_manager,
                                   num_input_channels, num_output_channels,
                                   enable_deep_supervision=True):
        import pydoc
        kwargs = dict(configuration_manager.network_arch_init_kwargs)
        for key in configuration_manager.network_arch_init_kwargs_req_import:
            value = kwargs.get(key)
            if isinstance(value, str):
                kwargs[key] = pydoc.locate(value)
        kwargs.pop("deep_supervision", None)
        return build_network(
            input_channels=num_input_channels,
            num_classes=num_output_channels,
            enable_deep_supervision=enable_deep_supervision,
            **kwargs)

    def _do_i_compile(self) -> bool:
        return False

    def configure_optimizers(self):
        params = [p for n, p in self.network.named_parameters()
                  if p.requires_grad and (n.startswith("decoder.stages.6.")
                                          or n.startswith("projection."))]
        if not params:
            raise RuntimeError("no trainable MSBNP parameters found")
        optimizer = torch.optim.SGD(params, lr=self.initial_lr, momentum=0.99,
                                    nesterov=True, weight_decay=self.weight_decay)
        return optimizer, PolyLRScheduler(optimizer, self.initial_lr, self.num_epochs)

    def initialize(self):
        nnUNetTrainer.initialize(self)
        ckpt_path = os.environ.get(B2_ENV)
        if not ckpt_path:
            raise RuntimeError(f"{B2_ENV} is not set")
        info = load_b2_into_network(self.network, ckpt_path)

        # Freeze everything except decoder.stages[-1] and the projection head.
        for name, param in self.network.named_parameters():
            trainable = name.startswith("decoder.stages.6.") or name.startswith("projection.")
            param.requires_grad_(trainable)

        self.network.encoder.eval()
        self.network.decoder.eval()
        self.network.decoder.stages[-1].train()
        self.network.projection.train()

        # Verify exact teacher/student initial equality.
        self._teacher = _make_teacher(self.network, ckpt_path).to(self.device)
        self._verify_initial_equivalence()

        trainable = sum(p.numel() for p in self.network.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in self.network.parameters() if not p.requires_grad)
        self.print_to_log_file(
            f"ID6-MSBNP: B2 loaded from {info['checkpoint']} "
            f"({info['b2_num_tensors']} tensors, sha256={info['b2_sha256'][:16]}...); "
            f"trainable_params={trainable} frozen_params={frozen}")
        self.print_to_log_file(
            f"ID6-MSBNP seed={self.early_seed} batch_seed={self.batch_seed} "
            f"num_epochs={self.num_epochs} initial_lr={self.initial_lr} "
            f"proto_ema={PROTO_EMA} max_neg={MAX_NEG_BATCH}")

    @torch.no_grad()
    def _verify_initial_equivalence(self):
        """Student/Teacher forward must be element-identical at init (no GPU weight changes)."""
        was_training_s = self.network.training
        was_training_t = self._teacher.training
        self.network.eval()
        self._teacher.eval()
        x = torch.zeros(1, 3, 768, 768, device=self.device)
        s = self.network(x)
        t = self._teacher(x)
        s0 = s[0] if isinstance(s, (list, tuple)) else s
        t0 = t[0] if isinstance(t, (list, tuple)) else t
        max_diff = float((s0 - t0).abs().max().item())
        if max_diff != 0.0:
            raise RuntimeError(f"Student/Teacher initial outputs differ: max={max_diff}")
        self.network.train(was_training_s)
        self._teacher.train(was_training_t)
        self._teacher.eval()
        self.print_to_log_file("ID6-MSBNP initial Student/Teacher equivalence: max_abs_diff=0.0")

    # ---- deterministic data order (inherits frozen protocol) ----------
    def on_train_start(self):
        super().on_train_start()
        for loader in (self.dataloader_train, self.dataloader_val):
            dl = getattr(loader, "data_loader", loader)
            dl.indices = sorted(dl.indices)
            dl.rs = np.random.RandomState(self.batch_seed)
            dl.current_position = None
            dl.was_initialized = False
            dl.last_reached = False
        _reseed(self.early_seed * 10000)
        self.print_to_log_file(
            f"ID6-MSBNP deterministic data order: batch_seed={self.batch_seed}")

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        _reseed(self.early_seed * 10000 + int(self.current_epoch))
        # Auxiliary sampling RNG is independent of the global RNG used by augmentations.
        self._sample_rng = np.random.RandomState(
            self.early_seed * 10000 + int(self.current_epoch) + 7)
        self._skip_stats = {}
        self._step_stats = {}
        if self._teacher is not None:
            self._teacher.eval()
        self.network.encoder.eval()
        self.network.decoder.eval()
        self.network.decoder.stages[-1].train()
        self.network.projection.train()

    def on_train_epoch_end(self, train_outputs):
        super().on_train_epoch_end(train_outputs)
        if self._skip_stats:
            self.print_to_log_file(
                "MSBNP proto-skip counts: " +
                ", ".join(f"{k}={v}" for k, v in sorted(self._skip_stats.items())))
        if self._step_stats:
            parts = []
            for k, v in sorted(self._step_stats.items()):
                parts.append(f"{k}={float(np.mean(v)):.5f}")
            self.print_to_log_file("MSBNP aux stats: " + ", ".join(parts))

    # ---- helpers -------------------------------------------------------
    def _gt6_distance(self, gt6: torch.Tensor) -> torch.Tensor:
        """Distance to GT ID6 boundary in pixels; 0 inside GT6, >0 outside."""
        gt6_np = gt6.detach().cpu().numpy().astype(bool)
        dist = np.zeros(gt6_np.shape, dtype=np.float32)
        if gt6_np.any():
            # distance_transform_edt gives distance to nearest False (background) for True pixels.
            # For outside pixels, distance to nearest True (GT6) is obtained from the inversion.
            inside = ndimage.distance_transform_edt(gt6_np)
            outside = ndimage.distance_transform_edt(~gt6_np)
            dist = np.where(gt6_np, inside, outside).astype(np.float32)
        return torch.from_numpy(dist).to(gt6.device)

    def _select_candidates(self, logits_teacher, gt, data_shape):
        """Return dict of selected flat indices per semantic group and per-patch Top-5%."""
        b, _, h, w = logits_teacher.shape
        prob_teacher = torch.softmax(logits_teacher.float(), dim=1)
        p6 = prob_teacher[:, ID6_CLASS_INDEX]
        pred6 = logits_teacher.argmax(1) == ID6_CLASS_INDEX
        neg = (gt != ID6_CLASS_INDEX) & pred6
        # exclude pixels within 5 px of GT6 boundary
        gt6 = gt == ID6_CLASS_INDEX
        keep_neg = torch.zeros_like(neg)
        for bi in range(b):
            if not bool(gt6[bi].any()):
                continue
            dist = self._gt6_distance(gt6[bi])
            keep_neg[bi] = neg[bi] & (dist >= BOUNDARY_EXCLUDE_PX)
        # Top-5% within each patch, ranked by Teacher p6.
        top_mask = torch.zeros_like(keep_neg)
        for bi in range(b):
            cand = torch.nonzero(keep_neg[bi].reshape(-1), as_tuple=False).reshape(-1)
            if cand.numel() == 0:
                continue
            k = max(1, int(round(TOPK_FRACTION * cand.numel())))
            if k >= cand.numel():
                top_mask[bi].view(-1)[cand] = True
            else:
                top = torch.topk(p6[bi].reshape(-1)[cand], k, largest=True).indices
                top_mask[bi].view(-1)[cand[top]] = True
        top_mask = top_mask & keep_neg
        return p6, pred6, top_mask

    def _sample_negatives(self, top_mask: torch.Tensor, gt: torch.Tensor, p6: torch.Tensor):
        """Deterministic quota sampling over merged batch candidate pool."""
        flat_top = top_mask.reshape(-1)
        flat_gt = gt.reshape(-1)
        flat_p6 = p6.reshape(-1)
        cand_idx = torch.nonzero(flat_top, as_tuple=False).reshape(-1)
        groups = {}
        for cls in range(0, 6):
            m = flat_top & (flat_gt == cls)
            idx = torch.nonzero(m, as_tuple=False).reshape(-1)
            if idx.numel() > 0:
                # rank by Teacher p6 descending within group
                order = torch.argsort(flat_p6[idx], descending=True)
                groups[cls] = idx[order]

        total = min(MAX_NEG_BATCH, int(cand_idx.numel()))
        if total == 0:
            return groups, torch.empty(0, dtype=torch.long, device=gt.device)

        n_id0 = min(int(round(ID0_FRACTION * total)), int(groups.get(0, torch.empty(0, dtype=torch.long)).numel()))
        n_anat_target = min(total - n_id0, int(round(ANATOMY_FRACTION * total)))
        # anatomical present classes among 1..5
        present = [c for c in range(1, 6) if c in groups and groups[c].numel() > 0]
        chosen = []
        if 0 in groups and n_id0 > 0:
            chosen.append(groups[0][:n_id0])
        if present and n_anat_target > 0:
            remaining = {c: int(groups[c].numel()) for c in present}
            quota = {c: 0 for c in present}
            rem = n_anat_target
            active = list(present)
            while rem > 0 and active:
                share = max(1, rem // len(active))
                progressed = False
                for c in list(active):
                    take = min(share, remaining[c], rem)
                    if take > 0:
                        quota[c] += take
                        remaining[c] -= take
                        rem -= take
                        progressed = True
                    if remaining[c] == 0:
                        active.remove(c)
                    if rem == 0:
                        break
                if not progressed:
                    break
            for c in present:
                if quota[c] > 0:
                    chosen.append(groups[c][:quota[c]])
        if chosen:
            sel = torch.cat(chosen)
        else:
            sel = torch.empty(0, dtype=torch.long, device=gt.device)
        # global cap (already <= total) and deterministic ordering
        if sel.numel() > MAX_NEG_BATCH:
            sel = sel[:MAX_NEG_BATCH]
        return groups, sel

    def _update_prototypes(self, z_flat: torch.Tensor, proto: torch.Tensor,
                           pos_idx, neg_sel, neg_gt):
        """EMA prototype update after optimizer step (no_grad)."""
        with torch.no_grad():
            z_norm = F.normalize(z_flat.float(), dim=1)
            # positive (GT6 -> proto 0)
            if pos_idx.numel() > 0:
                obs = z_norm[pos_idx]
                if obs.shape[0] >= MIN_PROTO_OBS:
                    vec = F.normalize(obs.mean(0), dim=0)
                    proto[0] = F.normalize(PROTO_EMA * proto[0] + (1.0 - PROTO_EMA) * vec, dim=0)
            # ID1-ID5
            for cls in range(1, 6):
                m = (neg_gt == cls)
                if int(m.sum()) >= MIN_PROTO_OBS:
                    obs = z_norm[neg_sel[m]]
                    vec = F.normalize(obs.mean(0), dim=0)
                    proto[cls] = F.normalize(PROTO_EMA * proto[cls] + (1.0 - PROTO_EMA) * vec, dim=0)
            # ID0 soft assignment to rows 6..8
            m0 = (neg_gt == 0)
            if int(m0.sum()) >= MIN_PROTO_OBS:
                obs = z_norm[neg_sel[m0]]
                id0_p = F.normalize(proto[6:9], dim=1)
                logits = (obs @ id0_p.T) / TAU_ASSIGN
                assign = torch.softmax(logits, dim=1)
                for j in range(3):
                    w = assign[:, j]
                    wsum = float(w.sum())
                    if wsum >= MIN_PROTO_OBS:
                        vec = F.normalize((obs * w[:, None]).sum(0) / wsum, dim=0)
                        proto[6 + j] = F.normalize(
                            PROTO_EMA * proto[6 + j] + (1.0 - PROTO_EMA) * vec, dim=0)

    def train_step(self, batch):
        data = batch["data"]
        target = batch["target"]
        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [t.to(self.device, non_blocking=True) for t in target]
        else:
            target = target.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)
        use_amp = self.device.type == "cuda"
        ctx = torch.autocast("cuda", enabled=use_amp) if use_amp else torch.enable_grad()
        with ctx:
            output = self.network(data)
            seg_loss = self.loss(output, target)
            # Teacher forward (frozen, no_grad)
            with torch.no_grad():
                teacher_out = self._teacher(data)
            t_out0 = teacher_out[0] if isinstance(teacher_out, (list, tuple)) else teacher_out
            s_out0 = output[0] if isinstance(output, (list, tuple)) else output
            tgt0 = target[0] if isinstance(target, (list, tuple)) else target
            gt = tgt0[:, 0]

            # ---- ID1-ID5 KL distillation ----
            T = T_KD
            s_id = s_out0[:, 1:6].float() / T
            t_id = t_out0[:, 1:6].float() / T
            log_p = F.log_softmax(s_id, dim=1)
            q = F.softmax(t_id, dim=1)
            # Per-pixel KL over the 5 ID1-ID5 channels, averaged over pixels.
            kd = (F.kl_div(log_p, q, reduction="none").sum(1) * (T * T)).mean()
            loss = seg_loss + LM_KD * kd

            # ---- hard-negative mining + proto loss ----
            aux_applied = False
            proto_terms = []
            p6, pred6, top_mask = self._select_candidates(t_out0, gt, data.shape)
            groups, neg_sel = self._sample_negatives(top_mask, gt, p6)
            pos_mask = (gt == ID6_CLASS_INDEX).reshape(-1)
            pos_idx = torch.nonzero(pos_mask, as_tuple=False).reshape(-1)

            skip_reason = None
            if pos_idx.numel() == 0:
                skip_reason = "no_positive"
            elif neg_sel.numel() == 0:
                skip_reason = "no_negative"
            if skip_reason is not None:
                self._skip_stats[skip_reason] = self._skip_stats.get(skip_reason, 0) + 1
            else:
                feat = self.network._feature if self.network._feature is not None else None
                if feat is None:
                    # Recompute through a forward hook if DS returned an earlier output
                    raise RuntimeError("MSBNP could not capture decoder.stages[-1] feature")
                z = self.network.project(feat)
                z_flat = z.float().reshape(z.shape[1], -1).transpose(0, 1)  # [N, D]

                proto = F.normalize(self.network.prototypes.float(), dim=1)
                z_norm = F.normalize(z_flat, dim=1)

                # positive loss
                if pos_idx.numel() > 0:
                    zp = z_norm[pos_idx]
                    logits_pos = (zp @ proto.T) / TAU_PROTO
                    lpos = -F.log_softmax(logits_pos, dim=1)[:, 0].mean()
                    proto_terms.append(lpos)
                # ID1-ID5 loss
                neg_gt = gt.reshape(-1)[neg_sel]
                anat_sel_mask = neg_gt > 0
                if int(anat_sel_mask.sum()) > 0:
                    idx_a = neg_sel[anat_sel_mask]
                    y_a = neg_gt[anat_sel_mask].long()
                    za = z_norm[idx_a]
                    logits_a = (za @ proto.T) / TAU_PROTO
                    logp_a = F.log_softmax(logits_a, dim=1)
                    lneg = -logp_a[torch.arange(za.shape[0], device=za.device), y_a].mean()
                    proto_terms.append(lneg)
                # ID0 soft-assignment loss
                id0_sel_mask = neg_gt == 0
                if int(id0_sel_mask.sum()) > 0:
                    idx_0 = neg_sel[id0_sel_mask]
                    z0 = z_norm[idx_0]
                    id0_proto = proto[6:9]
                    logits_0 = (z0 @ proto.T) / TAU_PROTO
                    logp_0 = F.log_softmax(logits_0, dim=1)[:, 6:9]
                    assign_logits = (z0 @ id0_proto.T) / TAU_ASSIGN
                    assign = torch.softmax(assign_logits, dim=1)
                    lid0 = -(assign * logp_0).sum(1).mean()
                    proto_terms.append(lid0)
                if proto_terms:
                    l_proto = torch.stack(proto_terms).sum()
                    # L_bal
                    cos = proto @ proto.T
                    off = ~torch.eye(NUM_PROTOTYPES, dtype=torch.bool, device=proto.device)
                    l_bal = torch.relu(cos[off]).mean()
                    loss = loss + LM_PROTO * l_proto + LM_BAL * l_bal
                    aux_applied = True
                    self._step_stats.setdefault("l_proto", []).append(float(l_proto.detach()))
                    self._step_stats.setdefault("l_bal", []).append(float(l_bal.detach()))
                else:
                    self._skip_stats["empty_proto_terms"] = self._skip_stats.get("empty_proto_terms", 0) + 1

            self._step_stats.setdefault("kd", []).append(float(kd.detach()))
            self._step_stats.setdefault("seg", []).append(float(seg_loss.detach()))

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

        if aux_applied:
            # Prototype EMA update after optimizer step, no grad.
            with torch.no_grad():
                self._update_prototypes(z_flat, self.network.prototypes, pos_idx, neg_sel, neg_gt)
                self.network.prototypes.copy_(F.normalize(self.network.prototypes.float(), dim=1))
        return {"loss": loss.detach().cpu().numpy()}

    def on_validation_epoch_start(self):
        super().on_validation_epoch_start()
        if self._teacher is not None:
            self._teacher.eval()

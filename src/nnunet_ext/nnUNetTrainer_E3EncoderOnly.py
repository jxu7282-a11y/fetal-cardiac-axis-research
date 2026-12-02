"""E3: transfer the mid-trimester ENCODER only, then fine-tune on early trimester.

Sole difference from the E0 baseline trainer (`nnUNetTrainer_300Epochs`):
after the network is built, the parameters living under ``encoder.`` (and its
alias ``decoder.encoder.``) are overwritten in place with the matching tensors
of the mid-trimester checkpoint.  Decoder (including ``transpconvs``, which
carry real weights and belong to the decoder) and ``seg_layers`` keep their
fresh random initialisation.

Architecture facts this relies on (verified, see encoder_loading_audit.md):
  * the network is a ``PlainConvUNet`` exposing ``encoder`` (PlainConvEncoder)
    and ``decoder`` (UNetDecoder), and ``net.decoder.encoder is net.encoder``;
  * therefore every encoder tensor appears TWICE in ``state_dict``
    ('encoder.X' and 'decoder.encoder.X').  A naive partial ``load_state_dict``
    can silently re-randomise the loaded encoder through that alias, so this
    trainer writes into the ``Parameter`` objects directly and then verifies the
    result instead of relying on dict-merge semantics;
  * the official loader (``-pretrained_weights``) cannot be used: it asserts
    that every non-``seg_layers`` key exists in the checkpoint.

Everything else (loss, optimizer, LR schedule, batch size, patch size,
augmentation, plans, preprocessing, validation) is inherited unchanged;
``num_epochs = 300`` matches the E0 baseline trainer.
"""
from __future__ import annotations

import json
import os

import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

ENCODER_PREFIXES = ("encoder.", "decoder.encoder.")


def unwrap_network(net):
    """Strip DDP / torch.compile wrappers (torch.compile is on by default)."""
    from torch._dynamo import OptimizedModule
    from torch.nn.parallel import DistributedDataParallel as DDP
    if isinstance(net, DDP):
        net = net.module
    if isinstance(net, OptimizedModule):
        net = net._orig_mod
    return net


def load_network_weights(path: str) -> dict:
    """Load and de-prefix the ``network_weights`` of an nnU-Net checkpoint."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("network_weights")
    if sd is None:
        raise RuntimeError(f"no 'network_weights' entry in {path}")
    out = {}
    for key, value in sd.items():
        for prefix in ("module.", "_orig_mod."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        out[key] = value
    return out


def _is_encoder_key(name: str) -> bool:
    return name.startswith("encoder.") or name.startswith("decoder.encoder.")


def transfer_encoder_weights(net, mid: dict) -> dict:
    """Copy every encoder tensor of ``mid`` into ``net``; return an audit dict.

    Raises ``RuntimeError`` if the module split is ambiguous, a tensor is
    missing or shape-mismatched, or if the post-condition does not hold.

    Verification is done at ``state_dict`` level because the network exposes
    each encoder tensor through several names:
      * ``encoder.stages.N...conv.weight`` and
        ``encoder.stages.N...all_modules.0.weight`` are the SAME tensor object;
      * ``decoder.encoder`` IS ``encoder``, so every encoder tensor also shows
        up as ``decoder.encoder.<same suffix>``.
    ``named_parameters()`` deduplicates these (148 unique parameter objects vs
    396 state_dict entries), so the assertions below are made on all 396
    state_dict entries instead.
    """
    # ---- 1. structural guard: the two module views must really agree --------
    if getattr(net, "encoder", None) is None or getattr(net, "decoder", None) is None:
        raise RuntimeError("network does not expose .encoder/.decoder as expected")
    if getattr(net.decoder, "encoder", None) is not net.encoder:
        raise RuntimeError(
            "net.decoder.encoder is not net.encoder; encoder/decoder split is "
            "ambiguous, refusing to transfer weights")

    # ---- 2. split the state dict into encoder area vs decoder/seg area ------
    sd_before = net.state_dict()
    enc_sd_keys = sorted(k for k in sd_before if _is_encoder_key(k))
    dec_sd_keys = sorted(k for k in sd_before if not _is_encoder_key(k))
    if not enc_sd_keys:
        raise RuntimeError("no encoder state_dict entries found; refusing to continue")

    # ---- 3. snapshot decoder + seg heads for the "untouched" proof ---------
    fresh_dec = {k: sd_before[k].detach().cpu().clone() for k in dec_sd_keys}

    # ---- 4. in-place overwrite of the unique encoder tensors --------------
    uniq = {}
    for name, param in net.named_parameters():
        if _is_encoder_key(name):
            uniq.setdefault(id(param), (name, param))
    enc_params = list(uniq.values())

    missing = [name for name, _ in enc_params if name not in mid]
    mismatched = [
        {"name": name, "mid_shape": list(mid[name].shape), "net_shape": list(param.shape)}
        for name, param in enc_params
        if name in mid and tuple(mid[name].shape) != tuple(param.shape)
    ]
    if missing or mismatched:
        raise RuntimeError(
            f"encoder transfer impossible: missing={missing[:5]} ({len(missing)}), "
            f"shape_mismatch={mismatched[:5]} ({len(mismatched)})")

    for name, param in enc_params:
        with torch.no_grad():
            param.copy_(mid[name].to(device=param.device, dtype=param.dtype))

    # ---- 5. post-condition: every encoder state_dict entry == mid ---------
    sd_after = net.state_dict()
    enc_not_equal = [k for k in enc_sd_keys
                     if not torch.equal(sd_after[k].detach().cpu(),
                                        mid[k].detach().to(torch.float32).cpu())]
    if enc_not_equal:
        raise RuntimeError(
            f"{len(enc_not_equal)}/{len(enc_sd_keys)} encoder state_dict entries != mid: "
            f"{enc_not_equal[:5]}")

    # ---- 6. decoder/seg untouched, and demonstrably NOT mid values --------
    dec_changed = [k for k in dec_sd_keys if not torch.equal(fresh_dec[k], sd_after[k].detach().cpu())]
    if dec_changed:
        raise RuntimeError(
            f"{len(dec_changed)} decoder/seg state_dict entries changed during transfer: "
            f"{dec_changed[:5]}")

    dec_equal_mid = [
        k for k in dec_sd_keys
        if k in mid and tuple(mid[k].shape) == tuple(sd_after[k].shape)
        and torch.equal(sd_after[k].detach().cpu(), mid[k].detach().to(torch.float32).cpu())]
    if dec_equal_mid:
        raise RuntimeError(
            f"{len(dec_equal_mid)} decoder/seg entries still carry mid-trimester values: "
            f"{dec_equal_mid[:5]}")

    mid_enc_absent_in_net = sorted(
        k for k in mid if _is_encoder_key(k) and k not in set(enc_sd_keys))

    return {
        "encoder_state_dict_entries": len(enc_sd_keys),
        "encoder_unique_parameter_objects": len(enc_params),
        "encoder_state_dict_entries_equal_to_mid": len(enc_sd_keys),
        "encoder_entries_not_equal_to_mid": [],
        "encoder_entries_in_mid_but_not_in_net": mid_enc_absent_in_net,
        "decoder_and_seg_state_dict_entries": len(dec_sd_keys),
        "decoder_and_seg_entries_modified_by_transfer": 0,
        "decoder_and_seg_entries_equal_to_mid": dec_equal_mid,
        "seg_layer_entries": len([k for k in dec_sd_keys if k.startswith("decoder.seg_layers.")]),
        "transpconv_entries": len([k for k in dec_sd_keys if "transpconvs" in k]),
        "encoder_loaded_names": sorted(name for name, _ in enc_params),
    }


class nnUNetTrainer_E3EncoderOnly(nnUNetTrainer):
    """E0 baseline (300 epochs) + mid-trimester encoder initialisation."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        # `nnUNetTrainer.__init__` pops this key; capture it first. It is the
        # only reliable "am I resuming?" signal, because a freshly killed run
        # already leaves a checkpoint_best.pth from epoch 0 in the fold folder.
        self.e3_continue_training = bool(plans.get("continue_training", False))
        super().__init__(plans, configuration, fold, dataset_json, device)
        # ---- the ONLY deviation from nnUNetTrainer_300Epochs ----
        self.num_epochs = 300

        self.e3_mid_checkpoint = os.environ.get("E3_MID_CHECKPOINT")
        self.e3_audit_dir = os.environ.get(
            "E3_AUDIT_DIR", "local/e3_encoder_only_transfer")
        self.e3_encoder_loaded = False

    # ------------------------------------------------------------ main override
    def initialize(self):
        super().initialize()

        # nnU-Net calls initialize() from load_checkpoint() *before* restoring the
        # state dict. On a resumed run the weights must come from the checkpoint,
        # not from a fresh encoder transfer, so skip it in that case.
        if self.e3_continue_training:
            self.print_to_log_file(
                "E3 encoder transfer skipped: resuming an existing run "
                "(continue_training=True); weights come from the checkpoint")
            return

        if not self.e3_mid_checkpoint:
            raise RuntimeError(
                "E3_MID_CHECKPOINT is not set but no checkpoint exists in "
                f"{self.output_folder}; refusing to start E3 from scratch")
        if not os.path.isfile(self.e3_mid_checkpoint):
            raise RuntimeError(
                f"E3_MID_CHECKPOINT does not exist: {self.e3_mid_checkpoint}")

        net = unwrap_network(self.network)
        mid = load_network_weights(self.e3_mid_checkpoint)
        audit = transfer_encoder_weights(net, mid)
        audit.update({
            "mid_checkpoint": os.path.abspath(self.e3_mid_checkpoint),
            "fold": self.fold,
            "num_epochs": self.num_epochs,
            "trainer": self.__class__.__name__,
            "optimizer_state_restored": False,
            "current_epoch_at_start": self.current_epoch,
            "applied_at": "network built, before the first training step",
        })
        self.e3_encoder_loaded = True
        self._write_audit(audit)
        self.print_to_log_file(
            f"E3 encoder transfer OK: {audit['encoder_state_dict_entries']} encoder "
            f"state_dict entries == mid checkpoint "
            f"({audit['encoder_unique_parameter_objects']} unique tensors); "
            f"{audit['decoder_and_seg_state_dict_entries']} decoder/seg entries untouched "
            f"(seg_layers={audit['seg_layer_entries']}, "
            f"transpconvs={audit['transpconv_entries']}); "
            f"audit -> {self._audit_path()}")

    def _audit_path(self):
        return os.path.join(self.e3_audit_dir,
                            f"encoder_load_fold_{self.fold}.json")

    def _write_audit(self, audit: dict):
        os.makedirs(self.e3_audit_dir, exist_ok=True)
        with open(self._audit_path(), "w", encoding="utf-8") as fh:
            json.dump(audit, fh, indent=2, ensure_ascii=False)

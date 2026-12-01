"""E1-pre weight initialisation for the JT dual-decoder network.

Initialisation contract (fixed by ``reports/JT_implementation_audit_v1.md``):

* ``encoder``            <- E1-pre encoder weights
* ``mid_decoder``        <- E1-pre decoder, *excluding* ``seg_layers``
* ``early_decoder``      <- random init (whatever the freshly built net has)
* both ``seg_layers``    <- random init

The E1-pre checkpoint (``PlainConvUNet``, 10 classes) stores every encoder
tensor TWICE: once as ``encoder.*`` and once through the ``UNetDecoder.encoder``
alias as ``decoder.encoder.*``.  Those are the same ``Parameter`` objects.  The
JT network registers the encoder only under ``encoder.*`` (the per-decoder alias
is non-registering), so a faithful transfer must:

1. de-duplicate the checkpoint by ``Parameter`` identity (load each tensor once),
2. fail loudly -- never skip silently -- on missing keys or shape mismatches,
3. re-randomise the two segmentation heads, because the checkpoint head is a
   10-class head while early=7 and mid=9.

Everything runs on CPU-compatible tensors; no inference, no data access.
"""
from __future__ import annotations

import hashlib
from typing import Dict, List

import torch

from experiments.JT.jt_unet import JTPlainConvUNet

__all__ = [
    "build_initialised_jt_network",
    "MID_DECODER_SEG_PREFIX",
    "SHA256_E1_PRE",
    "audit_checkpoint_keys",
    "initialise_jt_network",
    "load_e1pre_state_dict",
    "sha256_file",
]

# Expected identity of ``local/mid_pretraining/results/checkpoint_final.pth``
# (from reports/JT_implementation_audit_v1.md).  Checked by tests, not enforced
# at runtime, so a deliberate re-export does not brick the loader.
SHA256_E1_PRE = "df94a1d9aac1557a50d63856d684ef236508b45731dbcfd3479c85493314cd9f"

MID_DECODER_SEG_PREFIX = "mid_decoder.seg_layers."

# Checkpoint key prefixes that hold encoder tensors.  ``decoder.encoder.`` is an
# alias of ``encoder.`` and is dropped during de-duplication.
_ENC_PREFIX = "encoder."
_ENC_ALIAS_PREFIX = "decoder.encoder."


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_e1pre_state_dict(path: str) -> Dict[str, torch.Tensor]:
    """Load ``network_weights`` from an nnU-Net checkpoint and strip wrappers.

    The returned dict still contains the ``decoder.encoder.*`` alias; callers
    that copy parameters should go through :func:`audit_checkpoint_keys` /
    :func:`initialise_jt_network` so each tensor is loaded exactly once.
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("network_weights")
    if sd is None:
        raise RuntimeError(f"no 'network_weights' entry in {path}")
    out: Dict[str, torch.Tensor] = {}
    for key, value in sd.items():
        for prefix in ("module.", "_orig_mod."):
            while key.startswith(prefix):
                key = key[len(prefix):]
        out[key] = value
    return out


def audit_checkpoint_keys(state_dict: Dict[str, torch.Tensor]) -> dict:
    """Describe the E1-pre checkpoint without touching a network."""
    enc = [k for k in state_dict if k.startswith(_ENC_PREFIX)
           and not k.startswith(_ENC_ALIAS_PREFIX)]
    alias = [k for k in state_dict if k.startswith(_ENC_ALIAS_PREFIX)]
    seg = [k for k in state_dict if "seg_layers" in k]
    mid_src = [k for k in state_dict
               if k.startswith("decoder.")
               and not k.startswith(_ENC_ALIAS_PREFIX)
               and "seg_layers" not in k]
    # alias integrity: decoder.encoder.<x> must equal encoder.<x>
    alias_mismatch = [
        k for k in alias
        if ("encoder." + k[len(_ENC_ALIAS_PREFIX):]) not in state_dict
        or not torch.equal(
            state_dict[k].detach().cpu(),
            state_dict["encoder." + k[len(_ENC_ALIAS_PREFIX):]].detach().cpu())
    ]
    return {
        "total_keys": len(state_dict),
        "encoder_keys": len(enc),
        "encoder_alias_keys": len(alias),
        "encoder_alias_mismatch": alias_mismatch,
        "seg_layer_keys": len(seg),
        "mid_decoder_non_seg_keys": len(mid_src),
    }


def _expected_mid_key(param_name: str) -> str:
    """``mid_decoder.stages.0...`` -> ``decoder.stages.0...`` in E1-pre."""
    assert param_name.startswith("mid_decoder."), param_name
    return "decoder." + param_name[len("mid_decoder."):]


def initialise_jt_network(
    net: JTPlainConvUNet,
    state_dict: Dict[str, torch.Tensor],
    *,
    seed: int | None = 0,
    dry_run: bool = False,
) -> dict:
    """Apply the E1-pre initialisation contract in place; return an audit dict.

    Both JT-C and JT-J must call this with the same ``seed`` and the same fresh
    network so that their initial parameters are bitwise identical.  The audit
    can be compared between the two arms with :func:`initialisation_digest`.
    """
    enc_params = [(n, p) for n, p in net.named_parameters()
                  if n.startswith("encoder.")]
    mid_non_seg = [(n, p) for n, p in net.named_parameters()
                   if n.startswith("mid_decoder.")
                   and not n.startswith(MID_DECODER_SEG_PREFIX)]
    mid_seg = [(n, p) for n, p in net.named_parameters()
               if n.startswith(MID_DECODER_SEG_PREFIX)]
    early_params = [(n, p) for n, p in net.named_parameters()
                    if n.startswith("early_decoder.")]
    # early decoder *body* only: the early seg head is re-initialised below and
    # is therefore expected to change, unlike the randomly-initialised body.
    early_body = [(n, p) for n, p in early_params
                  if not n.startswith("early_decoder.seg_layers.")]

    # ---- (a) shape / presence validation BEFORE writing anything -----------
    missing: List[str] = []
    mismatched: List[dict] = []
    for name, param in enc_params:
        if name not in state_dict:
            missing.append(name)
        elif tuple(state_dict[name].shape) != tuple(param.shape):
            mismatched.append({"target": name, "source": name,
                               "target_shape": list(param.shape),
                               "source_shape": list(state_dict[name].shape)})
    for name, param in mid_non_seg:
        src = _expected_mid_key(name)
        if src not in state_dict:
            missing.append(f"{name}  <-  {src}")
        elif tuple(state_dict[src].shape) != tuple(param.shape):
            mismatched.append({"target": name, "source": src,
                               "target_shape": list(param.shape),
                               "source_shape": list(state_dict[src].shape)})
    audit_base = {
        "encoder_parameters_loaded": len(enc_params) if not (missing or mismatched) else 0,
        "mid_decoder_non_seg_parameters_loaded":
            len(mid_non_seg) if not (missing or mismatched) else 0,
        "encoder_alias_keys_skipped": sum(
            1 for k in state_dict if k.startswith(_ENC_ALIAS_PREFIX)),
        "early_decoder_parameters_random": len(early_body),
        "early_seg_head_parameters_reinitialised": sum(
            1 for n, _ in early_params
            if n.startswith("early_decoder.seg_layers.")),
        "mid_seg_head_parameters_reinitialised": len(mid_seg),
        "checkpoint_seg_layer_keys_ignored": sum(
            1 for k in state_dict if "seg_layers" in k),
        "seed": seed,
        "missing": missing,
        "shape_mismatch": mismatched,
    }
    if dry_run:
        return audit_base
    if missing or mismatched:
        raise RuntimeError(
            "E1-pre initialisation impossible; refusing to skip silently.\n"
            f"  missing ({len(missing)}): {missing[:8]}\n"
            f"  shape_mismatch ({len(mismatched)}): {mismatched[:8]}")

    # ---- (b) snapshot the pieces that MUST stay fresh ----------------------
    # snapshot on CPU: the network may already live on CUDA here (nnU-Net moves
    # it before initialisation), and the verification compares on CPU
    fresh_early_body = {n: p.detach().cpu().clone() for n, p in early_body}

    # ---- (c) deterministic re-initialisation of the two seg heads ----------
    # Both heads are freshly He-initialised (nnU-Net's own scheme) so the
    # 10-class checkpoint head never leaks in.  A fixed generator makes JT-C
    # and JT-J start from bitwise-identical heads.
    #
    # The draws are made on CPU and then copied to the parameter's device:
    # ``torch.Generator`` is device-typed, so sampling directly into a CUDA
    # tensor with a CPU generator raises, and sampling per-device would make
    # the initial values depend on the device.  CPU sampling keeps the result
    # bitwise identical on CPU and GPU.
    if seed is not None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        seg_heads = list(net.early_decoder.seg_layers) + list(net.mid_decoder.seg_layers)
        with torch.no_grad():
            for module in seg_heads:
                weight_cpu = torch.empty_like(module.weight.detach(), device="cpu")
                torch.nn.init.kaiming_normal_(weight_cpu, a=1e-2, generator=gen)
                module.weight.copy_(weight_cpu.to(module.weight.device))
                if module.bias is not None:
                    module.bias.zero_()

    # ---- (d) copy encoder + mid decoder (each tensor exactly once) ---------
    copied_enc, copied_mid = [], []
    with torch.no_grad():
        for name, param in enc_params:
            param.copy_(state_dict[name].to(device=param.device, dtype=param.dtype))
            copied_enc.append(name)
        for name, param in mid_non_seg:
            src = _expected_mid_key(name)
            param.copy_(state_dict[src].to(device=param.device, dtype=param.dtype))
            copied_mid.append(src)

    # ---- (e) post-conditions ----------------------------------------------
    now = dict(net.named_parameters())
    enc_ok = all(torch.equal(now[n].detach().cpu(),
                             state_dict[n].detach().to(torch.float32).cpu())
                 for n, _ in enc_params)
    mid_ok = all(torch.equal(now[n].detach().cpu(),
                             state_dict[_expected_mid_key(n)].detach().to(torch.float32).cpu())
                 for n, _ in mid_non_seg)
    if not (enc_ok and mid_ok):
        raise RuntimeError("post-condition failed: loaded weights differ from checkpoint")
    # heads/early decoder must not equal their pre-seed values unless the seed
    # overwrote them (seg heads do get re-initialised, so they are expected to
    # differ from the snapshot; the *early decoder body* and *mid seg head* must
    # both differ from the checkpoint's seg head values for class-shape reasons).
    early_untouched = all(torch.equal(now[n].detach().cpu(), fresh_early_body[n])
                          for n, _ in early_body)
    if not early_untouched:
        raise RuntimeError("early_decoder body changed during initialisation")

    audit = dict(audit_base)
    audit["encoder_parameters_loaded"] = len(copied_enc)
    audit["mid_decoder_non_seg_parameters_loaded"] = len(copied_mid)
    audit["parameter_digest"] = initialisation_digest(net)
    return audit


def build_initialised_jt_network(
    arch_kwargs: dict,
    *,
    input_channels: int,
    early_num_classes: int,
    mid_num_classes: int,
    state_dict: Dict[str, torch.Tensor],
    deep_supervision: bool = True,
    seed: int = 0,
) -> tuple[JTPlainConvUNet, dict]:
    """Build a JT network and apply the E1-pre init, deterministically.

    ``torch.manual_seed(seed)`` is set *before* construction so the random
    early decoder (and the 1x1 heads) are identical for JT-C and JT-J.  Call
    this once per experiment with the same ``seed`` and checkpoint.
    """
    torch.manual_seed(seed)
    import numpy as np
    np.random.seed(seed)
    net = JTPlainConvUNet(
        input_channels=input_channels,
        num_classes=early_num_classes,
        mid_num_classes=mid_num_classes,
        deep_supervision=deep_supervision,
        **arch_kwargs,
    )
    net.apply(net.initialize)
    audit = initialise_jt_network(net, state_dict, seed=seed)
    return net, audit


def initialisation_digest(net: JTPlainConvUNet) -> str:
    """Stable SHA-256 over every parameter, for JT-C vs JT-J equality checks."""
    h = hashlib.sha256()
    for name, param in net.named_parameters():
        h.update(name.encode())
        h.update(param.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

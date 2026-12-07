"""R1 encoder-only loader, isolated from the historical E3 trainer."""
from __future__ import annotations

import torch


def load_network_weights(path: str) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    weights = checkpoint.get("network_weights")
    if weights is None:
        raise RuntimeError(f"no network_weights in {path}")
    result = {}
    for key, value in weights.items():
        for prefix in ("module.", "_orig_mod."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        result[key] = value
    return result


def unwrap(net):
    from torch._dynamo import OptimizedModule
    from torch.nn.parallel import DistributedDataParallel
    if isinstance(net, DistributedDataParallel):
        net = net.module
    if isinstance(net, OptimizedModule):
        net = net._orig_mod
    return net


def is_encoder_key(name: str) -> bool:
    return name.startswith("encoder.") or name.startswith("decoder.encoder.")


def transfer_encoder(net, source: dict) -> dict:
    if getattr(net, "encoder", None) is None or getattr(net, "decoder", None) is None:
        raise RuntimeError("network lacks encoder/decoder")
    if net.decoder.encoder is not net.encoder:
        raise RuntimeError("net.decoder.encoder is not net.encoder")
    before = net.state_dict()
    enc_keys = sorted(k for k in before if is_encoder_key(k))
    dec_keys = sorted(k for k in before if not is_encoder_key(k))
    snapshot = {k: before[k].detach().cpu().clone() for k in dec_keys}
    unique = {}
    for name, parameter in net.named_parameters():
        if is_encoder_key(name):
            unique.setdefault(id(parameter), (name, parameter))
    params = list(unique.values())
    missing = [name for name, _ in params if name not in source]
    mismatch = [name for name, p in params
                if name in source and tuple(source[name].shape) != tuple(p.shape)]
    if missing or mismatch:
        raise RuntimeError(f"encoder transfer mismatch: missing={missing[:5]} shape={mismatch[:5]}")
    for name, parameter in params:
        with torch.no_grad():
            parameter.copy_(source[name].to(device=parameter.device, dtype=parameter.dtype))
    after = net.state_dict()
    bad = [k for k in enc_keys
           if not torch.equal(after[k].detach().cpu(), source[k].detach().to(torch.float32).cpu())]
    changed = [k for k in dec_keys if not torch.equal(snapshot[k], after[k].detach().cpu())]
    if bad or changed:
        raise RuntimeError(f"transfer postcondition failed: encoder={bad[:5]} decoder={changed[:5]}")
    return {
        "encoder_state_dict_entries": len(enc_keys),
        "encoder_unique_parameters": len(params),
        "decoder_and_seg_entries": len(dec_keys),
        "decoder_and_seg_modified": 0,
        "source_class_head_shapes": {k: list(source[k].shape) for k in source
                                     if k.startswith("decoder.seg_layers.0.")},
        "target_class_head_shapes": {k: list(after[k].shape) for k in dec_keys
                                     if k.startswith("decoder.seg_layers.0.")},
    }

"""Create the frozen Fold-0 JT initialisation checkpoint (run ONCE).

Produces ``local/phase0/jt_formal_init/fold_0_init.pth`` containing the full
``state_dict`` of the shared encoder, both decoders and both segmentation heads,
plus the random seed, the configuration and the SHA256 of the file itself.

JT-C and JT-J must both train from this exact file (``JT_INIT_CHECKPOINT``);
it must never be regenerated between the two arms.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "local", "phase0", "jt_formal_init")
OUT_FILE = os.path.join(OUT_DIR, "fold_0_init.pth")
META_FILE = os.path.join(OUT_DIR, "fold_0_init.json")

os.environ.setdefault("nnUNet_preprocessed", os.path.join(ROOT, "local", "nnunet_preprocessed"))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import torch  # noqa: E402

from experiments.JT.jt_init import (  # noqa: E402
    SHA256_E1_PRE,
    initialisation_digest,
    initialise_jt_network,
    load_e1pre_state_dict,
    sha256_file,
)
from experiments.JT.jt_trainer import (  # noqa: E402
    EARLY_NUM_CLASSES,
    MID_NUM_CLASSES,
    JTTrainerBase,
)

SEED = 0
E1_PRE = os.path.join(ROOT, "local", "mid_pretraining", "results", "checkpoint_final.pth")
DATASET = os.path.join(ROOT, "local", "nnunet_preprocessed", "Dataset501_EarlyRetroCardiac")


class Cfg:
    def __init__(self, arch: dict):
        self.network_arch_class_name = arch["network_class_name"]
        self.network_arch_init_kwargs = dict(arch["arch_kwargs"])
        self.network_arch_init_kwargs_req_import = list(arch["_kw_requires_import"])


def main() -> int:
    if os.path.exists(OUT_FILE):
        raise SystemExit(
            f"refusing to overwrite an existing frozen initialisation: {OUT_FILE}")
    os.makedirs(OUT_DIR, exist_ok=True)

    plans = json.load(open(os.path.join(DATASET, "nnUNetPlans.json"), encoding="utf-8"))
    arch = plans["configurations"]["2d"]["architecture"]
    cfg = Cfg(arch)

    e1_sha = sha256_file(E1_PRE)
    if e1_sha != SHA256_E1_PRE:
        raise SystemExit(f"E1-pre SHA256 changed: {e1_sha} != {SHA256_E1_PRE}")

    torch.manual_seed(SEED)
    import numpy as np
    np.random.seed(SEED)

    net = JTTrainerBase.build_network_architecture(
        None, cfg, 3, EARLY_NUM_CLASSES, True)
    audit = initialise_jt_network(net, load_e1pre_state_dict(E1_PRE), seed=SEED)
    if audit["missing"] or audit["shape_mismatch"]:
        raise SystemExit(f"initialisation audit failed: {audit}")

    state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    digest = initialisation_digest(net)
    payload = {
        "network_weights": state,
        "seed": SEED,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "parameter_digest": digest,
        "e1_pre_checkpoint": os.path.abspath(E1_PRE),
        "e1_pre_sha256": e1_sha,
        "dataset_json": json.load(open(os.path.join(DATASET, "dataset.json"), encoding="utf-8")),
        "configuration": "2d",
        "fold": 0,
        "num_epochs": 300,
        "early_num_classes": EARLY_NUM_CLASSES,
        "mid_num_classes": MID_NUM_CLASSES,
        "init_audit": audit,
    }
    torch.save(payload, OUT_FILE)
    file_sha = sha256_file(OUT_FILE)

    meta = {
        "file": os.path.abspath(OUT_FILE),
        "sha256": file_sha,
        "size_bytes": os.path.getsize(OUT_FILE),
        "seed": SEED,
        "parameter_digest": digest,
        "tensors": len(state),
        "encoder_tensors": len([k for k in state if k.startswith("encoder.")]),
        "early_decoder_tensors": len([k for k in state if k.startswith("early_decoder.")]),
        "mid_decoder_tensors": len([k for k in state if k.startswith("mid_decoder.")]),
        "e1_pre_checkpoint": os.path.abspath(E1_PRE),
        "e1_pre_sha256": e1_sha,
        "init_audit": audit,
        "created_utc": payload["created_utc"],
        "configuration": "2d",
        "fold": 0,
        "num_epochs": 300,
        "network_arch": arch,
    }
    with open(META_FILE, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


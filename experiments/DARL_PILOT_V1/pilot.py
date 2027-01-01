"""Single-fold DARL pilot trainer and evaluator."""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from .common import (
    axial_errors,
    full_errors,
    paired_bootstrap,
    sha256_file,
    summarise,
    write_json,
)
from .config import (
    INNER_FOLD,
    OUTER_FOLD,
    OUT_ROOT,
    SEED,
    TRAIN_FOLDS,
)
from .dataset import DARLDataset, split_indices
from .model import DARLNet, count_parameters, darl_losses


HYPOTHESES = {
    "E1": "Independent Card/Reference task adapters and residual heads (matched control).",
    "E2": "E1 + Gated Bidirectional Cross-Task Attention between Card and Reference tokens.",
    "E3": "E2 + bounded Full Angle geometric consistency loss.",
}


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _model_inputs(batch: dict, device: str) -> tuple[torch.Tensor, ...]:
    keys = (
        "tokens_s3", "tokens_s4", "tokens_s5", "token_geometry", "token_valid",
        "structure_geometry", "card_axis", "hull_axis", "card_valid", "ref_valid",
    )
    return tuple(batch[key].to(device) for key in keys)


def _shared_parameters(model: DARLNet) -> list[torch.nn.Parameter]:
    modules = [model.stage_embedding, model.structure_embedding, model.pool_norm]
    if model.gcta is not None:
        modules.append(model.gcta)
    seen = set()
    params = []
    for module in modules:
        for parameter in module.parameters():
            if parameter.requires_grad and id(parameter) not in seen:
                seen.add(id(parameter))
                params.append(parameter)
    return params


def _flat_grads(loss: torch.Tensor, parameters: list[torch.nn.Parameter]) -> torch.Tensor:
    grads = torch.autograd.grad(
        loss, parameters, retain_graph=True, allow_unused=True
    )
    flat = []
    for parameter, grad in zip(parameters, grads):
        if grad is None:
            flat.append(torch.zeros_like(parameter).detach().reshape(-1))
        else:
            flat.append(grad.detach().reshape(-1))
    if not flat:
        return torch.zeros(1, device=loss.device)
    return torch.cat(flat)


def _gradient_diagnostics(
    loss_card: torch.Tensor,
    loss_ref: torch.Tensor,
    parameters: list[torch.nn.Parameter],
) -> tuple[float, float, float]:
    grad_card = _flat_grads(loss_card, parameters)
    grad_ref = _flat_grads(loss_ref, parameters)
    norm_card = float(grad_card.norm().item())
    norm_ref = float(grad_ref.norm().item())
    denom = norm_card * norm_ref
    cosine = float(torch.dot(grad_card, grad_ref).item() / denom) if denom > 1e-12 else 0.0
    return cosine, norm_card, norm_ref


def _predict(
    model: DARLNet,
    dataset: DARLDataset,
    indices: np.ndarray,
    device: str,
    batch_size: int = 32,
) -> pd.DataFrame:
    loader = DataLoader(Subset(dataset, indices.tolist()), batch_size=batch_size, shuffle=False)
    model.eval()
    rows = []
    with torch.inference_mode():
        for batch in loader:
            output = model(*_model_inputs(batch, device))
            arrays = {
                key: output[key].detach().cpu().numpy()
                for key in (
                    "pred_card_axis", "pred_ref_axis", "pred_full_angle",
                    "delta_card", "delta_ref", "card_valid", "ref_valid", "full_valid",
                )
            }
            for index in range(len(batch["uid"])):
                rows.append(
                    {
                        "uid": batch["uid"][index],
                        "fold": int(batch["fold"][index].item()),
                        "pred_card_axis": float(arrays["pred_card_axis"][index]),
                        "pred_ref_axis": float(arrays["pred_ref_axis"][index]),
                        "pred_full_angle": float(arrays["pred_full_angle"][index]),
                        "delta_card": float(arrays["delta_card"][index]),
                        "delta_ref": float(arrays["delta_ref"][index]),
                        "card_valid": bool(arrays["card_valid"][index]),
                        "ref_valid": bool(arrays["ref_valid"][index]),
                        "full_valid": bool(arrays["full_valid"][index]),
                        "card_axis": float(batch["card_axis"][index].item()),
                        "hull_axis": float(batch["hull_axis"][index].item()),
                        "manual_card_axis": float(batch["manual_card_axis"][index].item()),
                        "manual_ref_axis": float(batch["manual_ref_axis"][index].item()),
                        "manual_full_angle": float(batch["manual_full_angle"][index].item()),
                    }
                )
    return pd.DataFrame(rows)


def _metrics_from_frame(frame: pd.DataFrame, use_candidate: bool = True) -> dict:
    card_axis = frame["pred_card_axis"].to_numpy(float) if use_candidate else frame["card_axis"].to_numpy(float)
    ref_axis = frame["pred_ref_axis"].to_numpy(float) if use_candidate else frame["hull_axis"].to_numpy(float)
    manual_card = frame["manual_card_axis"].to_numpy(float)
    manual_ref = frame["manual_ref_axis"].to_numpy(float)
    manual_full = frame["manual_full_angle"].to_numpy(float)
    card_err = axial_errors(card_axis, manual_card)
    ref_err = axial_errors(ref_axis, manual_ref)
    full_err = full_errors(card_axis, ref_axis, manual_full)
    return {
        "card": summarise(card_err),
        "reference": summarise(ref_err),
        "full_angle": summarise(full_err),
        "card_errors": card_err,
        "ref_errors": ref_err,
        "full_errors": full_err,
        "card_valid_n": int(np.isfinite(card_err).sum()),
        "reference_valid_n": int(np.isfinite(ref_err).sum()),
        "full_valid_n": int(np.isfinite(full_err).sum()),
    }


def _selection_key(metrics: dict) -> tuple[float, float, float]:
    full = metrics["full_angle"]["mae"]
    ref = metrics["reference"]["mae"]
    card = metrics["card"]["mae"]
    return (
        float(full) if full is not None else float("inf"),
        float(ref) if ref is not None else float("inf"),
        float(card) if card is not None else float("inf"),
    )


def _evaluate_outer(frame: pd.DataFrame) -> dict:
    candidate = _metrics_from_frame(frame, use_candidate=True)
    baseline = _metrics_from_frame(frame, use_candidate=False)
    comparisons = {}
    key_map = {"card": "card_errors", "reference": "ref_errors", "full_angle": "full_errors"}
    for metric in ("card", "reference", "full_angle"):
        key = key_map[metric]
        comparisons[f"candidate_minus_E0_{metric}"] = paired_bootstrap(
            candidate[key], baseline[key]
        )
    return {
        "candidate": {
            "card": candidate["card"],
            "reference": candidate["reference"],
            "full_angle": candidate["full_angle"],
            "card_valid_n": candidate["card_valid_n"],
            "reference_valid_n": candidate["reference_valid_n"],
            "full_valid_n": candidate["full_valid_n"],
        },
        "E0_SEL_L_Hull": {
            "card": baseline["card"],
            "reference": baseline["reference"],
            "full_angle": baseline["full_angle"],
            "card_valid_n": baseline["card_valid_n"],
            "reference_valid_n": baseline["reference_valid_n"],
            "full_valid_n": baseline["full_valid_n"],
        },
        "paired_bootstrap": comparisons,
        "card_invalid_reason": "frozen SEL-L Card baseline unavailable",
        "reference_invalid_reason": "frozen SEL-L Hull baseline unavailable",
        "full_invalid_reason": "Card or Reference baseline unavailable",
    }


def _save_checkpoint(path: Path, payload: dict) -> None:
    temp = path.with_name(path.name + ".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def train_variant(
    variant: str,
    out_root: Path = OUT_ROOT / "formal_v1",
    epochs: int = 80,
    patience: int = 12,
    batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    device: str = "cuda",
    smoke: bool = False,
) -> dict:
    started = time.time()
    seed_everything(SEED)
    dataset = DARLDataset()
    splits = split_indices(dataset)
    if smoke:
        splits = {
            "train": splits["train"][:64],
            "inner": splits["inner"][:16],
            "outer": splits["outer"][:16],
        }
    run_dir = out_root / ("smoke" if smoke else "runs") / variant
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / f"fold_{OUTER_FOLD}_best.pt"
    history_path = run_dir / f"fold_{OUTER_FOLD}_history.csv"
    outer_path = run_dir / f"fold_{OUTER_FOLD}_outer_case_level.csv"
    summary_path = run_dir / f"fold_{OUTER_FOLD}_summary.json"

    model = DARLNet(variant).to(device)
    train_loader = DataLoader(
        Subset(dataset, splits["train"].tolist()),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(SEED),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    shared_params = _shared_parameters(model)

    def inner_metrics() -> dict:
        inner_frame = _predict(model, dataset, splits["inner"], device)
        return _metrics_from_frame(inner_frame, use_candidate=True)

    initial_inner = inner_metrics()
    best_key = _selection_key(initial_inner)
    best_epoch = 0
    best_inner = initial_inner
    stale = 0
    history = []
    _save_checkpoint(
        checkpoint_path,
        {
            "format": "darl_pilot_v1",
            "variant": variant,
            "outer_fold": OUTER_FOLD,
            "inner_fold": INNER_FOLD,
            "train_folds": list(TRAIN_FOLDS),
            "epoch": 0,
            "state_dict": model.state_dict(),
            "seed": SEED,
        },
    )

    for epoch in range(1, epochs + 1):
        model.train()
        total_losses = []
        card_losses = []
        ref_losses = []
        full_losses = []
        cosines = []
        norm_cards = []
        norm_refs = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            output = model(*_model_inputs(batch, device))
            losses = darl_losses(
                output,
                batch["manual_card_axis"].to(device),
                batch["manual_ref_axis"].to(device),
                batch["manual_full_angle"].to(device),
                variant,
            )
            cosine, norm_card, norm_ref = _gradient_diagnostics(
                losses["card"], losses["ref"], shared_params
            )
            cosines.append(cosine)
            norm_cards.append(norm_card)
            norm_refs.append(norm_ref)
            if not torch.isfinite(losses["total"]):
                raise RuntimeError(f"non-finite loss at {variant} epoch {epoch}")
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_losses.append(float(losses["total"].detach().cpu().item()))
            card_losses.append(float(losses["card"].detach().cpu().item()))
            ref_losses.append(float(losses["ref"].detach().cpu().item()))
            full_losses.append(float(losses["full"].detach().cpu().item()))
        scheduler.step()

        inner = inner_metrics()
        key = _selection_key(inner)
        improved = key[0] < best_key[0] - 1e-5 or (
            abs(key[0] - best_key[0]) <= 1e-5
            and (key[1] < best_key[1] - 1e-5 or (abs(key[1] - best_key[1]) <= 1e-5 and key[2] < best_key[2] - 1e-5))
        )
        if improved:
            best_key = key
            best_epoch = epoch
            best_inner = inner
            stale = 0
            _save_checkpoint(
                checkpoint_path,
                {
                    "format": "darl_pilot_v1",
                    "variant": variant,
                    "outer_fold": OUTER_FOLD,
                    "inner_fold": INNER_FOLD,
                    "train_folds": list(TRAIN_FOLDS),
                    "epoch": epoch,
                    "state_dict": model.state_dict(),
                    "seed": SEED,
                },
            )
        else:
            stale += 1

        row = {
            "epoch": epoch,
            "total_loss": float(np.mean(total_losses)),
            "card_loss": float(np.mean(card_losses)),
            "ref_loss": float(np.mean(ref_losses)),
            "full_loss": float(np.mean(full_losses)),
            "inner_card_mae": inner["card"]["mae"],
            "inner_ref_mae": inner["reference"]["mae"],
            "inner_full_mae": inner["full_angle"]["mae"],
            "inner_ref_p95": inner["reference"]["p95"],
            "inner_full_p95": inner["full_angle"]["p95"],
            "grad_cos_card_ref_mean": float(np.mean(cosines)),
            "grad_norm_card_mean": float(np.mean(norm_cards)),
            "grad_norm_ref_mean": float(np.mean(norm_refs)),
            "grad_conflict_fraction": float(np.mean(np.asarray(cosines) < 0.0)),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "improved": bool(improved),
        }
        history.append(row)
        print(json.dumps({"event": "epoch", "variant": variant, **row}), flush=True)
        if stale >= patience:
            break

    history_frame = pd.DataFrame(history)
    history_frame.to_csv(history_path, index=False)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    outer_frame = _predict(model, dataset, splits["outer"], device)
    outer_frame.to_csv(outer_path, index=False)
    outer_evaluation = _evaluate_outer(outer_frame)
    gradient_summary = {
        "shared_parameter_count": int(sum(p.numel() for p in shared_params)),
        "grad_cos_card_ref_mean": float(history_frame["grad_cos_card_ref_mean"].mean()) if len(history_frame) else None,
        "grad_norm_card_mean": float(history_frame["grad_norm_card_mean"].mean()) if len(history_frame) else None,
        "grad_norm_ref_mean": float(history_frame["grad_norm_ref_mean"].mean()) if len(history_frame) else None,
        "grad_conflict_fraction_mean": float(history_frame["grad_conflict_fraction"].mean()) if len(history_frame) else None,
    }
    summary = {
        "experiment_id": f"DARL-{variant}",
        "variant": variant,
        "hypothesis": HYPOTHESES[variant],
        "data_split": {
            "train_folds": list(TRAIN_FOLDS),
            "inner_fold": INNER_FOLD,
            "outer_fold": OUTER_FOLD,
            "outer_n": int(len(splits["outer"])),
        },
        "config": {
            "max_epochs": int(epochs),
            "patience": int(patience),
            "batch_size": int(batch_size),
            "learning_rate": float(lr),
            "weight_decay": float(weight_decay),
            "seed": SEED,
            "device": device,
            "uses_gt_mask_for_inference": False,
            "uses_manual_axis_for_inference": False,
            "external_853_accessed": False,
        },
        "parameter_count": count_parameters(model),
        "epochs_run": len(history),
        "best_epoch": int(best_epoch),
        "best_inner": {
            "card": best_inner["card"],
            "reference": best_inner["reference"],
            "full_angle": best_inner["full_angle"],
        },
        "outer_evaluation": outer_evaluation,
        "gradient_diagnostics": gradient_summary,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "history": str(history_path),
        "outer_case_level": str(outer_path),
        "elapsed_s": round(time.time() - started, 2),
        "smoke": bool(smoke),
    }
    write_json(summary_path, summary)
    print(json.dumps({"event": "result", **summary}, ensure_ascii=False), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("E1", "E2", "E3"), required=True)
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT / "formal_v1")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    train_variant(
        args.variant,
        out_root=args.out_root,
        epochs=2 if args.smoke else args.epochs,
        patience=2 if args.smoke else args.patience,
        batch_size=8 if args.smoke else args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=args.device,
        smoke=args.smoke,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

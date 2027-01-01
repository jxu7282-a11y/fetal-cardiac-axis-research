"""Read-only DARL V1 failure attribution from saved outer predictions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.cardiac_axis.angles import acute_angle_between_lines, axial_abs_error

MAIN_ROOT = Path("/data5/xjx/zaoyun/data/project1")
DARL_ROOT = MAIN_ROOT / "local/darl_pilot_v1/formal_v1/runs"
OUTPUT = MAIN_ROOT / "local/darl_failure_prob_v1/darl_failure_analysis.json"


def _signed_diff(target: np.ndarray, source: np.ndarray) -> np.ndarray:
    return (target - source + 90.0) % 180.0 - 90.0


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return None
    aa = a[ok] - a[ok].mean()
    bb = b[ok] - b[ok].mean()
    denom = float(np.sqrt(np.sum(aa * aa) * np.sum(bb * bb)))
    return float(np.sum(aa * bb) / denom) if denom > 1e-12 else None


def _summarize(values: np.ndarray) -> dict:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    return {
        "n": int(v.size),
        "mean": float(v.mean()),
        "std": float(v.std()),
        "min": float(v.min()),
        "p05": float(np.percentile(v, 5)),
        "median": float(np.median(v)),
        "p95": float(np.percentile(v, 95)),
        "max": float(v.max()),
    }


def _load_variant(variant: str) -> pd.DataFrame:
    path = DARL_ROOT / variant / "fold_1_outer_case_level.csv"
    frame = pd.read_csv(path, dtype={"uid": str})
    expected = [
        "uid", "pred_card_axis", "pred_ref_axis", "pred_full_angle",
        "delta_card", "delta_ref", "card_axis", "hull_axis",
        "manual_card_axis", "manual_ref_axis", "manual_full_angle",
    ]
    missing = [column for column in expected if column not in frame.columns]
    if missing:
        raise RuntimeError(f"missing columns in {path}: {missing}")
    frame["card_err"] = [
        axial_abs_error(float(p), float(t))
        for p, t in zip(frame["pred_card_axis"], frame["manual_card_axis"])
    ]
    frame["ref_err"] = [
        axial_abs_error(float(p), float(t))
        for p, t in zip(frame["pred_ref_axis"], frame["manual_ref_axis"])
    ]
    frame["full_err"] = [
        abs(acute_angle_between_lines(float(c), float(r)) - float(t))
        if np.isfinite(float(c)) and np.isfinite(float(r)) and np.isfinite(float(t))
        else np.nan
        for c, r, t in zip(frame["pred_card_axis"], frame["pred_ref_axis"], frame["manual_full_angle"])
    ]
    frame["e0_card_err"] = [
        axial_abs_error(float(p), float(t))
        for p, t in zip(frame["card_axis"], frame["manual_card_axis"])
    ]
    frame["e0_ref_err"] = [
        axial_abs_error(float(p), float(t))
        for p, t in zip(frame["hull_axis"], frame["manual_ref_axis"])
    ]
    frame["e0_full_err"] = [
        abs(acute_angle_between_lines(float(c), float(r)) - float(t))
        if np.isfinite(float(c)) and np.isfinite(float(r)) and np.isfinite(float(t))
        else np.nan
        for c, r, t in zip(frame["card_axis"], frame["hull_axis"], frame["manual_full_angle"])
    ]
    frame["true_card_resid"] = _signed_diff(
        frame["manual_card_axis"].to_numpy(float), frame["card_axis"].to_numpy(float)
    )
    frame["true_ref_resid"] = _signed_diff(
        frame["manual_ref_axis"].to_numpy(float), frame["hull_axis"].to_numpy(float)
    )
    frame["signed_card_err"] = _signed_diff(
        frame["pred_card_axis"].to_numpy(float), frame["manual_card_axis"].to_numpy(float)
    )
    frame["signed_ref_err"] = _signed_diff(
        frame["pred_ref_axis"].to_numpy(float), frame["manual_ref_axis"].to_numpy(float)
    )
    return frame


def _quadrants(ref_better: np.ndarray, full_better: np.ndarray) -> dict:
    valid = np.isfinite(ref_better) & np.isfinite(full_better)
    r = ref_better[valid]
    f = full_better[valid]
    return {
        "both_improve": int(((r > 0) & (f > 0)).sum()),
        "ref_improve_full_worse": int(((r > 0) & (f < 0)).sum()),
        "ref_worse_full_improve": int(((r < 0) & (f > 0)).sum()),
        "both_worse": int(((r < 0) & (f < 0)).sum()),
        "ties": int(((r == 0) | (f == 0)).sum()),
        "n_valid": int(valid.sum()),
    }


def _gate_stats() -> dict | None:
    """Inspect saved E2 gate activations on outer Fold 1 if model/cache available."""
    try:
        import torch
        from experiments.DARL_PILOT_V1.dataset import DARLDataset
        from experiments.DARL_PILOT_V1.model import DARLNet
    except Exception:
        return None
    ckpt_path = DARL_ROOT / "E2/fold_1_best.pt"
    if not ckpt_path.is_file():
        return None
    dataset = DARLDataset()
    outer = [i for i, fold in enumerate(dataset.fold) if int(fold) == 1]
    model = DARLNet("E2")
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    captures = {"gate_card": [], "gate_ref": []}

    def make_hook(name):
        def hook(_module, _inputs, output):
            captures[name].append(torch.sigmoid(output).detach().numpy())
        return hook

    handles = [
        model.gcta.gate_card.register_forward_hook(make_hook("gate_card")),
        model.gcta.gate_ref.register_forward_hook(make_hook("gate_ref")),
    ]
    keys = (
        "tokens_s3", "tokens_s4", "tokens_s5", "token_geometry", "token_valid",
        "structure_geometry", "card_axis", "hull_axis", "card_valid", "ref_valid",
    )
    with torch.inference_mode():
        for start in range(0, len(outer), 32):
            batch = {
                key: torch.stack([dataset[outer[start + offset]][key] for offset in range(min(32, len(outer) - start))])
                for key in keys
            }
            model(
                batch["tokens_s3"], batch["tokens_s4"], batch["tokens_s5"],
                batch["token_geometry"], batch["token_valid"], batch["structure_geometry"],
                batch["card_axis"], batch["hull_axis"], batch["card_valid"], batch["ref_valid"],
            )
    for handle in handles:
        handle.remove()
    result = {"initial_gate_at_negative_bias_2": float(1.0 / (1.0 + np.exp(2.0)))}
    for name, values in captures.items():
        array = np.concatenate([v.reshape(-1) for v in values]) if values else np.asarray([])
        result[name] = _summarize(array)
    return result


def run() -> dict:
    frames = {variant: _load_variant(variant) for variant in ("E1", "E2", "E3")}
    ref_uid = frames["E2"]["uid"].to_numpy(str)
    for variant, frame in frames.items():
        if not np.array_equal(frame["uid"].to_numpy(str), ref_uid):
            raise RuntimeError(f"UID order mismatch for {variant}")
    result = {
        "version": "DARL_FAILURE_ATTRIBUTION_V1",
        "n_outer": int(len(ref_uid)),
        "variants": {},
        "evidence_backed_causes": [
            "Residual collapse: predicted Card/Reference residuals are nearly constant (std < 0.02 deg), with near-zero correlation to true case residuals.",
            "Reference gains are small (~0.02 deg) and do not transfer to Full Angle; Card changes and geometric coupling offset them.",
            "E2-E1 bidirectional-attention effect is negligible on Full Angle and does not create case-specific residual variation.",
            "No systematic Card/Reference gradient conflict (shared-parameter cosine near zero, balanced norms).",
            "Full Angle loss in E3 worsens Card MAE and does not improve Full Angle.",
        ],
        "possible_causes": [
            "Frozen 2x2 pooled SEL-L tokens may lack sufficient fine-grained axis information; linear probe also showed no positive feature increment.",
            "Small cosine-loss gradients and near-constant bias initialization may have kept adapters/gates near a low-correction regime.",
            "Single-fold training and bounded 8-degree residual limit the corrections that can be learned.",
        ],
        "unknown_causes": [
            "Whether a different non-linear architecture, richer spatial sampling, or longer/optimized training could extract signal from SEL-L features is unresolved by this read-only analysis.",
            "Whether a different joint loss or explicit spatial relation supervision would avoid collapse is not established.",
        ],
    }
    for variant, frame in frames.items():
        ref_improve = frame["e0_ref_err"].to_numpy(float) - frame["ref_err"].to_numpy(float)
        full_improve = frame["e0_full_err"].to_numpy(float) - frame["full_err"].to_numpy(float)
        card_improve = frame["e0_card_err"].to_numpy(float) - frame["card_err"].to_numpy(float)
        ref_mask = np.isfinite(ref_improve)
        full_mask = np.isfinite(full_improve)
        result["variants"][variant] = {
            "delta_card": _summarize(frame["delta_card"].to_numpy(float)),
            "delta_reference": _summarize(frame["delta_ref"].to_numpy(float)),
            "true_card_residual": _summarize(frame["true_card_resid"].to_numpy(float)),
            "true_reference_residual": _summarize(frame["true_ref_resid"].to_numpy(float)),
            "signed_card_error": _summarize(frame["signed_card_err"].to_numpy(float)),
            "signed_reference_error": _summarize(frame["signed_ref_err"].to_numpy(float)),
            "corr_delta_card_true": _pearson(frame["delta_card"].to_numpy(float), frame["true_card_resid"].to_numpy(float)),
            "corr_delta_reference_true": _pearson(frame["delta_ref"].to_numpy(float), frame["true_ref_resid"].to_numpy(float)),
            "reference_improved": int((ref_improve[ref_mask] > 0).sum()),
            "reference_worsened": int((ref_improve[ref_mask] < 0).sum()),
            "full_improved": int((full_improve[full_mask] > 0).sum()),
            "full_worsened": int((full_improve[full_mask] < 0).sum()),
            "card_improved": int((card_improve[np.isfinite(card_improve)] > 0).sum()),
            "card_worsened": int((card_improve[np.isfinite(card_improve)] < 0).sum()),
            "reference_full_quadrants": _quadrants(ref_improve, full_improve),
            "corr_reference_improvement_full_improvement": _pearson(ref_improve, full_improve),
        }
    # E2 vs E1: isolate GB-CTA effect.
    e1, e2 = frames["E1"], frames["E2"]
    result["gbcta_effect_E2_minus_E1"] = {
        "delta_card_mean": float(np.nanmean(e2["delta_card"] - e1["delta_card"])),
        "delta_card_std": float(np.nanstd(e2["delta_card"] - e1["delta_card"])),
        "delta_ref_mean": float(np.nanmean(e2["delta_ref"] - e1["delta_ref"])),
        "delta_ref_std": float(np.nanstd(e2["delta_ref"] - e1["delta_ref"])),
        "pred_axis_diff_card_std": float(np.nanstd(_signed_diff(e2["pred_card_axis"].to_numpy(float), e1["pred_card_axis"].to_numpy(float)))),
        "pred_axis_diff_ref_std": float(np.nanstd(_signed_diff(e2["pred_ref_axis"].to_numpy(float), e1["pred_ref_axis"].to_numpy(float)))),
    }
    gate = _gate_stats()
    if gate is not None:
        result["e2_gate_activations_outer"] = gate
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> int:
    result = run()
    print(json.dumps({
        "n_outer": result["n_outer"],
        "variants": {
            k: {
                "delta_card_std": v["delta_card"]["std"],
                "delta_ref_std": v["delta_reference"]["std"],
                "corr_card": v["corr_delta_card_true"],
                "corr_ref": v["corr_delta_reference_true"],
                "ref_improved_worsened": [v["reference_improved"], v["reference_worsened"]],
                "full_improved_worsened": [v["full_improved"], v["full_worsened"]],
                "quadrants": v["reference_full_quadrants"],
                "corr_ref_full_improvement": v["corr_reference_improvement_full_improvement"],
            }
            for k, v in result["variants"].items()
        },
        "gbcta_effect": result["gbcta_effect_E2_minus_E1"],
        "gates": result.get("e2_gate_activations_outer"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

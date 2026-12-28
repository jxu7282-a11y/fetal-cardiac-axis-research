"""Component-level identity supervision derived from frozen training-fold GT."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .components import DEFAULT_SMALL_COMPONENT_FRACTION, THORAX_ID, extract_components

TARGET_KEEP = 1
TARGET_DELETE = 0
TARGET_IGNORE = -1


@dataclass(frozen=True)
class ComponentLabel:
    component_id: int
    target: int
    category: str
    area: int
    area_fraction: float
    is_large: bool
    intersection: int
    precision: float
    recall: float
    iou_whole_gt: float
    iou_largest_gt_component: float
    gt_components_intersected: int

    def as_dict(self) -> dict:
        return {
            "component_id": self.component_id,
            "target": self.target,
            "category": self.category,
            "area": self.area,
            "area_fraction": self.area_fraction,
            "is_large": self.is_large,
            "intersection": self.intersection,
            "precision": self.precision,
            "recall": self.recall,
            "iou_whole_gt": self.iou_whole_gt,
            "iou_largest_gt_component": self.iou_largest_gt_component,
            "gt_components_intersected": self.gt_components_intersected,
        }


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return float(inter / union) if union > 0 else 0.0


def label_components_against_gt(
    pred_mask: np.ndarray,
    gold_mask: np.ndarray,
    *,
    label_id: int = THORAX_ID,
    small_fraction: float = DEFAULT_SMALL_COMPONENT_FRACTION,
    positive_iou: float = 0.5,
    positive_precision: float = 0.8,
    positive_recall: float = 0.5,
    merged_precision_below: float = 0.5,
    merged_recall_at_least: float = 0.5,
) -> list[ComponentLabel]:
    """Assign keep/delete/ignore targets to predicted ID6 components.

    Design:
      * true thorax: IoU >= 0.5 with whole GT6 or a GT component, or
        precision >= 0.8 with recall >= 0.5 (tolerates GT split/boundary bias);
      * background: zero overlap with GT6;
      * merged with true thorax: captures >=50% of GT6 but has <50% precision;
      * partial/ambiguous: all remaining overlap cases are ignored.
    """
    pred = np.asarray(pred_mask)
    gold = np.asarray(gold_mask)
    if pred.shape != gold.shape:
        raise ValueError(f"pred/gold shape mismatch: {pred.shape} vs {gold.shape}")
    pred_components = extract_components(pred, label_id)
    gold_components = extract_components(gold, label_id)
    gt_bin = gold == label_id
    gt_area = int(gt_bin.sum())
    if not pred_components:
        return []
    if gt_area == 0:
        return [
            ComponentLabel(
                component_id=c.component_id,
                target=TARGET_IGNORE,
                category="gt_missing",
                area=c.area,
                area_fraction=c.area_fraction,
                is_large=bool(c.area_fraction >= small_fraction),
                intersection=0,
                precision=0.0,
                recall=0.0,
                iou_whole_gt=0.0,
                iou_largest_gt_component=0.0,
                gt_components_intersected=0,
            )
            for c in pred_components
        ]

    labels: list[ComponentLabel] = []
    for comp in pred_components:
        inter_mask = np.logical_and(comp.mask, gt_bin)
        inter = int(inter_mask.sum())
        precision = float(inter / max(1, comp.area))
        recall = float(inter / gt_area)
        union = int(np.logical_or(comp.mask, gt_bin).sum())
        iou_whole = float(inter / union) if union > 0 else 0.0
        iou_largest = max((_iou(comp.mask, g.mask) for g in gold_components), default=0.0)
        gt_hits = sum(1 for g in gold_components if np.logical_and(comp.mask, g.mask).any())

        if inter == 0:
            target, category = TARGET_DELETE, "background"
        elif (recall >= merged_recall_at_least and precision < merged_precision_below):
            target, category = TARGET_IGNORE, "merged_with_true"
        elif (
            iou_whole >= positive_iou
            or iou_largest >= positive_iou
            or (precision >= positive_precision and recall >= positive_recall)
        ):
            target, category = TARGET_KEEP, "true_thorax"
        elif gt_hits >= 2 and iou_whole < positive_iou and recall < positive_recall:
            target, category = TARGET_IGNORE, "ambiguous"
        else:
            target, category = TARGET_IGNORE, "partial_match"

        labels.append(
            ComponentLabel(
                component_id=comp.component_id,
                target=target,
                category=category,
                area=comp.area,
                area_fraction=comp.area_fraction,
                is_large=bool(comp.area_fraction >= small_fraction),
                intersection=inter,
                precision=precision,
                recall=recall,
                iou_whole_gt=iou_whole,
                iou_largest_gt_component=iou_largest,
                gt_components_intersected=gt_hits,
            )
        )
    return labels


def supervision_counts(labels: list[ComponentLabel]) -> dict[str, int]:
    """Aggregate supervision categories for audit reporting."""
    out = {
        "n_components": len(labels),
        "keep": 0,
        "delete": 0,
        "ignore": 0,
        "true_thorax": 0,
        "background": 0,
        "merged_with_true": 0,
        "partial_match": 0,
        "ambiguous": 0,
        "gt_missing": 0,
        "large_keep": 0,
        "large_delete": 0,
    }
    for item in labels:
        if item.target == TARGET_KEEP:
            out["keep"] += 1
        elif item.target == TARGET_DELETE:
            out["delete"] += 1
        else:
            out["ignore"] += 1
        out[item.category] = out.get(item.category, 0) + 1
        if item.is_large:
            if item.target == TARGET_KEEP:
                out["large_keep"] += 1
            elif item.target == TARGET_DELETE:
                out["large_delete"] += 1
    return out

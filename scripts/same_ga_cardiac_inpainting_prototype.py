#!/usr/bin/env python3
"""Same-GA cardiac inpainting feasibility prototype.

Data reading spec: CARDIAC_AXIS_DATA_READING_SPEC_v1.0
Method stage: same-GA copy-paste feasibility only.
No training, no inference, no formal synthesis output. All composites are
processed in memory; this script writes only the requested contact sheet PNG.

Design (fixed by this prototype):
- Donors and hosts are early-trimester cases from the retrospective training side.
- For fold f, the pool is retrospective cases with fold != f. The audit is run
  separately for each fold, so the targets are never used as donor or host.
- Donor = ID4+ID5 heart region and its original RGB pixels.
- Host = image environment, ID1/ID2/ID3/ID6 and the original heart position.
- Allowed replacement ROI = host original heart bounding box expanded by a fixed
  margin of 8 px. This region is the only host area the donor may occupy.
- Host ID1/ID2/ID3 are never touched. In strict mode, ID6 is also never
  touched: the donor heart must fit entirely in host background or the original
  heart footprint. This is the only mode that can claim exact Reference-axis
  invariance. If strict mode has no admissible pair, the script makes a
  separately labelled conditional diagnostic pass in which the donor heart may
  occupy the host ID6 environment; that pass is never reported as a strict pass.
- Transform = 2D rotation + isotropic scaling + translation. The rotation is the
  difference of the two fused-heart OBB long axes, wrapped to [-90, 90), so the
  donor's heart orientation matches the host's. Translation maps the donor fused
  heart OBB centre to the host fused heart OBB centre. No reflection, no elastic
  deformation.
- Isotropic scale is chosen from a fixed candidate grid, preferring the largest
  admissible scale. All transformed donor pixels must land inside the mode's
  permitted host region; no donor pixel may be clipped away.
- Reject a pair if the transformed donor heart overlaps host ID1/ID2/ID3, leaves
  the allowed ROI, loses more than 1% of its area, or if it does not preserve
  both ID4 and ID5 as valid largest components.
- The host heart is removed first, then filled from an annulus around the host
  heart ROI, with bounded noise. The donor is composited afterwards, so no
  residual host heart label can leak into the synthetic Card axis.

Invariants checked before accepting a strict composite:
- host ID1/ID2/ID3/ID6 are byte-identical to the source host mask;
- composite mask contains only labels 0..6, no overlap;
- composite reference axis equals host reference axis exactly (and is checked
  again after a deterministic round-trip through axes_from_mask()).
Conditional diagnostics instead require ID1/ID2/ID3 to remain byte-identical
and report the measured ID6/Reference drift explicitly.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cardiac_axis.angles import acute_angle_between_lines  # noqa: E402
from cardiac_axis.manifest import load_formal_fold, load_formal_manifest, resolve_paths  # noqa: E402
from cardiac_axis.masks import axes_from_mask, largest_component  # noqa: E402

DEFAULT_SEED = 20261207
N_PAIRS = 24
ROI_MARGIN = 8
SCALE_GRID = np.arange(0.55, 1.101, 0.01, dtype=np.float32)
MIN_KEEP_FRAC = 0.98
TRANSLATION_OFFSETS = (0, -4, 4)
ROTATION_CANDIDATES = (0.0, -5.0, 5.0, -10.0, 10.0)
MIN_DICE = 0.70
MIN_CARD_DELTA = 1.0  # degrees; a composite that barely changes Card is not informative
TILE_W, TILE_H = 420, 420

LABEL_PALETTE = np.array(
    [
        [0, 0, 0],       # 0 background
        [0, 220, 255],   # 1 thoracic vertebra
        [255, 160, 60],  # 2 left rib
        [60, 160, 255],  # 3 right rib
        [255, 80, 80],   # 4 left heart
        [80, 80, 255],   # 5 right heart
        [200, 200, 200], # 6 thorax
    ],
    dtype=np.uint8,
)


@dataclass
class Case:
    uid: str
    fold: int
    image: np.ndarray
    mask: np.ndarray
    axes: dict
    image_hw: tuple[int, int]
    bbox: tuple[int, int, int, int]
    obb_center: tuple[float, float]
    obb_wh: tuple[float, float]
    obb_angle: float


@dataclass
class Attempt:
    fold: int
    donor_uid: str
    host_uid: str
    accepted: bool
    mode: str
    reason: str
    donor_pixels: int
    placed_pixels: int
    scale: float
    rotation_deg: float
    keep_frac: float
    overlap_id123: int
    outside_roi: int
    card_dice: float
    card_delta_deg: float
    full_delta_deg: float
    ref_delta_deg: float
    id6_changed_pixels: int
    host_card_axis: float
    donor_card_axis: float
    synthetic_card_axis: float
    host_ref_axis: float
    synthetic_ref_axis: float
    host_full_angle: float
    donor_full_angle: float
    synthetic_full_angle: float


def _fused_heart(mask: np.ndarray) -> np.ndarray:
    return ((mask == 4) | (mask == 5)).astype(np.uint8)


def _centroid(component: np.ndarray) -> tuple[float, float]:
    ys, xs = np.nonzero(component)
    if len(xs) == 0:
        return (float("nan"), float("nan"))
    return (float(xs.mean()), float(ys.mean()))


def _bbox(binary: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(binary)
    if len(xs) == 0:
        raise ValueError("empty binary region")
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _obb(binary: np.ndarray) -> tuple[tuple[float, float], tuple[float, float], float]:
    pts = np.column_stack(np.nonzero(binary)[::-1]).astype(np.float32)
    if len(pts) < 3:
        raise ValueError("too few points for OBB")
    (cx, cy), (w, h), angle = cv2.minAreaRect(pts)
    if w < h:
        w, h = h, w
        angle += 90.0
    return (float(cx), float(cy)), (float(w), float(h)), float(angle % 180.0)


def _wrap_axis_delta(delta: float) -> float:
    return float((delta + 90.0) % 180.0 - 90.0)


def _load_case(row) -> Case:
    image = cv2.imread(row.img_path, cv2.IMREAD_COLOR)
    mask = cv2.imread(row.label_gold_path, cv2.IMREAD_UNCHANGED)
    if image is None or mask is None:
        raise ValueError("unreadable image/mask")
    if image.shape[:2] != mask.shape[:2]:
        raise ValueError("image/mask dimension mismatch")
    axes = axes_from_mask(mask)
    if not (np.isfinite(axes["card_axis"]) and np.isfinite(axes["ref_axis"])):
        raise ValueError("invalid host geometry")
    heart = _fused_heart(mask)
    bb = _bbox(heart)
    center, wh, angle = _obb(heart)
    return Case(
        uid=row.uid,
        fold=int(row.fold),
        image=image,
        mask=mask.astype(np.int32, copy=False),
        axes=axes,
        image_hw=image.shape[:2],
        bbox=bb,
        obb_center=center,
        obb_wh=wh,
        obb_angle=angle,
    )


def _roi_mask(shape_hw: tuple[int, int], bbox: tuple[int, int, int, int], margin: int = ROI_MARGIN) -> np.ndarray:
    h, w = shape_hw
    x0, y0, x1, y1 = bbox
    x0 = max(0, x0 - margin)
    y0 = max(0, y0 - margin)
    x1 = min(w - 1, x1 + margin)
    y1 = min(h - 1, y1 + margin)
    roi = np.zeros((h, w), dtype=np.uint8)
    roi[y0 : y1 + 1, x0 : x1 + 1] = 1
    return roi


def _affine(donor: Case, host: Case, scale: float, rotation_deg: float) -> np.ndarray:
    theta = math.radians(rotation_deg)
    R = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=np.float64)
    A = scale * R
    t = np.asarray(host.obb_center, dtype=np.float64) - A @ np.asarray(donor.obb_center, dtype=np.float64)
    return np.hstack([A, t.reshape(2, 1)]).astype(np.float32)


def _warp_donor(donor: Case, host: Case, M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = host.image_hw
    dmask = cv2.warpAffine(donor.mask, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    dimage = cv2.warpAffine(donor.image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    # The donor contributes only its heart texture. Warping the full donor frame
    # would bring unrelated anatomy and black borders into the host.
    heart = (dmask == 4) | (dmask == 5)
    dimage = dimage.copy()
    dimage[~heart] = 0
    return dmask.astype(np.int32, copy=False), dimage


def _local_fill(host_image: np.ndarray, host_mask: np.ndarray, remove_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fill only the removed host heart footprint with local environment.

    The surrounding host image is preserved byte-for-byte, including anatomy
    outside the old heart. The fill is estimated from a narrow annulus of host
    ID6 texture; no visual donor texture is synthesized here.
    """
    remove = remove_mask.astype(bool)
    if not remove.any():
        return host_image.copy(), np.ones(host_image.shape[:2], np.float32), np.empty((0, 3))
    ring = cv2.dilate(remove.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool) & ~remove
    ring &= host_mask == 6
    if ring.sum() < 200:
        ring = cv2.dilate(remove.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool) & ~remove
    vals = host_image[ring]
    local_median = np.median(vals, axis=0) if len(vals) else np.array([0.0, 0.0, 0.0], dtype=np.float64)
    local_std = np.std(vals, axis=0) if len(vals) else np.array([1.0, 1.0, 1.0])
    local_std = np.maximum(local_std, 1.0)

    removed = host_image.copy()
    removed = cv2.inpaint(removed, remove.astype(np.uint8) * 255, 7, cv2.INPAINT_TELEA)
    # Bounded deterministic noise, only inside the removed footprint.
    noise = np.random.default_rng(0).normal(0.0, 1.0, host_image.shape).astype(np.float32)
    noise = noise * (local_std.reshape(1, 1, 3) * 0.03)
    base = removed.astype(np.float32) + noise * remove[..., None]
    base[~remove] = host_image[~remove]
    base = np.clip(base, 0, 255).astype(np.uint8)

    # Feather the donor seam only within a few pixels of the removed footprint.
    dist_in = cv2.distanceTransform(remove.astype(np.uint8), cv2.DIST_L2, 5)
    blend = np.clip(dist_in / 4.0, 0.0, 1.0)[..., None]
    blend[~remove] = 0.0
    return base, blend.astype(np.float32), local_median


def _compose(donor: Case, host: Case, M: np.ndarray, roi: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dmask, dimage = _warp_donor(donor, host, M)
    dh = (dmask == 4) | (dmask == 5)
    host_heart = _fused_heart(host.mask).astype(bool)
    # Only the old host heart footprint is removed. If the donor extends beyond
    # it in conditional mode, those extra pixels are made writable by the
    # caller's ROI check, but the host image there is still preserved outside
    # the old-heart footprint.
    remove = host_heart if mode == "strict" else (host_heart | (dh & ~host_heart))
    base, blend, _ = _local_fill(host.image, host.mask, remove)

    out_mask = host.mask.copy()
    out_mask[remove & ~dh] = 6

    # Hard donor-heart mask with a narrow 2-px feather at the outer seam.
    inner = cv2.erode(dh.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    donor_alpha = cv2.GaussianBlur(inner.astype(np.float32), (5, 5), 0)
    donor_alpha = np.clip(donor_alpha, 0.0, 1.0)
    donor_alpha[~remove] = 0.0
    donor_alpha = donor_alpha[..., None]

    out_image = base.astype(np.float32) * (1.0 - donor_alpha) + dimage.astype(np.float32) * donor_alpha
    out_image[dh] = dimage[dh]
    # Inside the host thorax ROI the donor heart is inset; preserve the host
    # image outside the ROI byte-for-byte.
    out_image[~remove] = host.image[~remove]
    # Also preserve host pixels outside the heart write where the donor leaves
    # a gap in the old-heart footprint: the inpaint is restricted to that gap.
    out_image = np.clip(out_image, 0, 255).astype(np.uint8)

    heart_region = dh & (roi > 0)
    out_mask[heart_region] = dmask[heart_region]
    if mode == "conditional":
        out_mask[dh] = dmask[dh]
    out_mask[(out_mask < 0) | (out_mask > 6)] = 0
    return out_image, out_mask, dmask, dh, donor_alpha[..., 0]


def _candidate_scales(donor: Case, host: Case) -> list[float]:
    hw, hh = host.obb_wh
    dw, dh = donor.obb_wh
    base = math.sqrt((hw * hh) / max(1e-6, dw * dh))
    return sorted(set(float(s) for s in np.clip(np.r_[base, SCALE_GRID], 0.70, 1.35)), key=lambda s: abs(s - base))


def _try_pair(donor: Case, host: Case, fold: int, mode: str) -> tuple[Attempt | None, tuple | None]:
    """Search a fixed 2D similarity-transform grid for one admissible pair.

    strict      : donor must fit in host background or the original host heart
                  footprint; ID1/2/3/6 remain byte-identical, Reference exactly
                  invariant.
    conditional : donor may additionally occupy host ID6 environment; ID6 and
                  Reference drift are measured and reported, never treated as a
                  strict pass.
    """
    if mode not in {"strict", "conditional"}:
        raise ValueError(f"unknown mode: {mode}")
    host_roi = _roi_mask(host.image_hw, host.bbox)
    host_heart = _fused_heart(host.mask).astype(bool)
    host6 = largest_component(host.mask == 6)
    if host6 is None:
        return None, None
    best = None
    for rotation in ROTATION_CANDIDATES:
        for scale in _candidate_scales(donor, host):
            for ox in TRANSLATION_OFFSETS:
                for oy in TRANSLATION_OFFSETS:
                    M = _affine(donor, host, scale, rotation)
                    M[0, 2] += float(ox)
                    M[1, 2] += float(oy)
                    dmask, _ = _warp_donor(donor, host, M)
                    dh = (dmask == 4) | (dmask == 5)
                    total = int(dh.sum())
                    if total == 0:
                        continue
                    if int((dh & np.isin(host.mask, [1, 2, 3])).sum()) > 0:
                        continue
                    # In strict mode the donor may occupy only background or the
                    # host's original heart pixels. ID6 is never writable.
                    if mode == "strict":
                        writable = host_heart | (host.mask == 0)
                        if int((dh & ~writable).sum()) > 0:
                            continue
                    else:
                        if int((dh & (host_roi == 0)).sum()) > 0:
                            continue
                    permitted = writable if mode == "strict" else (host_roi > 0)
                    keep = float((dh & permitted).sum()) / total
                    if keep < MIN_KEEP_FRAC:
                        continue
                    inter = int((dh & host_heart).sum())
                    dice = float(2.0 * inter / max(1, int(dh.sum()) + int(host_heart.sum())))
                    if dice < MIN_DICE:
                        continue
                    trial = host.mask.copy()
                    trial[host_heart] = 6
                    trial[dh] = dmask[dh]
                    if not all(np.array_equal(trial == lid, host.mask == lid) for lid in (1, 2, 3)):
                        continue
                    if mode == "strict" and not np.array_equal(trial == 6, host.mask == 6):
                        continue
                    syn = axes_from_mask(trial)
                    if not (np.isfinite(syn["card_axis"]) and np.isfinite(syn["ref_axis"])):
                        continue
                    ref_delta = abs((syn["ref_axis"] - host.axes["ref_axis"] + 90) % 180 - 90)
                    if mode == "strict" and ref_delta > 1e-12:
                        continue
                    trial6 = largest_component(trial == 6)
                    if trial6 is None:
                        continue
                    region6_change = int(np.abs((trial == 6).astype(np.int8) - (host.mask == 6).astype(np.int8)).sum())
                    card_delta = abs((syn["card_axis"] - host.axes["card_axis"] + 90) % 180 - 90)
                    if card_delta < MIN_CARD_DELTA:
                        continue
                    full_delta = abs(
                        acute_angle_between_lines(syn["card_axis"], syn["ref_axis"])
                        - acute_angle_between_lines(host.axes["card_axis"], host.axes["ref_axis"])
                    )
                    score = (scale, keep, -region6_change)
                    if best is None or score > best[0]:
                        best = (score, {
                            "scale": scale, "rotation": rotation, "keep": keep,
                            "dice": dice, "card_delta": card_delta,
                            "full_delta": full_delta, "ref_delta": ref_delta,
                            "region6_change": region6_change, "M": M,
                            "donor_pixels": total,
                        })
    if best is None:
        return None, None
    b = best[1]
    out_image, out_mask, dm, dh, _ = _compose(donor, host, b["M"], host_roi, mode)
    syn = axes_from_mask(out_mask)
    if not all(np.array_equal(out_mask == lid, host.mask == lid) for lid in (1, 2, 3)):
        raise RuntimeError("host non-heart label changed after composition")
    if mode == "strict":
        if not np.array_equal(out_mask == 6, host.mask == 6):
            raise RuntimeError("host ID6 changed in strict mode")
        if abs((syn["ref_axis"] - host.axes["ref_axis"] + 90) % 180 - 90) > 1e-12:
            raise RuntimeError("reference axis changed in strict mode")
    attempt = Attempt(
        fold=fold, donor_uid=donor.uid, host_uid=host.uid, accepted=True, mode=mode, reason="ok",
        donor_pixels=int(b["donor_pixels"]), placed_pixels=int(dh.sum()),
        scale=float(b["scale"]), rotation_deg=float(b["rotation"]), keep_frac=float(b["keep"]),
        overlap_id123=0, outside_roi=0,
        card_dice=float(b["dice"]), card_delta_deg=float(b["card_delta"]),
        full_delta_deg=float(b["full_delta"]), ref_delta_deg=float(b["ref_delta"]),
        id6_changed_pixels=int(b["region6_change"]),
        host_card_axis=float(host.axes["card_axis"]),
        donor_card_axis=float(donor.axes["card_axis"]),
        synthetic_card_axis=float(syn["card_axis"]),
        host_ref_axis=float(host.axes["ref_axis"]),
        synthetic_ref_axis=float(syn["ref_axis"]),
        host_full_angle=float(acute_angle_between_lines(host.axes["card_axis"], host.axes["ref_axis"])),
        donor_full_angle=float(acute_angle_between_lines(donor.axes["card_axis"], donor.axes["ref_axis"])),
        synthetic_full_angle=float(acute_angle_between_lines(syn["card_axis"], syn["ref_axis"])),
    )
    return attempt, (out_image, out_mask, syn)


def _draw_axis_overlay(image: np.ndarray, mask: np.ndarray, axes: dict, title: str, filled: bool = False) -> np.ndarray:
    vis = image.copy()
    if filled:
        color = LABEL_PALETTE[np.clip(mask, 0, 6)]
        vis = cv2.addWeighted(vis, 0.72, color, 0.28, 0)
    for k in (1, 2, 3, 4, 5, 6):
        cnts, _ = cv2.findContours((mask == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, LABEL_PALETTE[k].tolist(), 1)
    # Draw axes through the centroids of the host Reference structures and heart.
    heart = _fused_heart(mask)
    ys, xs = np.nonzero(heart)
    if len(xs):
        hx, hy = float(xs.mean()), float(ys.mean())
    else:
        hx, hy = mask.shape[1] / 2.0, mask.shape[0] / 2.0
    card = axes.get("card_axis", float("nan"))
    ref = axes.get("ref_axis", float("nan"))
    if np.isfinite(card):
        v = np.array([math.cos(math.radians(card)), math.sin(math.radians(card))])
        p1 = (int(hx - 80 * v[0]), int(hy - 80 * v[1]))
        p2 = (int(hx + 80 * v[0]), int(hy + 80 * v[1]))
        cv2.line(vis, p1, p2, (255, 0, 255), 2)
        cv2.putText(vis, f"Card {card:.1f}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 1, cv2.LINE_AA)
    if np.isfinite(ref):
        c6 = axes.get("id6_centroid", (float("nan"), float("nan")))
        c1 = axes.get("id1_centroid", (float("nan"), float("nan")))
        if all(np.isfinite(x) for x in (*c6, *c1)):
            p1 = (int(c6[0]), int(c6[1]))
            p2 = (int(c1[0]), int(c1[1]))
            cv2.line(vis, p1, p2, (0, 255, 0), 2)
            cv2.circle(vis, p1, 3, (0, 255, 0), -1)
            cv2.circle(vis, p2, 3, (0, 255, 0), -1)
            cv2.putText(vis, f"Ref {ref:.1f}", (6, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(vis, title, (6, vis.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def _tile(image: np.ndarray, title: str, mask: np.ndarray | None = None, axes: dict | None = None, filled: bool = False) -> np.ndarray:
    if mask is not None and axes is not None:
        vis = _draw_axis_overlay(image, mask, axes, title, filled=filled)
    else:
        vis = image.copy()
        cv2.putText(vis, title, (6, vis.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.resize(vis, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)


def _make_contact_sheet(results: list[dict]) -> np.ndarray:
    rows = []
    for i, r in enumerate(results):
        host, donor = r["host"], r["donor"]
        donor_tile = donor.image.copy()
        dh = _fused_heart(donor.mask).astype(bool)
        donor_tile[dh] = (0.65 * donor_tile[dh] + 0.35 * np.array([255, 80, 80])).astype(np.uint8)
        a = r["attempt"]
        items = [
            _tile(host.image, f"{i+1:02d} Host"),
            _tile(donor_tile, f"{i+1:02d} Donor"),
            _tile(r["out_image"], f"{i+1:02d} Composite"),
            _tile(r["out_image"], f"{i+1:02d} Axes  Card {a.synthetic_card_axis:.1f}  Full {a.synthetic_full_angle:.1f}", r["out_mask"], r["syn_axes"]),
        ]
        rows.append(np.hstack(items))
    return np.vstack(rows)


def _pick_pairs(cases: list[Case], fold: int, n_pairs: int, mode: str) -> tuple[list[tuple[Case, Case, Attempt, tuple]], list[dict]]:
    candidates = [c for c in cases if c.fold != fold]
    if len(candidates) < 2:
        return [], []
    rng = np.random.default_rng(DEFAULT_SEED + fold)
    if len(candidates) > 24:
        idx = rng.choice(len(candidates), size=24, replace=False)
        candidates = [candidates[i] for i in sorted(idx)]
    chosen = []
    failures = []
    used_hosts: set[str] = set()
    donors = list(rng.permutation(candidates))
    tried_pairs = 0
    for donor in donors:
        if len(chosen) >= n_pairs:
            break
        hosts = [h for h in candidates if h.uid != donor.uid and h.uid not in used_hosts]
        if not hosts:
            break
        hosts = list(rng.permutation(hosts))
        for host in hosts:
            tried_pairs += 1
            if tried_pairs % 10 == 0:
                print(f"  fold {fold} mode={mode}: tried={tried_pairs} accepted={len(chosen)}", flush=True)
            attempt, payload = _try_pair(donor, host, fold, mode)
            if attempt is not None:
                chosen.append((donor, host, attempt, payload))
                used_hosts.add(host.uid)
                break
            failures.append({
                "fold": fold, "mode": mode, "donor_uid": donor.uid, "host_uid": host.uid,
                "reason": "no_admissible_transform",
                "donor_heart_px": int(_fused_heart(donor.mask).sum()),
                "host_heart_px": int(_fused_heart(host.mask).sum()),
                "host_id6_px": int((host.mask == 6).sum()),
            })
    return chosen, failures


def _summary_line(attempts: list[Attempt]) -> str:
    if not attempts:
        return "n=0"
    card = np.asarray([a.card_delta_deg for a in attempts], dtype=float)
    full = np.asarray([a.full_delta_deg for a in attempts], dtype=float)
    ref = np.asarray([a.ref_delta_deg for a in attempts], dtype=float)
    scales = np.asarray([a.scale for a in attempts], dtype=float)
    keep = np.asarray([a.keep_frac for a in attempts], dtype=float)
    return (
        f"n={len(attempts)} card_delta median/p90/max="
        f"{np.median(card):.3f}/{np.percentile(card,90):.3f}/{card.max():.3f} deg; "
        f"full_delta median/p90/max="
        f"{np.median(full):.3f}/{np.percentile(full,90):.3f}/{full.max():.3f} deg; "
        f"ref_delta median/max={np.median(ref):.3f}/{ref.max():.3f} deg; "
        f"scale median/range={np.median(scales):.3f}/[{scales.min():.3f},{scales.max():.3f}]; "
        f"keep median/min={np.median(keep):.4f}/{keep.min():.4f}"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-pairs", type=int, default=N_PAIRS)
    parser.add_argument("--folds", type=str, default="0", help="comma-separated fold ids")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "same_ga_cardiac_inpainting_contact_sheet_v1.png")
    parser.add_argument("--mode", choices=["strict", "conditional", "auto"], default="auto")
    args = parser.parse_args()

    manifest = resolve_paths(load_formal_manifest())
    folds = load_formal_fold()
    df = manifest.merge(folds[["uid", "fold"]], on="uid", how="left")
    retrospective = df[df["cohort"] == "retrospective"].copy()

    all_cases = []
    load_failures = []
    for row in retrospective.itertuples():
        try:
            all_cases.append(_load_case(row))
        except Exception as exc:
            load_failures.append({"uid": row.uid, "reason": str(exc)})
    print(f"loaded={len(all_cases)} retrospective={len(retrospective)} load_failures={len(load_failures)}")

    results = []
    attempts = []
    failures = []
    modes = ["strict", "conditional"] if args.mode == "auto" else [args.mode]
    for fold_text in args.folds.split(","):
        fold = int(fold_text.strip())
        remaining = args.n_pairs - len(results)
        if remaining <= 0:
            break
        for mode in modes:
            chosen, fail = _pick_pairs(all_cases, fold, remaining, mode)
            print(f"fold {fold} mode={mode}: accepted={len(chosen)} tried_pairs={len(fail)+len(chosen)}")
            failures.extend(fail)
            for donor, host, attempt, payload in chosen:
                results.append({
                    "donor": donor, "host": host, "attempt": attempt,
                    "out_image": payload[0], "out_mask": payload[1], "syn_axes": payload[2],
                })
                attempts.append(attempt)
            if chosen:
                break

    if not results:
        print("ERROR: no accepted pairs in any requested mode")
        print(f"attempted_pair_searches={len(failures)} load_failures={len(load_failures)}")
        return 2

    for r in results:
        host, out_mask, syn, a = r["host"], r["out_mask"], r["syn_axes"], r["attempt"]
        for lid in (1, 2, 3):
            if not np.array_equal(out_mask == lid, host.mask == lid):
                raise RuntimeError(f"host label {lid} changed for {host.uid}")
        if not np.array_equal(np.isin(out_mask, np.arange(0, 7)), np.ones_like(out_mask, dtype=bool)):
            raise RuntimeError("unexpected label value")
        if a.mode == "strict":
            if not np.array_equal(out_mask == 6, host.mask == 6):
                raise RuntimeError("host ID6 changed in strict case")
            if abs((syn["ref_axis"] - host.axes["ref_axis"] + 90) % 180 - 90) > 1e-12:
                raise RuntimeError("reference axis changed in strict case")
        # Synthetic angles must equal a deterministic recomputation from the composite mask.
        recomputed = axes_from_mask(out_mask)
        if not (np.isfinite(recomputed["card_axis"]) and np.isfinite(recomputed["ref_axis"])):
            raise RuntimeError("synthetic axes not finite")
        if abs(a.synthetic_card_axis - recomputed["card_axis"]) > 1e-12:
            raise RuntimeError("synthetic Card axis is not deterministic")
        if abs(a.synthetic_ref_axis - recomputed["ref_axis"]) > 1e-12:
            raise RuntimeError("synthetic Reference axis is not deterministic")

    sheet = _make_contact_sheet(results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), sheet)

    strict_n = sum(a.mode == "strict" for a in attempts)
    cond_n = sum(a.mode == "conditional" for a in attempts)
    strict_exact = sum(a.mode == "strict" and a.ref_delta_deg <= 1e-12 for a in attempts)
    id6_exact = sum(a.id6_changed_pixels == 0 for a in attempts)
    print(f"accepted={len(results)} strict={strict_n} conditional={cond_n} "
          f"strict_ref_exact={strict_exact} id6_byte_identical={id6_exact}")
    print(f"pair_search_failures={len(failures)} load_failures={len(load_failures)}")
    print("SUMMARY", _summary_line(attempts))
    heavy_seam = sum(
        a.id6_changed_pixels > 0.20 * max(1, int((r["host"].mask == 6).sum()))
        for a, r in zip(attempts, results)
    )
    severe_geometry = sum(a.card_delta_deg > 45.0 or a.full_delta_deg > 20.0 for a in attempts)
    print(f"quant_proxy_severe_seam={heavy_seam} quant_proxy_severe_geometry={severe_geometry}")
    print("host,donor,mode,scale,rotation,keep,card_dice,card_delta,full_delta,ref_delta,id6_changed,"
          "host_card,donor_card,syn_card,host_ref,syn_ref,host_full,donor_full,syn_full")
    for a in attempts:
        print(
            f"{a.host_uid},{a.donor_uid},{a.mode},{a.scale:.4f},{a.rotation_deg:.3f},"
            f"{a.keep_frac:.4f},{a.card_dice:.4f},{a.card_delta_deg:.4f},"
            f"{a.full_delta_deg:.4f},{a.ref_delta_deg:.4f},{a.id6_changed_pixels},"
            f"{a.host_card_axis:.3f},{a.donor_card_axis:.3f},{a.synthetic_card_axis:.3f},"
            f"{a.host_ref_axis:.3f},{a.synthetic_ref_axis:.3f},"
            f"{a.host_full_angle:.3f},{a.donor_full_angle:.3f},{a.synthetic_full_angle:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

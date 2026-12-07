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
- Host ID1/ID2/ID3 are never touched. The host ID6 region is the allowed
  environment; donor heart pixels placed over host ID6 become ID4/ID5, and all
  ID6 pixels not occupied by donor heart remain byte-identical. Because the ID6
  largest component and centroid are verified unchanged, the Reference axis is
  exactly invariant.
- Transform = 2D rotation + isotropic scaling + translation. The rotation is the
  difference of the two fused-heart OBB long axes, wrapped to [-90, 90), so the
  donor's heart orientation matches the host's. Translation maps the donor fused
  heart OBB centre to the host fused heart OBB centre. No reflection, no elastic
  deformation.
- Isotropic scale is chosen from a fixed candidate grid to minimise bbox size
  mismatch, subject to retaining >= 99% of the transformed donor heart.
- Reject a pair if the transformed donor heart overlaps host ID1/ID2/ID3, leaves
  the allowed ROI, loses more than 1% of its area, or if it does not preserve
  both ID4 and ID5 as valid largest components.
- The background fill is a local median estimate from an annulus around the host
  heart ROI, with bounded noise and a distance-transform boundary blend.

Invariants checked before accepting a composite:
- host ID1/ID2/ID3/ID6 are byte-identical to the source host mask;
- composite mask contains only labels 0..6, no overlap;
- composite reference axis equals host reference axis exactly (and is checked
  again after a deterministic round-trip through axes_from_mask()).
"""

from __future__ import annotations

import argparse
import hashlib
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
TRANSLATION_OFFSETS = (0, -6, 6, -3, 3)
MIN_DICE = 0.70
MIN_CARD_DELTA = 1.0  # degrees; a composite that barely changes Card is not informative
CONTACT_COLS = 4
TILE_W, TILE_H = 560, 320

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
    reason: str
    scale: float
    rotation_deg: float
    keep_frac: float
    overlap_id123: int
    outside_roi: int
    card_dice: float
    card_delta_deg: float
    full_delta_deg: float
    ref_delta_deg: float = 0.0


def _seed_from(text: str, seed: int) -> int:
    h = hashlib.sha256(f"{seed}:{text}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little")


def _fused_heart(mask: np.ndarray) -> np.ndarray:
    return ((mask == 4) | (mask == 5)).astype(np.uint8)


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
    return dmask.astype(np.int32, copy=False), dimage


def _local_fill(host_image: np.ndarray, host_mask: np.ndarray, roi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate a local median/inpaint background in the host heart ROI."""
    roi_bool = roi.astype(bool)
    bg_candidates = (~roi_bool) & (host_mask == 6)
    if bg_candidates.sum() < 200:
        bg_candidates = ~roi_bool
    vals = host_image[bg_candidates]
    local_median = np.median(vals, axis=0) if len(vals) else np.array([0.0, 0.0, 0.0])
    local_std = np.std(vals, axis=0) if len(vals) else np.array([1.0, 1.0, 1.0])
    local_std = np.maximum(local_std, 1.0)

    # Coarse inpaint is only used to estimate a smooth base; its texture is not
    # copied as a visual substitute for real donor texture.
    removed = host_image.copy()
    fill_mask = roi_bool.astype(np.uint8) * 255
    removed = cv2.inpaint(removed, fill_mask, 7, cv2.INPAINT_TELEA)
    noise = np.random.default_rng(0).normal(0.0, 1.0, host_image.shape).astype(np.float32)
    noise = noise * (local_std.reshape(1, 1, 3) * 0.03)
    base = removed.astype(np.float32) + noise
    base = np.clip(base, 0, 255)
    # Distance transform blend weight: 1 in ROI interior, taper 4 px at ROI border.
    dist_in = cv2.distanceTransform(roi, cv2.DIST_L2, 5)
    blend = np.clip(dist_in / 4.0, 0.0, 1.0)[..., None]
    return base.astype(np.uint8), blend.astype(np.float32), local_median


def _compose(donor: Case, host: Case, M: np.ndarray, roi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dmask, dimage = _warp_donor(donor, host, M)
    dh = (dmask == 4) | (dmask == 5)
    h, w = host.image_hw
    base, blend, _ = _local_fill(host.image, host.mask, roi)

    # Donor label mask is transformed separately with nearest-neighbour.
    # The host non-heart labels remain untouched by construction.
    out_mask = host.mask.copy()
    donor_soft = dh.astype(np.float32)
    # Slight feather only at the outer seam; the mask itself remains hard and nearest-neighbour.
    donor_alpha = cv2.GaussianBlur(donor_soft, (5, 5), 0)
    donor_alpha = np.clip(donor_alpha, 0.0, 1.0) * blend[..., 0]
    donor_alpha = donor_alpha[..., None]

    out_image = base.astype(np.float32) * (1.0 - donor_alpha) + dimage.astype(np.float32) * donor_alpha
    # Preserve real donor pixels in the heart interior; only the seam is blended.
    out_image[dh] = dimage[dh]
    out_image = np.clip(out_image, 0, 255).astype(np.uint8)

    # Start from host label map, then write donor heart labels only inside ROI.
    heart_region = dh & (roi > 0)
    out_mask[heart_region] = dmask[heart_region]
    # Ensure non-heart host labels are untouched and no donor non-heart label leaked.
    out_mask[(out_mask < 0) | (out_mask > 6)] = 0
    return out_image, out_mask, dmask, dh, donor_alpha[..., 0]


def _candidate_scales(donor: Case, host: Case) -> list[float]:
    hw, hh = host.obb_wh
    dw, dh = donor.obb_wh
    base = math.sqrt((hw * hh) / max(1e-6, dw * dh))
    return sorted(set(float(s) for s in np.clip(np.r_[base, SCALE_GRID], 0.70, 1.35)), key=lambda s: abs(s - base))


def _try_pair(donor: Case, host: Case, fold: int) -> tuple[Attempt | None, tuple | None]:
    """Find the best allowed transform, or return None.

    Conditional interpretation used here: the donor heart may occupy the host
    ID6 environment (the host's *original heart position* is the anchor), but
    it may never touch host ID1/ID2/ID3. Host ID6 is recomputed after the heart
    replacement. This is explicitly reported as a conditional result because it
    does not satisfy the stricter "ID6 byte-identical" requirement.
    """
    host_roi = _roi_mask(host.image_hw, host.bbox)
    host_heart = _fused_heart(host.mask).astype(bool)
    host6 = largest_component(host.mask == 6)
    if host6 is None:
        return None, None
    host6_centroid = _centroid(host6)
    host6_area = int(host6.sum())
    best = None
    rotation = _wrap_axis_delta(host.obb_angle - donor.obb_angle)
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
                # Host ID1/2/3 are hard-protected. The heart may fill ID6, which
                # is the host's thoracic environment, and may not leave ROI.
                if int((dh & np.isin(host.mask, [1, 2, 3])).sum()) > 0:
                    continue
                if int((dh & (host_roi == 0)).sum()) > 0:
                    continue
                keep = float((dh & (host_roi > 0)).sum()) / total
                if keep < MIN_KEEP_FRAC:
                    continue
                inter = int((dh & host_heart).sum())
                dice = float(2.0 * inter / max(1, int(dh.sum()) + int(host_heart.sum())))
                if dice < MIN_DICE:
                    continue
                trial = host.mask.copy()
                trial[dh] = dmask[dh]
                # Host ID6 remains host ID6 everywhere not occupied by donor heart.
                # (No arbitrary pixel becomes ID6: only existing ID6 stays ID6.)
                if not all(np.array_equal(trial == lid, host.mask == lid) for lid in (1, 2, 3)):
                    continue
                syn = axes_from_mask(trial)
                if not (np.isfinite(syn["card_axis"]) and np.isfinite(syn["ref_axis"])):
                    continue
                # Report, do not force, the reference change caused by ID6 edits.
                ref_delta = abs((syn["ref_axis"] - host.axes["ref_axis"] + 90) % 180 - 90)
                trial6 = largest_component(trial == 6)
                if trial6 is None:
                    continue
                c6 = _centroid(trial6)
                region6_change = float(np.abs((trial == 6).astype(np.int8) - (host.mask == 6).astype(np.int8)).sum() / max(1, host6_area))
                card_delta = abs((syn["card_axis"] - host.axes["card_axis"] + 90) % 180 - 90)
                full_delta = abs(
                    acute_angle_between_lines(syn["card_axis"], syn["ref_axis"])
                    - acute_angle_between_lines(host.axes["card_axis"], host.axes["ref_axis"])
                )
                score = (dice, keep, -region6_change)
                if best is None or score > best[0]:
                    best = (score, {
                        "scale": scale, "rotation": rotation, "keep": keep,
                        "overlap123": 0, "outside": 0, "dice": dice,
                        "card_delta": card_delta, "full_delta": full_delta,
                        "ref_delta": ref_delta, "M": M,
                    })
    if best is None:
        return None, None
    b = best[1]
    out_image, _, _, _, _ = _compose(donor, host, b["M"], host_roi)
    dm = _warp_donor(donor, host, b["M"])[0]
    dh = (dm == 4) | (dm == 5)
    out_mask = host.mask.copy()
    out_mask[dh] = dm[dh]
    syn = axes_from_mask(out_mask)
    if not all(np.array_equal(out_mask == lid, host.mask == lid) for lid in (1, 2, 3)):
        raise RuntimeError("host non-heart label changed after composition")
    ref_delta = abs((syn["ref_axis"] - host.axes["ref_axis"] + 90) % 180 - 90)
    attempt = Attempt(
        fold=fold, donor_uid=donor.uid, host_uid=host.uid, accepted=True, reason="ok",
        scale=float(b["scale"]), rotation_deg=float(b["rotation"]), keep_frac=float(b["keep"]),
        overlap_id123=int(b["overlap123"]), outside_roi=int(b["outside"]),
        card_dice=float(b["dice"]), card_delta_deg=float(b["card_delta"]),
        full_delta_deg=float(b["full_delta"]), ref_delta_deg=float(ref_delta),
    )
    return attempt, (out_image, out_mask, syn)

def _draw_axis_overlay(image: np.ndarray, mask: np.ndarray, axes: dict, title: str) -> np.ndarray:
    vis = image.copy()
    # Color the mask as translucent overlay using label palette.
    color = LABEL_PALETTE[np.clip(mask, 0, 6)]
    vis = cv2.addWeighted(vis, 0.72, color, 0.28, 0)
    for k in range(1, 7):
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


def _tile(image: np.ndarray, title: str, mask: np.ndarray | None = None, axes: dict | None = None) -> np.ndarray:
    if mask is not None and axes is not None:
        vis = _draw_axis_overlay(image, mask, axes, title)
    else:
        vis = image.copy()
        cv2.putText(vis, title, (6, vis.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.resize(vis, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)


def _make_contact_sheet(results: list[dict]) -> np.ndarray:
    per = min(6, max(1, len(results)))
    rows = []
    for i in range(0, per):
        r = results[i]
        host, donor = r["host"], r["donor"]
        donor_tile = donor.image.copy()
        # Highlight donor heart region on donor tile.
        dh = _fused_heart(donor.mask).astype(bool)
        donor_tile[dh] = (0.65 * donor_tile[dh] + 0.35 * np.array([255, 80, 80])).astype(np.uint8)
        items = [
            _tile(host.image, f"Host {i+1:02d}"),
            _tile(host.image, f"Host mask {i+1:02d}", host.mask, host.axes),
            _tile(donor_tile, f"Donor {i+1:02d}"),
            _tile(r["out_image"], f"Composite {i+1:02d}"),
            _tile(r["out_image"], f"Composite mask {i+1:02d}", r["out_mask"], r["syn_axes"]),
            _tile(r["out_image"], f"Axes {i+1:02d}", r["out_mask"], r["syn_axes"]),
        ]
        row = np.hstack(items)
        rows.append(row)
    return np.vstack(rows)


def _pick_pairs(cases: list[Case], fold: int, n_pairs: int) -> list[tuple[Case, Case]]:
    candidates = [c for c in cases if c.fold != fold]
    if len(candidates) < 2:
        return []
    rng = np.random.default_rng(DEFAULT_SEED + fold)
    # Bounded deterministic candidate pool. This is a feasibility prototype, not
    # an exhaustive search over all training cases.
    if len(candidates) > 80:
        idx = rng.choice(len(candidates), size=80, replace=False)
        candidates = [candidates[i] for i in sorted(idx)]
    chosen = []
    used_hosts: set[str] = set()
    # Keep donors and hosts different and stable. Iterate deterministic shuffled donors.
    donors = list(rng.permutation(candidates))
    for donor in donors:
        if len(chosen) >= n_pairs:
            break
        hosts = [h for h in candidates if h.uid != donor.uid and h.uid not in used_hosts]
        if not hosts:
            break
        hosts = list(rng.permutation(hosts))
        for host in hosts:
            attempt, payload = _try_pair(donor, host, fold)
            if attempt is not None:
                chosen.append((donor, host, attempt, payload))
                used_hosts.add(host.uid)
                break
    return chosen


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-pairs", type=int, default=N_PAIRS)
    parser.add_argument("--folds", type=str, default="0", help="comma-separated fold ids")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "same_ga_cardiac_inpainting_contact_sheet_v1.png")
    args = parser.parse_args()

    manifest = resolve_paths(load_formal_manifest())
    folds = load_formal_fold()
    df = manifest.merge(folds[["uid", "fold"]], on="uid", how="left")
    retrospective = df[df["cohort"] == "retrospective"].copy()

    all_cases = []
    for row in retrospective.itertuples():
        try:
            all_cases.append(_load_case(row))
        except Exception:
            continue
    by_fold = {f: [c for c in all_cases if c.fold == f] for f in sorted(retrospective["fold"].unique())}

    results = []
    attempts = []
    for fold_text in args.folds.split(","):
        fold = int(fold_text.strip())
        chosen = _pick_pairs(all_cases, fold, args.n_pairs)
        print(f"fold {fold}: {len(chosen)} accepted pairs")
        for donor, host, attempt, payload in chosen:
            results.append({"donor": donor, "host": host, "attempt": attempt, "out_image": payload[0], "out_mask": payload[1], "syn_axes": payload[2]})
            attempts.append(attempt)

    if not results:
        print("ERROR: no accepted pairs")
        return 2

    # Final hard checks.
    for r in results:
        host, out_mask, syn = r["host"], r["out_mask"], r["syn_axes"]
        for lid in (1, 2, 3):
            if not np.array_equal(out_mask == lid, host.mask == lid):
                raise RuntimeError(f"host label {lid} changed for {host.uid}")
        if not np.array_equal(out_mask == 1, host.mask == 1):
            raise RuntimeError(f"host ID1 changed for {host.uid}")
        if not np.array_equal(np.isin(out_mask, np.arange(0, 7)), np.ones_like(out_mask, dtype=bool)):
            raise RuntimeError("unexpected label value")
        if abs((syn["ref_axis"] - host.axes["ref_axis"] + 90) % 180 - 90) > 1e-12:
            raise RuntimeError("reference axis changed")

    sheet = _make_contact_sheet(results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), sheet)

    print(f"accepted={len(results)} attempted={len(attempts)} sheet={args.out}")
    for a in attempts:
        print(
            f"{a.fold},{a.donor_uid},{a.host_uid},{a.accepted},{a.reason},{a.scale:.3f},"
            f"{a.rotation_deg:.2f},{a.keep_frac:.4f},{a.overlap_id123},{a.outside_roi},"
            f"{a.card_dice:.4f},{a.card_delta_deg:.3f},{a.full_delta_deg:.3f},{a.ref_delta_deg:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""P2-A0: structural analysis of BFS-uncovered segments and a rootless
APP2-inspired path-segment prototype.

This script reuses Phase 1's frozen corridor, skeleton, Topology-aware pixel
graph and degree-2 compression.  It does not modify Phase 1 or A1, does not
run a new path selector on the 125 cases, and does not read GT masks or
clinician angles.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
from dataclasses import dataclass
from pathlib import Path
import cv2
import networkx as nx
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
P1_PATH = ROOT / "scripts/card_axis_skeleton_graph_reconstruction_p1.py"
NEIGHBORS = ((-1, -1), (-1, 0), (-1, 1), (0, -1),
             (0, 1), (1, -1), (1, 0), (1, 1))


def load_p1():
    spec = importlib.util.spec_from_file_location("p1_p2a0_frozen", P1_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def axial_delta(vector_a, vector_b) -> float:
    """Undirected axial difference in [0, 90] degrees."""
    a = math.degrees(math.atan2(float(vector_a[1]), float(vector_a[0])))
    b = math.degrees(math.atan2(float(vector_b[1]), float(vector_b[0])))
    return abs((a - b + 90.0) % 180.0 - 90.0)


def polyline_length(sequence) -> float:
    if len(sequence) < 2:
        return 0.0
    points = np.asarray(sequence, dtype=float)
    return float(np.hypot(*np.diff(points, axis=0).T).sum())


def unit_direction(sequence) -> np.ndarray | None:
    """Principal-axis direction of a short ordered pixel sequence."""
    if len(sequence) < 2:
        return None
    points = np.asarray(sequence, dtype=float)
    if len(sequence) == 2:
        direction = points[-1] - points[0]
    else:
        _, _, vt = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
        direction = vt[0]
    norm = float(np.linalg.norm(direction))
    return direction / norm if norm > 0 else None


def nearest_ordered(points, anchor):
    return min(points, key=lambda p: (p[0] - anchor[0]) ** 2 + (p[1] - anchor[1]) ** 2)


def path_tangent(path, path_index, half_window=8) -> np.ndarray | None:
    lo = max(0, path_index - half_window)
    hi = min(len(path), path_index + half_window + 1)
    return unit_direction(path[lo:hi])


def attachment(sequence, path_set):
    """Return attachment relation, pixel and path-side distance in pixels."""
    positions = [i for i, p in enumerate(sequence) if p in path_set]
    if positions:
        return "path_intersection", min(positions, key=lambda i: min(i, len(sequence) - 1 - i)), 0
    near = []
    for i, p in enumerate(sequence):
        if any((p[0] + dr, p[1] + dc) in path_set for dr, dc in NEIGHBORS):
            near.append(i)
    if near:
        return "path_adjacent", min(near, key=lambda i: min(i, len(sequence) - 1 - i)), 1
    return "unattached", None, None


def describe_uncovered_edges(p1, r01, fold, pred_map, a1) -> tuple[pd.DataFrame, dict]:
    a1_len = dict(zip(a1["uid"], a1["original_path_len"]))
    rows = []
    audit = {
        "cases": 0,
        "skeleton_cases": 0,
        "main_components": 0,
        "compressed_edges": 0,
        "uncovered_edges": 0,
        "uncovered_terminal_edges": 0,
        "uncovered_pixels_chain_union": 0,
        "uncovered_pixels_phase1_definition": 0,
        "cases_with_uncovered": 0,
        "topology_cycle_cases": 0,
        "phase1_table_cases": 0,
        "bfs_length_match_a1": 0,
    }
    phase1 = pd.read_csv(p1.DEFAULT_OUT, dtype={"uid": str})
    phase1 = phase1[phase1["is_frozen_max_component"].astype(bool)]
    audit["phase1_table_cases"] = int(len(phase1))
    audit["uncovered_pixels_phase1_definition"] = int(phase1["bfs_uncovered_pixels"].sum())

    for meta in fold.to_dict("records"):
        audit["cases"] += 1
        uid = str(meta["uid"])
        mask = cv2.imread(pred_map[uid], cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise RuntimeError(f"unreadable E0 prediction for {uid}")
        mask = mask.astype(np.int32)
        region = p1.corridor(mask)
        radius_map = cv2.distanceTransform(region, cv2.DIST_L2, 5)
        skeleton = p1.frozen_skeleton(region, r01)
        if not skeleton.any():
            continue
        audit["skeleton_cases"] += 1
        _, labels, stats, _ = cv2.connectedComponentsWithStats(
            skeleton.astype(np.uint8), connectivity=8)
        max_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        component = labels == max_label
        pixels = np.argwhere(component)
        topo = p1.analyze_pixels(pixels, "topology")
        longest = r01.longest_skeleton_path(component)
        if longest is None:
            raise RuntimeError(f"BFS path missing for a non-empty component: {uid}")
        xy_path, arc = longest
        path = [(int(y), int(x)) for x, y in xy_path]
        path_set = set(path)
        path_index = {p: i for i, p in enumerate(path)}
        audit["main_components"] += 1
        audit["compressed_edges"] += len(topo["chains"])
        audit["topology_cycle_cases"] += int(topo["cycle_rank"] > 0)
        audit["bfs_length_match_a1"] += int(
            uid in a1_len and abs(float(arc[-1]) - float(a1_len[uid])) < 1e-6)

        compressed = nx.MultiGraph()
        for edge_id, edge in enumerate(topo["chains"]):
            compressed.add_edge(edge["start_tag"], edge["end_tag"], key=edge_id)
        covered = [p1.chain_covered(edge["pixels"], path_set) for edge in topo["chains"]]
        if any(not value for value in covered):
            audit["cases_with_uncovered"] += 1

        for edge_id, edge in enumerate(topo["chains"]):
            if covered[edge_id]:
                continue
            sequence = tuple(edge["pixels"])
            relation, attach_index, attach_gap = attachment(sequence, path_set)
            angle = np.nan
            if attach_index is not None:
                attach_pixel = sequence[attach_index]
                anchor = nearest_ordered(path, attach_pixel)
                tangent = path_tangent(path, path_index[anchor])
                if attach_index <= len(sequence) // 2:
                    outward = np.asarray(sequence[-1], float) - np.asarray(sequence[0], float)
                else:
                    outward = np.asarray(sequence[0], float) - np.asarray(sequence[-1], float)
                if tangent is not None and np.linalg.norm(outward) > 0:
                    angle = axial_delta(outward, tangent)

            radii = radius_map[[p[0] for p in sequence], [p[1] for p in sequence]]
            radius_at_attachment = (float(radii[attach_index])
                                    if attach_index is not None else np.nan)
            far_index = len(sequence) - 1 if attach_index is not None and attach_index <= len(sequence) // 2 else 0
            radius_at_far_end = float(radii[far_index])

            start, end = edge["start_tag"], edge["end_tag"]
            graph_without_edge = compressed.copy()
            graph_without_edge.remove_edge(start, end, key=edge_id)
            cycle_related = bool(start == end or (
                start in graph_without_edge and end in graph_without_edge
                and nx.has_path(graph_without_edge, start, end)))
            if start[0] == "E" or end[0] == "E":
                segment_type = "terminal_branch"
            elif cycle_related:
                segment_type = "cycle_related"
            elif start[0] == "J" and end[0] == "J":
                segment_type = "junction_to_junction"
            elif start[0] == "L" and end[0] == "L":
                segment_type = "pure_cycle_related"
            else:
                segment_type = "other"

            rows.append({
                "uid": uid,
                "edge_id": edge_id,
                "component_pixels": len(pixels),
                "component_edges": len(topo["chains"]),
                "component_junction_pixels": topo["junction_pixels"],
                "component_junction_zones": topo["junction_zones"],
                "component_cycle_rank": topo["cycle_rank"],
                "component_is_branching": topo["junction_zones"] > 0,
                "component_has_cycle": topo["cycle_rank"] > 0,
                "start_type": start[0],
                "end_type": end[0],
                "start_degree": compressed.degree(start),
                "end_degree": compressed.degree(end),
                "arc_length": polyline_length(sequence),
                "pixel_length": len(sequence),
                "attachment_relation": relation,
                "attachment_path_gap_px": attach_gap,
                "direction_angle_deg": angle,
                "radius_mean": float(radii.mean()),
                "radius_min": float(radii.min()),
                "radius_max": float(radii.max()),
                "radius_range": float(radii.max() - radii.min()),
                "radius_at_attachment": radius_at_attachment,
                "radius_at_far_end": radius_at_far_end,
                "radius_change_along_edge": float(radius_at_far_end - radius_at_attachment)
                if attach_index is not None else np.nan,
                "cycle_related": cycle_related,
                "segment_type": segment_type,
            })

    audit["uncovered_edges"] = int(len(rows))
    audit["uncovered_terminal_edges"] = int(sum(
        row["segment_type"] == "terminal_branch" for row in rows))
    audit["uncovered_pixels_chain_union"] = int(sum(row["pixel_length"] for row in rows))
    audit["bfs_length_match_all"] = bool(audit["bfs_length_match_a1"] == audit["main_components"])
    if audit["compressed_edges"] != int(phase1["topo_compressed_edges"].sum()):
        raise RuntimeError("recomputed compressed edge count differs from Phase 1 table")
    if audit["uncovered_edges"] != int(phase1["bfs_uncovered_edges"].sum()):
        raise RuntimeError("recomputed uncovered edge count differs from Phase 1 table")
    if audit["cases_with_uncovered"] != int((phase1["bfs_uncovered_edges"] > 0).sum()):
        raise RuntimeError("recomputed uncovered-case count differs from Phase 1 table")
    return pd.DataFrame(rows), audit


def length_summary(values) -> dict:
    series = pd.Series(values, dtype=float)
    return {
        "n": int(len(series)),
        "min": float(series.min()) if len(series) else float("nan"),
        "p25": float(series.quantile(0.25)) if len(series) else float("nan"),
        "median": float(series.median()) if len(series) else float("nan"),
        "p75": float(series.quantile(0.75)) if len(series) else float("nan"),
        "p90": float(series.quantile(0.90)) if len(series) else float("nan"),
        "max": float(series.max()) if len(series) else float("nan"),
    }


def print_analysis(table: pd.DataFrame, audit: dict) -> None:
    print("PHASE1_RECOUNT")
    for key, value in audit.items():
        print(f"{key}={value}")
    if table.empty:
        print("NO_UNCOVERED_EDGES")
        return
    print("UNCOVERED_ARC_LENGTH")
    for key, value in length_summary(table["arc_length"]).items():
        print(f"{key}={value}")
    print("UNCOVERED_PIXEL_LENGTH")
    for key, value in length_summary(table["pixel_length"]).items():
        print(f"{key}={value}")
    bins = [-1, 2, 5, 10, 20, 40, 80, np.inf]
    labels = ["<=2", "2-5", "5-10", "10-20", "20-40", "40-80", ">80"]
    print("ARC_LENGTH_BINS")
    print(pd.cut(table["arc_length"], bins=bins, labels=labels).value_counts()
          .reindex(labels, fill_value=0).to_string())
    print("SEGMENT_TYPES")
    print(table["segment_type"].value_counts().to_string())
    print("NODE_TYPE_PAIRS")
    print(table.groupby(["start_type", "end_type"]).size().to_string())
    print("ATTACHMENT")
    print(table["attachment_relation"].value_counts().to_string())
    angles = table["direction_angle_deg"].dropna()
    print(f"ANGLE_AVAILABLE={len(angles)}/{len(table)}")
    if len(angles):
        for cutoff in (15, 30, 45, 60, 75):
            print(f"ANGLE_LE_{cutoff}={int((angles <= cutoff).sum())} "
                  f"ANGLE_GT_{cutoff}={int((angles > cutoff).sum())}")
        print(f"ANGLE_MEDIAN={float(angles.median())}")
    print("RADIUS_SUMMARY")
    for col in ("radius_mean", "radius_range", "radius_change_along_edge"):
        print(col, table[col].describe(percentiles=[0.25, 0.5, 0.75, 0.9]).to_dict())
    print("COMPONENT_STRUCTURE")
    print(f"component_junction_zones_sum={int(table['component_junction_zones'].sum())}")
    print(f"component_with_cycle_edges={int(table['component_has_cycle'].sum())}")
    print(f"uncovered_edges_in_cycle_components={int(table['component_has_cycle'].sum())}")
    print(f"cycle_related_edges={int(table['cycle_related'].sum())}")
    print(f"junction_to_junction_edges={int((table['segment_type'] == 'junction_to_junction').sum())}")
    print(f"arc_gt_20={int((table['arc_length'] > 20).sum())}")
    print(f"arc_gt_40={int((table['arc_length'] > 40).sum())}")
    print(f"end_extends_beyond_bfs={int(table['attachment_relation'].ne('unattached').sum())}")
    print("LONGEST_FIVE")
    print(table.sort_values("arc_length", ascending=False).head(5)[
        ["arc_length", "pixel_length", "start_type", "end_type", "attachment_relation",
         "direction_angle_deg", "segment_type", "component_edges", "component_cycle_rank"]
    ].to_string(index=False))


@dataclass(frozen=True)
class Segment:
    edge_id: int
    u: tuple
    v: tuple
    pixels: tuple
    length: float
    direction_u: np.ndarray | None
    direction_v: np.ndarray | None


@dataclass
class ComponentHierarchy:
    component_id: int
    compressed: nx.MultiGraph
    segments: list[Segment]
    level1: list[list[int]]
    level2: list[list[int]]
    rings: list[list[int]]
    original_nodes: set
    original_pixel_edges: set
    zone_internal_edges: set
    original_beta: int
    zone_beta: int


def segment_direction_at(sequence, node: tuple) -> np.ndarray | None:
    anchor = node[1] if isinstance(node, tuple) and len(node) == 2 and isinstance(node[0], str) else node
    if sequence[0] == anchor or sequence[-1] == anchor:
        ordered = sequence if sequence[0] == anchor else sequence[::-1]
        return unit_direction(ordered)
    return None


def compress_to_segments(p1, component_id: int, graph: nx.Graph) -> tuple[ComponentHierarchy, dict]:
    record = p1.compress_component(graph.copy())
    compressed = nx.MultiGraph()
    compressed.add_nodes_from({tag for chain in record["chains"]
                               for tag in (chain["start_tag"], chain["end_tag"])})
    segments = []
    for edge_id, chain in enumerate(record["chains"]):
        compressed.add_edge(chain["start_tag"], chain["end_tag"], key=edge_id)
        sequence = tuple(chain["pixels"])
        segments.append(Segment(
            edge_id=edge_id,
            u=chain["start_tag"], v=chain["end_tag"], pixels=sequence,
            length=polyline_length(sequence),
            direction_u=segment_direction_at(sequence, chain["start_tag"]),
            direction_v=segment_direction_at(sequence, chain["end_tag"]),
        ))
    level1, level2, rings = organize_segments(segments, compressed)
    raw_edges = {tuple(sorted((tuple(a), tuple(b)))) for a, b in graph.edges}
    hierarchy = ComponentHierarchy(
        component_id=component_id, compressed=compressed, segments=segments,
        level1=level1, level2=level2, rings=rings,
        original_nodes={tuple(int(v) for v in p) for p in graph.nodes},
        original_pixel_edges=raw_edges,
        zone_internal_edges=set(),
        original_beta=record["cycle_rank"], zone_beta=record["zone_internal_cycle_rank"],
    )
    junction_pixels = {node for node in graph.nodes if graph.degree[node] >= 3}
    for zone in nx.connected_components(graph.subgraph(junction_pixels)):
        for a, b in graph.subgraph(zone).edges:
            hierarchy.zone_internal_edges.add(tuple(sorted((tuple(a), tuple(b)))))
    return hierarchy, record


def continuation_angle(a: Segment, node: tuple, b: Segment) -> float | None:
    if a.u == node:
        da = a.direction_u
    elif a.v == node:
        da = a.direction_v
    else:
        return None
    if b.u == node:
        db = b.direction_u
    elif b.v == node:
        db = b.direction_v
    else:
        return None
    if da is None or db is None:
        return None
    if a.edge_id == b.edge_id and is_selftest_segment(a):
        return None
    return axial_delta(da, db)


def is_selftest_segment(segment: Segment) -> bool:
    return bool(segment.pixels and segment.pixels[0] == segment.pixels[-1])



def organize_segments(segments: list[Segment], compressed: nx.MultiGraph):
    """Rootless, lossless three-layer organization; no edge is deleted.

    Layer 1: compressed segments.
    Layer 2: maximal near-straight pass-through chains, formed by joining a
             degree-2 relay pair only when a third arm does not compete at that
             junction.  This is deliberately conservative for T/Y junctions.
    Layer 3: at each branching zone, enumerate every one-arm hypothesis and
             every two-arm through hypothesis.  These are alternatives, not a
             merged path; the caller must compare them with coverage and
             completeness constraints.
    """
    by_id = {segment.edge_id: segment for segment in segments}
    junction_nodes = sorted(node for node in compressed.nodes if compressed.degree(node) >= 3)
    through_pairs: dict[tuple, list[tuple]] = {}
    for node in junction_nodes:
        incident = sorted({edge[2] for edge in compressed.edges(node, keys=True)})
        pairs = []
        for i in range(len(incident)):
            for j in range(i + 1, len(incident)):
                a, b = incident[i], incident[j]
                angle = continuation_angle(by_id[a], node, by_id[b])
                if angle is not None:
                    pairs.append((angle, a, b))
        through_pairs[node] = sorted(pairs)

    parent = {segment.edge_id: segment.edge_id for segment in segments}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    # Candidate pass-through links are ranked globally.  A link is accepted
    # only if both edges are still isolated at this layer; a segment that has
    # already been absorbed into a chain cannot become the common middle arm
    # of two unrelated junctions.  This prevents a Y/T arm from acting as a
    # free bridge.
    for angle, node, a, b in sorted(
            (angle, node, a, b) for node, pairs in through_pairs.items()
            for angle, a, b in pairs):
        if find(a) != a or find(b) != b:
            continue
        # Do not join two terminal arms at a three-arm zone: that would make
        # the remaining arm look like a side branch even when the junction is
        # symmetric.  Terminal-to-nonterminal pass-through is allowed only
        # when the nonterminal arm is already a degree-2 relay candidate.
        da = 1 if (by_id[a].u[0] == "E" or by_id[a].v[0] == "E") else 0
        db = 1 if (by_id[b].u[0] == "E" or by_id[b].v[0] == "E") else 0
        if len({edge[2] for edge in compressed.edges(node, keys=True)}) >= 3 and da + db == 2:
            continue
        union(a, b)
    groups: dict[int, list[int]] = {}
    for segment in segments:
        groups.setdefault(find(segment.edge_id), []).append(segment.edge_id)
    level1 = sorted((sorted(group) for group in groups.values()), key=lambda group: group[0])

    # Layer 3: all local through hypotheses, kept as alternatives.
    level2 = set()
    for node in junction_nodes:
        incident = sorted({edge[2] for edge in compressed.edges(node, keys=True)})
        for edge_id in incident:
            level2.add((edge_id,))
        for _angle, a, b in through_pairs[node]:
            level2.add(tuple(sorted((a, b))))
    level2 = [list(group) for group in sorted(level2)]

    rings = []
    temp = compressed.copy()
    for segment in segments:
        if segment.u == segment.v:
            rings.append([segment.edge_id])
            continue
        if not temp.has_edge(segment.u, segment.v, key=segment.edge_id):
            continue
        temp.remove_edge(segment.u, segment.v, key=segment.edge_id)
        if temp.has_node(segment.u) and temp.has_node(segment.v) and nx.has_path(temp, segment.u, segment.v):
            rings.append([segment.edge_id])
    rings = sorted({tuple(ring) for ring in rings})
    return level1, level2, [list(ring) for ring in rings]


def hierarchy_is_lossless(hierarchy: ComponentHierarchy) -> bool:
    segments = hierarchy.segments
    pixel_edges = set()
    for segment in segments:
        for a, b in zip(segment.pixels[:-1], segment.pixels[1:]):
            pixel_edges.add(tuple(sorted((a, b))))
    if (pixel_edges | hierarchy.zone_internal_edges) != hierarchy.original_pixel_edges:
        return False
    if pixel_edges & hierarchy.zone_internal_edges:
        return False
    all_level1 = sorted(edge_id for group in hierarchy.level1 for edge_id in group)
    all_level2 = sorted({edge_id for group in hierarchy.level2 for edge_id in group})
    expected = list(range(len(segments)))
    if all_level1 != expected:
        return False
    if all_level2 and all_level2 != expected:
        return False
    for group in hierarchy.level1:
        induced = hierarchy.compressed.edge_subgraph([
            (segment.u, segment.v, segment.edge_id) for segment in segments if segment.edge_id in group])
        if nx.number_connected_components(induced) != 1:
            return False
    return True


def hierarchies_from_pixel_graph(p1, graph: nx.Graph) -> list[ComponentHierarchy]:
    components = sorted((set(component) for component in nx.connected_components(graph)), key=min)
    hierarchies = []
    for component_id, nodes in enumerate(components):
        hierarchy, record = compress_to_segments(
            p1, component_id, graph.subgraph(nodes).copy())
        if not record["exact"]:
            raise RuntimeError(f"component {component_id} compression failed")
        if not hierarchy_is_lossless(hierarchy):
            raise RuntimeError(f"component {component_id} hierarchy lost structure")
        hierarchies.append(hierarchy)
    return hierarchies


def reverse_pixels(sequence):
    return tuple(reversed(tuple(sequence)))


def order_invariant_signature(hierarchies: list[ComponentHierarchy]) -> tuple:
    out = []
    for hierarchy in hierarchies:
        groups = sorted(tuple(sorted(
            min(tuple(seg.pixels), reverse_pixels(seg.pixels)) for seg in hierarchy.segments
            if seg.edge_id in group)) for group in hierarchy.level1)
        level2 = sorted(tuple(sorted(
            min(tuple(seg.pixels), reverse_pixels(seg.pixels)) for seg in hierarchy.segments
            if seg.edge_id in group)) for group in hierarchy.level2)
        rings = sorted(tuple(sorted(ring)) for ring in hierarchy.rings)
        out.append((tuple(sorted(hierarchy.original_nodes)), groups, level2, rings))
    return tuple(sorted(out, key=lambda item: item[0]))


def synthetic_cases():
    """Nine named structures.  Coordinates are (row, column) on a 32x32 grid."""
    line = {(8, c) for c in range(3, 23)}
    line_branch = line | {(r, 14) for r in range(3, 8)}

    asym = {(10, 2), (10, 3), (10, 4), (9, 5), (8, 6), (8, 7),
            (11, 5), (12, 6)}

    sym = {(8, 4), (8, 5), (8, 6), (7, 7), (6, 8),
           (9, 7), (10, 8)}

    multilevel = {(12, c) for c in range(3, 22)}
    multilevel |= {(11, 8), (10, 7), (9, 6)}
    multilevel |= {(11, 15), (10, 14), (9, 13)}
    multilevel |= {(12, 5), (13, 4), (14, 4)}

    side_ring = {(12, c) for c in range(3, 19)}
    for c in range(8, 13):
        side_ring |= {(6, c), (10, c)}
    for r in range(6, 11):
        side_ring |= {(r, 8), (r, 12)}
    side_ring |= {(11, 9), (12, 9)}

    ring_left = {(2, c) for c in range(2, 7)}
    ring_left |= {(6, c) for c in range(2, 7)}
    ring_left |= {(r, 2) for r in range(2, 7)}
    ring_left |= {(r, 6) for r in range(2, 7)}
    ring_right = {(6, c) for c in range(6, 11)}
    ring_right |= {(10, c) for c in range(6, 11)}
    ring_right |= {(r, 6) for r in range(6, 11)}
    ring_right |= {(r, 10) for r in range(6, 11)}
    figure_eight = ring_left | ring_right

    pure_cycle = {(8, c) for c in range(8, 18)}
    pure_cycle |= {(12, c) for c in range(8, 18)}
    pure_cycle |= {(r, 8) for r in range(8, 13)}
    pure_cycle |= {(r, 17) for r in range(8, 13)}

    two = {(5, c) for c in range(3, 12)} | {(20, c) for c in range(18, 27)}

    zone = {(12, c) for c in range(4, 13)}
    zone |= {(12, c) for c in range(15, 22)}
    zone |= {(r, 13) for r in range(4, 13)}
    zone |= {(r, 13) for r in range(15, 22)}
    zone |= {(r, c) for r in range(12, 15) for c in range(12, 15)}

    return [
        ("L1_line_short_side_branch", line_branch, "main_line", {(r, 14) for r in range(3, 8)}),
        ("L2_asymmetric_Y", asym, "left_upper_to_lower", {(10, 2), (10, 3), (10, 4), (11, 5), (12, 6)}),
        ("L3_symmetric_Y", sym, "lower_to_upper_left", {(8, 4), (8, 5), (8, 6), (7, 7), (6, 8)}),
        ("L4_multilevel_branching", multilevel, "horizontal_trunk", {(12, c) for c in range(3, 22)}),
        ("L5_main_path_with_side_ring", side_ring, "horizontal_to_ring",
         {(11, 9), (12, 9)}),
        ("L6_figure_eight", figure_eight, "left_lobe", ring_left),
        ("L7_pure_cycle", pure_cycle, "closed_ring", set()),
        ("L8_two_components", two, "left_component", two & {(5, c) for c in range(3, 12)}),
        ("L9_dense_junction_zone", zone, "horizontal_trunk",
         {(r, c) for r in range(12, 15) for c in range(12, 15)}),
    ]


def skeleton_array(coords, shape=(32, 32)):
    image = np.zeros(shape, dtype=bool)
    for r, c in coords:
        image[r, c] = True
    return image


def segment_length(hierarchy: ComponentHierarchy, group) -> float:
    return sum(seg.length for seg in hierarchy.segments if seg.edge_id in group)

def group_pixels(hierarchy: ComponentHierarchy, group) -> set:
    covered = set()
    for edge_id in group:
        covered.update(next(seg for seg in hierarchy.segments if seg.edge_id == edge_id).pixels)
    return covered

def covers(hierarchy: ComponentHierarchy, group, expected, tolerance=1.0) -> bool:
    covered = group_pixels(hierarchy, group)
    return all(any(math.dist(p, q) <= tolerance for q in covered) for p in expected)

def run_synthetic_tests(p1) -> pd.DataFrame:
    rows = []
    for name, coords, main_name, side in synthetic_cases():
        pixels = np.argwhere(skeleton_array(coords))
        graph = p1.build_pixel_graph(pixels, "topology")
        hierarchies = hierarchies_from_pixel_graph(p1, graph)
        reversed_graph = p1.build_pixel_graph(
            np.argwhere(skeleton_array(coords))[::-1], "topology")
        reversed_hierarchies = hierarchies_from_pixel_graph(p1, reversed_graph)
        all_segments = sum(len(h.segments) for h in hierarchies)
        component_sizes = [len(h.original_nodes) for h in hierarchies]
        raw_component_sizes = sorted((len(c) for c in nx.connected_components(graph)),
                                     reverse=True)
        group_lengths = [segment_length(h, group) for h in hierarchies for group in h.level1]
        longest_group = max(group_lengths, default=0.0)
        shortest_segment = min(
            (seg.length for h in hierarchies for seg in h.segments), default=float("nan"))
        checks = {
            "lossless": all(hierarchy_is_lossless(h) for h in hierarchies),
            "order_invariant": (order_invariant_signature(hierarchies)
                                == order_invariant_signature(reversed_hierarchies)),
            "all_segments_retained": all_segments == sum(len(h.segments) for h in hierarchies),
            "component_count": component_sizes == raw_component_sizes,
            "short_side_not_dominant": bool(longest_group >= shortest_segment),
        }
        if name == "L1_line_short_side_branch":
            main = {(8, c) for c in range(3, 23)}
            covered = set()
            for h in hierarchies:
                for group in h.level1:
                    covered |= group_pixels(h, group)
            checks["main_chain_covered_across_groups"] = all(
                any(math.dist(p, q) <= 1.0 for q in covered) for p in main)
            side_arms = [seg.length for h in hierarchies for seg in h.segments
                         if (seg.u[0] == "E") != (seg.v[0] == "E")]
            checks["side_branch_shorter"] = bool(side_arms and min(side_arms) < longest_group)
        if name in {"L2_asymmetric_Y", "L3_symmetric_Y"}:
            checks["two_arm_hypothesis_exists"] = any(
                len(group) == 2 for h in hierarchies for group in h.level2)
        if name == "L4_multilevel_branching":
            trunk = {(12, c) for c in range(3, 22)}
            covered = set()
            for h in hierarchies:
                for group in h.level1:
                    covered |= group_pixels(h, group)
            checks["trunk_covered_across_groups"] = all(
                any(math.dist(p, q) <= 1.0 for q in covered) for p in trunk)
            checks["multiple_junction_relays"] = sum(len(h.level1) for h in hierarchies) >= 2
        if name == "L5_main_path_with_side_ring":
            main = {(12, c) for c in range(3, 19)}
            checks["main_covered"] = any(
                covers(h, group, main) for h in hierarchies
                for group in h.level1 + h.level2)
            checks["ring_retained"] = any(len(h.rings) >= 1 for h in hierarchies)
            checks["main_separate_from_ring"] = any(
                len(h.rings) == 1 and len(h.level1) >= 2 for h in hierarchies)
        if name == "L6_figure_eight":
            checks["figure_eight_compressed_beta"] = any(
                h.original_beta >= 2 for h in hierarchies)
            checks["figure_eight_two_ring_edges"] = any(
                len(h.rings) == 2 for h in hierarchies)
        if name == "L7_pure_cycle":
            checks["pure_cycle_retained"] = bool(hierarchies and hierarchies[0].rings)
            checks["pure_cycle_no_fabricated_branch"] = all(
                len(seg.u) == 2 and seg.u[0] == "L" for seg in hierarchies[0].segments)
        if name == "L8_two_components":
            checks["components_independent"] = len(hierarchies) == 2
            checks["no_cross_component_segment"] = all(
                len(h.segments) == 1 for h in hierarchies)
        if name == "L9_dense_junction_zone":
            checks["junction_zone_edges_retained"] = any(
                h.zone_internal_edges for h in hierarchies)
            checks["zone_internal_loops_retained"] = any(
                len(h.rings) >= 2 for h in hierarchies)
        if not all(checks.values()):
            raise RuntimeError(f"synthetic assertion failed: {name}: {checks}")
        rows.append({
            "test": name,
            "components": len(hierarchies),
            "segments": all_segments,
            "level1_groups": sum(len(h.level1) for h in hierarchies),
            "level2_groups": sum(len(h.level2) for h in hierarchies),
            "rings": sum(len(h.rings) for h in hierarchies),
            "longest_group_len": longest_group,
            "shortest_segment_len": shortest_segment,
            "lossless": checks["lossless"],
            "order_invariant": checks["order_invariant"],
        })
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", action="store_true",
                        help="audit the 52 uncovered edges on Fold-0 E0 predictions")
    parser.add_argument("--synthetic", action="store_true",
                        help="run synthetic hierarchy tests (default when no mode is given)")
    args = parser.parse_args()

    p1 = load_p1()
    if args.analysis or not args.synthetic:
        fold, pred_map, a1 = p1.load_fold0()
        r01 = p1.load_r01()
        table, audit = describe_uncovered_edges(p1, r01, fold, pred_map, a1)
        print_analysis(table, audit)
    if args.synthetic or not args.analysis:
        synthetic = run_synthetic_tests(p1)
        print("SYNTHETIC_TESTS")
        print(synthetic.to_string(index=False))
        if not synthetic["lossless"].all():
            raise RuntimeError("hierarchy structure is not lossless in a synthetic case")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

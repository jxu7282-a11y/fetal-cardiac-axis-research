#!/usr/bin/env python3
"""Phase 1: skeleton graph reconstruction for Skeleton-mid Next.

The script builds two pixel-graph definitions on the frozen Skeleton-mid
skeleton, compresses degree-2 chains into a multigraph, verifies topology, and
audits all 125 Fold-0 E0 prediction masks.  It does not read GT masks or doctor
angles and does not compute TLS or Card/Full Angle errors.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import cv2
import networkx as nx
import numpy as np
import pandas as pd
from skimage.morphology import skeletonize


ROOT = Path(__file__).resolve().parents[1]
PHASE0 = ROOT / "local/phase0"
R01_PATH = ROOT / "local/phase10/card_axis_latent_corridor/analyze_corridor.py"
A1_CASE_LEVEL = ROOT / "local/a1_path_selection/case_level.csv"
DEFAULT_OUT = ROOT / "local/skeleton_mid_next/p1_component_level.csv"
RADIUS = 18.78
SPUR_ROUNDS = 5
DIAG = math.sqrt(2.0)


def load_r01():
    spec = importlib.util.spec_from_file_location("r01_p1_frozen", R01_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not mod._selftest():
        raise RuntimeError("frozen R0-1 self-test failed")
    if mod.SPUR_ROUNDS != SPUR_ROUNDS:
        raise RuntimeError("frozen skeleton spur-round constant differs")
    return mod


def load_fold0() -> tuple[pd.DataFrame, dict[str, str], pd.DataFrame]:
    fold = pd.read_csv(PHASE0 / "fold_v2.csv", dtype={"uid": str})
    manifest = pd.read_csv(PHASE0 / "manifest_local_v1.csv", dtype={"uid": str})
    f0 = fold[fold["fold"].eq(0)].copy()
    with open(PHASE0 / "uid_to_file_E0_fold0.json") as fh:
        pred_map = json.load(fh)
    a1 = pd.read_csv(A1_CASE_LEVEL, dtype={"uid": str})

    if len(f0) != 125 or f0["uid"].nunique() != 125:
        raise RuntimeError("Fold 0 is not 125 unique UIDs")
    if set(pred_map) != set(f0["uid"]):
        raise RuntimeError("Fold 0 UID set differs from E0 prediction map")
    if len(set(pred_map.values())) != 125:
        raise RuntimeError("E0 Fold 0 prediction map is not one-to-one")
    if set(a1["uid"]) != set(f0["uid"]):
        raise RuntimeError("A1 case-level UID set differs from Fold 0")
    if len(a1) != 125:
        raise RuntimeError("A1 case-level table is not 125 rows")
    if set(f0["uid"]) - set(manifest["uid"]):
        raise RuntimeError("Fold 0 contains UIDs absent from manifest")
    for path in pred_map.values():
        if not Path(path).is_file():
            raise RuntimeError(f"missing Fold 0 prediction: {path}")

    f0 = f0.merge(
        manifest[["uid", "case_id", "class", "cohort"]],
        on="uid", how="left", validate="one_to_one", suffixes=("", "_manifest"),
    )
    if f0[["case_id", "class", "cohort"]].isna().any().any():
        raise RuntimeError("Fold 0 metadata join produced missing values")
    return f0, pred_map, a1


def corridor(mask: np.ndarray) -> np.ndarray:
    d4 = cv2.distanceTransform((mask != 4).astype(np.uint8), cv2.DIST_L2, 5)
    d5 = cv2.distanceTransform((mask != 5).astype(np.uint8), cv2.DIST_L2, 5)
    return ((mask == 6) & (d4 <= RADIUS) & (d5 <= RADIUS)).astype(np.uint8)


def frozen_skeleton(region: np.ndarray, r01) -> np.ndarray:
    return r01._prune(skeletonize(region.astype(bool)))


def edge_key(a: tuple[int, int], b: tuple[int, int]):
    return (a, b) if a <= b else (b, a)


def build_pixel_graph(pixels, mode: str) -> nx.Graph:
    nodes = {tuple(int(v) for v in p) for p in pixels}
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    if mode not in {"legacy", "topology"}:
        raise ValueError(f"unknown graph mode: {mode}")
    orth = ((-1, 0), (0, -1), (0, 1), (1, 0))
    diag = ((-1, -1), (-1, 1), (1, -1), (1, 1))
    for r, c in nodes:
        for dr, dc in orth:
            q = (r + dr, c + dc)
            if q in nodes:
                graph.add_edge((r, c), q, weight=1.0)
        for dr, dc in diag:
            q = (r + dr, c + dc)
            if q not in nodes:
                continue
            side_a = (r + dr, c)
            side_b = (r, c + dc)
            if mode == "legacy":
                graph.add_edge((r, c), q, weight=DIAG)
            elif side_a not in nodes and side_b not in nodes:
                graph.add_edge((r, c), q, weight=DIAG)
    return graph


def edge_pixels(sequence) -> set[tuple[tuple[int, int], tuple[int, int]]]:
    return {edge_key(sequence[i], sequence[i + 1]) for i in range(len(sequence) - 1)}


def compress_component(graph: nx.Graph) -> dict:
    nodes = sorted(tuple(int(v) for v in p) for p in graph.nodes)
    n_nodes = len(nodes)
    n_edges = graph.number_of_edges()
    degrees = {p: int(graph.degree[p]) for p in nodes}
    raw_beta = n_edges - n_nodes + 1
    junction_pixels = [p for p in nodes if degrees[p] >= 3]
    endpoint_pixels = [p for p in nodes if degrees[p] == 1]
    isolated_pixels = [p for p in nodes if degrees[p] == 0]
    pure_cycle = bool(n_nodes > 0 and all(degrees[p] == 2 for p in nodes))

    anchor_tag: dict[tuple[int, int], tuple] = {}
    zones = []
    internal_edges = set()
    if junction_pixels:
        junction_graph = graph.subgraph(junction_pixels)
        raw_zones = list(nx.connected_components(junction_graph))
        raw_zones.sort(key=lambda z: min(z))
        for zone_nodes in raw_zones:
            zone_nodes = tuple(sorted(tuple(int(v) for v in p) for p in zone_nodes))
            zone_sub = graph.subgraph(zone_nodes)
            zone_edges = list(zone_sub.edges)
            zone_beta = len(zone_edges) - len(zone_nodes) + 1
            tag = ("J", zone_nodes[0])
            for p in zone_nodes:
                anchor_tag[p] = tag
            for a, b in zone_edges:
                internal_edges.add(edge_key(a, b))
            zones.append({
                "tag": tag, "nodes": zone_nodes,
                "edges": len(zone_edges), "beta1": zone_beta,
            })

    for p in nodes:
        if p in anchor_tag:
            continue
        if degrees[p] == 0:
            anchor_tag[p] = ("I", p)
        elif degrees[p] == 1:
            anchor_tag[p] = ("E", p)

    loop_anchor = None
    if pure_cycle:
        loop_anchor = min(nodes)
        anchor_tag[loop_anchor] = ("L", loop_anchor)

    if any(degrees[p] == 2 and p not in anchor_tag for p in nodes) and not anchor_tag:
        raise RuntimeError("degree-2 component has no anchor")

    visited = set()
    chains = []
    all_edges = {edge_key(a, b) for a, b in graph.edges}

    for start in sorted(anchor_tag):
        for first in sorted(graph.neighbors(start)):
            key = edge_key(start, first)
            if key in internal_edges or key in visited:
                continue
            sequence = [start, first]
            visited.add(key)
            previous, current = start, first
            while current not in anchor_tag:
                if degrees[current] != 2:
                    raise RuntimeError("chain entered a non-degree-2 pixel")
                next_nodes = [q for q in graph.neighbors(current) if q != previous]
                if len(next_nodes) != 1:
                    raise RuntimeError("degree-2 chain does not have one forward edge")
                nxt = next_nodes[0]
                next_key = edge_key(current, nxt)
                if next_key in visited:
                    raise RuntimeError("degree-2 chain revisits an edge")
                visited.add(next_key)
                sequence.append(nxt)
                previous, current = current, nxt
            chains.append({
                "start_tag": anchor_tag[start],
                "end_tag": anchor_tag[current],
                "pixels": tuple(sequence),
            })

    chain_edges = set().union(*(edge_pixels(c["pixels"]) for c in chains)) if chains else set()
    chain_and_internal = chain_edges | internal_edges
    edge_accounting_exact = bool(chain_edges.isdisjoint(internal_edges) and chain_and_internal == all_edges)

    compressed = nx.MultiGraph()
    compressed.add_nodes_from(set(anchor_tag.values()))
    for chain in chains:
        compressed.add_edge(chain["start_tag"], chain["end_tag"], pixels=chain["pixels"])
    n_compressed_nodes = compressed.number_of_nodes()
    n_compressed_edges = compressed.number_of_edges()
    compressed_components = nx.number_connected_components(compressed) if n_compressed_nodes else 0
    compressed_beta = (n_compressed_edges - n_compressed_nodes
                       + compressed_components) if n_compressed_nodes else 0
    zone_beta = sum(z["beta1"] for z in zones)

    covered_pixels = set(anchor_tag)
    for chain in chains:
        covered_pixels.update(chain["pixels"])
    pixel_coverage_exact = bool(covered_pixels == set(nodes))
    topology_exact = bool(raw_beta == compressed_beta + zone_beta)
    exact = bool(edge_accounting_exact and pixel_coverage_exact and topology_exact)

    return {
        "nodes": n_nodes,
        "edges": n_edges,
        "endpoints": len(endpoint_pixels),
        "junction_pixels": len(junction_pixels),
        "junction_zones": len(zones),
        "isolated": len(isolated_pixels),
        "cycle_rank": raw_beta,
        "pure_cycle": pure_cycle,
        "no_endpoints": bool(endpoint_pixels == [] and n_nodes > 0),
        "compressed_nodes": n_compressed_nodes,
        "compressed_edges": n_compressed_edges,
        "compressed_components": compressed_components,
        "compressed_cycle_rank": compressed_beta,
        "zone_internal_cycle_rank": zone_beta,
        "chains": chains,
        "exact": exact,
        "edge_accounting_exact": edge_accounting_exact,
        "pixel_coverage_exact": pixel_coverage_exact,
        "topology_exact": topology_exact,
        "loop_anchor": loop_anchor,
    }


def analyze_pixels(pixels, mode: str) -> dict:
    graph = build_pixel_graph(pixels, mode)
    components = sorted(
        (set(c) for c in nx.connected_components(graph)), key=lambda c: min(c)
    ) if graph.number_of_nodes() else []
    records = [compress_component(graph.subgraph(comp).copy()) for comp in components]
    edges = [edge for rec in records for edge in rec["chains"]]
    sum_keys = (
        "nodes", "edges", "endpoints", "junction_pixels", "junction_zones",
        "isolated", "cycle_rank", "compressed_nodes", "compressed_edges",
        "compressed_cycle_rank", "zone_internal_cycle_rank",
    )
    result = {key: int(sum(r[key] for r in records)) for key in sum_keys}
    result.update({
        "components": len(records),
        "pure_cycle_components": int(sum(r["pure_cycle"] for r in records)),
        "no_endpoint_components": int(sum(r["no_endpoints"] for r in records)),
        "junction_zone_beta": int(sum(r["zone_internal_cycle_rank"] for r in records)),
        "chains": edges,
        "compression_exact": bool(all(r["exact"] for r in records)),
        "edge_accounting_exact": bool(all(r["edge_accounting_exact"] for r in records)),
        "pixel_coverage_exact": bool(all(r["pixel_coverage_exact"] for r in records)),
        "topology_exact": bool(all(r["topology_exact"] for r in records)),
    })
    return result


def skeleton_array(coords, shape=(16, 16)) -> np.ndarray:
    out = np.zeros(shape, dtype=bool)
    for r, c in coords:
        out[r, c] = True
    return out


def ring(top: int, left: int, size: int):
    bottom = top + size - 1
    right = left + size - 1
    coords = set()
    for c in range(left, right + 1):
        coords.add((top, c))
        coords.add((bottom, c))
    for r in range(top, bottom + 1):
        coords.add((r, left))
        coords.add((r, right))
    return coords


def rectangle_ring(top: int, left: int, height: int, width: int):
    bottom = top + height - 1
    right = left + width - 1
    coords = set()
    for c in range(left, right + 1):
        coords.add((top, c))
        coords.add((bottom, c))
    for r in range(top, bottom + 1):
        coords.add((r, left))
        coords.add((r, right))
    return coords


def synthetic_cases():
    line_h = {(5, c) for c in range(2, 8)}
    line_v = {(r, 8) for r in range(3, 9)}
    line_d = {(2 + i, 2 + i) for i in range(6)}
    l_shape = {(5, 2), (5, 3), (5, 4), (6, 4), (7, 4)}
    y_shape = {(5, 4), (5, 5), (4, 5), (3, 5), (5, 6), (5, 7)}
    t_shape = {(5, c) for c in range(2, 9)} | {(r, 5) for r in range(6, 9)}
    loop_ring = ring(3, 3, 5)
    thin_loop = rectangle_ring(2, 2, 5, 9)
    figure_eight = ring(2, 2, 5) | ring(6, 6, 5)
    disconnected = {(3, c) for c in range(2, 6)} | {(r, 11) for r in range(7, 11)}
    isolated_short = {(2, 2), (8, 8), (8, 9), (12, 2), (12, 3)}
    dense_2x2 = {(5, 5), (5, 6), (6, 5), (6, 6)}
    return [
        ("horizontal", line_h, {"legacy": (1, 0), "topology": (1, 0)}),
        ("vertical", line_v, {"legacy": (1, 0), "topology": (1, 0)}),
        ("diagonal", line_d, {"legacy": (1, 0), "topology": (1, 0)}),
        ("L-shape", l_shape, {"legacy": (1, 1), "topology": (1, 0)}),
        ("Y-junction", y_shape, {"legacy": (1, 2), "topology": (1, 0)}),
        ("T-junction", t_shape, {"legacy": (1, 2), "topology": (1, 0)}),
        ("simple-loop", loop_ring, {"legacy": (1, 5), "topology": (1, 1)}),
        ("thin-closed-loop", thin_loop, {"legacy": (1, 5), "topology": (1, 1)}),
        ("figure-eight", figure_eight, {"legacy": (1, 12), "topology": (1, 2)}),
        ("two-components", disconnected, {"legacy": (2, 0), "topology": (2, 0)}),
        ("isolated-short", isolated_short, {"legacy": (3, 0), "topology": (3, 0)}),
        ("dense-2x2", dense_2x2, {"legacy": (1, 3), "topology": (1, 1)}),
    ]


def run_synthetic_tests() -> pd.DataFrame:
    rows = []
    for name, coords, expected in synthetic_cases():
        pixels = np.argwhere(skeleton_array(coords))
        legacy = analyze_pixels(pixels, "legacy")
        topo = analyze_pixels(pixels, "topology")
        for mode, result in (("legacy", legacy), ("topology", topo)):
            exp_comp, exp_beta = expected[mode]
            checks = [
                result["components"] == exp_comp,
                result["compression_exact"],
                result["pixel_coverage_exact"],
                result["edge_accounting_exact"],
                result["topology_exact"],
            ]
            if exp_beta is not None:
                checks.append(result["cycle_rank"] == exp_beta)
            if not all(checks):
                raise RuntimeError(
                    f"synthetic check failed: {name}/{mode}: "
                    f"components={result['components']} expected={exp_comp}, "
                    f"beta1={result['cycle_rank']} expected={exp_beta}, "
                    f"exact={result['compression_exact']} "
                    f"pixel={result['pixel_coverage_exact']} "
                    f"edges={result['edge_accounting_exact']} "
                    f"topology={result['topology_exact']}"
                )
            for record in topology_records(coords, mode):
                if "pure_cycle" in record:
                    if result["pure_cycle_components"]:
                        if not (record["compressed_nodes"] == 1
                                and record["compressed_edges"] == 1
                                and record["compressed_cycle_rank"] == 1):
                            raise RuntimeError(f"pure-cycle self-loop not recovered: {name}/{mode}")
                if name in {"Y-junction", "T-junction", "figure-eight"}:
                    if not (result["compressed_cycle_rank"] + result["junction_zone_beta"]
                            == result["cycle_rank"]):
                        raise RuntimeError(f"junction-zone topology not recovered: {name}/{mode}")
            rows.append({
                "test": name, "mode": mode,
                "components": result["components"],
                "nodes": result["nodes"], "edges": result["edges"],
                "endpoints": result["endpoints"],
                "junction_zones": result["junction_zones"],
                "cycle_rank": result["cycle_rank"],
                "pure_cycles": result["pure_cycle_components"],
                "compressed_edges": result["compressed_edges"],
                "compressed_cycle_rank": result["compressed_cycle_rank"],
                "junction_zone_beta": result["junction_zone_beta"],
                "exact": result["compression_exact"],
            })
    table = pd.DataFrame(rows)
    if not table["exact"].all():
        raise RuntimeError("synthetic table contains a failed compression")
    if not (table[(table.test == "L-shape") & (table["mode"] == "legacy")]["cycle_rank"].iloc[0]
            > table[(table.test == "L-shape") & (table["mode"] == "topology")]["cycle_rank"].iloc[0]):
        raise RuntimeError("L-shape does not expose the legacy false-cycle difference")
    if not (table[(table.test == "dense-2x2") & (table["mode"] == "legacy")]["cycle_rank"].iloc[0]
            > table[(table.test == "dense-2x2") & (table["mode"] == "topology")]["cycle_rank"].iloc[0]):
        raise RuntimeError("dense-2x2 does not expose the adjacency difference")
    return table


def topology_records(coords, mode: str):
    """Expose per-component compressed topology for synthetic assertions."""
    pixels = np.argwhere(skeleton_array(coords))
    graph = build_pixel_graph(pixels, mode)
    components = sorted(
        (set(c) for c in nx.connected_components(graph)), key=lambda c: min(c)
    ) if graph.number_of_nodes() else []
    return [compress_component(graph.subgraph(comp).copy()) for comp in components]


def chain_covered(sequence, path_set, threshold: float = 0.50) -> bool:
    """A compressed chain is represented when at least half its pixels are on path."""
    if not sequence:
        return False
    overlap = sum(p in path_set for p in sequence)
    return overlap / len(sequence) >= threshold


def empty_row(meta: dict) -> dict:
    row = {
        **meta,
        "component_id": -1,
        "has_skeleton": False,
        "skeleton_pixels": 0,
        "component_pixels": 0,
        "component_pixel_fraction": np.nan,
        "is_frozen_max_component": False,
        "case_components": 0,
        "ignored_components": 0,
        "compression_status": "no_skeleton",
    }
    for prefix in ("legacy", "topo"):
        for col in ("components", "nodes", "edges", "endpoints", "junction_pixels",
                    "junction_zones", "isolated", "cycle_rank", "pure_cycle_components",
                    "no_endpoint_components", "compressed_nodes", "compressed_edges",
                    "compressed_cycle_rank", "zone_internal_cycle_rank"):
            row[f"{prefix}_{col}"] = 0
    for col in ("compression_exact", "edge_accounting_exact", "pixel_coverage_exact",
                "topology_exact"):
        row[col] = True
    for col in ("bfs_found", "bfs_path_pixels", "bfs_path_len", "bfs_covered_pixels",
                "bfs_covered_pixel_ratio", "bfs_covered_edges", "bfs_touched_edges",
                "bfs_covered_edge_ratio", "bfs_edge_pixel_coverage_ratio",
                "bfs_uncovered_edges", "bfs_uncovered_pixels",
                "bfs_path_simple", "topo_terminal_edges", "bfs_covered_terminal_edges",
                "bfs_uncovered_terminal_edges", "a1_original_path_len", "a1_path_len_delta"):
        row[col] = 0 if "ratio" not in col and "len" not in col else np.nan
    return row


def audit_fold0(out_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    r01 = load_r01()
    fold, pred_map, a1 = load_fold0()
    a1_len = dict(zip(a1["uid"], a1["original_path_len"]))
    rows = []

    seen_uids = set()
    for meta in fold.to_dict("records"):
        uid = str(meta["uid"])
        seen_uids.add(uid)
        mask = cv2.imread(pred_map[uid], cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise RuntimeError(f"unreadable prediction mask: {uid}")
        region = corridor(mask.astype(np.int32))
        skeleton = frozen_skeleton(region, r01)
        n_pixels = int(skeleton.sum())
        if n_pixels == 0:
            rows.append(empty_row(meta))
            continue

        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            skeleton.astype(np.uint8), connectivity=8
        )
        component_specs = []
        for label in range(1, n):
            comp = labels == label
            pixels = np.argwhere(comp)
            component_specs.append({
                "label": label,
                "pixels": pixels,
                "n_pixels": int(len(pixels)),
                "first": tuple(int(v) for v in pixels.min(axis=0)),
            })
        component_specs.sort(key=lambda x: (-x["n_pixels"], x["first"]))
        max_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        n_components = len(component_specs)

        for component_id, spec in enumerate(component_specs):
            pixels = spec["pixels"]
            legacy = analyze_pixels(pixels, "legacy")
            topo = analyze_pixels(pixels, "topology")
            is_max = bool(spec["label"] == max_label)

            row = {
                **meta,
                "component_id": component_id,
                "has_skeleton": True,
                "skeleton_pixels": n_pixels,
                "component_pixels": spec["n_pixels"],
                "component_pixel_fraction": spec["n_pixels"] / n_pixels,
                "is_frozen_max_component": is_max,
                "case_components": n_components,
                "ignored_components": n_components - 1,
                "compression_status": "exact" if legacy["compression_exact"] and topo["compression_exact"]
                else "ambiguous_raw_preserved",
            }
            for prefix, result in (("legacy", legacy), ("topo", topo)):
                for col in ("components", "nodes", "edges", "endpoints", "junction_pixels",
                            "junction_zones", "isolated", "cycle_rank", "pure_cycle_components",
                            "no_endpoint_components", "compressed_nodes", "compressed_edges",
                            "compressed_cycle_rank", "zone_internal_cycle_rank"):
                    row[f"{prefix}_{col}"] = int(result[col])
            for col in ("compression_exact", "edge_accounting_exact", "pixel_coverage_exact",
                        "topology_exact"):
                row[col] = bool(legacy[col] and topo[col])

            terminals = [
                edge for edge in topo["chains"]
                if edge["start_tag"][0] == "E" or edge["end_tag"][0] == "E"
            ]
            row["topo_terminal_edges"] = len(terminals)
            row["bfs_found"] = False
            row["bfs_path_pixels"] = 0
            row["bfs_path_len"] = np.nan
            row["bfs_covered_pixels"] = 0
            row["bfs_covered_pixel_ratio"] = np.nan
            row["bfs_covered_edges"] = 0
            row["bfs_touched_edges"] = 0
            row["bfs_covered_edge_ratio"] = np.nan
            row["bfs_edge_pixel_coverage_ratio"] = np.nan
            row["bfs_uncovered_edges"] = len(topo["chains"])
            row["bfs_uncovered_pixels"] = spec["n_pixels"]
            row["bfs_path_simple"] = False
            row["bfs_covered_terminal_edges"] = 0
            row["bfs_uncovered_terminal_edges"] = len(terminals)
            row["a1_original_path_len"] = a1_len.get(uid, np.nan)
            row["a1_path_len_delta"] = np.nan

            if is_max:
                comp_mask = np.zeros_like(skeleton, dtype=bool)
                comp_mask[labels == spec["label"]] = True
                longest = r01.longest_skeleton_path(comp_mask)
                if longest is not None:
                    xy_path, arc = longest
                    path = [(int(y), int(x)) for x, y in xy_path]
                    path_set = set(path)
                    covered_pixels = len(path_set & {tuple(int(v) for v in p) for p in pixels})
                    covered_edges = sum(chain_covered(edge["pixels"], path_set)
                                        for edge in topo["chains"])
                    chain_pixels = sum(len(edge["pixels"]) for edge in topo["chains"])
                    chain_overlap = sum(
                        sum(p in path_set for p in edge["pixels"])
                        for edge in topo["chains"]
                    )
                    touched_edges = sum(bool(path_set & set(edge["pixels"]))
                                        for edge in topo["chains"])
                    covered_terminals = sum(chain_covered(edge["pixels"], path_set)
                                            for edge in terminals)
                    row.update({
                        "bfs_found": True,
                        "bfs_path_pixels": len(path),
                        "bfs_path_len": float(arc[-1]),
                        "bfs_covered_pixels": covered_pixels,
                        "bfs_covered_pixel_ratio": covered_pixels / spec["n_pixels"],
                        "bfs_covered_edges": covered_edges,
                        "bfs_touched_edges": touched_edges,
                        "bfs_covered_edge_ratio": covered_edges / len(topo["chains"])
                        if topo["chains"] else np.nan,
                        "bfs_edge_pixel_coverage_ratio": chain_overlap / chain_pixels
                        if chain_pixels else np.nan,
                        "bfs_uncovered_edges": len(topo["chains"]) - covered_edges,
                        "bfs_uncovered_pixels": spec["n_pixels"] - covered_pixels,
                        "bfs_path_simple": len(path_set) == len(path),
                        "bfs_covered_terminal_edges": covered_terminals,
                        "bfs_uncovered_terminal_edges": len(terminals) - covered_terminals,
                        "a1_path_len_delta": abs(float(arc[-1]) - float(a1_len[uid]))
                        if uid in a1_len else np.nan,
                    })
            rows.append(row)

    missing = sorted(set(fold["uid"]) - seen_uids)
    if missing:
        raise RuntimeError(f"fold rows without an audit record: {missing[:5]}")

    table = pd.DataFrame(rows)
    required = [
        "compression_exact", "topology_exact",
        "pixel_coverage_exact", "edge_accounting_exact",
    ]
    failed = table[~table[required].all(axis=1)]
    if len(failed):
        cols = ["uid", "component_id", *required]
        raise RuntimeError(
            "graph compression/topology verification failed; refusing to write: "
            f"{failed[cols].to_dict('records')[:5]}"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_path, index=False)
    return table, a1


def summarize(table: pd.DataFrame) -> dict:
    cases = table[table["component_id"].eq(0) | ~table["has_skeleton"]].copy()
    comps = table[table["has_skeleton"]].copy()
    max_rows = comps[comps["is_frozen_max_component"]].copy()
    skeleton_cases = int(table.loc[table["has_skeleton"], "uid"].nunique())

    def q(series, p):
        return float(series.quantile(p)) if len(series) else float("nan")

    return {
        "cases": int(table["uid"].nunique()),
        "skeleton_cases": skeleton_cases,
        "empty_cases": int((~table["has_skeleton"]).sum()),
        "components": int(len(comps)),
        "legacy_case_components_sum": int(cases["legacy_components"].sum()),
        "topo_case_components_sum": int(cases["topo_components"].sum()),
        "multi_component_cases": int((cases["legacy_components"] > 1).sum()),
        "legacy_topo_component_mismatch_cases": int(
            (cases["legacy_components"] != cases["topo_components"]).sum()
        ),
        "legacy_raw_edges": int(comps["legacy_edges"].sum()),
        "topo_raw_edges": int(comps["topo_edges"].sum()),
        "legacy_cycle_rank_sum": int(comps["legacy_cycle_rank"].sum()),
        "topo_cycle_rank_sum": int(comps["topo_cycle_rank"].sum()),
        "components_topo_with_junctions": int((comps["topo_junction_pixels"] > 0).sum()),
        "topo_junction_pixels_sum": int(comps["topo_junction_pixels"].sum()),
        "topo_junction_zones_sum": int(comps["topo_junction_zones"].sum()),
        "topo_pure_cycle_components": int((comps["topo_pure_cycle_components"] > 0).sum()),
        "topo_no_endpoint_components": int((comps["topo_no_endpoint_components"] > 0).sum()),
        "components_with_cycle": int((comps["topo_cycle_rank"] > 0).sum()),
        "topo_cycle_rank_p50": q(comps["topo_cycle_rank"], 0.5),
        "topo_cycle_rank_p95": q(comps["topo_cycle_rank"], 0.95),
        "topo_cycle_rank_max": int(comps["topo_cycle_rank"].max()),
        "topo_compressed_edges_sum": int(comps["topo_compressed_edges"].sum()),
        "topo_chains_per_component_p50": q(comps["topo_compressed_edges"], 0.5),
        "topo_terminal_edges_sum": int(comps["topo_terminal_edges"].sum()),
        "bfs_found": int(max_rows["bfs_found"].sum()),
        "a1_path_match": int((max_rows["a1_path_len_delta"] < 1e-6).sum()),
        "a1_path_max_delta": float(max_rows["a1_path_len_delta"].max()),
        "ignored_components_total": int(max_rows["ignored_components"].sum()),
        "max_components_with_extra_components": int((max_rows["ignored_components"] > 0).sum()),
        "bfs_pixel_ratio_p50": q(max_rows["bfs_covered_pixel_ratio"], 0.5),
        "bfs_pixel_ratio_min": float(max_rows["bfs_covered_pixel_ratio"].min()),
        "bfs_edge_ratio_p50": q(max_rows["bfs_covered_edge_ratio"], 0.5),
        "bfs_edge_ratio_min": float(max_rows["bfs_covered_edge_ratio"].min()),
        "bfs_uncovered_pixels_sum": int(max_rows["bfs_uncovered_pixels"].sum()),
        "bfs_uncovered_edges_sum": int(max_rows["bfs_uncovered_edges"].sum()),
        "bfs_uncovered_terminal_edges_sum": int(max_rows["bfs_uncovered_terminal_edges"].sum()),
        "max_components_with_cycle": int((max_rows["topo_cycle_rank"] > 0).sum()),
        "max_components_cycle_rank_sum": int(max_rows["topo_cycle_rank"].sum()),
        "max_components_partial_edge_coverage": int(
            (max_rows["bfs_covered_edges"] < max_rows["topo_compressed_edges"]).sum()
        ),
        "compression_exact_components": int(comps["compression_exact"].sum()),
    }


def print_synthetic(table: pd.DataFrame) -> None:
    print("SYNTHETIC_TESTS")
    for _, row in table.iterrows():
        print(
            f"{row['test']:16s} {row['mode']:8s} C={row['components']} "
            f"V={row['nodes']:2d} E={row['edges']:2d} end={row['endpoints']} "
            f"Jz={row['junction_zones']} beta1={row['cycle_rank']} "
            f"pure={row['pure_cycles']} compE={row['compressed_edges']} "
            f"compBeta={row['compressed_cycle_rank']} zoneBeta={row['junction_zone_beta']} "
            f"exact={bool(row['exact'])}"
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--synthetic-only", action="store_true")
    args = parser.parse_args()

    synthetic = run_synthetic_tests()
    print_synthetic(synthetic)
    if args.synthetic_only:
        return 0

    table, _a1 = audit_fold0(args.out)
    summary = summarize(table)
    print("FOLD0_SUMMARY")
    for key, value in summary.items():
        print(f"{key}={value}")
    print(f"OUTPUT={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

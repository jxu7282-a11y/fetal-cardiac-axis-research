#!/usr/bin/env python3
"""P2-A1a: ordered Level-1 paths, cycle identity, and verified junction
crossings on the frozen Phase-1 / P2-A0 compressed graph.

This is a structural prototype only.  It does not read prediction masks, GT,
or clinician angles, and it does not select a global main path.
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import math
from dataclasses import dataclass, field
from pathlib import Path
import sys

import networkx as nx
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
P1_PATH = ROOT / "scripts/card_axis_skeleton_graph_reconstruction_p1.py"
P0_PATH = ROOT / "scripts/card_axis_skeleton_path_segments_p2a0.py"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def axial_angle(a: np.ndarray, b: np.ndarray) -> float:
    """Undirected axial angle in [0, 90] degrees."""
    da = math.degrees(math.atan2(float(a[1]), float(a[0])))
    db = math.degrees(math.atan2(float(b[1]), float(b[0])))
    return abs((da - db + 90.0) % 180.0 - 90.0)


def outward_tangent(sequence, node: tuple, window: int = 8) -> tuple[np.ndarray | None, tuple]:
    """Tangent pointing away from ``node``, plus the window used to fit it."""
    anchor = node[1]
    ordered = tuple(sequence if tuple(sequence[0]) == anchor else reversed(sequence))
    if tuple(ordered[0]) != anchor or len(ordered) < 2:
        return None, ()
    fit = ordered[:min(window + 1, len(ordered))]
    a = np.asarray(fit[0], dtype=float)
    b = np.asarray(fit[-1], dtype=float)
    vector = a - b
    norm = float(np.linalg.norm(vector))
    if norm <= 0:
        return None, fit
    return vector / norm, fit


def polyline_length(sequence) -> float:
    if len(sequence) < 2:
        return 0.0
    points = np.asarray(sequence, dtype=float)
    return float(np.hypot(*np.diff(points, axis=0).T).sum())


def segment_pixel_edges(sequence) -> frozenset:
    return frozenset(tuple(sorted((tuple(a), tuple(b))))
                     for a, b in zip(sequence[:-1], sequence[1:]))


@dataclass(frozen=True)
class SegmentPort:
    segment_id: int
    side: str
    node: tuple
    pixel: tuple
    tangent: np.ndarray | None
    tangent_pixels: tuple


@dataclass
class JunctionCrossing:
    junction_id: tuple
    entry: SegmentPort
    exit: SegmentPort
    internal_pixels: tuple
    internal_pixel_edges: frozenset
    forward_angle_deg: float | None
    reverse_angle_deg: float | None
    alternatives: int
    zone_ambiguous: bool

    @property
    def ports(self) -> tuple[int, int]:
        return self.entry.segment_id, self.exit.segment_id


@dataclass
class CycleIdentity:
    cycle_id: int
    junction_id: tuple
    segment_ids: tuple[int, ...]
    pixel_edges: frozenset
    status: str
    uniqueness: str


@dataclass
class PathChain:
    chain_id: int
    start_port: SegmentPort
    end_port: SegmentPort
    segment_ids: tuple[int, ...]
    crossing_ids: tuple[int, ...]
    pixels: tuple
    length: float
    continuation_rationale: str


@dataclass
class OrderedHierarchy:
    component_id: int
    base: object
    zone_nodes: dict[tuple, tuple]
    ports: list[SegmentPort]
    crossings: list[JunctionCrossing]
    cycles: list[CycleIdentity]
    chains: list[PathChain]
    cycle_rank: int


def segment_by_id(hierarchy) -> dict[int, object]:
    return {segment.edge_id: segment for segment in hierarchy.segments}


def port_tangent(segment, side: str) -> tuple[np.ndarray | None, tuple]:
    sequence = segment.pixels if side == "u" else tuple(reversed(segment.pixels))
    return outward_tangent(sequence, segment.u if side == "u" else segment.v)


def make_port(segment, side: str) -> SegmentPort:
    node = segment.u if side == "u" else segment.v
    tangent, fit = port_tangent(segment, side)
    sequence = segment.pixels if side == "u" else tuple(reversed(segment.pixels))
    return SegmentPort(segment.edge_id, side, node, tuple(sequence[0]), tangent, tuple(fit))


def zone_map(pixel_graph: nx.Graph, nodes: set) -> dict[tuple, tuple]:
    junction_pixels = {node for node in nodes if pixel_graph.degree[node] >= 3}
    zones = sorted((tuple(sorted(zone)) for zone in
                    nx.connected_components(pixel_graph.subgraph(junction_pixels))),
                   key=lambda zone: zone[0])
    return {("J", zone[0]): zone for zone in zones}


def ports_at(hierarchy, junction_id: tuple) -> list[SegmentPort]:
    """All segment ends incident to one compressed junction.

    A self-loop contributes two ends even when both tags equal the same J tag.
    """
    ports: list[SegmentPort] = []
    for segment in hierarchy.segments:
        touches_u = segment.u == junction_id
        touches_v = segment.v == junction_id
        if touches_u:
            ports.append(make_port(segment, "u"))
        if touches_v:
            ports.append(make_port(segment, "v"))
    return sorted(ports, key=lambda p: (p.segment_id, p.side, p.pixel))


def enumerate_crossings(hierarchy, zones: dict[tuple, tuple], pixel_graph: nx.Graph):
    """Enumerate zone-port pairs and verify an internal pixel path.

    A crossing is emitted only when both endpoint pixels and an actual
    junction-zone pixel path are connected.  No straight line is synthesized.
    """
    crossings: list[JunctionCrossing] = []
    for junction_id, zone_nodes in sorted(zones.items()):
        ports = ports_at(hierarchy, junction_id)
        loop_ids = {segment.edge_id for segment in hierarchy.segments
                    if segment.u == segment.v == junction_id}
        zone_graph = pixel_graph.subgraph(set(zone_nodes)).copy()
        for entry, exit_ in itertools.combinations(ports, 2):
            # Self-loops carry cycle identity, not an open through-transition.
            if entry.segment_id in loop_ids or exit_.segment_id in loop_ids:
                continue
            if entry.segment_id == exit_.segment_id and entry.side == exit_.side:
                continue
            if not (entry.pixel in zone_graph and exit_.pixel in zone_graph):
                continue
            if not nx.has_path(zone_graph, entry.pixel, exit_.pixel):
                continue
            paths = list(nx.all_simple_paths(
                zone_graph, entry.pixel, exit_.pixel,
                cutoff=len(zone_nodes) + 1))
            if not paths:
                continue
            for internal in paths:
                internal = tuple(tuple(int(v) for v in p) for p in internal)
                angle = (axial_angle(entry.tangent, exit_.tangent)
                         if entry.tangent is not None and exit_.tangent is not None
                         else None)
                crossings.append(JunctionCrossing(
                    junction_id=junction_id, entry=entry, exit=exit_,
                    internal_pixels=internal,
                    internal_pixel_edges=segment_pixel_edges(internal),
                    forward_angle_deg=angle, reverse_angle_deg=angle,
                    alternatives=len(paths), zone_ambiguous=len(zone_nodes) > 1))
    crossings.sort(key=lambda c: (c.junction_id, c.ports, c.internal_pixels))
    return crossings


def transition_candidates(crossings: list[JunctionCrossing]) -> list[JunctionCrossing]:
    """Deterministic representative for each unordered segment-end pair.

    All internal pixel paths remain available in the full crossing inventory;
    the representative carries their count in ``alternatives``.
    """
    groups: dict[tuple, list[JunctionCrossing]] = {}
    for crossing in crossings:
        key = crossing.junction_id, tuple(sorted((crossing.ports,)))
        groups.setdefault(key, []).append(crossing)
    selected = []
    for key in sorted(groups):
        group = sorted(groups[key], key=lambda c: (
            c.forward_angle_deg if c.forward_angle_deg is not None else 999.0,
            c.internal_pixels))
        chosen = group[0]
        chosen.alternatives = len({c.internal_pixels for c in group})
        selected.append(chosen)
    return selected


def build_chains(hierarchy, crossings: list[JunctionCrossing]) -> list[PathChain]:
    """Ordered open chains with segment-level uniqueness.

    Each segment has at most one chain home.  At a junction, the best mutual
    axial continuation forms an open chain; all other verified pairs remain in
    the separate crossing inventory.  A self-loop is cycle-only and never an
    open-chain substitute.
    """
    by_id = segment_by_id(hierarchy)
    loop_ids = {s.edge_id for s in hierarchy.segments if s.u == s.v}
    incident: dict[tuple[int, str], list[JunctionCrossing]] = {}
    for crossing in crossings:
        incident.setdefault((crossing.entry.segment_id, crossing.entry.side), []).append(crossing)
        incident.setdefault((crossing.exit.segment_id, crossing.exit.side), []).append(crossing)

    def peer(crossing, end):
        return ((crossing.exit.segment_id, crossing.exit.side)
                if (crossing.entry.segment_id, crossing.entry.side) == end
                else (crossing.entry.segment_id, crossing.entry.side))

    ranked = {}
    for end, options in incident.items():
        ranked[end] = sorted(
            options,
            key=lambda c: (c.forward_angle_deg if c.forward_angle_deg is not None else 999.0,
                           -(by_id[c.entry.segment_id].length + by_id[c.exit.segment_id].length),
                           c.ports, c.internal_pixels))
    linked: dict[tuple[int, str], JunctionCrossing] = {}
    for end in sorted(ranked):
        if end[0] in loop_ids:
            continue
        options = [c for c in ranked[end]
                   if c.entry.segment_id not in loop_ids and c.exit.segment_id not in loop_ids]
        if not options:
            continue
        chosen = options[0]
        other = peer(chosen, end)
        back = ranked.get(other, [])
        if back and peer(back[0], other) == end:
            linked[end] = chosen

    # Each connected group of mutual links is a maximal transition component.
    # A simple path group becomes one open chain.  A selection cycle is not an
    # open path; its edges remain represented by the base segments and the
    # crossing inventory, and it is never converted into a fake open chain.
    adj: dict[tuple[int, str], set[tuple[int, str]]] = {}
    for end, crossing in linked.items():
        nxt = peer(crossing, end)
        adj.setdefault(end, set()).add(nxt)
        adj.setdefault(nxt, set()).add(end)
    groups = []
    seen_nodes = set()
    for node in sorted(adj):
        if node in seen_nodes:
            continue
        stack = [node]
        group = set()
        while stack:
            cur = stack.pop()
            if cur in group:
                continue
            group.add(cur)
            stack.extend(adj[cur] - group)
        seen_nodes |= group
        groups.append(group)
    chains: list[PathChain] = []
    owned_segments: set[int] = set()
    for group in sorted(groups, key=lambda g: sorted(g)):
        group_edges = {end: linked[end] for end in group if end in linked
                       and peer(linked[end], end) in group}
        degrees = {end: len(adj.get(end, set()) & group) for end in group}
        # A group with all degree 2 is a closed selection cycle.
        if all(degree == 2 for degree in degrees.values()):
            continue
        endpoints = sorted(end for end in group if degrees.get(end, 0) < 2)
        if not endpoints:
            continue
        start = endpoints[0]
        current = start
        sequence_segments: list[int] = []
        sequence_crossings: list[JunctionCrossing] = []
        material: list[tuple] = []
        used = set()
        while current in group_edges and current not in used:
            used.add(current)
            crossing = group_edges[current]
            nxt = peer(crossing, current)
            if nxt in used:
                break
            entry_id = current[0]
            exit_id = nxt[0]
            if entry_id in loop_ids or exit_id in loop_ids:
                break
            if entry_id not in sequence_segments:
                sequence_segments.append(entry_id)
            if exit_id not in sequence_segments:
                sequence_segments.append(exit_id)
            sequence_crossings.append(crossing)
            entry_px = by_id[entry_id].pixels
            exit_px = by_id[exit_id].pixels
            internal = tuple(crossing.internal_pixels)
            if not material:
                material = list(entry_px if current == (crossing.entry.segment_id, crossing.entry.side)
                                else exit_px)
            internal_use = (internal if internal[0] in (material[0], material[-1])
                            else tuple(reversed(internal)))
            if internal_use[0] == material[-1]:
                material += list(internal_use[1:])
            elif internal_use[0] == material[0]:
                material = material[::-1] + list(internal_use[1:])
            else:
                break
            next_px = list(exit_px if current[0] == entry_id else entry_px)
            if next_px[-1] == material[-1]:
                next_px.reverse()
            elif next_px[0] != material[-1]:
                break
            material += next_px[1:]
            current = nxt
        if not sequence_segments or len(set(sequence_segments)) != len(sequence_segments):
            continue
        if any(edge_id in owned_segments for edge_id in sequence_segments):
            continue
        owned_segments.update(sequence_segments)
        start_segment = by_id[sequence_segments[0]]
        end_segment = by_id[sequence_segments[-1]]
        chains.append(PathChain(
            chain_id=-1, start_port=make_port(start_segment, "u"),
            end_port=make_port(end_segment, "v"),
            segment_ids=tuple(sequence_segments),
            crossing_ids=tuple(crossings.index(c) for c in sequence_crossings),
            pixels=tuple(material), length=polyline_length(material),
            continuation_rationale="mutual_best_verified_crossing"))

    for segment in hierarchy.segments:
        if segment.edge_id in owned_segments or segment.edge_id in loop_ids:
            continue
        chains.append(PathChain(
            chain_id=-1, start_port=make_port(segment, "u"),
            end_port=make_port(segment, "v"),
            segment_ids=(segment.edge_id,), crossing_ids=(),
            pixels=tuple(segment.pixels), length=segment.length,
            continuation_rationale="isolated_base_segment"))
    chains.sort(key=lambda chain: (chain.continuation_rationale, chain.segment_ids,
                                   chain.start_port.pixel))
    for index, chain in enumerate(chains):
        chain.chain_id = index
    return chains

def provisional_cycles(hierarchy, zones: dict[tuple, tuple]) -> list[CycleIdentity]:
    """Cycle identity without deleting or cutting any compressed edge.

    A self-loop is one identity.  For a non-self-loop, that edge is subdivided
    by a fresh vertex before biconnected-component search, so the candidate
    edge itself cannot appear as a bridge.  Blocks with beta1 > 1 remain cycle
    blocks and are explicitly marked non-unique instead of being decomposed by
    an arbitrary rule.
    """
    by_id = segment_by_id(hierarchy)
    compressed = hierarchy.compressed
    found: list[CycleIdentity] = []
    for segment in sorted(hierarchy.segments, key=lambda s: s.edge_id):
        if segment.u == segment.v:
            found.append(CycleIdentity(
                -1, segment.u, (segment.edge_id,),
                segment_pixel_edges(segment.pixels), "self_loop",
                "unique_segment_label"))
            continue
        work = nx.Graph()
        for u, v, key in compressed.edges(keys=True):
            if key != segment.edge_id:
                work.add_edge(u, v, edge_id=key)
        split = ("S", segment.edge_id)
        work.add_edge(segment.u, split, edge_id=segment.edge_id)
        work.add_edge(split, segment.v, edge_id=segment.edge_id)
        if not nx.has_path(work, segment.u, segment.v):
            continue
        blocks = [set(block) for block in nx.biconnected_components(work)
                  if segment.u in block and segment.v in block]
        if not blocks:
            continue
        block = min(blocks, key=lambda nodes: (len(nodes), sorted(nodes)))
        segment_ids = set()
        for u, v, data in work.subgraph(block).edges(data=True):
            segment_ids.add(data["edge_id"])
        segment_ids = tuple(sorted(segment_ids))
        beta = len(segment_ids) - len(block) + 1
        status = "simple_cycle" if beta == 1 else "cycle_block"
        uniqueness = ("unique_segment_set" if beta == 1
                      else "block_has_multiple_cycles_non_unique")
        pixel_edges = frozenset().union(
            *(segment_pixel_edges(by_id[edge_id].pixels) for edge_id in segment_ids))
        found.append(CycleIdentity(
            -1, segment.u, segment_ids, pixel_edges, status, uniqueness))
    unique: dict[tuple, CycleIdentity] = {}
    for cycle in found:
        identity = (cycle.junction_id, cycle.segment_ids, cycle.status)
        if identity not in unique:
            unique[identity] = cycle
    ordered = sorted(unique.values(), key=lambda c: (c.junction_id, c.segment_ids))
    for index, cycle in enumerate(ordered):
        cycle.cycle_id = index
    return ordered


def build_order_hierarchy(p1, p0, component_id: int, graph: nx.Graph) -> OrderedHierarchy:
    base, record = p0.compress_to_segments(p1, component_id, graph.copy())
    nodes = {tuple(int(v) for v in p) for p in graph.nodes}
    zones = zone_map(graph, nodes)
    ports = []
    for segment in base.segments:
        if segment.u in zones:
            ports.append(make_port(segment, "u"))
        if segment.v in zones:
            ports.append(make_port(segment, "v"))
    crossings = enumerate_crossings(base, zones, graph)
    transitions = transition_candidates(crossings)
    cycles = provisional_cycles(base, zones)
    chains = build_chains(base, transitions)
    return OrderedHierarchy(
        component_id=component_id, base=base, zone_nodes=zones, ports=ports,
        crossings=transitions, cycles=cycles, chains=chains,
        cycle_rank=record["cycle_rank"])


def hierarchy_signature(hierarchies: list[OrderedHierarchy]) -> tuple:
    out = []
    for hierarchy in hierarchies:
        segment_sig = sorted(min(tuple(segment.pixels), tuple(reversed(segment.pixels)))
                             for segment in hierarchy.base.segments)
        crossing_sig = sorted((
            crossing.junction_id, crossing.ports,
            min(tuple(crossing.internal_pixels), tuple(reversed(crossing.internal_pixels))),
            round(crossing.forward_angle_deg, 8)
            if crossing.forward_angle_deg is not None else None,
        ) for crossing in hierarchy.crossings)
        cycle_sig = sorted((cycle.junction_id, cycle.segment_ids, cycle.status,
                             cycle.uniqueness) for cycle in hierarchy.cycles)
        chain_sig = sorted((chain.segment_ids, chain.crossing_ids,
                            min(tuple(chain.pixels), tuple(reversed(chain.pixels))))
                           for chain in hierarchy.chains)
        out.append((tuple(sorted(hierarchy.base.original_nodes)), tuple(segment_sig),
                    tuple(crossing_sig), tuple(cycle_sig), tuple(chain_sig)))
    return tuple(sorted(out, key=lambda item: item[0]))


def hierarchies_from_graph(p1, p0, graph: nx.Graph) -> list[OrderedHierarchy]:
    components = sorted((set(c) for c in nx.connected_components(graph)), key=min)
    return [build_order_hierarchy(p1, p0, index, graph.subgraph(nodes).copy())
            for index, nodes in enumerate(components)]


def lossless(hierarchy: OrderedHierarchy) -> bool:
    segment_edges = set()
    for segment in hierarchy.base.segments:
        segment_edges |= set(segment_pixel_edges(segment.pixels))
    if segment_edges | set(hierarchy.base.zone_internal_edges) != hierarchy.base.original_pixel_edges:
        return False
    if segment_edges & set(hierarchy.base.zone_internal_edges):
        return False
    for chain in hierarchy.chains:
        if len(chain.segment_ids) != len(set(chain.segment_ids)):
            return False
        if any(tuple(sorted((a, b))) not in hierarchy.base.original_pixel_edges
               for a, b in zip(chain.pixels[:-1], chain.pixels[1:])):
            return False
        for edge_id in chain.segment_ids:
            if edge_id not in {segment.edge_id for segment in hierarchy.base.segments}:
                return False
        for crossing_id in chain.crossing_ids:
            crossing = hierarchy.crossings[crossing_id]
            if crossing.entry.segment_id not in chain.segment_ids or crossing.exit.segment_id not in chain.segment_ids:
                return False
    # Every original segment remains available either in a chain or as a
    # cycle-only segment.  Chains may overlap only through base edges, but no
    # base segment is silently dropped.
    chain_ids = {edge_id for chain in hierarchy.chains for edge_id in chain.segment_ids}
    loop_ids = {segment.edge_id for segment in hierarchy.base.segments if segment.u == segment.v}
    return chain_ids | loop_ids == {segment.edge_id for segment in hierarchy.base.segments}


def run_synthetic_tests(p1, p0) -> pd.DataFrame:
    cases = {name: coords for name, coords, _, _ in p0.synthetic_cases()}
    cases["L10_two_adjacent_junctions"] = (
        {(12, c) for c in range(3, 21)}
        | {(r, 7) for r in range(7, 12)}
        | {(r, 15) for r in range(13, 18)})
    cases["L11_two_cycles_with_bridge"] = (
        {(4, c) for c in range(5, 10)} | {(8, c) for c in range(5, 10)}
        | {(r, 5) for r in range(4, 9)} | {(r, 9) for r in range(4, 9)}
        | {(9, 9), (9, 10), (9, 11), (9, 12)}
        | {(10, c) for c in range(12, 16)} | {(14, c) for c in range(12, 16)}
        | {(r, 12) for r in range(10, 15)} | {(r, 15) for r in range(10, 15)})
    rows = []
    for name, coords in cases.items():
        graph = p1.build_pixel_graph(np.argwhere(p0.skeleton_array(coords)), "topology")
        reverse = p1.build_pixel_graph(
            np.argwhere(p0.skeleton_array(coords))[::-1], "topology")
        hierarchies = hierarchies_from_graph(p1, p0, graph)
        reversed_hierarchies = hierarchies_from_graph(p1, p0, reverse)
        checks = {
            "lossless": all(lossless(h) for h in hierarchies),
            "order_invariant": hierarchy_signature(hierarchies) == hierarchy_signature(reversed_hierarchies),
            "segments_retained": all(
                len({edge_id for chain in h.chains for edge_id in chain.segment_ids}
                    | {segment.edge_id for segment in h.base.segments if segment.u == segment.v})
                == len(h.base.segments) for h in hierarchies),
        }
        if name == "L1_line_short_side_branch":
            checks["main_chain_crosses_junction"] = any(
                {1, 2} <= set(chain.segment_ids) for h in hierarchies for chain in h.chains)
            checks["main_chain_19px"] = any(
                abs(chain.length - 19.0) < 1e-6 for h in hierarchies for chain in h.chains)
        if name == "L4_multilevel_branching":
            checks["crosses_two_junctions"] = any(
                {5, 6} <= set(chain.segment_ids) for h in hierarchies for chain in h.chains)
            checks["main_chain_13px"] = any(
                abs(chain.length - 13.0) < 1e-6 for h in hierarchies for chain in h.chains)
        if name == "L6_figure_eight":
            checks["two_cycle_identities"] = any(len(h.cycles) == 2 for h in hierarchies)
            checks["shared_junction_retained"] = any(
                len(h.cycles) == 2 and len({c.junction_id for c in h.cycles}) == 1
                for h in hierarchies)
            checks["no_open_chain_through_loop"] = all(
                not any(segment_id in {s.edge_id for s in h.base.segments if s.u == s.v}
                        for chain in h.chains for segment_id in chain.segment_ids)
                for h in hierarchies)
        if name == "L9_dense_junction_zone":
            checks["crossing_internal_pixels"] = all(
                set(crossing.internal_pixels) <= set(h.zone_nodes[crossing.junction_id])
                for h in hierarchies for crossing in h.crossings)
            checks["crossing_connects_ports"] = all(
                crossing.internal_pixels[0] in (crossing.entry.pixel, crossing.exit.pixel)
                and crossing.internal_pixels[-1] in (crossing.entry.pixel, crossing.exit.pixel)
                for h in hierarchies for crossing in h.crossings)
            checks["multi_internal_paths"] = max(
                (c.alternatives for h in hierarchies for c in h.crossings), default=0) >= 2
        if name in {"L2_asymmetric_Y", "L3_symmetric_Y"}:
            checks["turn_hypotheses"] = any(
                len({round(c.forward_angle_deg, 6) for c in h.crossings
                     if c.forward_angle_deg is not None}) >= 2 for h in hierarchies)
        if name == "L7_pure_cycle":
            checks["pure_cycle_identity"] = any(len(h.cycles) >= 1 for h in hierarchies)
            checks["no_fabricated_endpoint"] = all(
                not any(port.node[0] == "E" for port in h.ports) for h in hierarchies)
        if name == "L8_two_components":
            checks["independent_components"] = len(hierarchies) == 2
            checks["no_cross_component_chain"] = all(
                all(all(edge_id in {s.edge_id for s in h.base.segments}
                        for edge_id in chain.segment_ids) for chain in h.chains)
                for h in hierarchies)
        if name == "L11_two_cycles_with_bridge":
            checks["two_cycle_identities"] = any(len(h.cycles) == 2 for h in hierarchies)
            checks["cycles_remain_separate"] = all(
                len({c.junction_id for c in h.cycles}) == len(h.cycles)
                for h in hierarchies if len(h.cycles) == 2)
        checks["cycle_rank_preserved"] = all(
            h.cycle_rank == h.base.original_beta for h in hierarchies)
        checks["chain_pixels_are_original_edges"] = all(
            all(tuple(sorted((a, b))) in h.base.original_pixel_edges
                for chain in h.chains for a, b in zip(chain.pixels[:-1], chain.pixels[1:]))
            for h in hierarchies)
        if not all(checks.values()):
            raise RuntimeError(f"synthetic assertion failed: {name}: {checks}")
        rows.append({
            "test": name,
            "components": len(hierarchies),
            "segments": sum(len(h.base.segments) for h in hierarchies),
            "zones": sum(len(h.zone_nodes) for h in hierarchies),
            "crossings": sum(len(h.crossings) for h in hierarchies),
            "chains": sum(len(h.chains) for h in hierarchies),
            "cycles": sum(len(h.cycles) for h in hierarchies),
            "longest_chain": max((chain.length for h in hierarchies for chain in h.chains), default=0.0),
            "lossless": checks["lossless"],
            "order_invariant": checks["order_invariant"],
        })
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true", default=True)
    parser.parse_args()
    p1 = load_module("p1_frozen_a1a", P1_PATH)
    p0 = load_module("p0_frozen_a1a", P0_PATH)
    table = run_synthetic_tests(p1, p0)
    print("P2A1A_SYNTHETIC_TESTS")
    print(table.to_string(index=False))
    if not table[["lossless", "order_invariant"]].all().all():
        raise RuntimeError("synthetic structure checks failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

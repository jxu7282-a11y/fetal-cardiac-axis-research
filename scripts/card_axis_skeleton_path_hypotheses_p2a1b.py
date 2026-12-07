#!/usr/bin/env python3
"""P2-A1b: complete skeleton path hypothesis generation.

Pre-registered structural definitions are frozen in this file before any
Fold-0 analysis.  The script generates candidates only: it does not score,
rank, select, or evaluate them against GT or clinician angles.

Complete open path
  Two distinct degree-1 endpoints in one connected component, joined by a
  simple compressed-segment path.  Every internal junction step uses a
  P2-A1a-verified JunctionCrossing; no compressed segment repeats.

Cycle candidate
  One P2-A1a CycleIdentity, kept as a cycle block.  A self-loop is a closed
  pixel route.  A larger cycle block is retained as a cyclic compression graph
  and is not artificially cut at an invented point.

Cycle-attached diagnostic
  An open path sharing at least one junction with a cycle identity.  It records
  the association but does not claim to traverse that cycle.

Incomplete diagnostic
  A component/local structure that lacks two distinct terminal endpoints or a
  verified transition.  It never enters the complete-open candidate set.
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import itertools
import math
from dataclasses import dataclass, field
from pathlib import Path
import sys

import cv2
import networkx as nx
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
P1_PATH = ROOT / "scripts/card_axis_skeleton_graph_reconstruction_p1.py"
P0_PATH = ROOT / "scripts/card_axis_skeleton_path_segments_p2a0.py"
P1A_PATH = ROOT / "scripts/card_axis_skeleton_path_segments_p2a1a.py"
OUT_CSV = ROOT / "local/skeleton_mid_next/p2a1b_candidate_level.csv"

# Engineering safety limits are fixed before Fold-0.  Reaching one marks the
# component enumeration_incomplete; it never silently returns a truncated set.
MAX_OPEN_PATHS_PER_COMPONENT = 50_000
MAX_CYCLE_CANDIDATES_PER_COMPONENT = 2_000
MAX_ENUMERATION_STEPS_PER_COMPONENT = 2_000_000

OPEN_COMPLETE = "complete_open_path"
CYCLE_BLOCK = "cycle_block_candidate"
CYCLE_ATTACHED = "cycle_attached_path"
INCOMPLETE = "incomplete_diagnostic"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def polyline_length(sequence) -> float:
    if len(sequence) < 2:
        return 0.0
    points = np.asarray(sequence, dtype=float)
    return float(np.hypot(*np.diff(points, axis=0).T).sum())


def undirected_key(sequence) -> tuple:
    sequence = tuple(sequence)
    reverse = tuple(reversed(sequence))
    return min(sequence, reverse)


def rotate_cycle(sequence) -> tuple:
    """Canonical rotation and direction for a closed edge sequence."""
    sequence = tuple(sequence)
    if not sequence:
        return ()
    rotations = [sequence[i:] + sequence[:i] for i in range(len(sequence))]
    reverse = tuple(reversed(sequence))
    rotations += [reverse[i:] + reverse[:i] for i in range(len(reverse))]
    return min(rotations)


@dataclass
class Candidate:
    uid: str
    component_id: int
    candidate_type: str
    completeness_status: str
    start_port: str
    end_port: str
    ordered_edge_ids: tuple[int, ...]
    transition_ids: tuple[int, ...]
    cycle_ids: tuple[int, ...]
    edge_count: int
    pixel_count: int
    arc_length_px: float
    junction_count: int
    component_edge_coverage: float
    component_pixel_coverage: float
    duplicate_edge: bool
    traverses_cycle: bool
    shares_cycle_junction: bool
    pixels: tuple = field(default=(), repr=False)
    endpoint_nodes: tuple = field(default=(), repr=False)
    cycle_segment_edges: frozenset = field(default=frozenset(), repr=False)
    incomplete_reason: str = ""
    start_entry_side: str = ""


@dataclass
class ComponentResult:
    candidates: list[Candidate]
    incomplete: list[Candidate]
    status: str
    enumeration_incomplete: bool
    reason: str
    endpoints: int
    segments: int
    zones: int
    cycles: int
    open_complete: int
    cycle_candidates: int
    attached_candidates: int
    max_pair_paths: int
    enumeration_steps: int


def segment_map(hierarchy) -> dict[int, object]:
    return {segment.edge_id: segment for segment in hierarchy.base.segments}


def port_id(port) -> str:
    return f"{port.segment_id}:{port.side}"


def end_peer(crossing, end: tuple[int, str]) -> tuple[int, str]:
    entry = (crossing.entry.segment_id, crossing.entry.side)
    if entry == end:
        return crossing.exit.segment_id, crossing.exit.side
    return entry


def build_successors(hierarchy) -> dict[tuple[int, str], list[tuple[int, tuple[int, str], int, object]]]:
    """Segment-end lattice induced only by verified P2-A1a crossings.

    From one segment end, the only allowed continuation is through a
    crossing's internal pixel path to the other segment end.  The list keeps
    every verified crossing, not merely the straightest one.
    """
    successors: dict[tuple[int, str], list[tuple[int, tuple[int, str], int, object]]] = collections.defaultdict(list)
    for crossing_id, crossing in enumerate(hierarchy.crossings):
        a = (crossing.entry.segment_id, crossing.entry.side)
        b = (crossing.exit.segment_id, crossing.exit.side)
        successors[a].append((crossing.exit.segment_id, b, crossing_id, crossing))
        successors[b].append((crossing.entry.segment_id, a, crossing_id, crossing))
    for key in successors:
        successors[key].sort(key=lambda item: (item[0], item[1], item[2]))
    return successors


def other_side(side: str) -> str:
    return "v" if side == "u" else "u"


def _crossing_peer(crossing, end):
    entry = (crossing.entry.segment_id, crossing.entry.side)
    if entry == end:
        return crossing.exit.segment_id, crossing.exit.side
    return entry


def materialize_path(hierarchy, segment_ids: tuple[int, ...], crossings: tuple[object, ...], start_side: str = "u"):
    """Rebuild pixels by walking segment/crossing/segment in path order.

    Each crossing's other end must equal the next segment's entry end.  This
    explicit check prevents a valid internal pixel path from being attached to
    the wrong (or repeated) segment.
    """
    by_id = segment_map(hierarchy)
    if not segment_ids:
        return None
    first_pixels = list(by_id[segment_ids[0]].pixels)
    if start_side == "u":
        pixels = first_pixels
        current_exit = (segment_ids[0], "v")
    else:
        pixels = first_pixels[::-1]
        current_exit = (segment_ids[0], "u")
    for index, crossing in enumerate(crossings):
        if index + 1 >= len(segment_ids):
            return None
        internal = list(crossing.internal_pixels)
        if internal[0] == pixels[-1]:
            oriented = internal
        elif internal[-1] == pixels[-1]:
            oriented = list(reversed(internal))
        else:
            return None
        peer_edge, peer_side = _crossing_peer(crossing, current_exit)
        if peer_edge != segment_ids[index + 1]:
            return None
        if tuple(oriented[-1]) != crossing.exit.pixel and tuple(oriented[-1]) != crossing.entry.pixel:
            return None
        pixels += oriented[1:]
        next_segment = by_id[peer_edge]
        next_pixels = list(next_segment.pixels)
        if peer_side == "u":
            if next_pixels[0] != pixels[-1]:
                return None
            pixels += next_pixels[1:]
            current_exit = (peer_edge, "v")
        else:
            if next_pixels[-1] != pixels[-1]:
                return None
            pixels += next_pixels[::-1][1:]
            current_exit = (peer_edge, "u")
    if current_exit[1] != "v" and current_exit[1] != "u":
        return None
    valid = all(tuple(sorted((a, b))) in hierarchy.base.original_pixel_edges
                for a, b in zip(pixels[:-1], pixels[1:]))
    return tuple(pixels) if valid else None

def simple_path_sequences(hierarchy):
    """Enumerate simple compressed-segment paths between all terminal pairs.

    Returns (path_records, stats, incomplete_reason).  A path record is
    (start_node, end_node, segment_ids, crossings, endpoint_ports).
    Statistics include the maximum number of verified paths for a single
    unordered terminal pair and the traversal-step count used.
    """
    by_id = segment_map(hierarchy)
    segments = hierarchy.base.segments
    endpoints = sorted(segment.edge_id for segment in segments
                       if segment.u[0] == "E" or segment.v[0] == "E")
    terminal_ends = []
    for edge_id in endpoints:
        segment = by_id[edge_id]
        if segment.u[0] == "E":
            terminal_ends.append((edge_id, "u"))
        if segment.v[0] == "E":
            terminal_ends.append((edge_id, "v"))
    terminal_ends = sorted(set(terminal_ends))
    if len(terminal_ends) < 2:
        return [], {"max_pair_paths": 0, "steps": 0}, "no_terminal_pair"

    successors = build_successors(hierarchy)
    # Convert from an entering segment end to a traversed segment.  A segment
    # is entered at one side and exits at the other.
    entered: dict[tuple[int, str], int] = {}
    for segment in segments:
        entered[(segment.edge_id, "u")] = segment.edge_id
        entered[(segment.edge_id, "v")] = segment.edge_id

    records = []
    pair_counts: dict[tuple[str, str], int] = collections.Counter()
    steps = 0
    stopped_reason = ""
    for start_port in terminal_ends:
        start_edge, start_side = start_port
        start_node = hierarchy.base.segments[start_edge].u if start_side == "u" else hierarchy.base.segments[start_edge].v
        # DFS over (segment, exit-end, used segment set, crossings).
        stack = [(start_edge, other_side(start_side), (start_edge,), (), start_node, start_side)]
        while stack:
            edge_id, exit_side, used, cross_seq, start_node, start_entry = stack.pop()
            steps += 1
            if steps > MAX_ENUMERATION_STEPS_PER_COMPONENT:
                stopped_reason = "step_limit"
                break
            exit_end = (edge_id, exit_side)
            out_options = successors.get(exit_end, [])
            if not out_options:
                # Without a crossing, this segment cannot continue to another
                # endpoint.  It may still be a terminal segment of length one.
                seg = by_id[edge_id]
                end_node = seg.u if exit_side == "u" else seg.v
                if end_node[0] == "E" and end_node != start_node:
                    pair = tuple(sorted((str(exit_end), str(start_port))))
                    pair_counts[tuple(sorted((start_node, end_node)))] += 1
                    records.append((start_node, end_node, used, cross_seq,
                                    (start_port, exit_end), start_entry))
                    if len(records) > MAX_OPEN_PATHS_PER_COMPONENT:
                        stopped_reason = "candidate_limit"
                        break
                continue
            for next_edge, next_end, crossing_id, crossing in out_options:
                if next_edge in used:
                    continue
                # The crossing must be incident to the current exit end and the
                # next segment must be entered through the other side of the
                # crossing.  This is guaranteed by build_successors.
                next_exit_side = other_side(next_end[1])
                stack.append((next_edge, next_exit_side, used + (next_edge,),
                              cross_seq + (crossing_id,), start_node, start_entry))
        if stopped_reason:
            break
    # Keep one orientation per unordered terminal pair and edge sequence, but
    # never collapse genuinely different edge orders or alternate transitions.
    unique = []
    keys = set()
    for record in records:
        start_node, end_node, segment_ids, cross_ids, ports, _entry_side = record
        canonical_ids = undirected_key(segment_ids)
        canonical_cross = undirected_key(cross_ids)
        key = (min(start_node, end_node), max(start_node, end_node),
               canonical_ids, canonical_cross)
        if key in keys:
            continue
        keys.add(key)
        unique.append(record)
    max_pair = max(pair_counts.values(), default=0)
    return unique, {"max_pair_paths": max_pair, "steps": steps}, stopped_reason


def candidate_metrics(hierarchy, segment_ids, pixels, cycle_ids=(), traverses_cycle=False):
    segments = segment_map(hierarchy)
    total_edges = len(hierarchy.base.segments)
    total_pixels = len({p for segment in hierarchy.base.segments for p in segment.pixels})
    covered_edges = len(set(segment_ids))
    covered_pixels = {p for edge_id in segment_ids for p in segments[edge_id].pixels}
    return {
        "component_edge_coverage": covered_edges / max(total_edges, 1),
        "component_pixel_coverage": len(covered_pixels) / max(total_pixels, 1),
        "traverses_cycle": bool(traverses_cycle),
        "cycle_ids": tuple(cycle_ids),
    }


def cycle_attachments(hierarchy, segment_ids):
    ids = set(segment_ids)
    shared = []
    touched_cycle = False
    for cycle in hierarchy.cycles:
        if any(edge_id in ids for edge_id in cycle.segment_ids):
            touched_cycle = True
        junction_nodes = {port.node for port in hierarchy.ports
                          if port.segment_id in ids}
        if cycle.junction_id in junction_nodes:
            shared.append(cycle.cycle_id)
    return touched_cycle, tuple(sorted(set(shared)))


def endpoint_node(hierarchy, edge_id: int, side: str):
    segment = segment_map(hierarchy)[edge_id]
    return segment.u if side == "u" else segment.v


def emit_open_candidate(uid, hierarchy, record):
    start_node, end_node, segment_ids, crossing_ids, ports, start_side = record
    by_id = segment_map(hierarchy)
    if len(set(segment_ids)) != len(segment_ids):
        return None
    crossings = tuple(hierarchy.crossings[cid] for cid in crossing_ids)
    pixels = materialize_path(hierarchy, segment_ids, crossings, start_side)
    if pixels is None:
        return None
    traverses, shared = cycle_attachments(hierarchy, segment_ids)
    metrics = candidate_metrics(hierarchy, segment_ids, pixels)
    start_port, end_port = ports
    if str(start_port) > str(end_port):
        start_port, end_port = end_port, start_port
        segment_ids = tuple(reversed(segment_ids))
        crossing_ids = tuple(reversed(crossing_ids))
        pixels = tuple(reversed(pixels))
    return Candidate(
        uid=uid, component_id=hierarchy.component_id,
        candidate_type=OPEN_COMPLETE, completeness_status="complete",
        start_port=str(start_port), end_port=str(end_port),
        ordered_edge_ids=tuple(segment_ids), transition_ids=tuple(crossing_ids),
        cycle_ids=metrics["cycle_ids"], edge_count=len(set(segment_ids)),
        pixel_count=len(set(pixels)), arc_length_px=polyline_length(pixels),
        junction_count=len(set(crossing_ids)),
        component_edge_coverage=metrics["component_edge_coverage"],
        component_pixel_coverage=metrics["component_pixel_coverage"],
        duplicate_edge=False, traverses_cycle=traverses,
        shares_cycle_junction=bool(shared), pixels=pixels,
        endpoint_nodes=(start_node, end_node), start_entry_side=start_side,
    )


def emit_cycle_candidate(uid, hierarchy, cycle):
    by_id = segment_map(hierarchy)
    pixels = []
    for edge_id in cycle.segment_ids:
        pixels.extend(by_id[edge_id].pixels)
    ordered_edges = list(cycle.segment_ids)
    traverses, shared = True, tuple([cycle.cycle_id])
    return Candidate(
        uid=uid, component_id=hierarchy.component_id,
        candidate_type=CYCLE_BLOCK, completeness_status=cycle.status,
        start_port="", end_port="",
        ordered_edge_ids=tuple(ordered_edges), transition_ids=(),
        cycle_ids=(cycle.cycle_id,), edge_count=len(set(ordered_edges)),
        pixel_count=len(set(pixels)), arc_length_px=sum(by_id[e].length for e in ordered_edges),
        junction_count=1, component_edge_coverage=len(set(ordered_edges)) / max(len(hierarchy.base.segments), 1),
        component_pixel_coverage=len(set(pixels)) / max(len({p for s in hierarchy.base.segments for p in s.pixels}), 1),
        duplicate_edge=len(ordered_edges) != len(set(ordered_edges)),
        traverses_cycle=True, shares_cycle_junction=bool(shared),
        pixels=tuple(pixels), cycle_segment_edges=cycle.pixel_edges,
    )


def emit_incomplete_candidate(uid, hierarchy, reason, edge_ids=(), junction_id=None):
    by_id = segment_map(hierarchy)
    edge_ids = tuple(edge_ids)
    pixels = tuple(p for edge_id in edge_ids for p in by_id[edge_id].pixels)
    return Candidate(
        uid=uid, component_id=hierarchy.component_id,
        candidate_type=INCOMPLETE,
        completeness_status="incomplete_" + reason,
        start_port="", end_port="", ordered_edge_ids=edge_ids,
        transition_ids=(), cycle_ids=(),
        edge_count=len(set(edge_ids)), pixel_count=len(set(pixels)),
        arc_length_px=polyline_length(pixels), junction_count=0,
        component_edge_coverage=len(set(edge_ids)) / max(len(hierarchy.base.segments), 1),
        component_pixel_coverage=len(set(pixels)) / max(len({p for s in hierarchy.base.segments for p in s.pixels}), 1),
        duplicate_edge=False, traverses_cycle=False,
        shares_cycle_junction=junction_id is not None,
        pixels=pixels, incomplete_reason=reason,
    )


def dedupe_candidates(candidates):
    """Structural deduplication of open and cyclic candidates separately."""
    out = []
    seen = set()
    for candidate in candidates:
        if candidate.candidate_type == OPEN_COMPLETE:
            key = (candidate.candidate_type, candidate.component_id,
                   undirected_key(candidate.ordered_edge_ids),
                   undirected_key(candidate.transition_ids))
        elif candidate.candidate_type == CYCLE_BLOCK:
            key = (candidate.candidate_type, candidate.component_id,
                   rotate_cycle(candidate.ordered_edge_ids),
                   tuple(sorted(candidate.cycle_ids)))
        else:
            key = (candidate.candidate_type, candidate.component_id,
                   candidate.completeness_status, candidate.ordered_edge_ids)
        if key in seen:
            continue
        seen.add(key)
        out.append(candidate)
    return out


def component_candidates(uid: str, hierarchy) -> ComponentResult:
    records, stats, stopped = simple_path_sequences(hierarchy)
    raw = []
    for record in records:
        candidate = emit_open_candidate(uid, hierarchy, record)
        if candidate is not None:
            raw.append(candidate)
    open_candidates = [c for c in dedupe_candidates(raw) if c.candidate_type == OPEN_COMPLETE]
    cycles = [emit_cycle_candidate(uid, hierarchy, cycle) for cycle in hierarchy.cycles]
    # A complete endpoint-to-endpoint path remains complete even when it shares
    # a junction with a cycle.  The association is recorded in cycle_ids and
    # shares_cycle_junction; attached_candidates counts that subset.
    attached = [c for c in open_candidates if c.shares_cycle_junction]
    incomplete = []
    if not open_candidates and not cycles:
        if stats["max_pair_paths"] == 0:
            reason = "no_verified_terminal_pair_path"
        else:
            reason = "no_materializable_complete_path"
        incomplete.append(emit_incomplete_candidate(uid, hierarchy, reason))
    limit_reached = stopped in {"step_limit", "candidate_limit"}
    status = "enumeration_incomplete" if limit_reached else (
        "has_candidates" if (open_candidates or cycles) else "no_candidate")
    return ComponentResult(
        candidates=open_candidates + cycles,
        incomplete=incomplete, status=status,
        enumeration_incomplete=limit_reached, reason=stopped,
        endpoints=len([s for s in hierarchy.base.segments if s.u[0] == "E" or s.v[0] == "E"]),
        segments=len(hierarchy.base.segments), zones=len(hierarchy.zone_nodes),
        cycles=len(hierarchy.cycles), open_complete=len(open_candidates),
        cycle_candidates=len(cycles), attached_candidates=len(attached),
        max_pair_paths=stats["max_pair_paths"], enumeration_steps=stats["steps"],
    )


def validate_open_candidate(hierarchy, candidate: Candidate) -> bool:
    by_id = segment_map(hierarchy)
    ids = candidate.ordered_edge_ids
    if len(ids) != len(set(ids)):
        return False
    if candidate.transition_ids:
        if any(cid < 0 or cid >= len(hierarchy.crossings) for cid in candidate.transition_ids):
            return False
    pixels = candidate.pixels
    if not pixels or len(pixels) != len(set(pixels)):
        # Junction anchors can be revisited in a cycle block, but an open
        # simple path may not revisit a pixel.
        return False
    if any(tuple(sorted((a, b))) not in hierarchy.base.original_pixel_edges
           for a, b in zip(pixels[:-1], pixels[1:])):
        return False
    if candidate.endpoint_nodes:
        if candidate.endpoint_nodes[0][0] != "E" or candidate.endpoint_nodes[1][0] != "E":
            return False
        if candidate.endpoint_nodes[0] == candidate.endpoint_nodes[1]:
            return False
    if candidate.transition_ids:
        entry = (ids[0], candidate.start_entry_side or "u")
        for index, cid in enumerate(candidate.transition_ids):
            crossing = hierarchy.crossings[cid]
            peer = _crossing_peer(crossing, entry)
            if index + 1 >= len(ids) or peer[0] != ids[index + 1]:
                return False
            entry = (ids[index + 1], peer[1])
    return True


def synthetic_cases(p0):
    cases = {name: coords for name, coords, _, _ in p0.synthetic_cases()}
    cases["S1_short_endpoint_to_endpoint"] = {(10, c) for c in range(8, 11)}
    cases["S2_parallel_legal_paths"] = (
        {(5, c) for c in range(2, 13)}
        | {(r, 7) for r in range(2, 5)}
        | {(r, 7) for r in range(6, 9)})
    cases["S3_open_path_with_cycle"] = (
        {(12, c) for c in range(4, 18)}
        | {(7, c) for c in range(9, 13)} | {(11, c) for c in range(9, 13)}
        | {(r, 9) for r in range(7, 12)} | {(r, 12) for r in range(7, 12)}
        | {(11, 10), (11, 11)})
    return cases

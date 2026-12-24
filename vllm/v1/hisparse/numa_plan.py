#!/usr/bin/env python3
"""H4 read-only NUMA capacity planner (no allocation, no server mutation).

Produce one immutable global segment plan for all 8 TP ranks. The launcher must
create that plan ONCE before workers start; a worker must never recompute from
changing live MemFree. This module is a dry-run precursor, not integrated into
vLLM. Fail closed if the snapshot cannot budget both sockets independently.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

GIB = 1 << 30
MIB = 1 << 20
SEGMENT_BYTES = 256 * MIB
NODE_ROOT = Path('/sys/devices/system/node')


@dataclass(frozen=True)
class Node:
    node: int
    total: int
    free: int
    file_pages: int
    shmem: int
    dirty: int
    writeback: int
    reclaimable: int

    @property
    def estimated_reclaimable(self) -> int:
        clean_file = max(0, self.file_pages - self.shmem - self.dirty - self.writeback)
        return min(self.total, self.free + clean_file + self.reclaimable)


def live_nodes(root: Path = NODE_ROOT) -> tuple[dict[int, Node], dict[int, list[int]]]:
    nodes: dict[int, Node] = {}
    distances: dict[int, list[int]] = {}
    paths = sorted(root.glob('node[0-9]*'), key=lambda p: int(p.name[4:]))
    for path in paths:
        nid = int(path.name[4:])
        fields: dict[str, int] = {}
        for line in (path / 'meminfo').read_text().splitlines():
            match = re.match(r'Node\s+\d+\s+(\w+):\s+(\d+)\s+kB', line)
            if match:
                fields[match.group(1)] = int(match.group(2)) * 1024
        required = ('MemTotal', 'MemFree', 'FilePages', 'Shmem', 'Dirty', 'Writeback', 'SReclaimable')
        missing = set(required) - set(fields)
        if missing:
            raise ValueError(f'node {nid} missing meminfo keys: {sorted(missing)}')
        nodes[nid] = Node(nid, *(fields[k] for k in required))
        distances[nid] = [int(x) for x in (path / 'distance').read_text().split()]
    return nodes, distances


def socket_groups(nodes: dict[int, Node], distances: dict[int, list[int]]) -> tuple[tuple[int, ...], ...]:
    ids = sorted(nodes)
    if ids != list(range(8)):
        raise ValueError(f'H4 prototype requires 8 contiguous NUMA nodes: got {ids}')
    for n in ids:
        if len(distances.get(n, [])) != 8 or distances[n][n] != 10:
            raise ValueError(f'missing/asymmetric NUMA distance row for {n}')
    nonlocal_values = sorted({distances[a][b] for a in ids for b in ids if a != b})
    if len(nonlocal_values) != 2 or nonlocal_values[0] >= nonlocal_values[1]:
        raise ValueError(f'expected two off-node distance tiers, got {nonlocal_values}')
    intra, inter = nonlocal_values
    for a in ids:
        for b in ids:
            if distances[a][b] != distances[b][a]:
                raise ValueError(f'asymmetric NUMA distance between {a} and {b}')
    remaining = set(ids)
    groups = []
    while remaining:
        start = min(remaining)
        group = tuple(sorted([start] + [n for n in ids if n != start and distances[start][n] == intra]))
        if len(group) != 4 or not set(group) <= remaining:
            raise ValueError(f'socket group invalid for {start}: {group}')
        for a in group:
            for b in ids:
                expected = 10 if a == b else intra if b in group else inter
                if distances[a][b] != expected:
                    raise ValueError(f'invalid distance pattern: {a} -> {b}')
        remaining.difference_update(group)
        groups.append(group)
    if len(groups) != 2:
        raise ValueError(f'expected two sockets, got {groups}')
    return tuple(groups)


def plan(nodes: dict[int, Node], distances: dict[int, list[int]], homes: list[int],
         pool_bytes_per_rank: int, ple_bytes_total: int, global_reserve_bytes: int,
         *, segment_bytes: int = SEGMENT_BYTES, production: bool = False,
         node_floor_bytes: int = 0, worker_floor_bytes: int = 0) -> dict:
    if production:
        # PRODUCTION_V1 plans are consumed by serving workers. The capacity
        # snapshot that produced them must be current (launcher preflight,
        # immediately before workers start); load_rank_plan re-verifies live
        # topology and per-node budgets on every consumer.
        pass
    groups = socket_groups(nodes, distances)
    if segment_bytes <= 0 or segment_bytes % 4096:
        raise ValueError('segment size must be positive and 4K page aligned')
    if len(homes) != 8 or any(n not in nodes for n in homes):
        raise ValueError('exactly eight valid rank home nodes required')
    if pool_bytes_per_rank <= 0 or pool_bytes_per_rank % segment_bytes:
        raise ValueError('per-rank physical pool must be positive and segment aligned')
    if ple_bytes_total < 0 or global_reserve_bytes < 0:
        raise ValueError('negative PLE or reserve bytes')
    homes_by_node = {n: homes.count(n) for n in nodes}
    if any(sum(h in g for h in homes) != 4 for g in groups):
        raise ValueError('exactly four ranks per socket required')
    ple_per_rank = (ple_bytes_total + 7) // 8  # round UP to reserve capacity
    reserve_per_node = (global_reserve_bytes + 7) // 8
    node_info = {}
    capacities = {}
    for n in sorted(nodes):
        node = nodes[n]
        reserve = reserve_per_node + homes_by_node[n] * ple_per_rank
        # Pinned-pool capacity is budgeted against MemFree ONLY. The
        # host pool is ANON memory allocated under mbind(BIND, node)
        # policy: satisfying it beyond MemFree forces synchronous
        # direct-reclaim of that node's page cache, which races
        # the other workers' concurrent allocations and degrades
        # into a NUMA-policy OOM-kill (observed 12-23: an MTP:2 plan
        # budgeted ~249 GiB of estimated-reclaimable against 147-173
        # GiB actually free on four nodes; a worker was SIGKILLed
        # mid-allocation). Clean file cache is recorded in the plan
        # for observability, never budgeted.
        available = node.free
        # Per-node MemFree floor: node base (C2O_POOL_NODE_FLOOR_GIB)
        # plus a per-worker increment (C2O_POOL_WORKER_FLOOR_GIB x
        # homes_per_node). Measured 12-24 (boot 12 sampler): each
        # homed worker adds ~11 GiB of non-POOL, non-PLE overhead
        # (other /dev/shm ~5.2 GiB + anon + TTM/SVM/SCG structures);
        # pool-only nodes need ~2 GiB. Boot 11 (uniform 6 GiB) and
        # boot 12 (uniform 13 GiB) both OOM'd on two-worker nodes
        # because the uniform floor under-budgeted the per-worker
        # term. The PLE/engram shm (23.8 GiB on two-worker homes)
        # is already covered by the PLE reserve above. Default 0 = legacy budget.
        floor = node_floor_bytes + homes_by_node[n] * worker_floor_bytes
        raw_budget = max(0, available - reserve - floor)
        cap = raw_budget // segment_bytes
        capacities[n] = cap
        node_info[n] = {'mem_total_bytes': node.total, 'mem_free_bytes': node.free,
                        'estimated_reclaimable_bytes': node.estimated_reclaimable,
                        'ple_reserve_bytes': homes_by_node[n] * ple_per_rank,
                        'other_reserve_bytes': reserve_per_node,
                        'kv_capacity_segments': cap}
    segment_count = pool_bytes_per_rank // segment_bytes
    segments_by_rank = {r: [] for r in range(8)}
    assigned = {n: 0 for n in nodes}
    for group in groups:
        ranks = [r for r, h in enumerate(homes) if h in group]
        demand = segment_count * len(ranks)
        if sum(capacities[n] for n in group) < demand:
            raise ValueError(f'FAIL_CLOSED socket={group} capacity_segments={sum(capacities[n] for n in group)} demand_segments={demand} node_floor_GiB={node_floor_bytes >> 30} worker_floor_GiB={worker_floor_bytes >> 30} deficits_by_node={node_info}'
                             ' The pinned pool is budgeted against per-node MemFree minus '
                             'the node floor. Release page cache '
                             '(sync; echo 3 > /proc/sys/vm/drop_caches) or free node-local memory, then '
                             're-run the preflight so a fresh plan is generated.')
        # One immutable global assignment: spread each round across ranks.
        # The highest remaining budget wins; local rank home breaks equal ties.
        # All rank processes must load THIS plan, never recalculate it.
        for round_index in range(segment_count):
            # Rotate rank priority, otherwise the first rank repeatedly wins
            # the same tie-break node and the plan never exercises striping.
            ordered = ranks[round_index % len(ranks):] + ranks[:round_index % len(ranks)]
            for rank in ordered:
                eligible = [n for n in group if assigned[n] < capacities[n]]
                if not eligible:
                    raise ValueError(f'FAIL_CLOSED exhausted socket={group}')
                home = homes[rank]
                choice = max(eligible, key=lambda n: (capacities[n] - assigned[n], n == home, -n))
                segments_by_rank[rank].append(choice)
                assigned[choice] += 1
    for n, info in node_info.items():
        info['assigned_segments'] = assigned[n]
        info['remaining_segments'] = capacities[n] - assigned[n]
        assert assigned[n] <= capacities[n]
    assert all(len(v) == segment_count for v in segments_by_rank.values())
    assert sum(assigned.values()) == 8 * segment_count
    assert all(all(node in next(g for g in groups if homes[rank] in g)
                   for node in seq) for rank, seq in segments_by_rank.items())
    mode = 'PRODUCTION_V1' if production else 'DRY_RUN_ONLY'
    return {'schema': 'c2o-h4-numa-plan-dryrun-v1', 'mode': mode,
            'segment_bytes': segment_bytes, 'pool_bytes_per_rank': pool_bytes_per_rank,
            'ple_bytes_total': ple_bytes_total, 'global_reserve_bytes': global_reserve_bytes,
            'homes': homes, 'socket_groups': groups, 'nodes': node_info,
            'rank_segments': segments_by_rank}


def load_rank_plan(path: Path, rank: int, *, expected_pool_bytes: int,
                   expected_homes: list[int], expected_segment_bytes: int = SEGMENT_BYTES,
                   allow_dry_run: bool = False,
                   node_root: Path = NODE_ROOT) -> tuple[tuple[int, ...], str]:
    """Validate a single immutable global plan before a worker binds pages.

    DRY_RUN_ONLY plans are rejected by default. Tests may opt in explicitly;
    a production-enable format must be designed after capacity qualification.
    Returns (rank nodes, sha256 of exact plan bytes) for audit receipts.
    """
    import hashlib
    import os
    import stat

    p = Path(path)
    if not p.is_absolute() or p.is_symlink():
        raise ValueError('plan path must be absolute and not a symlink')
    meta = p.stat()
    if not stat.S_ISREG(meta.st_mode) or not 0 < meta.st_size < 5 * MIB:
        raise ValueError('plan must be a regular, bounded nonempty file')
    raw = p.read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict) or data.get('schema') != 'c2o-h4-numa-plan-dryrun-v1':
        raise ValueError('unknown H4 plan schema')
    mode = data.get('mode')
    if mode == 'DRY_RUN_ONLY':
        if not allow_dry_run:
            raise ValueError('H4 dry-run plan cannot be consumed by production workers')
    elif mode != 'PRODUCTION_V1':
        raise ValueError(f'unknown H4 plan mode: {mode!r}')
    if type(rank) is not int or rank not in range(8):
        raise ValueError('rank must be integer 0..7')
    if type(expected_pool_bytes) is not int or expected_pool_bytes <= 0:
        raise ValueError('invalid expected pool size')
    # Capacity contract: the plan pool is segment-aligned and must COVER the
    # rank's actual need. Exact equality is not required — the launcher plan
    # is a GiB-granular capacity budget; the runtime need is block-derived
    # and slightly smaller. The runtime allocates the full plan pool and
    # slices its needed bytes.
    pool = data.get('pool_bytes_per_rank')
    if not isinstance(pool, int) or pool % expected_segment_bytes or pool < expected_pool_bytes:
        raise ValueError(
            f'rank physical pool below launcher plan: need {expected_pool_bytes} '
            f'({expected_pool_bytes / 2 ** 30:.4f} GiB) > plan {pool!r} '
            f'({pool / 2 ** 30:.4f} GiB if int, else invalid)')
    if data.get('segment_bytes') != expected_segment_bytes:
        raise ValueError('H4 segment size differs from expected')
    if data.get('homes') != expected_homes:
        raise ValueError('rank home-node mapping changed since plan creation')
    live, distances = live_nodes(node_root)
    groups = socket_groups(live, distances)
    if data.get('socket_groups') != [list(g) for g in groups]:
        raise ValueError('socket topology changed since plan creation')
    segments = data.get('rank_segments')
    infos = data.get('nodes')
    if not isinstance(segments, dict) or set(segments) != {str(r) for r in range(8)}:
        raise ValueError('plan must contain exactly eight rank schedules')
    if not isinstance(infos, dict) or set(infos) != {str(n) for n in live}:
        raise ValueError('plan must contain exactly the live node budgets')
    counts = {n: 0 for n in live}
    expected_count = pool // expected_segment_bytes
    for r in range(8):
        seq = segments[str(r)]
        if not isinstance(seq, list) or len(seq) != expected_count:
            raise ValueError(f'invalid rank {r} segment count')
        home = expected_homes[r]
        socket = next(g for g in groups if home in g)
        for n in seq:
            if type(n) is not int or n not in socket:
                raise ValueError(f'rank {r} segment escapes its CPU socket')
            counts[n] += 1
    for n, actual in counts.items():
        info = infos[str(n)]
        if not isinstance(info, dict) or any(type(info.get(k)) is not int for k in
                                             ('assigned_segments', 'kv_capacity_segments')):
            raise ValueError(f'node {n} budget invalid')
        if (info['assigned_segments'] != actual or actual > info['kv_capacity_segments']
                or info['kv_capacity_segments'] < 0):
            raise ValueError(f'node {n} assignment exceeds or disagrees with budget')
    return tuple(segments[str(rank)]), hashlib.sha256(raw).hexdigest()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rank-home-nodes', required=True,
                   help='comma-separated live rank->NUMA node mapping; never inferred from ordinals')
    p.add_argument('--pool-gib-per-rank', type=int, required=True)
    p.add_argument('--ple-gib-total', type=float, required=True)
    p.add_argument('--reserve-gib-total', type=float, required=True)
    p.add_argument('--out', type=Path, help='write JSON only on a feasible plan')
    p.add_argument('--production', action='store_true',
                   help='mark the plan PRODUCTION_V1 (consumable by serving workers)')
    args = p.parse_args()
    homes = [int(x) for x in args.rank_home_nodes.split(',')]
    nodes, distances = live_nodes()
    result = plan(nodes, distances, homes, args.pool_gib_per_rank * GIB,
                  int(args.ple_gib_total * GIB + 0.999),
                  int(args.reserve_gib_total * GIB + 0.999),
                  production=args.production)
    report = {'schema': result['schema'], 'mode': result['mode'],
              'socket_groups': result['socket_groups'], 'nodes': result['nodes'],
              'rank_segment_counts': {r: len(v) for r, v in result['rank_segments'].items()},
              'total_segments': sum(len(v) for v in result['rank_segments'].values())}
    print(json.dumps(report, indent=2))
    if args.out:
        # Refuse overwrites: a stale plan must never be mistaken for this snapshot.
        # The caller must choose a unique receipt name for every preflight.
        with args.out.open('x') as f:
            f.write(json.dumps(result, indent=2) + '\n')
        print(f'PLAN_WRITTEN={args.out}')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError) as e:
        print(f'PLAN_REJECTED: {e}', file=sys.stderr)
        sys.exit(2)

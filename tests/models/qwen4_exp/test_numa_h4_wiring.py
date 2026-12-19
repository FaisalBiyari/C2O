#!/usr/bin/env python3
"""H4 wiring tests: PRODUCTION_V1 plan mode + small real bound-pool roundtrip.

Runs on a host with 8 real NUMA nodes (x86_64 Linux). The allocator roundtrip
binds a few MiB on real nodes — no GPU registration in this file (the live
C1 boot with a real plan is the registration gate).
"""
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


SP = HERE / "../../../vllm/v1/hisparse"
m_plan = load_module('h4_plan_w', SP / "numa_plan.py")
m_alloc = load_module('h4_alloc_w', SP / "numa_allocator.py")

HOMES = [3, 3, 2, 2, 7, 7, 6, 6]
MiB = 1 << 20
GIB = 1 << 30


def synthetic():
    nodes = {}
    dist = {}
    for n in range(8):
        total = (232 if n == 7 else 251) * GIB
        free = (235 if n == 7 else 244) * GIB
        nodes[n] = m_plan.Node(n, total, free, 8 * GIB, 1 * GIB, 0, 0, 1 * GIB)
        dist[n] = [10 if n == j else 12 if n // 4 == j // 4 else 32 for j in range(8)]
    return nodes, dist


def write_plan(path, production, segment_bytes=MiB, pool=2 * MiB):
    nodes, dist = synthetic()
    r = m_plan.plan(nodes, dist, HOMES, pool, 0, 0,
                    segment_bytes=segment_bytes, production=production)
    with path.open('x') as f:
        f.write(json.dumps(r, indent=2) + '\n')
    return r


class TestH4ProductionPlan(unittest.TestCase):
    def test_production_mode_field(self):
        nodes, dist = synthetic()
        r = m_plan.plan(nodes, dist, HOMES, 2 * MiB, 0, 0,
                        segment_bytes=MiB, production=True)
        self.assertEqual(r['mode'], 'PRODUCTION_V1')
        self.assertEqual(r['schema'], 'c2o-h4-numa-plan-dryrun-v1')

    def test_default_stays_dry_run(self):
        nodes, dist = synthetic()
        r = m_plan.plan(nodes, dist, HOMES, 2 * MiB, 0, 0, segment_bytes=MiB)
        self.assertEqual(r['mode'], 'DRY_RUN_ONLY')

    def test_load_rank_plan_accepts_production(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'plan-prod.json'
            write_plan(p, production=True)
            segments, sha = m_plan.load_rank_plan(
                p, 0, expected_pool_bytes=2 * MiB, expected_homes=HOMES,
                expected_segment_bytes=MiB, allow_dry_run=False)
        self.assertEqual(len(segments), 2)
        self.assertTrue(sha.startswith('sha') or len(sha) == 64)

    def test_load_rank_plan_rejects_dryrun(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'plan-dry.json'
            write_plan(p, production=False)
            with self.assertRaisesRegex(ValueError, 'dry-run'):
                m_plan.load_rank_plan(
                    p, 0, expected_pool_bytes=2 * MiB, expected_homes=HOMES,
                    expected_segment_bytes=MiB, allow_dry_run=False)

    def test_load_rank_plan_rejects_pool_below_need(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'plan-prod2.json'
            write_plan(p, production=True)
            with self.assertRaisesRegex(ValueError, 'below launcher plan'):
                m_plan.load_rank_plan(
                    p, 0, expected_pool_bytes=3 * MiB, expected_homes=HOMES,
                    expected_segment_bytes=MiB, allow_dry_run=False)

    def test_load_rank_plan_accepts_superset_pool(self):
        # capacity contract: plan 2MiB covers need 1MiB (block-derived sizes
        # are smaller than the GiB-granular launcher budget)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'plan-sup.json'
            write_plan(p, production=True, segment_bytes=MiB, pool=2 * MiB)
            segments, _ = m_plan.load_rank_plan(
                p, 0, expected_pool_bytes=1 * MiB, expected_homes=HOMES,
                expected_segment_bytes=MiB, allow_dry_run=False)
        self.assertEqual(len(segments), 2)


class TestH4BoundPoolRoundtrip(unittest.TestCase):
    def test_small_bound_pool_torch_roundtrip(self):
        # 2 segments of 1 MiB on rank 0's home socket (live nodes)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'plan-small.json'
            r = write_plan(p, production=True, segment_bytes=MiB, pool=2 * MiB)
            segments, _ = m_plan.load_rank_plan(
                p, 0, expected_pool_bytes=2 * MiB, expected_homes=HOMES,
                expected_segment_bytes=MiB, allow_dry_run=False)
            pool = m_alloc.allocate_bound_pool(segments, segment_bytes=MiB)
        try:
            tensor = pool.as_torch_tensor((pool.size,), torch.int8)
            self.assertEqual(tensor.data_ptr(), pool.address)
            self.assertEqual(tensor.numel(), 2 * MiB)
            tensor[0] = 7
            tensor[-1] = 9
            self.assertEqual(tensor[0].item(), 7)
            self.assertEqual(tensor[-1].item(), 9)
            # double-adoption must be refused
            with self.assertRaises(m_alloc.NumaAllocationError):
                pool.as_torch_tensor((pool.size,), torch.int8)
        finally:
            del tensor
        # plan sanity: rank 0 stayed on its home socket
        self.assertTrue(set(segments) <= {0, 1, 2, 3})


if __name__ == '__main__':
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""Planner tests: synthetic data, optionally leave a bounded fixture receipt on the target host."""
import importlib.util
import json
import os
from pathlib import Path
import unittest

p = Path(os.environ.get('H4_PLAN_MODULE', Path(__file__).with_name('c2o-h4-plan.py')))
spec = importlib.util.spec_from_file_location('h4plan', p)
m = importlib.util.module_from_spec(spec)
import sys
sys.modules[spec.name] = m
spec.loader.exec_module(m)

HOMES = [3, 3, 2, 2, 7, 7, 6, 6]


def synthetic(busy=False):
    nodes = {}
    dist = {}
    for n in range(8):
        total = (232 if n == 7 else 251) * m.GIB
        free = (80 if busy and n == 4 else 235 if n == 7 else 244) * m.GIB
        nodes[n] = m.Node(n, total, free, 8*m.GIB, 1*m.GIB, 0, 0, 1*m.GIB)
        dist[n] = [10 if n == j else 12 if n//4 == j//4 else 32 for j in range(8)]
    return nodes, dist


class TestH4Planner(unittest.TestCase):
    def build(self, nodes=None, distances=None, homes=HOMES):
        a, b = synthetic() if nodes is None else (nodes, distances)
        return m.plan(a, b, list(homes), 195*m.GIB, int(95.37*m.GIB), 128*m.GIB)

    def test_balanced_all_eight_nodes(self):
        r = self.build()
        self.assertEqual(r['socket_groups'], ((0,1,2,3),(4,5,6,7)))
        self.assertEqual(sum(x['assigned_segments'] for x in r['nodes'].values()), 6240)
        self.assertEqual([len(v) for v in r['rank_segments'].values()], [780]*8)
        for rank, home in enumerate(HOMES):
            group = (0,1,2,3) if home < 4 else (4,5,6,7)
            self.assertTrue(set(r['rank_segments'][rank]) <= set(group))
        for node, info in r['nodes'].items():
            self.assertLessEqual(info['assigned_segments'],info['kv_capacity_segments'])
            self.assertGreater(info['remaining_segments'],0)
            self.assertGreater(info['assigned_segments'],0)
        self.assertLess(r['nodes'][7]['assigned_segments'],r['nodes'][5]['assigned_segments'])

    def test_busy_socket_rejected(self):
        nodes,dist=synthetic(busy=True)
        with self.assertRaisesRegex(ValueError, 'FAIL_CLOSED socket'):
            self.build(nodes,dist)

    def test_bad_topology_rejected(self):
        nodes,dist=synthetic()
        dist[2][5]=12
        with self.assertRaisesRegex(ValueError, 'asymmetric|invalid'):
            self.build(nodes,dist)

    def test_cross_socket_rank_mapping_rejected(self):
        nodes,dist=synthetic()
        with self.assertRaisesRegex(ValueError,'four ranks per socket'):
            self.build(nodes,dist,[3,3,2,2,7,7,6,2])

    def test_unaligned_pool_rejected(self):
        nodes,dist=synthetic()
        with self.assertRaisesRegex(ValueError,'aligned'):
            m.plan(nodes,dist,HOMES,195*m.GIB+1,int(95.37*m.GIB),128*m.GIB)

    def test_deterministic(self):
        a=self.build()
        b=self.build()
        self.assertEqual(a,b)

    def test_rank_plan_loader_and_corruption_guards(self):
        fixture = os.environ.get('H4_PLAN_FIXTURE')
        if not fixture:
            self.skipTest('set H4_PLAN_FIXTURE to a unique receipt path')
        nodes, dist = synthetic()
        small = 8*m.MIB
        data = m.plan(nodes, dist, HOMES, 2*small, 0, 0, segment_bytes=small)
        path = Path(fixture)
        with path.open('x') as f:
            json.dump(data, f)
        with self.assertRaisesRegex(ValueError, 'production workers'):
            m.load_rank_plan(path, 0, expected_pool_bytes=2*small,
                             expected_homes=HOMES, expected_segment_bytes=small)
        seq, sha = m.load_rank_plan(path, 0, expected_pool_bytes=2*small,
                                    expected_homes=HOMES, expected_segment_bytes=small,
                                    allow_dry_run=True)
        self.assertEqual(len(seq), 2)
        self.assertEqual(len(sha), 64)
        self.assertTrue(set(seq) <= set(range(4)))
        self.assertGreater(len(set(seq)), 1, 'rotated schedule must exercise segmented placement')
        allocator_path = os.environ.get('H4_ALLOC_MODULE')
        if allocator_path:
            spec = importlib.util.spec_from_file_location('h4_alloc_bridge', allocator_path)
            allocator = importlib.util.module_from_spec(spec)
            import sys
            sys.modules[spec.name] = allocator
            spec.loader.exec_module(allocator)
            import gc
            import torch
            pool = allocator.allocate_bound_pool(seq, segment_bytes=small)
            tensor = pool.as_torch_tensor((small,), torch.bfloat16)
            self.assertEqual(tensor.data_ptr(), pool.address)
            alias = tensor.detach()
            del pool, tensor
            gc.collect()
            self.assertEqual(alias[0].item(), 0.0)
            del alias
            gc.collect()
            print(f'PLAN_TO_ALLOCATOR_PASS rank0_nodes={seq}', flush=True)
        with self.assertRaisesRegex(ValueError, 'home-node mapping'):
            m.load_rank_plan(path, 0, expected_pool_bytes=2*small,
                             expected_homes=HOMES[::-1], expected_segment_bytes=small,
                             allow_dry_run=True)
        with self.assertRaisesRegex(ValueError, 'pool size'):
            m.load_rank_plan(path, 0, expected_pool_bytes=3*small,
                             expected_homes=HOMES, expected_segment_bytes=small,
                             allow_dry_run=True)
        tampered = dict(data)
        tampered['rank_segments'] = {k: list(v) for k, v in data['rank_segments'].items()}
        tampered['rank_segments'][0][0] = 7  # crosses socket; aggregate also now inconsistent
        wrong = path.with_name(path.stem + '-cross-socket.json')
        with wrong.open('x') as f:
            json.dump(tampered, f)
        with self.assertRaisesRegex(ValueError, 'escapes its CPU socket'):
            m.load_rank_plan(wrong, 0, expected_pool_bytes=2*small,
                             expected_homes=HOMES, expected_segment_bytes=small,
                             allow_dry_run=True)
        print(f'PLAN_LOADER_PASS rank0_nodes={seq} sha={sha} fixture={path}', flush=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)

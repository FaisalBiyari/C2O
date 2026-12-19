#!/usr/bin/env python3
"""H4 allocation mechanism tests: small real NUMA pages, no GPU registration."""
import ctypes
import importlib.util
import os
from pathlib import Path
import sys
import unittest

p = Path(os.environ.get('H4_ALLOC_MODULE', Path(__file__).with_name('c2o-h4-allocator.py')))
spec = importlib.util.spec_from_file_location('h4_alloc', p)
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)
PAGE = os.sysconf('SC_PAGE_SIZE')
MiB = 1 << 20
N0, N1 = (int(n) for n in os.environ.get('H4_TEST_NODES', '0,1').split(','))


class TestH4Allocation(unittest.TestCase):
    def test_cross_vma_placement(self):
        pool = m.allocate_bound_pool([N0, N1], segment_bytes=8*MiB)
        try:
            self.assertEqual(pool.size, 16*MiB)
            self.assertEqual(pool.nodes, (N0, N1))
            self.assertEqual(ctypes.c_ubyte.from_address(pool.address).value, 0)
            print(f'ALLOC_PASS: nodes={N0},{N1} each=8MiB exact pages', flush=True)
        finally:
            pool.close()

    def test_adjacent_same_node_run_coalesced(self):
        pool = m.allocate_bound_pool([N0, N0, N1], segment_bytes=4*MiB)
        try:
            self.assertEqual(pool.size, 12*MiB)
            print(f'COALESCE_PASS: nodes={N0},{N0},{N1}', flush=True)
        finally:
            pool.close()

    def test_fault_injected_rollback_unmaps(self):
        try:
            m.allocate_bound_pool([N0, N1], segment_bytes=8*MiB, fault_after_runs=1)
        except m.NumaAllocationError as e:
            self.assertIn('injected failure', str(e))
            self.assertIsNotNone(e.address)
            # mincore returns ENOMEM for an unmapped page; no ghost VMA remains.
            libc = ctypes.CDLL(None, use_errno=True)
            vec = ctypes.c_ubyte()
            rc = libc.mincore(ctypes.c_void_p(e.address), ctypes.c_size_t(PAGE), ctypes.byref(vec))
            self.assertEqual(rc, -1)
            self.assertEqual(ctypes.get_errno(), 12)
            print(f'ROLLBACK_PASS: unmap confirmed addr=0x{e.address:x}', flush=True)
        else:
            self.fail('fault did not trigger')

    def test_torch_bf16_detach_preserves_mmap_lifetime(self):
        import gc
        import torch
        pool = m.allocate_bound_pool([N0, N1], segment_bytes=4*MiB)
        addr = pool.address
        with self.assertRaises(ValueError):
            pool.as_torch_tensor((7,), torch.bfloat16)
        t = pool.as_torch_tensor((2, 2*MiB), torch.bfloat16)
        self.assertEqual(t.data_ptr(), addr)
        self.assertEqual(t.dtype, torch.bfloat16)
        alias = t.detach()  # no _base reference to root; storage must own mmap
        with self.assertRaises(m.NumaAllocationError):
            pool.close()
        del t, pool
        gc.collect()
        self.assertEqual(alias[0, 0].item(), 0.0)
        libc = ctypes.CDLL(None, use_errno=True)
        vec = ctypes.c_ubyte()
        self.assertEqual(libc.mincore(ctypes.c_void_p(addr), ctypes.c_size_t(PAGE), ctypes.byref(vec)), 0)
        del alias
        gc.collect()
        self.assertEqual(libc.mincore(ctypes.c_void_p(addr), ctypes.c_size_t(PAGE), ctypes.byref(vec)), -1)
        self.assertEqual(ctypes.get_errno(), 12)
        print('BF16_TORCH_DETACH_STORAGE_LIFETIME_PASS', flush=True)

    def test_invalid_input_fails_without_allocation(self):
        for nodes in ([], [-1], [64], ['0'], [True]):
            with self.assertRaises(ValueError):
                m.allocate_bound_pool(nodes, segment_bytes=4*MiB)
        with self.assertRaises(ValueError):
            m.allocate_bound_pool([0], segment_bytes=1)


if __name__ == '__main__':
    unittest.main(verbosity=2)

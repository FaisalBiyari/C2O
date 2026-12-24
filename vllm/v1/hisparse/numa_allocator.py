# SPDX-License-Identifier: Apache-2.0
"""H4 prototype: NUMA-bound anonymous backing for a private HiSparse host pool.

This module deliberately does NOT register GPU memory or wire into serving yet.
Each worker receives a single immutable launcher-produced segment schedule.
The segment schedule must have been validated for socket locality and capacity
before this call. Failure unmaps every partially populated page before raising.
"""
from __future__ import annotations

import ctypes
import mmap
import os
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass

MBIND_X86_64 = 237
MPOL_BIND = 2
MPOL_F_STATIC_NODES = 1 << 15
MADV_NOHUGEPAGE = 15
DEFAULT_SEGMENT_BYTES = 256 * (1 << 20)


class NumaAllocationError(RuntimeError):
    def __init__(self, message: str, address: int | None = None):
        super().__init__(message)
        self.address = address


@dataclass(slots=True)
class BoundPool:
    backing: mmap.mmap
    address: int
    size: int
    segment_bytes: int
    nodes: tuple[int, ...]
    mlocked: bool = False
    _adopted_by_torch: bool = False

    def as_torch_tensor(self, shape: tuple[int, ...], dtype):
        """Transfer backing ownership into Torch storage via NumPy's deleter.

        torch.frombuffer(mmap) is UNSAFE here: a detached alias can outlive
        the root tensor and does not keep the mmap mapped. torch.from_numpy
        retains the ndarray (and thus ndarray.base=mmap) in its StorageImpl,
        including across .detach() aliases. Never close this BoundPool after
        adoption; memory is released with the last Torch storage reference.
        """
        if self._adopted_by_torch:
            raise NumaAllocationError('backing already adopted by Torch', self.address)
        import math
        import numpy as np
        import torch
        if not shape or any(type(x) is not int or x <= 0 for x in shape):
            raise ValueError('positive tensor shape required')
        elem = torch.empty((), dtype=dtype).element_size()
        if math.prod(shape) * elem != self.size:
            raise ValueError(f'shape/dtype bytes != backing size {self.size}')
        arr = np.ndarray((self.size,), dtype=np.uint8, buffer=self.backing)
        if arr.__array_interface__['data'][0] != self.address:
            raise NumaAllocationError('NumPy buffer changed data pointer', self.address)
        tensor = torch.from_numpy(arr).view(dtype).view(shape)
        if tensor.data_ptr() != self.address:
            raise NumaAllocationError('Torch buffer changed data pointer', self.address)
        self._adopted_by_torch = True
        return tensor

    def close(self) -> None:
        if self._adopted_by_torch:
            raise NumaAllocationError('cannot close mmap adopted by Torch storage', self.address)
        self.backing.close()


def _runs(nodes: Sequence[int], segment_bytes: int):
    start = 0
    while start < len(nodes):
        end = start + 1
        while end < len(nodes) and nodes[end] == nodes[start]:
            end += 1
        yield start * segment_bytes, (end - start) * segment_bytes, nodes[start]
        start = end


def _verify_range(base: int, total: int, runs: list[tuple[int, int, int]], page: int) -> None:
    # mbind splits the mmap into distinct VMAs by policy. Adjacent identical
    # nodes are coalesced into runs, so each VMA has one exactly checked count.
    rows: dict[int, str] = {}
    with open('/proc/self/numa_maps') as f:
        for line in f:
            addr = int(line.split(' ', 1)[0], 16)
            if base <= addr < base + total:
                rows[addr] = line.rstrip()
    expected_starts = {base + offset for offset, _, _ in runs}
    if set(rows) != expected_starts:
        raise NumaAllocationError(
            f'NUMA VMA start mismatch: expected={sorted(expected_starts)} got={sorted(rows)}', base)
    for offset, length, node in runs:
        row = rows[base + offset]
        actual = {int(n): int(p) for n, p in re.findall(r'\bN(\d+)=(\d+)\b', row)}
        expected_pages = length // page
        if actual != {node: expected_pages}:
            raise NumaAllocationError(
                f'NUMA pages mismatch node={node} expected={expected_pages} got={actual}', base)


def allocate_bound_pool(
    segment_nodes: Sequence[int], *,
    segment_bytes: int = DEFAULT_SEGMENT_BYTES,
    fault_after_runs: int | None = None,
    mlock: bool = False,
) -> BoundPool:
    """Bind/touch/verify a private contiguous virtual allocation.

    No GPU registration here. ``fault_after_runs`` is ONLY for rollback tests:
    after N runs have been touched, raise and unmap the whole allocation.
    """
    if sys.platform != 'linux' or os.uname().machine != 'x86_64':
        raise NumaAllocationError('mbind syscall number validated only for Linux x86_64')
    page = os.sysconf('SC_PAGE_SIZE')
    if not segment_nodes or segment_bytes <= 0 or segment_bytes % page:
        raise ValueError('nonempty page-aligned segments required')
    nodes = tuple(segment_nodes)
    if any(type(n) is not int or n < 0 or n >= 64 for n in nodes):
        raise ValueError('invalid NUMA node (must be int in [0,63])')
    if fault_after_runs is not None and (type(fault_after_runs) is not int or fault_after_runs < 0):
        raise ValueError('fault_after_runs must be a nonnegative integer')
    total = segment_bytes * len(nodes)
    backing = mmap.mmap(-1, total, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
                        prot=mmap.PROT_READ | mmap.PROT_WRITE)
    base = ctypes.addressof(ctypes.c_char.from_buffer(backing))
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    libc.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    libc.madvise.restype = ctypes.c_int
    libc.memset.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t)
    libc.memset.restype = ctypes.c_void_p
    try:
        if base % page:
            raise NumaAllocationError('mmap address not page aligned', base)
        if libc.madvise(ctypes.c_void_p(base), total, MADV_NOHUGEPAGE):
            code = ctypes.get_errno()
            raise NumaAllocationError(f'madvise NOHUGEPAGE errno={code}: {os.strerror(code)}', base)
        runs = list(_runs(nodes, segment_bytes))
        for i, (offset, length, node) in enumerate(runs):
            if fault_after_runs == i:
                raise NumaAllocationError(f'injected failure after {i} runs', base)
            mask = ctypes.c_ulong(1 << node)
            rc = libc.syscall(ctypes.c_long(MBIND_X86_64), ctypes.c_void_p(base + offset),
                              ctypes.c_ulong(length), ctypes.c_int(MPOL_BIND | MPOL_F_STATIC_NODES),
                              ctypes.byref(mask), ctypes.c_ulong(64), ctypes.c_uint(0))
            if rc:
                code = ctypes.get_errno()
                raise NumaAllocationError(f'mbind node={node} errno={code}: {os.strerror(code)}', base)
            libc.memset(ctypes.c_void_p(base + offset), 0, ctypes.c_size_t(length))
        if fault_after_runs == len(runs):
            raise NumaAllocationError(f'injected failure after {len(runs)} runs', base)
        mlocked = False
        if mlock:
            # Pin the pool against swap/reclaim. The pool pages are
            # GPU-visible via SVM/HMM; swapping them out under load
            # forces the amdgpu svm_range_restore_work path (observed
            # 12-23: C32 64K step saturated the restore workqueue while
            # worker pages sat in swap - 97% of the 8G swap file).
            # mlock makes eviction impossible by construction. Fails
            # closed: RLIMIT_MEMLOCK must cover the whole pool (the
            # serve user's cap is raised in /etc/security/limits.d/).
            try:
                import resource
                resource.setrlimit(
                    resource.RLIMIT_MEMLOCK,
                    (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
            except (ValueError, OSError):
                pass  # hard limit stays; the mlock below enforces the cap
            libc.mlock.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
            libc.mlock.restype = ctypes.c_int
            code = libc.mlock(ctypes.c_void_p(base), ctypes.c_size_t(total))
            if code:
                err = ctypes.get_errno()
                raise NumaAllocationError(
                    f'mlock errno={err}: {os.strerror(err)} '
                    f'(RLIMIT_MEMLOCK must cover {total} bytes; raise it '
                    f'in /etc/security/limits.d/ for the serve user)', base)
            mlocked = True
        _verify_range(base, total, runs, page)
        return BoundPool(backing, base, total, segment_bytes, nodes,
                         mlocked=mlocked)
    except BaseException:
        backing.close()  # kernel releases all touched pages and policies
        raise

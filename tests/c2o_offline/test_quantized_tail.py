# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU model of INT4 medium-kernel tail and bias indexing."""

import unittest


class QuantizedTailTests(unittest.TestCase):
    def test_old_per_row_bias_index_can_exceed_storage(self):
        m, n, bx, by = 17, 3, 1, 3
        old = 0 % bx + (n - 1) % by * m
        self.assertGreaterEqual(old, bx * by)
        self.assertEqual(0 % bx + (n - 1) % by * bx, 2)

    def test_broadcast_index_matches_dense_reference(self):
        for m in (1, 2, 17, 64):
            for n in (1, 3, 8):
                for bx in (1, m):
                    for by in (1, n):
                        for row in range(n):
                            for col in range(m):
                                index = col % bx + (row % by) * bx
                                expected = (0 if by == 1 else row) * bx + (
                                    0 if bx == 1 else col
                                )
                                self.assertEqual(index, expected)
                                self.assertLess(index, bx * by)

    def test_clamped_medium_loads_and_monotonic_stores(self):
        for m in (1, 2, 3, 7, 17, 63, 65, 481, 1025):
            for tile in (1, 2, 4):
                for waves in (1, 4, 12, 16, 32):
                    for grid in (1, 2, 104):
                        count = [0] * m
                        for start in range(0, grid * waves * tile, tile):
                            for base in range(start, m, grid * waves * tile):
                                for y in range(tile):
                                    load_row = min(base + y, m - 1)
                                    self.assertTrue(0 <= load_row < m)
                                    if base + y < m:
                                        count[base + y] += 1
                        self.assertEqual(count, [1] * m)


if __name__ == "__main__":
    unittest.main()

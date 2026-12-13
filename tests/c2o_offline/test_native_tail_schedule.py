# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU model of persistent output-tile scheduling, not a GPU launch."""

import unittest


def schedule(m, tile, waves, grid, *, shifted=False):
    group_width = tile * waves
    rounded = (m + group_width - 1) // group_width * group_width
    counts = [0] * m
    rounds = []
    for block in range(grid):
        block_rounds = []
        for wave in range(waves):
            start = (block * waves + wave) * tile
            iterations = 0
            while start < rounded:
                logical = start
                if shifted and start < m <= start + tile:
                    start = m - tile
                if logical < m:
                    for column in range(max(logical, start), min(m, start + tile)):
                        counts[column] += 1
                start += grid * group_width
                iterations += 1
                if iterations > rounded // group_width + 1:
                    raise AssertionError("schedule did not advance")
            block_rounds.append(iterations)
        rounds.append(block_rounds)
    return counts, rounds


class NativeTailScheduleTests(unittest.TestCase):
    def test_old_shift_changes_barrier_iterations(self):
        _, rounds = schedule(481, 2, 16, 1, shifted=True)
        self.assertEqual(sorted(set(rounds[0])), [16, 17])

    def test_unshifted_tail_writes_every_column_once(self):
        for m in (1, 2, 3, 9, 17, 63, 64, 65, 127, 128, 129,
                  480, 481, 482, 1023, 1024, 1025, 1792, 4352):
            for tile in (1, 2, 3, 4):
                if m < tile:
                    continue
                for waves in (4, 7, 11, 16):
                    for grid in (1, 2, 3, 104):
                        counts, rounds = schedule(m, tile, waves, grid)
                        self.assertTrue(all(c == 1 for c in counts),
                                        (m, tile, waves, grid))
                        self.assertTrue(all(len(set(r)) == 1 for r in rounds),
                                        (m, tile, waves, grid))

    def test_reproduced_grid_with_unshifted_tail(self):
        counts, rounds = schedule(481, 2, 16, 1)
        self.assertEqual(counts, [1] * 481)
        self.assertEqual(rounds, [[16] * 16])


if __name__ == "__main__":
    unittest.main()

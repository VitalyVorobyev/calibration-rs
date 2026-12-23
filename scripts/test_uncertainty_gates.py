#!/usr/bin/env python3
"""Test how `uncertainty_gates.py` splits and times the gates; it runs none.

Usage:
    python3 scripts/test_uncertainty_gates.py
"""

from __future__ import annotations

import unittest

import uncertainty_gates as ug


class Shards(unittest.TestCase):
    def test_the_shards_run_every_gate_once(self) -> None:
        for gates in (ug.LONG_GATES, ug.QUICK_GATES, ug.GATES):
            for count in (1, 2, 7, 8):
                split = [g for k in range(1, count + 1) for g in ug.shard(gates, k, count)]
                self.assertCountEqual(split, gates)


class Alone(unittest.TestCase):
    def test_gates_that_run_together_share_the_runner(self) -> None:
        # One gate alone for 10 s, then with a second for 20 s, then with a
        # third that is still running.
        spans = {0: [0.0, 40.0], 1: [10.0, 30.0], 2: [30.0, None], 3: [41.0, None]}
        self.assertAlmostEqual(ug.alone(0, spans), 10 + 20 / 2 + 10 / 2)
        self.assertAlmostEqual(ug.alone(1, spans), 20 / 2)

    def test_the_times_of_a_full_shard_add_up_to_its_length(self) -> None:
        spans = {0: [0.0, 5.0], 1: [0.0, 17.0], 2: [0.0, 23.0], 3: [5.0, 31.0]}
        self.assertAlmostEqual(sum(ug.alone(i, spans) for i in spans), 31.0)


if __name__ == "__main__":
    unittest.main()

"""Check bound validity independently of the scheduling heuristic."""
import itertools
import random
import unittest
from decimal import Decimal
from unittest.mock import patch
import context

class BoundsTest(unittest.TestCase):
    def test_relaxations_cover_bruteforce(self):
        rng = random.Random(17)
        for _ in range(25):
            items = [(Decimal(rng.randint(1, 10)), Decimal(rng.randint(0, 20))) for _ in range(8)]
            capacity = Decimal(35)
            optimum = max(sum(p for (p, _), take in zip(items, mask) if take)
                          for mask in itertools.product([0, 1], repeat=8)
                          if sum(w for (_, w), take in zip(items, mask) if take) <= capacity)
            self.assertEqual(context.resource_bound(items, capacity)[0], optimum)
            with patch.object(context, 'DP_UPDATES', 0):
                self.assertGreaterEqual(context.resource_bound(items, capacity)[0], optimum)

    def test_large_resource_problem(self):
        items = [(Decimal(10), Decimal(20))] * 10000
        bound, method = context.resource_bound(items, Decimal(100 * 1000))
        self.assertEqual((bound, method), (50000, 'fractional_resource'))

if __name__ == '__main__':
    unittest.main()

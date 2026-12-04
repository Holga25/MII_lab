import unittest
from itertools import product

import numpy as np

from lab2 import central_gap, normalize_gaps, random_matrix, wigner_density


class TestRandomMatrices(unittest.TestCase):
    def test_symmetrization(self):
        for distribution in ("normal", "signs"):
            with self.subTest(distribution=distribution):
                rng = np.random.default_rng(42)
                if distribution == "normal":
                    a = rng.normal(0, 1, (4, 4))
                else:
                    a = rng.choice([-1, 1], size=(4, 4))
                matrix = random_matrix(4, distribution, np.random.default_rng(42))
                np.testing.assert_array_equal(matrix, a + a.T)

    def test_central_pair(self):
        matrix = np.diag([9, 0, 5, 2])
        self.assertAlmostEqual(central_gap(matrix), 3)

    def test_normalization(self):
        s = normalize_gaps(np.array([0, 2, 4]))
        np.testing.assert_allclose(s, [0, 1, 2])
        with self.assertRaises(ValueError):
            normalize_gaps(np.zeros(3))

    def test_signs_exact_distribution(self):
        gaps = []
        for values in product([-1, 1], repeat=4):
            a = np.array(values).reshape(2, 2)
            gaps.append(central_gap(a + a.T))
        expected = [0] * 4 + [4] * 8 + [4 * np.sqrt(2)] * 4
        np.testing.assert_allclose(sorted(gaps), expected, atol=1e-12)

    def test_wigner_density(self):
        self.assertEqual(wigner_density(0), 0)
        self.assertAlmostEqual(wigner_density(1), np.pi / 2 * np.exp(-np.pi / 4))


if __name__ == "__main__":
    unittest.main(verbosity=2)

import unittest
from pathlib import Path

import numpy as np

from lab3 import fit_regression, read_data


class TestRegression(unittest.TestCase):
    def test_line_and_intervals(self):
        x = np.array([[-1], [0], [1]])
        y = np.array([2, 1, 6])
        model = fit_regression(x, y)
        np.testing.assert_allclose(model.coefficients, [3, 2])
        np.testing.assert_allclose(model.residuals, [1, -2, 1])
        self.assertAlmostEqual(model.variance, 6)
        self.assertAlmostEqual(model.r_squared, 4 / 7)
        # Для одной степени свободы квантиль t равен 12,7062.
        margin = 12.706205 * np.sqrt([2, 3])
        np.testing.assert_allclose(model.intervals[:, 0], [3, 2] - margin, rtol=1e-6)
        np.testing.assert_allclose(model.intervals[:, 1], [3, 2] + margin, rtol=1e-6)

    def test_dependent_columns(self):
        features = np.array([[0, 0], [1, 2], [2, 4], [3, 6]])
        with self.assertRaises(ValueError):
            fit_regression(features, np.arange(4))

    def test_no_degrees_of_freedom(self):
        with self.assertRaises(ValueError):
            fit_regression([[0], [1]], np.array([2, 4]))

    def test_constant_response(self):
        with self.assertRaises(ValueError):
            fit_regression([[0], [1], [2]], np.ones(3))

    def test_lab_data(self):
        names, labels, features, y = read_data(Path(__file__).with_name("lipo.csv"))
        self.assertEqual((len(names), len(labels)), (82, 24))
        model = fit_regression(features, y)
        self.assertEqual(model.intervals.shape, (25, 2))
        np.testing.assert_allclose(model.predicted + model.residuals, y)
        self.assertAlmostEqual(model.residuals.sum(), 0, places=8)
        np.testing.assert_allclose(features.T @ model.residuals, 0, atol=1e-7)


if __name__ == "__main__":
    unittest.main(verbosity=2)

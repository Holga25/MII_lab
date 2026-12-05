import unittest

import numpy as np

from minimum import f, golden_section
from training import INITIAL, X, Y, loss, numerical_gradient, predict, train


class TestMinimum(unittest.TestCase):
    def test_golden_section(self):
        self.assertAlmostEqual(golden_section(lambda z: (z + 2)**2, -4, 1), -2)
        with self.assertRaises(ValueError):
            golden_section(f, 1, 0)

    def test_minimum_from_lab(self):
        z = golden_section(f, 0.35, 0.40)
        self.assertAlmostEqual(z, 0.38032153, places=7)
        self.assertAlmostEqual(f(z), 0.32860366, places=7)
        edges = np.linspace(0.40, 0.65, 251)
        lower = 1 - 0.5 * np.exp(-10 * (edges[1:] - 0.65)**2)
        lower -= 0.45 * np.exp(-50 * (edges[:-1] - 0.35)**2)
        self.assertGreater(min(lower), f(z))


class TestTraining(unittest.TestCase):
    def test_relu_layers(self):
        x = np.array([-1., 0.5, 2.])
        params = np.array([1., 1., 2., -1., 0., -1., -0.5])
        np.testing.assert_allclose(predict("relu", x, params), [0., 0.5, 2.5])

    def test_gradient_and_penalty(self):
        p = np.array([0.3, -0.4, 0.6])
        design = np.column_stack((X**2, X, np.ones_like(X)))
        errors = design @ p - Y
        expected = 2 * design.T @ errors + 0.4 * np.array([p[0], p[1], 0])
        grad = numerical_gradient("quadratic", X, Y, p, penalty=0.2)
        np.testing.assert_allclose(grad, expected, atol=1e-8)
        self.assertAlmostEqual(loss("quadratic", X, Y, p, 0.2),
                               errors @ errors + 0.2 * (p[0]**2 + p[1]**2))

    def test_batch_scale(self):
        p = np.array([0.9, 0.4])
        batches = [loss("line", X[i:i+3], Y[i:i+3], p, 0.2) for i in range(0, 12, 3)]
        self.assertAlmostEqual(np.mean(batches), loss("line", X, Y, p, 0.2))

    def test_line_fit(self):
        design = np.column_stack((X, np.ones_like(X)))
        expected = np.linalg.lstsq(design, Y, rcond=None)[0]
        np.testing.assert_allclose(train("line", "GD", 12), expected, atol=1e-6)

    def test_minibatch_methods(self):
        initial = loss("line", X, Y, np.array(INITIAL["line"]))
        for method in ["SGD", "NAG", "Adam"]:
            for batch in [3, 6]:
                with self.subTest(method=method, batch=batch):
                    p = train("line", method, batch, epochs=20)
                    self.assertLess(loss("line", X, Y, p), initial)
        with self.assertRaises(ValueError):
            train("line", "GD", 3)

    def test_nesterov_and_adam_steps(self):
        design = np.column_stack((X, np.ones_like(X)))
        g0 = -2 * design.T @ Y
        r0, r1 = 0.008, 0.008 / (1 + 1 / 500)
        m1 = 0.1 * g0
        p1 = -r0 * m1
        lookahead = p1 - r1 * 0.9 * m1
        g1 = 2 * design.T @ (design @ lookahead - Y)
        expected = p1 - r1 * (0.9 * m1 + 0.1 * g1)
        np.testing.assert_allclose(train("line", "NAG", 12, epochs=2), expected)
        expected = -r0 * g0 / (np.abs(g0) + 1e-8)
        np.testing.assert_allclose(train("line", "Adam", 12, epochs=1), expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)

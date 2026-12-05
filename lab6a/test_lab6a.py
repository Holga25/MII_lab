import unittest
from decimal import Decimal, localcontext

import numpy as np

from lab6a import parameter_counts, self_attention, softmax, softmax_jacobian


class TestAttention(unittest.TestCase):
    def test_parameter_counts(self):
        self.assertEqual(parameter_counts(4, 2, 8), (18, 16, 144))
        self.assertEqual(parameter_counts(3, 2, 5), (18, 9, 71))

    def test_column_softmax(self):
        logits = np.array([[1000, -1000], [1000, -999]])
        probs = softmax(logits)
        np.testing.assert_allclose(probs.sum(axis=0), [1, 1])
        np.testing.assert_allclose(probs[:, 0], [0.5, 0.5])
        self.assertAlmostEqual(probs[1, 1] / probs[0, 1], np.e)

    def test_permutation(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(3, 4))
        weights = [rng.normal(size=shape) for shape in [(3, 3), 3] * 3]
        order = [1, 3, 0, 2]
        left = self_attention(x[:, order], *weights)
        right = self_attention(x, *weights)[:, order]
        np.testing.assert_allclose(left, right, rtol=0, atol=1e-12)

    def test_jacobian_by_differences(self):
        z = np.array([1.0, -2.0, 0.5])
        h = 1e-5
        jacobian = softmax_jacobian(z)
        for j in range(len(z)):
            shift = np.zeros_like(z)
            shift[j] = h
            derivative = (softmax(z + shift) - softmax(z - shift)) / (2 * h)
            np.testing.assert_allclose(jacobian[:, j], derivative, atol=1e-10, rtol=0)

    def test_all_25_derivatives(self):
        z = [-3, 1, 100, 5, -1]
        with localcontext() as context:
            context.prec = 100
            exps = [Decimal(value).exp() for value in z]
            y = [value / sum(exps) for value in exps]
            expected = [[float(yi * (int(i == j) - yj)) for j, yj in enumerate(y)]
                        for i, yi in enumerate(y)]
        np.testing.assert_allclose(softmax_jacobian(z), expected, atol=0, rtol=1e-14)


if __name__ == "__main__":
    unittest.main(verbosity=2)

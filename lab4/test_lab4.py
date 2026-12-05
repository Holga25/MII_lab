import unittest

import numpy as np

from lab4 import TOLERANCE, forward, gradients, initial_weights, read_data, sensitivities, train


class TestPerceptron(unittest.TestCase):
    def test_forward_and_sensitivity(self):
        x = np.array([[-1.0], [1.0]])
        weights = (np.array([[2.0]]), np.array([0.0]), np.array([3.0]), np.array(-1.0))
        _, predicted = forward(x, weights)
        np.testing.assert_allclose(predicted, [-1, 5])
        absolute, signed = sensitivities(x, weights)
        np.testing.assert_allclose(absolute, [3])
        np.testing.assert_allclose(signed, [3])

    def test_gradient_by_finite_differences(self):
        x = np.array([[0.3, 0.9], [1.2, -0.5], [-0.8, 0.4]])
        y = np.array([1.0, -0.2, 0.7])
        weights = initial_weights(2, 3)
        grad = gradients(x, y, weights)
        h = 1e-6
        for weight, derivative in zip(weights, grad):
            for index in np.ndindex(weight.shape):
                original = weight[index]
                weight[index] = original + h
                plus = np.mean((forward(x, weights)[1] - y) ** 2) / 2
                weight[index] = original - h
                minus = np.mean((forward(x, weights)[1] - y) ** 2) / 2
                weight[index] = original
                self.assertAlmostEqual(derivative[index], (plus - minus) / (2 * h), places=6)

    def test_stop_and_limit(self):
        x = np.ones((3, 1))
        _, target = forward(x, initial_weights(1, 2))
        _, steps, norm = train(x, target, 2)
        self.assertEqual((steps, norm), (0, 0))
        _, steps, norm = train(x, target + 5, 2, max_steps=1)
        self.assertEqual(steps, 1)
        self.assertGreaterEqual(norm, TOLERANCE)

    def test_learning_modes(self):
        x = np.array([[-1.0], [0.5], [2.0]])
        y = np.array([-1.0, 1.0, 4.0])
        initial = forward(x, initial_weights(1, 4))[1]
        predictions = []
        for decay in (False, True):
            weights, _, _ = train(x, y, 4, decay, max_steps=25)
            predicted = forward(x, weights)[1]
            self.assertLess(np.mean((predicted - y)**2), np.mean((initial - y)**2))
            predictions.append(predicted)
        self.assertFalse(np.allclose(predictions[0], predictions[1]))

    def test_lab_data(self):
        labels, features, y = read_data()
        self.assertEqual(features.shape, (82, 24))
        self.assertEqual(len(labels), 24)
        self.assertEqual(len(y), 82)
        self.assertTrue(np.isfinite(features).all() and np.isfinite(y).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)

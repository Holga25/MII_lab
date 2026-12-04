import math
import unittest

from lab1 import JacobiMethod


class TestJacobiMethod(unittest.TestCase):
    def check_eigenpairs(self, matrix, result):
        size = len(matrix)
        self.assertEqual(len(result.values), size)
        self.assertEqual(len(result.vectors), size)
        for row in result.vectors:
            self.assertEqual(len(row), size)
        for j, value in enumerate(result.values):
            vector = [row[j] for row in result.vectors]
            for i, row in enumerate(matrix):
                product = sum(row[k] * vector[k] for k in range(size))
                self.assertAlmostEqual(product, value * vector[i], delta=1e-7)
            for k in range(size):
                dot = sum(vector[i] * result.vectors[i][k] for i in range(size))
                self.assertAlmostEqual(dot, 1 if j == k else 0, delta=1e-12)

    def test_equal_diagonal(self):
        matrix = [[2, 1], [1, 2]]
        result = JacobiMethod.solve(matrix)
        self.assertEqual(sorted(result.values), [1, 3])
        self.assertEqual(result.sweeps, 1)
        self.check_eigenpairs(matrix, result)

    def test_diagonal_and_single_element(self):
        examples = [
            ([[-4]], [-4]),
            ([[0, 0], [0, 0]], [0, 0]),
            ([[3, 0, 0], [0, -1, 0], [0, 0, 3]], [3, -1, 3]),
        ]
        for matrix, expected_values in examples:
            with self.subTest(matrix=matrix):
                result = JacobiMethod.solve(matrix)
                self.assertEqual(result.values, expected_values)
                self.assertEqual(result.sweeps, 0)
                self.check_eigenpairs(matrix, result)

    def test_matrix_from_lab(self):
        matrix = [
            [1, 4, 7, 10, 13],
            [4, 7, 10, 13, 16],
            [7, 10, 13, 16, 19],
            [10, 13, 16, 19, 22],
            [13, 16, 19, 22, 25],
        ]
        original = [row[:] for row in matrix]
        result = JacobiMethod.solve(matrix, eps=1e-16)
        self.assertEqual(matrix, original)
        self.check_eigenpairs(matrix, result)

    def test_accuracy_counts_both_halves(self):
        matrix = [[0, 0.5], [0.5, 0]]
        # Сумма квадратов равна 0.5. Остановка разрешена только при S < eps.
        self.assertEqual(JacobiMethod.solve(matrix, eps=0.5).sweeps, 1)
        self.assertEqual(JacobiMethod.solve(matrix, eps=0.6).sweeps, 0)

    def test_invalid_matrix(self):
        for matrix in ([], [[1, 2]], [[1, 2], [3, 4]], [[1], [2, 3]],
                       [[math.nan]], [[math.inf]], [[1j]], [["1"]], [[True]]):
            with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                JacobiMethod.solve(matrix)

    def test_invalid_settings(self):
        for eps in (0, -1, math.nan, math.inf):
            with self.subTest(eps=eps), self.assertRaises(ValueError):
                JacobiMethod.solve([[1]], eps=eps)
        for limit in (0, -1, 1.5, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                JacobiMethod.solve([[1]], max_sweeps=limit)

    def test_sweep_limit(self):
        with self.assertRaises(RuntimeError):
            JacobiMethod.solve([[3, 1, 2], [1, 2, 1], [2, 1, 4]], max_sweeps=1)

    def test_numeric_overflow(self):
        with self.assertRaises(ArithmeticError):
            JacobiMethod.solve([[0, 1e200], [1e200, 0]])


if __name__ == "__main__":
    unittest.main(verbosity=2)

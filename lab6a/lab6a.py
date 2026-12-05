import numpy as np


def parameter_counts(n, d, hidden):
    inputs = n * d
    projections = 3 * (d * d + d)
    attention_entries = n * n
    perceptron = (inputs + 1) * hidden + (hidden + 1) * inputs
    return projections, attention_entries, perceptron


def softmax(z):
    """В матрице каждый столбец задает отдельное распределение."""
    z = np.asarray(z, dtype=float)
    exp_z = np.exp(z - np.max(z, axis=0, keepdims=True))
    return exp_z / exp_z.sum(axis=0, keepdims=True)


def self_attention(x, wq, bq, wk, bk, wv, bv):
    q = wq @ x + bq[:, None]
    k = wk @ x + bk[:, None]
    v = wv @ x + bv[:, None]
    return v @ softmax(k.T @ q)


def softmax_jacobian(z):
    y = softmax(z)
    # В ячейке (i, j) получается произведение -y[i] * y[j].
    jacobian = -np.outer(y, y)
    for i in range(len(y)):
        # Сумма остальных вероятностей сохраняет точность при y[i], близком к 1.
        others = sum(y[j] for j in range(len(y)) if j != i)
        jacobian[i, i] = y[i] * others
    return jacobian


def main():
    print("Задача 1. Число параметров при N = 4, D = 2, H = 8")
    params, entries, mlp_params = parameter_counts(4, 2, 8)
    print(f"Веса и смещения для Q, K, V: {params}")
    print(f"Матрица внимания: {entries} элементов, 0 обучаемых параметров")
    print(f"Двухслойный перцептрон: {mlp_params} параметра")

    print("\nЗадача 2. Перестановка входных векторов")
    x = np.array([[1, 0, 2, -1], [0, 1, 1, 2]])
    p = np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 1, 0, 0]])
    wq = np.array([[1, 0], [1, -1]])
    wk = np.array([[0, 1], [1, 0]])
    wv = np.array([[2, 1], [0, -1]])
    bq, bk, bv = np.array([0, 1]), np.array([1, 0]), np.array([1, -1])
    left = self_attention(x @ p, wq, bq, wk, bk, wv, bv)
    right = self_attention(x, wq, bq, wk, bk, wv, bv) @ p
    print("Sa(XP):\n", left.round(5))
    print("Sa(X)P:\n", right.round(5))
    print(f"Наибольшая разность по модулю: {np.max(np.abs(left - right)):.2e}")

    print("\nЗадача 3. Строка i, столбец j: производная y_i по z_j")
    z = [-3, 1, 100, 5, -1]
    for row in softmax_jacobian(z):
        print("  ".join(f"{value: .6e}" for value in row))


if __name__ == "__main__":
    main()

import numpy as np


X = np.array([0.03, 0.19, 0.34, 0.46, 0.78, 0.81, 1.08, 1.18, 1.39, 1.60, 1.65, 1.90])
Y = np.array([0.67, 0.85, 1.05, 1.00, 1.40, 1.50, 1.30, 1.54, 1.55, 1.68, 1.73, 1.60])
INITIAL = {
    "line": [0.0, 0.0],
    "quadratic": [0.0, 0.0, 0.0],
    "relu": [1.0, 1.0, 0.8, -0.5, 0.05, -0.8, 0.5],
}
WEIGHT_COUNT = {"line": 1, "quadratic": 2, "relu": 4}
EPOCHS = 1500


def predict(model, x, params):
    if model == "line":
        w1, b1 = params
        return w1 * x + b1
    if model == "quadratic":
        w1, w2, b1 = params
        return w1 * x**2 + w2 * x + b1
    if model == "relu":
        w11, w12, w21, w22, b11, b12, b21 = params
        a1 = np.maximum(0, w11 * x + b11)
        a2 = np.maximum(0, w12 * x + b12)
        return np.maximum(0, w21 * a1 + w22 * a2 + b21)
    raise ValueError("Неизвестная модель.")


def loss(model, x, y, params, penalty=0.0):
    errors = predict(model, x, params) - y
    weights = params[:WEIGHT_COUNT[model]]
    return (len(X) / len(x)) * (errors @ errors) + penalty * (weights @ weights)


def numerical_gradient(model, x, y, params, penalty=0.0, h=1e-5):
    gradient = np.empty_like(params, dtype=float)
    offset = np.zeros_like(gradient)
    for j in range(len(params)):
        offset[j] = h
        plus = loss(model, x, y, params + offset, penalty)
        minus = loss(model, x, y, params - offset, penalty)
        gradient[j] = (plus - minus) / (2 * h)
        offset[j] = 0
    return gradient


def train(model, method, batch_size, penalty=0.0, epochs=EPOCHS):
    if method not in ("GD", "SGD", "NAG", "Adam"):
        raise ValueError("Неизвестный метод обучения.")
    if not 1 <= batch_size <= len(X) or (method == "GD" and batch_size != len(X)):
        raise ValueError("Для GD нужна вся выборка, для минибатча от 1 до 12 точек.")
    params = np.array(INITIAL[model])
    m = np.zeros_like(params)
    v = np.zeros_like(params)
    rng = np.random.default_rng(42)
    step = 0
    for epoch in range(epochs):
        order = np.arange(len(X)) if batch_size == len(X) else rng.permutation(len(X))
        rate = 0.008 / (1 + epoch / 500)
        for start in range(0, len(X), batch_size):
            batch = order[start:start + batch_size]
            point = params - rate * 0.9 * m if method == "NAG" else params
            grad = numerical_gradient(model, X[batch], Y[batch], point, penalty)
            step += 1
            if method == "NAG":
                m = 0.9 * m + 0.1 * grad
                update = m
            elif method == "Adam":
                m = 0.9 * m + 0.1 * grad
                v = 0.999 * v + 0.001 * grad**2
                m_hat = m / (1 - 0.9**step)
                v_hat = v / (1 - 0.999**step)
                update = m_hat / (np.sqrt(v_hat) + 1e-8)
            else:
                update = grad
            params -= rate * update
    return params

import csv
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


FOLDER = Path(__file__).resolve().parent
SEED = 42
RATE = 0.035
TOLERANCE = 0.005
MAX_STEPS = 4000


def read_data():
    with (FOLDER.parent / "lab3" / "lipo.csv").open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        labels = next(reader)[2:]
        data = np.array([row[1:] for row in reader], dtype=float)
    return labels, data[:, 1:], data[:, 0]


def initial_weights(inputs, width):
    rng = np.random.default_rng(SEED)
    w1 = rng.normal(0, 1 / np.sqrt(inputs), (inputs, width))
    w2 = rng.normal(0, 1 / np.sqrt(width), width)
    return w1, np.zeros(width), w2, np.array(0.0)


def forward(x, weights):
    w1, b1, w2, b2 = weights
    z = x @ w1 + b1
    prediction = np.maximum(0, z) @ w2 + b2
    return z, prediction


def gradients(x, y, weights):
    z, prediction = forward(x, weights)
    output_error = (prediction - y) / len(y)
    w2 = weights[2]
    hidden_error = output_error[:, None] * w2 * (z >= 0)
    dw1 = x.T @ hidden_error
    db1 = hidden_error.sum(axis=0)
    dw2 = np.maximum(0, z).T @ output_error
    db2 = output_error.sum()
    return dw1, db1, dw2, db2


def train(x, y, width, decay=False, max_steps=MAX_STEPS):
    weights = initial_weights(x.shape[1], width)
    for step in range(max_steps + 1):
        grad = gradients(x, y, weights)
        norm = max(np.max(np.abs(g)) for g in grad)
        if norm < TOLERANCE or step == max_steps:
            return weights, step, norm
        rate = RATE / (1 + step / 500) if decay else RATE
        for weight, derivative in zip(weights, grad):
            weight -= rate * derivative


def sensitivities(x, weights):
    w1, _, w2, _ = weights
    z, _ = forward(x, weights)
    slopes = ((z >= 0) * w2) @ w1.T
    return np.mean(np.abs(slopes), axis=0), np.mean(slopes, axis=0)


def compare_on_holdout(features, y):
    x_train, x_test, y_train, y_test = train_test_split(
        features, y, test_size=0.2, random_state=SEED
    )
    # Эффект признака можно оценить, если он меняется в обучающей части.
    varying = x_train.std(axis=0) > 0
    scaler = StandardScaler().fit(x_train[:, varying])
    x_train = scaler.transform(x_train[:, varying])
    x_test = scaler.transform(x_test[:, varying])
    weights, _, _ = train(x_train, y_train, 8)
    library = MLPRegressor(hidden_layer_sizes=(8,), activation="relu", solver="lbfgs",
                           alpha=0, random_state=SEED, max_iter=5000)
    library.fit(x_train, y_train)
    linear = LinearRegression().fit(x_train, y_train)

    print(f"\nОбучение: {len(y_train)}, контроль: {len(y_test)}")
    print("Модель            RMSE обучения   RMSE контроля   R² контроля")
    for name, train_pred, test_pred in [
        ("Своя сеть", forward(x_train, weights)[1], forward(x_test, weights)[1]),
        ("MLPRegressor", library.predict(x_train), library.predict(x_test)),
        ("Регрессия", linear.predict(x_train), linear.predict(x_test)),
    ]:
        print(f"{name:15} {root_mean_squared_error(y_train, train_pred):14.4f}"
              f" {root_mean_squared_error(y_test, test_pred):15.4f} {r2_score(y_test, test_pred):13.4f}")


def main():
    labels, features, y = read_data()
    scaler = StandardScaler().fit(features)
    x = scaler.transform(features)
    archive = {"mean": scaler.mean_, "scale": scaler.scale_, "features": np.array(labels)}
    print(f"Веществ: {len(y)}, признаков: {len(labels)}")
    print("Нейронов   Шаг         Итераций   Норма   Сошелся     RMSE       R²")
    for width in (2, 4, 8, 16, 32):
        for decay in (False, True):
            weights, steps, norm = train(x, y, width, decay)
            _, prediction = forward(x, weights)
            mode = "убывает" if decay else "постоянный"
            status = "да" if norm < TOLERANCE else "нет"
            print(f"{width:8}   {mode:10} {steps:7} {norm:8.5f} {status:7}"
                  f" {root_mean_squared_error(y, prediction):8.4f} {r2_score(y, prediction):8.4f}")
            prefix = "decay" if decay else "fixed"
            for name, value in zip(("w1", "b1", "w2", "b2"), weights):
                archive[f"{prefix}_{width}_{name}"] = value
            if width == 8 and not decay:
                importance, direction = sensitivities(x, weights)
    np.savez(FOLDER / "weights.npz", **archive)
    print("\nЧувствительность сети с 8 нейронами (постоянный шаг)")
    print("Признак   Средний модуль   Средняя производная")
    for j in np.argsort(-importance):
        print(f"{labels[j]:10} {importance[j]:13.4f} {direction[j]:21.4f}")
    baseline = LinearRegression().fit(x, y).predict(x)
    print(f"\nМНК на всей выборке: RMSE = {root_mean_squared_error(y, baseline):.4f},"
          f" R² = {r2_score(y, baseline):.4f}")
    compare_on_holdout(features, y)


if __name__ == "__main__":
    main()

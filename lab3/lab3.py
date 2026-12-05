import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t


@dataclass
class Regression:
    coefficients: np.ndarray
    predicted: np.ndarray
    residuals: np.ndarray
    variance: float
    r_squared: float
    intervals: np.ndarray


def read_data(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        header = next(reader)
        rows = list(reader)
    names = [row[0].strip() for row in rows]
    numbers = np.array([row[1:] for row in rows], dtype=float)
    return names, header[2:], numbers[:, 1:], numbers[:, 0]


def fit_regression(features, y):
    x = np.column_stack((np.ones(len(y)), features))
    n, k = x.shape
    if n <= k:
        raise ValueError("Для оценки дисперсии нужно больше наблюдений, чем коэффициентов.")
    coefficients, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank != k:
        raise ValueError("Столбцы матрицы признаков линейно зависимы.")

    predicted = x @ coefficients
    residuals = y - predicted
    rss = residuals @ residuals
    variance = rss / (n - k)
    total = np.sum((y - y.mean()) ** 2)
    if total == 0:
        raise ValueError("Для постоянного отклика коэффициент R² не определен.")
    r_squared = 1 - rss / total

    covariance = variance * np.linalg.inv(x.T @ x)
    standard_errors = np.sqrt(np.diag(covariance))
    margin = t.ppf(0.975, df=n - k) * standard_errors
    intervals = np.column_stack((coefficients - margin, coefficients + margin))
    return Regression(coefficients, predicted, residuals, variance, r_squared, intervals)


def save_residuals(path, names, y, model):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["Вещество", "logP", "Прогноз", "Остаток"])
        for name, actual, fitted, error in zip(names, y, model.predicted, model.residuals):
            writer.writerow([name, actual, f"{fitted:.6f}", f"{error:.6f}"])


def save_plot(path, y, model):
    figure, (fit, errors) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    fit.scatter(y, model.predicted, s=22, color="#287495", alpha=0.8)
    limits = [min(y.min(), model.predicted.min()), max(y.max(), model.predicted.max())]
    fit.plot(limits, limits, color="#943d29", label="Точное совпадение")
    fit.set(xlabel="Измеренный logP", ylabel="Расчетный logP", title=f"Прогноз для {len(y)} веществ")
    fit.legend()

    errors.scatter(model.predicted, model.residuals, s=22, color="#287495", alpha=0.8)
    errors.axhline(0, color="#943d29", linewidth=1)
    errors.set(xlabel="Расчетный logP", ylabel="Остаток", title="Отклонения от прогноза")
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    folder = Path(__file__).resolve().parent
    names, labels, features, y = read_data(folder / "lipo.csv")
    model = fit_regression(features, y)
    n, p = features.shape
    df = n - p - 1
    adjusted_r2 = 1 - (1 - model.r_squared) * (n - 1) / df
    print(f"Веществ: {n}, признаков: {p}, степеней свободы: {df}")
    print(f"Дисперсия ошибки s² = {model.variance:.4f}")
    print(f"Стандартная ошибка s = {np.sqrt(model.variance):.4f}")
    print(f"R² = {model.r_squared:.4f}, скорректированный R² = {adjusted_r2:.4f}")
    print(f"RMSE = {np.sqrt(np.mean(model.residuals ** 2)):.4f}")
    print("\nКоэффициент         Оценка      Нижняя      Верхняя  (95%)")
    for label, estimate, (low, high) in zip(["Константа"] + labels, model.coefficients, model.intervals):
        print(f"{label:15} {estimate:10.4f} {low:11.4f} {high:11.4f}")

    scaled = model.coefficients[1:] * features.std(axis=0) / y.std()
    print("\nСтандартизированные коэффициенты по убыванию модуля:")
    for j in np.argsort(-np.abs(scaled)):
        print(f"{labels[j]:10} {scaled[j]:8.4f}")
    save_residuals(folder / "residuals.csv", names, y, model)
    save_plot(folder / "regression.png", y, model)
    print("\nОстатки сохранены в residuals.csv, графики в regression.png.")


if __name__ == "__main__":
    main()

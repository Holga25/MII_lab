from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


MATRIX_COUNT = 5000
SEED = 42


def random_matrix(size, distribution, rng):
    if distribution == "normal":
        a = rng.normal(0, 1, size=(size, size))
    elif distribution == "signs":
        a = rng.choice([-1, 1], size=(size, size))
    else:
        raise ValueError("Неизвестное распределение элементов.")
    return a + a.T


def central_gap(matrix):
    eigenvalues = np.linalg.eigvalsh(matrix)
    middle = len(eigenvalues) // 2
    return eigenvalues[middle] - eigenvalues[middle - 1]


def normalize_gaps(gaps):
    mean_gap = np.mean(gaps)
    if mean_gap == 0:
        raise ValueError("Средний интервал равен нулю, нормировка невозможна.")
    return gaps / mean_gap


def wigner_density(s):
    return np.pi * s / 2 * np.exp(-np.pi * s**2 / 4)


def main():
    rng = np.random.default_rng(SEED)
    sizes = [2, 4, 16]
    distributions = [("normal", "Нормальное"), ("signs", "Знаки −1 и +1")]
    figure, axes = plt.subplots(3, 2, figsize=(10, 9), sharex=True, layout="constrained")
    print(f"Матриц в каждом ансамбле: {MATRIX_COUNT}")
    print("Распределение    Размер  Средний интервал  Среднее s  Доля s < 0,1  Доля s < 1")
    for row, size in enumerate(sizes):
        for column, (distribution, title) in enumerate(distributions):
            gaps = np.empty(MATRIX_COUNT)
            for i in range(MATRIX_COUNT):
                matrix = random_matrix(size, distribution, rng)
                gaps[i] = central_gap(matrix)
            s = normalize_gaps(gaps)
            print(f"{title:16} {size:6} {gaps.mean():16.4f} {s.mean():10.4f}"
                  f" {np.mean(s < 0.1):13.2%} {np.mean(s < 1):11.2%}")
            if size == 2 and distribution == "signs":
                for gap in (0, 4, 4 * np.sqrt(2)):
                    count = np.count_nonzero(np.isclose(gaps, gap))
                    print(f"  Интервал {gap:.4f}: {count} из {MATRIX_COUNT}")

            ax = axes[row, column]
            bins = np.arange(0, s.max() + 0.1, 0.1)
            ax.hist(s, bins=bins, density=True, color="#80b6d2", label="Эксперимент")
            x = np.linspace(0, max(4, s.max()), 400)
            ax.plot(x, wigner_density(x), color="#a33620", lw=2, label="Формула Вигнера")
            ax.set_title(f"{title}, {size} × {size}")
            ax.set_ylabel("Плотность")
            if row == len(sizes) - 1:
                ax.set_xlabel("Нормированный интервал s")
    axes[0, 0].set_xlim(left=0)
    axes[0, 0].legend()
    path = Path(__file__).with_name("intervals.png")
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print(f"Графики сохранены в {path.name}")


if __name__ == "__main__":
    main()

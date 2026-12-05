import matplotlib.pyplot as plt
import numpy as np


def f(z):
    return 1 - 0.5 * np.exp(-10 * (z - 0.65)**2) - 0.45 * np.exp(-50 * (z - 0.35)**2)


def golden_section(function, left, right, tolerance=1e-10):
    if right <= left or tolerance <= 0:
        raise ValueError("Нужен непустой интервал и положительная точность.")
    ratio = (np.sqrt(5) - 1) / 2
    c = right - ratio * (right - left)
    d = left + ratio * (right - left)
    fc, fd = function(c), function(d)
    while right - left > tolerance:
        if fc <= fd:
            right, d, fd = d, c, fc
            c = right - ratio * (right - left)
            fc = function(c)
        else:
            left, c, fc = c, d, fd
            d = left + ratio * (right - left)
            fd = function(d)
    return (left + right) / 2


def plot_minimum(path):
    z_min = golden_section(f, 0.35, 0.40)
    z = np.linspace(-0.2, 1.3, 600)
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    ax.plot(z, f(z), color="#246886", label="f(z)")
    ax.scatter(z_min, f(z_min), color="#ab4428", zorder=3, label="Минимум")
    ax.set(xlabel="z", ylabel="f(z)", title="Минимум функции")
    ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return z_min

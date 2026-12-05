import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from minimum import f, plot_minimum
from training import EPOCHS, WEIGHT_COUNT, X, Y, predict, train


FOLDER = Path(__file__).resolve().parent
MODELS = {"line": "Прямая", "quadratic": "Парабола", "relu": "Сеть ReLU"}
RUNS = [("GD", 12), ("SGD", 3), ("SGD", 6), ("NAG", 3), ("NAG", 6),
        ("Adam", 3), ("Adam", 6)]


def plot_models(fits, path, penalty):
    x = np.linspace(min(X), max(X), 250)
    fig, axes = plt.subplots(3, 3, figsize=(11, 7.5), sharex=True, sharey=True,
                             layout="constrained")
    groups = [["GD", "SGD"], ["NAG"], ["Adam"]]
    styles = {12: ("#444444", "-"), 3: ("#00739D", "--"), 6: ("#B64E28", "-.")}
    for row, model in enumerate(MODELS):
        for col, methods in enumerate(groups):
            ax = axes[row, col]
            for method, batch in RUNS:
                if method in methods:
                    color, style = styles[batch]
                    ax.plot(x, predict(model, x, fits[model, method, batch]),
                            color=color, linestyle=style, label=f"{method}, B={batch}")
            ax.scatter(X, Y, s=12, color="black", zorder=3)
            if row == 0:
                ax.set_title(" и ".join(methods))
                ax.legend(fontsize=8, loc="lower right")
            if col == 0:
                ax.set_ylabel(MODELS[model] + "\ny")
            if row == 2:
                ax.set_xlabel("x")
    fig.suptitle(f"Предсказания моделей и исходные точки (λ = {penalty:g})")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    z = plot_minimum(FOLDER / "minimum.png")
    print(f"Задача 1. Минимум: z = {z:.6f}, f(z) = {f(z):.6f}")
    with (FOLDER / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["task", "model", "method", "batch", "lambda", "epochs",
                         "updates", "SSE", "squared_weights", "objective", "parameters"])
        for penalty in [0.0, 0.2]:
            fits = {}
            previous_task = None
            for method, batch in RUNS:
                if penalty:
                    task = "5*"
                else:
                    task = {"GD": "2", "SGD": "3", "NAG": "4", "Adam": "4"}[method]
                if task != previous_task:
                    print(f"\nЗадача {task}. Штраф λ = {penalty:g}")
                    print("Метод  Размер  Модель       Сумма квадратов ошибок   Значение со штрафом")
                    previous_task = task
                for model, name in MODELS.items():
                    params = train(model, method, batch, penalty)
                    fits[model, method, batch] = params
                    sse = np.sum((predict(model, X, params) - Y)**2)
                    squared_weights = np.sum(params[:WEIGHT_COUNT[model]]**2)
                    objective = sse + penalty * squared_weights
                    writer.writerow([task, model, method, batch, penalty, EPOCHS,
                                     EPOCHS * (len(X) // batch), sse, squared_weights,
                                     objective, " ".join(f"{p:.12g}" for p in params)])
                    print(f"{method:5} {batch:6}  {name:10}  {sse:20.6f}  {objective:21.6f}")
            filename = "models_penalty.png" if penalty else "models.png"
            plot_models(fits, FOLDER / filename, penalty)


if __name__ == "__main__":
    main()

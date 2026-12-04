from dataclasses import dataclass
from math import hypot, isfinite, sqrt


@dataclass
class EigenResult:
    """Числу values[j] соответствует столбец j матрицы vectors."""

    values: list[float]
    vectors: list[list[float]]
    sweeps: int


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Ожидалось действительное число типа int или float.")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError("Число слишком велико для типа float.") from error
    if not isfinite(number):
        raise ValueError("Все числа должны быть конечными.")
    return number


class MatrixValidator:
    @staticmethod
    def checked_copy(matrix):
        if not isinstance(matrix, (list, tuple)) or not matrix:
            raise ValueError("Матрица должна содержать хотя бы одну строку.")
        size = len(matrix)
        result = []
        for row in matrix:
            if not isinstance(row, (list, tuple)) or len(row) != size:
                raise ValueError("Матрица должна быть квадратной.")
            result.append([_finite_number(value) for value in row])

        for p in range(size):
            for q in range(p + 1, size):
                if matrix[p][q] != matrix[q][p]:
                    raise ValueError("Матрица должна быть симметричной.")
        return result


def _off_diagonal_sum(a):
    # Каждая пара симметричных элементов входит в сумму дважды.
    total = 0.0
    for p in range(len(a)):
        for q in range(p + 1, len(a)):
            total += 2.0 * (a[p][q] * a[p][q])
    return total


def _rotate(a, vectors, p, q):
    pivot = a[p][q]
    if pivot == 0:
        return

    ratio = (0.5 * a[q][q] - 0.5 * a[p][p]) / pivot
    denominator = abs(ratio) + hypot(ratio, 1.0)
    if not isfinite(denominator):
        raise ArithmeticError("При вычислении угла превышен диапазон float.")
    tangent = 1.0 / denominator
    if ratio < 0:
        tangent = -tangent
    cosine = 1.0 / sqrt(1.0 + tangent * tangent)
    sine = tangent * cosine

    a[p][p] -= pivot * tangent
    a[q][q] += pivot * tangent
    a[p][q] = a[q][p] = 0.0
    factor = sine / (1.0 + cosine)
    for r in range(len(a)):
        if r != p and r != q:
            rp, rq = a[r][p], a[r][q]
            a[r][p] = a[p][r] = rp - sine * (rq + factor * rp)
            a[r][q] = a[q][r] = rq + sine * (rp - factor * rq)

        vp, vq = vectors[r][p], vectors[r][q]
        vectors[r][p] = vp * cosine - vq * sine
        vectors[r][q] = vp * sine + vq * cosine


class JacobiMethod:
    @staticmethod
    def solve(matrix, eps=1e-12, max_sweeps=100):
        """Находит собственные числа и векторы симметричной матрицы."""
        a = MatrixValidator.checked_copy(matrix)
        eps = _finite_number(eps)
        if eps <= 0:
            raise ValueError("Точность eps должна быть положительной.")
        if type(max_sweeps) is not int or max_sweeps < 1:
            raise ValueError("Лимит обходов должен быть положительным целым числом.")

        size = len(a)
        vectors = [[0.0] * size for _ in range(size)]
        for i in range(size):
            vectors[i][i] = 1.0

        for sweep in range(max_sweeps + 1):
            total = _off_diagonal_sum(a)
            values = [a[i][i] for i in range(size)]
            if not isfinite(total) or not all(isfinite(x) for x in values):
                raise ArithmeticError("При вычислениях превышен диапазон float.")
            if total < eps:
                return EigenResult(values, vectors, sweep)
            if sweep == max_sweeps:
                break
            for p in range(size):
                for q in range(p + 1, size):
                    _rotate(a, vectors, p, q)
        raise RuntimeError("За заданное число обходов точность не достигнута.")


def main():
    matrix = [
        [2, 1],
        [1, 2],
    ]
    result = JacobiMethod.solve(matrix)
    print("Собственное число | Собственный вектор")
    for j, value in enumerate(result.values):
        vector = [f"{row[j]:.6f}" for row in result.vectors]
        print(f"{value:17.6f} | ({', '.join(vector)})")
    print(f"Число обходов: {result.sweeps}")


if __name__ == "__main__":
    main()

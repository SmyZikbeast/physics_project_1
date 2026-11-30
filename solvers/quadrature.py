"""Квадратура Симпсона для данных на неравномерной сетке."""

from __future__ import annotations

import numpy as np


def simpson_nonuniform(x, y) -> float:
    """Интегрирует табличную функцию по неравномерной сетке.

    На каждой паре интервалов используется интегрирование квадратичного
    интерполянта через три соседние точки. Если число интервалов нечётное,
    последний интервал интегрируется по формуле трапеций.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.ndim != 1 or y.ndim != 1 or x.size != y.size:
        raise ValueError("x и y должны быть одномерными массивами одинаковой длины.")
    if x.size < 2:
        raise ValueError("Для интегрирования нужны как минимум две точки.")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("x и y должны содержать только конечные значения.")

    h = np.diff(x)
    if np.any(h <= 0.0):
        raise ValueError("Узлы x должны строго возрастать.")

    intervals = x.size - 1
    stop = intervals if intervals % 2 == 0 else intervals - 1
    integral = 0.0

    for i in range(0, stop, 2):
        h0 = x[i + 1] - x[i]
        h1 = x[i + 2] - x[i + 1]
        span = h0 + h1
        w0 = 2.0 - h1 / h0
        w1 = span * span / (h0 * h1)
        w2 = 2.0 - h0 / h1
        integral += span / 6.0 * (
            w0 * y[i] + w1 * y[i + 1] + w2 * y[i + 2]
        )

    if intervals % 2 == 1:
        integral += 0.5 * (x[-1] - x[-2]) * (y[-2] + y[-1])

    return float(integral)


def dissipative_work(result) -> dict[str, float]:
    """Вычисляет работу сопротивления воздуха и внутреннего демпфирования.

    Мощности интегрируются по каждому шагу Эрмита отдельно. Разбиение по
    шагам не переносит квадратуру через точки переключения режимов.
    Возвращаются положительные величины рассеянной энергии в джоулях.
    """
    from model.physics import dissipation_power_dimless
    from solvers.rk4_adaptive import hermite_eval

    params = result.params
    drag_work_dimless = 0.0
    damping_work_dimless = 0.0

    for step in result.steps:
        midpoint = hermite_eval(step, 0.5)
        states = (step.y0, midpoint, step.y1)
        powers = [
            dissipation_power_dimless(float(state[1]), params.dimless, step.regime)
            for state in states
        ]
        h = step.tau1 - step.tau0
        drag_work_dimless += h / 6.0 * (
            powers[0][0] + 4.0 * powers[1][0] + powers[2][0]
        )
        damping_work_dimless += h / 6.0 * (
            powers[0][1] + 4.0 * powers[1][1] + powers[2][1]
        )

    energy_scale = params.scales.E0
    drag_j = drag_work_dimless * energy_scale
    damping_j = damping_work_dimless * energy_scale
    return {
        "air_drag_J": float(drag_j),
        "internal_damping_J": float(damping_j),
        "total_J": float(drag_j + damping_j),
    }


def dissipative_work_history(result) -> dict[str, np.ndarray]:
    """Возвращает накопленную работу диссипативных сил во времени."""
    from model.physics import dissipation_power_dimless
    from solvers.rk4_adaptive import hermite_eval

    params = result.params
    time = [0.0]
    drag_history = [0.0]
    damping_history = [0.0]
    drag_total = 0.0
    damping_total = 0.0

    for step in result.steps:
        midpoint = hermite_eval(step, 0.5)
        states = (step.y0, midpoint, step.y1)
        powers = [
            dissipation_power_dimless(float(state[1]), params.dimless, step.regime)
            for state in states
        ]
        h = step.tau1 - step.tau0
        drag_total += h / 6.0 * (
            powers[0][0] + 4.0 * powers[1][0] + powers[2][0]
        )
        damping_total += h / 6.0 * (
            powers[0][1] + 4.0 * powers[1][1] + powers[2][1]
        )
        time.append(step.tau1 * params.scales.T0)
        drag_history.append(drag_total * params.scales.E0)
        damping_history.append(damping_total * params.scales.E0)

    return {
        "time_s": np.asarray(time, dtype=float),
        "air_drag_J": np.asarray(drag_history, dtype=float),
        "internal_damping_J": np.asarray(damping_history, dtype=float),
    }

# -*- coding: utf-8 -*-
"""Уточнение конца ветви n_max=3 на границе EA0=4000 Н."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import root_scalar

from model.params import BungeeParams
from solvers.shooting import calculate_residuals

EA_MAX = 4000.0
L_MIN = 15.0
L_MAX = 60.0
TARGET_N = 3.0
ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--l-min", type=float, default=55.50)
    parser.add_argument("--l-max", type=float, default=55.70)
    parser.add_argument("--samples", type=int, default=21)
    parser.add_argument("--xtol", type=float, default=1e-7)
    args = parser.parse_args()

    if not (L_MIN <= args.l_min < args.l_max <= L_MAX):
        parser.error("Require 15 <= --l-min < --l-max <= 60")
    if args.samples < 3:
        parser.error("--samples must be >= 3")

    params = BungeeParams()
    cache: dict[float, tuple[float, float]] = {}

    def evaluate_at_upper_bound(L0: float) -> tuple[float, float]:
        key = round(float(L0), 10)
        if key not in cache:
            residual = calculate_residuals(
                float(L0),
                EA_MAX,
                params,
                target_n=TARGET_N,
                target_clearance=0.0,
            )
            cache[key] = (float(residual[0]), float(residual[1]))
        return cache[key]

    grid = np.linspace(args.l_min, args.l_max, args.samples)
    values: list[float] = []
    print("УТОЧНЕНИЕ КОНЦА ВЕТВИ n_max = 3")
    print(f"Фиксированная жёсткость: EA0={EA_MAX:.1f} Н")
    print("Решается уравнение n_max(L0, EA_MAX)-3 = 0 методом секущих.\n")

    for L0 in grid:
        f_n, clearance = evaluate_at_upper_bound(float(L0))
        values.append(f_n)
        print(
            f"L0={L0:.6f} м | n_max-3={f_n:+.9e} | "
            f"запас={clearance:.6f} м"
        )

    brackets = []
    exact_points = []
    for i, f_value in enumerate(values):
        if abs(f_value) <= 1e-10:
            exact_points.append(float(grid[i]))
        if i and values[i - 1] * f_value < 0.0:
            brackets.append((float(grid[i - 1]), float(grid[i])))

    if exact_points:
        endpoint_L0 = exact_points[0]
        method = "sampled point (residual <= 1e-10)"
    elif brackets:
        left, right = brackets[0]
        print(f"\nСмена знака на интервале L0=[{left:.8f}, {right:.8f}] м.")
        result = root_scalar(
            lambda length: evaluate_at_upper_bound(float(length))[0],
            x0=left,
            x1=right,
            method="secant",
            xtol=args.xtol,
            rtol=1e-12,
            maxiter=80,
        )
        endpoint_L0 = float(result.root)
        f_endpoint, _ = evaluate_at_upper_bound(endpoint_L0)
        if not result.converged or abs(f_endpoint) > 1e-8:
            raise RuntimeError(
                "Secant did not verify the endpoint: "
                f"converged={result.converged}, residual={f_endpoint:.3e}"
            )
        method = "secant"
    else:
        print("\nНа выбранном интервале смена знака не обнаружена.")
        print(f"Диапазон невязки: [{min(values):+.6e}, {max(values):+.6e}]")
        print("Измените границы --l-min и --l-max, чтобы включить конец ветви.")
        return

    f_endpoint, clearance = evaluate_at_upper_bound(endpoint_L0)
    n_max = TARGET_N + f_endpoint

    FIGURES.mkdir(parents=True, exist_ok=True)
    output = FIGURES / "inverse_branch_endpoint_exact.csv"
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["L0_m", "EA0_N", "n_max", "n_residual", "clearance_m", "method"],
        )
        writer.writeheader()
        writer.writerow({
            "L0_m": f"{endpoint_L0:.10f}",
            "EA0_N": f"{EA_MAX:.8f}",
            "n_max": f"{n_max:.12f}",
            "n_residual": f"{f_endpoint:.12e}",
            "clearance_m": f"{clearance:.10f}",
            "method": method,
        })

    print("\nКонечная точка ветви:")
    print(f"L0 = {endpoint_L0:.8f} м")
    print(f"EA0 = {EA_MAX:.2f} Н")
    print(f"n_max = {n_max:.12f}")
    print(f"n_max residual = {f_endpoint:+.3e}")
    print(f"Минимальный запас высоты = {clearance:.6f} м")
    print(f"Условие обычного прыжка: {'выполнено' if clearance >= 0.5 else 'не выполнено'}")
    print(f"Условие диппинга: {'не выполнено' if abs(clearance) > 1e-6 else 'выполнено'}")
    print(f"Прямых расчётов: {len(cache)}")
    print(f"Таблица: {output}")


if __name__ == "__main__":
    main()

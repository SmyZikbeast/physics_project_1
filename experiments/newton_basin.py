"""Карта начальных приближений для двумерного метода Ньютона."""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
from pathlib import Path

import numpy as np

from model.params import BungeeParams
from solvers.shooting import newton_solve

L_MIN, L_MAX = 15.0, 60.0
EA_MIN, EA_MAX = 500.0, 4000.0
ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"


def solve_start(params: BungeeParams, L0: float, EA0: float, target_clearance: float, max_iter: int, tol: float) -> dict:
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        result = newton_solve(
            params,
            initial_L0=L0,
            initial_EA0=EA0,
            target_n=3.0,
            target_clearance=target_clearance,
            max_iter=max_iter,
            tol=tol,
        )

    residuals = np.asarray(result["residuals"], dtype=float)
    norm = float(np.linalg.norm(residuals / np.array([1.0, 10.0])))
    return {
        "start_L0": L0,
        "start_EA0": EA0,
        "converged": bool(result["converged"]),
        "L0": float(result["L0"]),
        "EA0": float(result["EA0"]),
        "n_max": float(result["n_max"]),
        "clearance": float(result["min_clearance"]),
        "residual_n": float(residuals[0]),
        "residual_clearance": float(residuals[1]),
        "norm": norm,
        "iterations": int(result["iterations"]),
        "message": result["message"],
        "simulation_count": int(result["simulation_count"]),
        "n_rhs_evals": int(result["n_rhs_evals"]),
    }


def save_plot(rows: list[dict], path: Path, target_clearance: float) -> None:
    import matplotlib.pyplot as plt

    successful = [row for row in rows if row["converged"]]
    failed = [row for row in rows if not row["converged"]]
    fig, ax = plt.subplots(figsize=(8, 6))
    if failed:
        ax.scatter(
            [row["start_L0"] for row in failed],
            [row["start_EA0"] for row in failed],
            marker="x",
            label="Нет сходимости",
        )
    if successful:
        ax.scatter(
            [row["start_L0"] for row in successful],
            [row["start_EA0"] for row in successful],
            marker="o",
            label="Сходимость",
        )
    ax.set_xlabel(r"Начальное $L_0$, м")
    ax.set_ylabel(r"Начальное $EA_0$, Н")
    ax.set_title(f"Область сходимости метода Ньютона, h = {target_clearance:g} м")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-clearance", type=float, default=0.0)
    parser.add_argument("--l-starts", type=int, default=9)
    parser.add_argument("--ea-starts", type=int, default=9)
    parser.add_argument("--max-iter", type=int, default=20)
    parser.add_argument("--tol", type=float, default=1e-3)
    args = parser.parse_args()

    if args.l_starts < 2 or args.ea_starts < 2:
        parser.error("Число начальных приближений по каждой оси должно быть не меньше двух.")

    params = BungeeParams()
    l_values = np.linspace(L_MIN, L_MAX, args.l_starts)
    ea_values = np.linspace(EA_MIN, EA_MAX, args.ea_starts)
    rows = []

    total = len(l_values) * len(ea_values)
    print("УЧАСТНИК 3 — КАРТА СХОДИМОСТИ МЕТОДА НЬЮТОНА")
    print(f"Целевые условия: n_max = 3, запас высоты = {args.target_clearance:g} м")
    print(f"Начальных приближений: {total}")

    for L0 in l_values:
        for EA0 in ea_values:
            row = solve_start(
                params,
                float(L0),
                float(EA0),
                args.target_clearance,
                args.max_iter,
                args.tol,
            )
            rows.append(row)
            status = "OK" if row["converged"] else "--"
            print(
                f"{status} ({L0:6.2f}, {EA0:7.1f}) -> "
                f"({row['L0']:7.3f}, {row['EA0']:8.3f}), "
                f"||F||={row['norm']:.3e}"
            )

    FIGURES.mkdir(parents=True, exist_ok=True)
    csv_path = FIGURES / f"newton_basin_clearance_{args.target_clearance:g}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    successful = [row for row in rows if row["converged"]]
    total_simulations = sum(row["simulation_count"] for row in rows)
    total_rhs = sum(row["n_rhs_evals"] for row in rows)
    print("\nИтоги:")
    print(f"  Сошлось: {len(successful)} из {total}")
    print(f"  Запуски прямого интегратора: {total_simulations}")
    print(f"  Суммарное число вызовов правой части: {total_rhs}")
    print(f"  Таблица: {csv_path}")

    try:
        plot_path = FIGURES / f"newton_basin_clearance_{args.target_clearance:g}.png"
        save_plot(rows, plot_path, args.target_clearance)
        print(f"  График: {plot_path}")
    except ImportError:
        print("  Matplotlib не установлен; график не построен.")


if __name__ == "__main__":
    main()

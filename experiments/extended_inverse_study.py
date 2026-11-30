# -*- coding: utf-8 -*-
"""Поиск ветвей, на которых выполняется условие n_max = 3."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.optimize import root_scalar

from model.params import BungeeParams
from solvers.shooting import calculate_residuals


EA_MIN = 500.0
EA_MAX = 4000.0
L_MIN = 15.0
L_MAX = 60.0
TARGET_N = 3.0
NORMAL_CLEARANCE = 0.5

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"


@dataclass
class Counters:
    simulations: int = 0
    secant_success: int = 0
    secant_failure: int = 0


class ResidualEvaluator:
    """Memoized access to the direct integrator through calculate_residuals."""

    def __init__(self, params: BungeeParams):
        self.params = params
        self.cache: dict[tuple[float, float], tuple[float, float]] = {}
        self.counters = Counters()

    def __call__(self, L0: float, EA0: float) -> tuple[float, float]:
        key = (round(float(L0), 8), round(float(EA0), 8))
        if key not in self.cache:
            residuals = calculate_residuals(
                float(L0),
                float(EA0),
                self.params,
                target_n=TARGET_N,
                target_clearance=0.0,
            )
            self.cache[key] = (float(residuals[0]), float(residuals[1]))
            self.counters.simulations += 1
        return self.cache[key]


def sign_change(a: float, b: float) -> bool:
    return (a == 0.0) or (b == 0.0) or (a < 0.0 < b) or (b < 0.0 < a)


def find_ea_roots_at_length(
    L0: float,
    evaluate: ResidualEvaluator,
    ea_grid: np.ndarray,
    residual_tol: float = 1e-8,
) -> list[float]:
    """Find sign-changing roots using secant; only accept essentially exact grid hits."""
    values = [evaluate(L0, float(ea))[0] for ea in ea_grid]
    roots: list[float] = []

    for i, (ea, value) in enumerate(zip(ea_grid, values)):
        if abs(value) <= residual_tol:
            roots.append(float(ea))
        if i == 0:
            continue
        ea_left = float(ea_grid[i - 1])
        ea_right = float(ea)
        f_left = values[i - 1]
        f_right = value
        if not sign_change(f_left, f_right) or f_left == 0.0 or f_right == 0.0:
            continue

        try:
            result = root_scalar(
                lambda ea0: evaluate(L0, float(ea0))[0],
                x0=ea_left,
                x1=ea_right,
                method="secant",
                xtol=1e-3,
                rtol=1e-9,
                maxiter=60,
            )
        except (ValueError, RuntimeError, OverflowError, ZeroDivisionError):
            evaluate.counters.secant_failure += 1
            continue

        if not result.converged:
            evaluate.counters.secant_failure += 1
            continue

        root = float(result.root)
        if not (EA_MIN <= root <= EA_MAX):
            evaluate.counters.secant_failure += 1
            continue

        f_root = evaluate(L0, root)[0]
        if abs(f_root) <= residual_tol and all(abs(root - old) > 0.5 for old in roots):
            roots.append(root)
            evaluate.counters.secant_success += 1
        else:
            evaluate.counters.secant_failure += 1

    roots.sort()
    unique: list[float] = []
    for root in roots:
        if not unique or abs(root - unique[-1]) > 0.5:
            unique.append(root)
    return unique


def build_tracks(samples: list[tuple[float, list[float], list[float]]]) -> list[list[dict[str, float]]]:
    """Connect roots at adjacent L0 values by nearest EA0 (branch tracking)."""
    tracks: list[list[dict[str, float]]] = []

    for l_index, (L0, roots, clearances) in enumerate(samples):
        pairs = list(zip(roots, clearances))
        active = [t for t in tracks if t[-1]["l_index"] == l_index - 1]
        candidates: list[tuple[float, int, int]] = []
        for ti, track in enumerate(active):
            for ri, (ea, _) in enumerate(pairs):
                candidates.append((abs(track[-1]["EA0"] - ea), ti, ri))
        candidates.sort()

        used_tracks: set[int] = set()
        used_roots: set[int] = set()
        for distance, ti, ri in candidates:
            if ti in used_tracks or ri in used_roots:
                continue
            if distance > 0.45 * (EA_MAX - EA_MIN):
                continue
            track = active[ti]
            ea, clearance = pairs[ri]
            track.append({"l_index": float(l_index), "L0": L0, "EA0": ea, "clearance": clearance})
            used_tracks.add(ti)
            used_roots.add(ri)

        for ri, (ea, clearance) in enumerate(pairs):
            if ri not in used_roots:
                tracks.append([{"l_index": float(l_index), "L0": L0, "EA0": ea, "clearance": clearance}])

    return tracks


def save_csv(path: Path, tracks: list[list[dict[str, float]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["branch", "L0_m", "EA0_N", "n_max", "clearance_m", "normal_jump_ok"])
        for branch_id, track in enumerate(tracks, start=1):
            for point in track:
                L0 = point["L0"]
                EA0 = point["EA0"]
                clearance = point["clearance"]
                writer.writerow([
                    branch_id,
                    f"{L0:.8f}",
                    f"{EA0:.8f}",
                    f"{TARGET_N:.8f}",
                    f"{clearance:.8f}",
                    int(clearance >= NORMAL_CLEARANCE),
                ])


def save_plot(path: Path, tracks: list[list[dict[str, float]]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib не установлен; график не построен.")
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)

    for branch_id, track in enumerate(tracks, start=1):
        if not track:
            continue
        l_values = [p["L0"] for p in track]
        ea_values = [p["EA0"] for p in track]
        c_values = [p["clearance"] for p in track]
        axes[0].plot(l_values, ea_values, marker="o", ms=3, label=f"Ветвь {branch_id}")
        axes[1].plot(l_values, c_values, marker="o", ms=3, label=f"Ветвь {branch_id}")

    axes[0].set_ylabel(r"$EA_0$, N")
    axes[0].set_title(r"Ветвь решений $n_{max}=3$")
    axes[0].grid(True, alpha=0.3)
    axes[1].axhline(NORMAL_CLEARANCE, linestyle="--", label="Порог обычного прыжка: 0.5 м")
    axes[1].axhline(0.0, linestyle=":", label="Условие диппинга: 0 м")
    axes[1].set_xlabel(r"$L_0$, m")
    axes[1].set_ylabel("Minimum clearance, m")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    if len(tracks) > 1:
        axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_scan(l_points: int, ea_points: int, make_plot: bool = True) -> None:
    params = BungeeParams()
    evaluator = ResidualEvaluator(params)
    l_grid = np.linspace(L_MIN, L_MAX, l_points)
    ea_grid = np.linspace(EA_MIN, EA_MAX, ea_points)

    print("ПОИСК ВЕТВИ РЕШЕНИЙ ОБРАТНОЙ ЗАДАЧИ")
    print(f"Область поиска: L0=[{L_MIN:g}, {L_MAX:g}] м, EA0=[{EA_MIN:g}, {EA_MAX:g}] Н")
    print(f"Сетка: {l_points} значений L0 x {ea_points} значений EA0")
    print("Невязки: [n_max - 3, минимальный запас высоты]")
    print("Каждая новая пара параметров требует прямого моделирования.\n")

    samples: list[tuple[float, list[float], list[float]]] = []
    for L0 in l_grid:
        roots = find_ea_roots_at_length(float(L0), evaluator, ea_grid)
        clearances = [evaluator(float(L0), ea)[1] for ea in roots]
        samples.append((float(L0), roots, clearances))
        if roots:
            summary = "; ".join(
                f"EA0={ea:.2f} Н, запас={clearance:.3f} м"
                for ea, clearance in zip(roots, clearances)
            )
            print(f"L0={L0:6.2f} м: {summary}")
        else:
            print(f"L0={L0:6.2f} м: корень n_max=3 в заданном диапазоне EA0 не найден")

    tracks = build_tracks(samples)
    csv_path = FIGURES / "inverse_branch_extended.csv"
    plot_path = FIGURES / "inverse_branch_extended.png"
    save_csv(csv_path, tracks)
    if make_plot:
        save_plot(plot_path, tracks)

    print("\nСводка по найденным ветвям:")
    for branch_id, track in enumerate(tracks, start=1):
        if not track:
            continue
        clearances = [p["clearance"] for p in track]
        min_point = min(track, key=lambda p: p["clearance"])
        max_point = max(track, key=lambda p: p["clearance"])
        normal_ok = all(c >= NORMAL_CLEARANCE for c in clearances)
        has_dip_crossing = any(
            sign_change(track[i - 1]["clearance"], track[i]["clearance"])
            for i in range(1, len(track))
        )
        print(f"Ветвь {branch_id}: {len(track)} точек")
        print(
            f"  диапазон запаса высоты: {min(clearances):.4f} .. {max(clearances):.4f} м"
        )
        print(
            f"  минимум при L0={min_point['L0']:.3f} м, "
            f"EA0={min_point['EA0']:.3f} Н"
        )
        print(f"  условие обычного прыжка (запас >= 0.5 м): {'выполнено' if normal_ok else 'нарушено'}")
        print(f"  смена знака для диппинга (запас = 0): {'есть' if has_dip_crossing else 'не обнаружена'}")

    print("\nВычислительные затраты:")
    print(f"Прямые расчёты (уникальные пары параметров): {evaluator.counters.simulations}")
    print(f"Успешные решения методом секущих: {evaluator.counters.secant_success}")
    print(f"Неудачные попытки метода секущих: {evaluator.counters.secant_failure}")
    print(f"Сохранено вычисленных точек: {len(evaluator.cache)}")
    print(f"Таблица: {csv_path}")
    if make_plot:
        print(f"График: {plot_path}")

    # The outer 1D equation for dipping is clearance(L0, EA0(L0)) = 0.
    # Only attempt its secant solve when sampled points actually bracket zero.
    for branch_id, track in enumerate(tracks, start=1):
        brackets = []
        for i in range(1, len(track)):
            a = track[i - 1]
            b = track[i]
            if sign_change(a["clearance"], b["clearance"]):
                brackets.append((a, b))
        if not brackets:
            continue

        left, right = brackets[0]
        print(f"\nНа ветви {branch_id} найден интервал диппинга; уточнение внешним методом секущих.")

        def branch_clearance(L0: float) -> float:
            roots = find_ea_roots_at_length(float(L0), evaluator, ea_grid)
            if not roots:
                raise ValueError(f"No inner n_max=3 root at L0={L0}")
            ea = min(roots, key=lambda candidate: abs(candidate - left["EA0"]))
            return evaluator(float(L0), ea)[1]

        try:
            outer = root_scalar(
                branch_clearance,
                x0=left["L0"],
                x1=right["L0"],
                method="secant",
                xtol=1e-3,
                rtol=1e-9,
                maxiter=40,
            )
            if outer.converged and L_MIN <= outer.root <= L_MAX:
                print(f"Кандидат диппинга: L0={outer.root:.4f} м")
                print(f"Невязка по запасу высоты={branch_clearance(float(outer.root)):.6g} м")
            else:
                print("Внешний метод секущих не сошёлся к допустимому корню.")
        except (ValueError, RuntimeError, OverflowError, ZeroDivisionError) as error:
            print(f"Внешний метод секущих завершился с ошибкой: {error}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--l-points", type=int, default=31, help="Number of L0 grid points (default: 31)")
    parser.add_argument("--ea-points", type=int, default=17, help="Number of EA0 scan points per L0 (default: 17)")
    parser.add_argument("--no-plot", action="store_true", help="Do not create a PNG plot")
    args = parser.parse_args()

    if args.l_points < 2 or args.ea_points < 3:
        parser.error("--l-points must be >= 2 and --ea-points must be >= 3")

    try:
        run_scan(args.l_points, args.ea_points, make_plot=not args.no_plot)
    except ImportError as error:
        print(f"Import error: {error}", file=sys.stderr)
        print("Run this command from the project root so 'model' and 'solvers' are importable.", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()

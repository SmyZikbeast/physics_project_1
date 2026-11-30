"""Проверки аналитических пределов и энергетического баланса модели."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from model.params import BungeeParams
from model.physics import (
    analytical_phase1_end_accel_dimless,
    analytical_zero_mass_limits,
    energy_phase1_dimless,
    energy_phase2_dimless,
)
from solvers.quadrature import dissipative_work, simpson_nonuniform
from solvers.rk4_adaptive import run_simulation
from visualization.plots_p1 import generate_plots


def check_zero_mass_limit() -> tuple[bool, float, float]:
    params = BungeeParams(
        M=80.0,
        m_c=0.0,
        H=100.0,
        L0=30.0,
        EA0=1500.0,
        c=0.0,
        S=0.0,
        C_D=0.0,
        elastic_model="linear",
        phase1_model="conservative",
    )
    result = run_simulation(params, stop_at_lowest=True, rtol=1e-10, atol=1e-12)
    y_exact, n_exact = analytical_zero_mass_limits(params)
    error_y = abs(result.y_max - y_exact)
    error_n = abs(result.n_max - n_exact)
    passed = error_y < 1e-8 and error_n < 1e-8
    print("Предел нулевой массы каната:")
    print(f"  |y_max - y_exact| = {error_y:.3e} м")
    print(f"  |n_max - n_exact| = {error_n:.3e}")
    print(f"  {'OK' if passed else 'FAIL'}")
    return passed, error_y, error_n


def check_phase1_acceleration() -> tuple[bool, float]:
    params = BungeeParams(
        M=80.0,
        m_c=15.0,
        H=100.0,
        L0=30.0,
        EA0=1500.0,
        c=0.0,
        S=0.0,
        C_D=0.0,
        elastic_model="linear",
        phase1_model="conservative",
    )
    result = run_simulation(params, stop_at_lowest=True, rtol=1e-10, atol=1e-12)
    event = next(event for event in result.events if event.name == "unfold_end")
    expected = analytical_phase1_end_accel_dimless(params.dimless.mu)
    error = abs(event.a_minus - expected)
    passed = error < 1e-8
    print("Ускорение в конце первой фазы:")
    print(f"  a(L0-) / g = {event.a_minus:.12f}")
    print(f"  аналитическое значение = {expected:.12f}")
    print(f"  невязка = {error:.3e}")
    print(f"  {'OK' if passed else 'FAIL'}")
    return passed, error


def check_energy_balance() -> tuple[bool, float, float]:
    params = BungeeParams(
        M=80.0,
        m_c=15.0,
        H=100.0,
        L0=30.0,
        EA0=1500.0,
        c=0.0,
        S=0.0,
        C_D=0.0,
        elastic_model="linear",
        phase1_model="conservative",
    )
    result = run_simulation(params, stop_at_lowest=True, rtol=1e-10, atol=1e-12)
    phase1_energy = []
    phase2_energy = []

    for xi, velocity, regime in zip(result.xi, result.v, result.regimes):
        if regime == "phase1":
            phase1_energy.append(
                energy_phase1_dimless(float(xi), float(velocity), params.dimless)["E_total"]
            )
        elif regime in ("phase2_slack", "phase2_taut_down"):
            phase2_energy.append(
                energy_phase2_dimless(float(xi), float(velocity), params.dimless)["E_total"]
            )

    drift_phase1 = float(np.ptp(phase1_energy))
    drift_phase2 = float(np.ptp(phase2_energy))
    passed = drift_phase1 < 1e-8 and drift_phase2 < 1e-8
    print("Сохранение энергии при отсутствии сопротивления и демпфирования:")
    print(f"  разброс энергии в первой фазе = {drift_phase1:.3e}")
    print(f"  разброс энергии во второй фазе = {drift_phase2:.3e}")
    print(f"  {'OK' if passed else 'FAIL'}")
    return passed, drift_phase1, drift_phase2


def check_quadrature() -> tuple[bool, float]:
    x = np.array([0.0, 0.2, 0.9, 1.8, 3.8])
    y = x * x
    numerical = simpson_nonuniform(x, y)
    exact = (x[-1] ** 3 - x[0] ** 3) / 3.0
    error = abs(numerical - exact)
    passed = error < 1e-12
    print("Квадратура Симпсона на неравномерной сетке:")
    print(f"  ошибка для f(x)=x^2 = {error:.3e}")
    print(f"  {'OK' if passed else 'FAIL'}")
    return passed, error


def print_dissipative_work() -> None:
    result = run_simulation(BungeeParams(), stop_at_lowest=True)
    work = dissipative_work(result)
    print("Работа диссипативных сил на базовой траектории:")
    print(f"  сопротивление воздуха = {work['air_drag_J']:.6f} Дж")
    print(f"  внутреннее демпфирование = {work['internal_damping_J']:.6f} Дж")
    print(f"  суммарные потери = {work['total_J']:.6f} Дж")


def main() -> int:
    print("УЧАСТНИК 1 — ПРОВЕРКА ФИЗИЧЕСКОЙ МОДЕЛИ И ИНТЕГРАТОРА")
    base = run_simulation(BungeeParams(), stop_at_lowest=True)
    print("Базовый расчёт:")
    print(f"  y_max = {base.y_max:.6f} м")
    print(f"  n_max = {base.n_max:.6f}")
    print(f"  минимальный запас высоты = {base.min_clearance:.6f} м")
    print(f"  вызовы правой части = {base.n_rhs_evals}")
    print("Графики:")
    for path in generate_plots(base, Path(__file__).resolve().parents[1] / "figures"):
        print(f"  {path}")

    print_dissipative_work()
    checks = [
        check_quadrature()[0],
        check_zero_mass_limit()[0],
        check_phase1_acceleration()[0],
        check_energy_balance()[0],
    ]
    print(f"\nРезультат проверок: {sum(checks)} из {len(checks)}")
    return 0 if all(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())

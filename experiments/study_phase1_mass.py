"""Исследование влияния массы каната на первую фазу движения."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from model.params import BungeeParams
from model.physics import analytical_phase1_end_accel_dimless, stone_overtake_critical_mass
from solvers.rk4_adaptive import run_simulation

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"


def phase1_end_acceleration(params: BungeeParams) -> float:
    result = run_simulation(params, stop_at_lowest=True)
    event = next(event for event in result.events if event.name == "unfold_end")
    return float(event.a_minus)


def overtakes_stone(params: BungeeParams, tolerance: float = 1e-7) -> tuple[bool, float]:
    result = run_simulation(params, stop_at_lowest=True)
    event = next(event for event in result.events if event.name == "unfold_end")
    time = np.asarray(result.t)
    position = np.asarray(result.y)
    phase1 = time <= event.t + 1e-12
    stone_position = 0.5 * params.g * time[phase1] ** 2
    gap = position[phase1] - stone_position
    maximum_gap = float(np.max(gap))
    return maximum_gap > tolerance, maximum_gap


def run_mass_sweep() -> list[dict[str, float]]:
    M = 80.0
    L0 = 30.0
    mu_values = np.linspace(0.0, 0.8, 17)
    rows = []

    for mu in mu_values:
        m_c = float(mu * M)
        params_air = BungeeParams(M=M, m_c=m_c, L0=L0, C_D=1.0, rho=1.225, S=0.5)
        params_no_air = params_air.with_updates(C_D=0.0, S=0.0)
        a_air = phase1_end_acceleration(params_air)
        a_no_air = phase1_end_acceleration(params_no_air)
        rows.append({
            "mu": float(mu),
            "m_c_kg": m_c,
            "a_end_with_air_over_g": a_air,
            "a_end_without_air_over_g": a_no_air,
            "a_end_analytical_over_g": analytical_phase1_end_accel_dimless(mu),
        })

    path = FIGURES / "participant1_phase1_mass.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def run_overtake_examples() -> list[dict[str, float | bool]]:
    examples = [(15.0, 22.0), (30.0, 30.0), (30.0, 45.0), (60.0, 60.0)]
    rows = []
    for L0, m_c in examples:
        params = BungeeParams(M=80.0, m_c=m_c, L0=L0, C_D=1.0, rho=1.225, S=0.5)
        critical_mass = stone_overtake_critical_mass(L0, params.C_D, params.rho, params.S)
        overtakes, maximum_gap = overtakes_stone(params)
        rows.append({
            "L0_m": L0,
            "m_c_kg": m_c,
            "critical_mass_kg": critical_mass,
            "above_boundary": m_c > critical_mass,
            "overtakes_stone": overtakes,
            "maximum_gap_m": maximum_gap,
        })
    path = FIGURES / "participant1_overtake_examples.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def make_plot(mass_rows: list[dict[str, float]], examples: list[dict[str, float | bool]]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    mu = [row["mu"] for row in mass_rows]
    axes[0].plot(
        mu,
        [row["a_end_with_air_over_g"] for row in mass_rows],
        "o-",
        label="С учётом сопротивления воздуха",
    )
    axes[0].plot(
        mu,
        [row["a_end_without_air_over_g"] for row in mass_rows],
        "s--",
        label="Без сопротивления воздуха",
    )
    axes[0].plot(
        mu,
        [row["a_end_analytical_over_g"] for row in mass_rows],
        ":",
        linewidth=2,
        label="Аналитическая оценка",
    )
    axes[0].set_xlabel(r"Отношение масс $\mu=m_c/M$")
    axes[0].set_ylabel(r"$a(L_0^-)/g$")
    axes[0].set_title("Ускорение в конце первой фазы")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    lengths = np.linspace(15.0, 60.0, 200)
    critical = [stone_overtake_critical_mass(L0, 1.0, 1.225, 0.5) for L0 in lengths]
    axes[1].fill_between(lengths, critical, 80.0, alpha=0.15, label="Выше границы обгона")
    axes[1].plot(lengths, critical, "k--", label=r"$m_c=2C_D\rho S L_0$")
    for row in examples:
        marker = "o" if row["overtakes_stone"] else "x"
        axes[1].scatter(row["L0_m"], row["m_c_kg"], marker=marker, s=60)
        axes[1].annotate(
            "обгон" if row["overtakes_stone"] else "без обгона",
            (row["L0_m"], row["m_c_kg"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
        )
    axes[1].set_xlim(14.0, 66.0)
    axes[1].set_ylim(0.0, 80.0)
    axes[1].set_xlabel(r"Длина каната $L_0$, м")
    axes[1].set_ylabel(r"Масса каната $m_c$, кг")
    axes[1].set_title("Граница обгона свободно падающего камня")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    path = FIGURES / "participant1_phase1_mass.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    print("УЧАСТНИК 1 — ВЛИЯНИЕ МАССЫ КАНАТА В ПЕРВОЙ ФАЗЕ")
    mass_rows = run_mass_sweep()
    examples = run_overtake_examples()

    print("\nУскорение в конце разматывания:")
    print("mu | mc, кг | с воздухом | без воздуха | аналитически")
    for row in mass_rows:
        print(
            f"{row['mu']:.3f} | {row['m_c_kg']:.2f} | "
            f"{row['a_end_with_air_over_g']:.6f} | "
            f"{row['a_end_without_air_over_g']:.6f} | "
            f"{row['a_end_analytical_over_g']:.6f}"
        )

    print("\nПроверка обгона камня:")
    for row in examples:
        print(
            f"L0={row['L0_m']:.1f} м, mc={row['m_c_kg']:.1f} кг, "
            f"m_crit={row['critical_mass_kg']:.2f} кг, "
            f"обгон={'да' if row['overtakes_stone'] else 'нет'}, "
            f"макс. разность={row['maximum_gap_m']:.4f} м"
        )

    print(f"\nГрафик: {make_plot(mass_rows, examples)}")
    print(f"Таблица зависимости от mu: {FIGURES / 'participant1_phase1_mass.csv'}")
    print(f"Таблица обгона: {FIGURES / 'participant1_overtake_examples.csv'}")


if __name__ == "__main__":
    main()

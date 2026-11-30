"""Графики траектории, фазового портрета и энергетических характеристик."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from model.physics import energy_phase1_dimless, energy_phase2_dimless
from solvers.quadrature import dissipative_work_history


def generate_plots(result, output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    params = result.params
    paths: list[Path] = []

    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    axes[0].plot(result.t, result.y, label="Положение прыгуна")
    axes[0].axhline(params.H, color="black", linestyle="--", label="Уровень воды")
    axes[0].set_ylabel("y, м")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(result.t, result.y_dot)
    axes[1].set_ylabel("Скорость, м/с")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(result.t, result.y_ddot / params.g, label=r"Ускорение $\ddot y/g$")
    axes[2].axhline(1.0, color="black", linestyle="--", label="Свободное падение")
    axes[2].axhline(-2.5, color="tab:red", linestyle=":", linewidth=1.0)
    axes[2].axhline(4.5, color="tab:red", linestyle=":", linewidth=1.0,
                    label=r"Граница $n=3.5$")
    axes[2].set_xlabel("Время, с")
    axes[2].set_ylabel(r"$\ddot y/g$")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()
    fig.suptitle("Траектория прыгуна")
    fig.tight_layout()
    path = output_dir / "participant1_trajectory.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(result.y, result.y_dot, linewidth=1.6)
    event_names = {
        "unfold_end": "Конец разматывания",
        "tension_on": "Начало натяжения",
        "lowest_point": "Нижняя точка",
    }
    for event in result.events:
        ax.scatter(event.y, event.y_dot, s=35)
        offsets = {
            "unfold_end": (-88, -22),
            "tension_on": (8, 12),
            "lowest_point": (8, -8),
        }
        ax.annotate(
            event_names.get(event.name, event.name),
            (event.y, event.y_dot),
            xytext=offsets.get(event.name, (5, 6)),
            textcoords="offset points",
            fontsize=8,
        )
    ax.set_xlabel("Положение y, м")
    ax.set_ylabel("Скорость, м/с")
    ax.set_title("Фазовый портрет")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = output_dir / "participant1_phase_portrait.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(path)

    phase1_t, phase1_e = [], []
    phase2_t, phase2_e = [], []
    for t, xi, velocity, regime in zip(result.t, result.xi, result.v, result.regimes):
        if regime == "phase1":
            energy = energy_phase1_dimless(float(xi), float(velocity), params.dimless)["E_total"]
            phase1_t.append(float(t))
            phase1_e.append(energy * params.scales.E0)
        else:
            energy = energy_phase2_dimless(float(xi), float(velocity), params.dimless)["E_total"]
            phase2_t.append(float(t))
            phase2_e.append(energy * params.scales.E0)

    work = dissipative_work_history(result)
    fig, axes = plt.subplots(3, 1, figsize=(9, 10))
    axes[0].plot(phase1_t, phase1_e)
    axes[0].set_title("Энергия первой фазы")
    axes[0].set_ylabel("Энергия, Дж")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(phase2_t, phase2_e)
    axes[1].set_title("Энергия второй фазы")
    axes[1].set_ylabel("Энергия, Дж")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(work["time_s"], work["air_drag_J"], label="Сопротивление воздуха")
    axes[2].plot(work["time_s"], work["internal_damping_J"], label="Внутреннее демпфирование")
    axes[2].set_xlabel("Время, с")
    axes[2].set_ylabel("Рассеянная энергия, Дж")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()
    fig.suptitle("Энергия и работа диссипативных сил")
    fig.tight_layout()
    path = output_dir / "participant1_energy_balance.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(path)

    return paths

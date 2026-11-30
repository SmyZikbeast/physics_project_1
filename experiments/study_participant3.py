# -*- coding: utf-8 -*-
"""Исследования участника 3 для проекта А1.

1) Сравнение линейного и неогуковского законов упругости при одинаковых
   параметрах и малом eta = m_c*g/EA0.
2) Учебная карта параметров (M, L0) для фиксированного опорного каната.

Run from project root:
    py -m experiments.study_participant3
    py -m experiments.study_participant3 --map-points 13
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from model.params import BungeeParams
from solvers.rk4_adaptive import run_simulation

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
DOCS = ROOT / "docs"


def run_elastic_model_comparison(rtol: float = 1e-10, atol: float = 1e-12):
    """Compare elastic laws in paired runs at the same small eta values.

    M, m_c, L0, damping and aerodynamic parameters are fixed. EA0 is selected
    from eta=mc*g/EA0. Thus the Phase-1 mass ratio is the same in every run,
    and within each pair the only changed model setting is elastic_model.
    eta values are kept <= 0.10.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None

    base = BungeeParams(
        M=80.0, m_c=15.0, L0=30.0, EA0=1500.0,
        c=40.0, S=0.5, C_D=1.0, H=100.0, l_b=2.2,
    )
    eta_values = (0.04, 0.05, 0.075, 0.10)
    rows = []

    for eta in eta_values:
        ea0 = base.m_c * base.g / eta
        pair = {}
        for model in ("linear", "neohookean"):
            p = base.with_updates(EA0=ea0, elastic_model=model)
            sim = run_simulation(p, stop_at_lowest=True, rtol=rtol, atol=atol)
            pair[model] = {
                "y_max": float(sim.y_max),
                "n_max": float(sim.n_max),
                "clearance": float(sim.min_clearance),
                "rhs": int(sim.n_rhs_evals),
            }

        lin = pair["linear"]
        neo = pair["neohookean"]
        rows.append({
            "eta": eta,
            "m_c_kg": base.m_c,
            "EA0_N": ea0,
            "L0_m": base.L0,
            "M_kg": base.M,
            "linear_ymax_m": lin["y_max"],
            "neohookean_ymax_m": neo["y_max"],
            "delta_ymax_neo_minus_linear_m": neo["y_max"] - lin["y_max"],
            "linear_nmax": lin["n_max"],
            "neohookean_nmax": neo["n_max"],
            "delta_nmax_neo_minus_linear": neo["n_max"] - lin["n_max"],
            "linear_clearance_m": lin["clearance"],
            "neohookean_clearance_m": neo["clearance"],
            "linear_rhs": lin["rhs"],
            "neohookean_rhs": neo["rhs"],
        })

    out = FIGURES / "participant3_elastic_model_comparison.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    if plt is not None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        eta = [r["eta"] for r in rows]
        axes[0].plot(eta, [r["linear_ymax_m"] for r in rows], marker="o", label="Линейная")
        axes[0].plot(eta, [r["neohookean_ymax_m"] for r in rows], marker="s", label="Неогуковская")
        axes[0].set_xlabel(r"Малый параметр $\eta=m_cg/EA_0$")
        axes[0].set_ylabel(r"Максимальная глубина $y_{max}$, м")
        axes[0].set_title("Глубина падения")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        axes[1].plot(eta, [r["linear_nmax"] for r in rows], marker="o", label="Линейная")
        axes[1].plot(eta, [r["neohookean_nmax"] for r in rows], marker="s", label="Неогуковская")
        axes[1].set_xlabel(r"Малый параметр $\eta=m_cg/EA_0$")
        axes[1].set_ylabel(r"Пиковая перегрузка $n_{max}$")
        axes[1].set_title("Пиковая перегрузка")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()
        fig.suptitle("Сравнение законов упругости при одинаковых параметрах")
        fig.tight_layout()
        fig.savefig(FIGURES / "participant3_elastic_model_comparison.png", dpi=200)
        plt.close(fig)
    else:
        print("Matplotlib не установлен; таблица сохранена, график не построен.")
    return rows


def run_parameter_map(points: int = 9, rtol: float = 1e-7, atol: float = 1e-9):
    """Build an academic (M,L0) map for one fixed reference cord.

    Reference cord is taken from BungeeParams defaults: mc=15 kg, EA0=1500 N,
    c=40 N*s/m, S=0.5 m^2, CD=1, H=100 m, lb=2.2 m. Only M and L0 vary.
    """
    if points < 3:
        raise ValueError("Число узлов карты должно быть не меньше трёх.")
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None

    ref = BungeeParams()
    masses = np.linspace(50.0, 110.0, points)
    lengths = np.linspace(15.0, 60.0, points)
    mm, ll = np.meshgrid(masses, lengths)
    clearance = np.empty_like(mm)
    nmax = np.empty_like(mm)
    ymax = np.empty_like(mm)
    rhs = np.empty_like(mm, dtype=int)

    rows = []
    for i, L0 in enumerate(lengths):
        for j, M in enumerate(masses):
            p = ref.with_updates(M=float(M), L0=float(L0))
            sim = run_simulation(p, stop_at_lowest=True, rtol=rtol, atol=atol)
            clearance[i, j] = sim.min_clearance
            nmax[i, j] = sim.n_max
            ymax[i, j] = sim.y_max
            rhs[i, j] = sim.n_rhs_evals
            rows.append({
                "M_kg": float(M), "L0_m": float(L0),
                "y_max_m": float(sim.y_max),
                "minimum_clearance_m": float(sim.min_clearance),
                "n_max": float(sim.n_max),
                "eta": float(p.dimless.eta),
                "n_rhs_evals": int(sim.n_rhs_evals),
            })

    out_csv = FIGURES / "participant3_parameter_map_M_L0.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    if plt is not None:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
        filled = axes[0].contourf(mm, ll, clearance, levels=18)
        cbar = fig.colorbar(filled, ax=axes[0])
        cbar.set_label("Минимальный запас высоты над водой, м")
        valid_c_levels = [v for v in (0.0, 0.5, 5.0, 10.0, 20.0, 30.0) if np.nanmin(clearance) <= v <= np.nanmax(clearance)]
        if valid_c_levels:
            cl = axes[0].contour(mm, ll, clearance, levels=valid_c_levels, colors="black", linewidths=0.8)
            axes[0].clabel(cl, inline=True, fontsize=8, fmt="%.1f")
        axes[0].set_xlabel("Масса прыгуна M, кг")
        axes[0].set_ylabel(r"Длина каната $L_0$, м")
        axes[0].set_title("Карта запаса высоты")

        filled_n = axes[1].contourf(mm, ll, nmax, levels=18)
        cbar_n = fig.colorbar(filled_n, ax=axes[1])
        cbar_n.set_label("Пиковая перегрузка n_max")
        valid_n_levels = [v for v in (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0) if np.nanmin(nmax) <= v <= np.nanmax(nmax)]
        if valid_n_levels:
            cn = axes[1].contour(mm, ll, nmax, levels=valid_n_levels, colors="black", linewidths=0.8)
            axes[1].clabel(cn, inline=True, fontsize=8, fmt="%.1f")
        axes[1].set_xlabel("Масса прыгуна M, кг")
        axes[1].set_ylabel(r"Длина каната $L_0$, м")
        axes[1].set_title("Карта пиковой перегрузки")

        fig.suptitle(
            "Учебная карта (M, L0); фиксированный канат: "
            f"mc={ref.m_c:g} кг, EA0={ref.EA0:g} Н, c={ref.c:g} Н·с/м"
        )
        fig.tight_layout()
        fig.savefig(FIGURES / "participant3_parameter_map_M_L0.png", dpi=200)
        plt.close(fig)
    else:
        print("Matplotlib не установлен; таблица сохранена, график карты не построен.")

    return rows, clearance, nmax, ymax, rhs, ref


def write_report(elastic_rows, map_rows, clearance, nmax, rhs, ref, points):
    all_clear = [r["minimum_clearance_m"] for r in map_rows]
    all_n = [r["n_max"] for r in map_rows]
    min_idx = int(np.argmin(clearance))
    max_idx = int(np.argmax(nmax))
    ii_min, jj_min = np.unravel_index(min_idx, clearance.shape)
    ii_nmax, jj_nmax = np.unravel_index(max_idx, nmax.shape)
    map_masses = sorted({r["M_kg"] for r in map_rows})
    map_lengths = sorted({r["L0_m"] for r in map_rows})
    lines = [
        "# Участник 3: модели упругости и карта параметров",
        "",
        "## Сравнение линейной и неогуковской моделей",
        "",
        "Сравнение выполнено попарно при одинаковых M, mc, L0, EA0, c, S, CD и H; "
        "в каждой паре менялся только `elastic_model`. Масса каната фиксирована "
        "mc=15 кг, а EA0 выбрана из заданных eta = 0.04, 0.05, 0.075 и 0.10 "
        "по формуле EA0=mc*g/eta. Таким образом, фазовая доля массы каната mu "
        "не меняется между сериями.",
        "",
        "| eta | EA0, Н | mc, кг | y_max лин., м | y_max нео., м | Δy, м | n_max лин. | n_max нео. | Δn |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in elastic_rows:
        lines.append(
            f"| {r['eta']:.3f} | {r['EA0_N']:.1f} | {r['m_c_kg']:.3f} | {r['linear_ymax_m']:.4f} | "
            f"{r['neohookean_ymax_m']:.4f} | {r['delta_ymax_neo_minus_linear_m']:+.4f} | "
            f"{r['linear_nmax']:.5f} | {r['neohookean_nmax']:.5f} | "
            f"{r['delta_nmax_neo_minus_linear']:+.5f} |"
        )
    lines += [
        "",
        "При одинаковых параметрах пара линейная/неогуковская отличается только законом упругости. "
        "Для lambda>1 отношение сил равно F_neo/F_linear=(lambda^2+lambda+1)/(3*lambda^2)<1, "
        "поэтому неогуковский канат при больших растяжениях мягче: в этих расчётах он даёт "
        "большую глубину падения и меньшую пиковую перегрузку. Важно: при переходе между "
        "разными eta изменяется EA0, а значит и безразмерная жёсткость kappa=EA0/(M*g); "
        "поэтому тренд между строками таблицы нельзя приписывать только eta. "
        "Именно попарная разность при одном eta изолирует влияние закона упругости.",
        "",
        "## Учебная карта параметров (M, L0)",
        "",
        f"Исследована сетка {len(map_masses)}×{len(map_lengths)}: M={map_masses[0]:.1f}–{map_masses[-1]:.1f} кг, "
        f"L0={map_lengths[0]:.1f}–{map_lengths[-1]:.1f} м. Параметры опорного набора каната "
        f"взяты из `BungeeParams()` и держались постоянными при изменении M и L0: mc={ref.m_c:g} кг, EA0={ref.EA0:g} Н, "
        f"c={ref.c:g} Н·с/м, S={ref.S:g} м², CD={ref.C_D:g}; высота H={ref.H:g} м, "
        f"длина тела lb={ref.l_b:g} м.",
        "",
        f"Минимальный запас высоты на сетке: {np.min(clearance):.4f} м при "
        f"M={map_masses[jj_min]:.2f} кг, L0={map_lengths[ii_min]:.2f} м.",
        f"Максимальная пиковая перегрузка на сетке: {np.max(nmax):.4f} при "
        f"M={map_masses[jj_nmax]:.2f} кг, L0={map_lengths[ii_nmax]:.2f} м.",
        f"Запуски интегратора на карте: {sum(int(r['n_rhs_evals']) for r in map_rows)} вызовов RHS суммарно.",
        "",
        "В карте m_c, EA0, c, S и остальные параметры каната считаются фиксированными "
        "при варьировании M и L0. Это параметризация именно данной модели; при трактовке "
        "L0 как изменения физической длины одного и того же каната с постоянной линейной "
        "плотностью следует дополнительно масштабировать m_c пропорционально L0 и повторить карту. "
        "Отрицательный запас высоты означает, что расчётная траектория проходит ниже уровня воды; "
        "в модели взаимодействие с водой не учитывается, поэтому это не физический прогноз движения под водой.",
        "",
        "Карта является учебным исследованием конкретной математической модели и "
        "выбранного набора параметров каната. Она не доказывает практическую "
        "безопасность прыжка и не заменяет инженерную сертификацию оборудования.",
        "",
        "## Файлы результатов",
        "",
        "- `figures/participant3_elastic_model_comparison.csv`",
        "- `figures/participant3_elastic_model_comparison.png`",
        "- `figures/participant3_parameter_map_M_L0.csv`",
        "- `figures/participant3_parameter_map_M_L0.png`",
        "",
        "Примечание: результаты карты зависят от выбранного фиксированного каната. "
        "Если преподавателем задан другой набор параметров каната, следует заменить "
        "опорный `BungeeParams()` в скрипте и повторить карту.",
    ]
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "report_part3_physics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map-points", type=int, default=13, help="число узлов по каждой оси карты (default: 13)")
    parser.add_argument("--rtol-map", type=float, default=1e-7)
    parser.add_argument("--atol-map", type=float, default=1e-9)
    parser.add_argument("--rtol-elastic", type=float, default=1e-10)
    parser.add_argument("--atol-elastic", type=float, default=1e-12)
    args = parser.parse_args()

    FIGURES.mkdir(parents=True, exist_ok=True)
    print("СРАВНЕНИЕ ЛИНЕЙНОЙ И НЕОГУКОВСКОЙ МОДЕЛЕЙ ПРИ МАЛОМ ETA")
    elastic_rows = run_elastic_model_comparison(args.rtol_elastic, args.atol_elastic)
    print("eta | mc, кг | y лин., м | y нео., м | Δy, м | n лин. | n нео. | Δn")
    for r in elastic_rows:
        print(
            f"{r['eta']:.3f} | {r['m_c_kg']:.3f} | {r['linear_ymax_m']:.5f} | "
            f"{r['neohookean_ymax_m']:.5f} | {r['delta_ymax_neo_minus_linear_m']:+.5f} | "
            f"{r['linear_nmax']:.5f} | {r['neohookean_nmax']:.5f} | "
            f"{r['delta_nmax_neo_minus_linear']:+.5f}"
        )
    print("\nКАРТА ПАРАМЕТРОВ (M, L0)")
    print(f"Сетка карты: {args.map_points} x {args.map_points}")
    map_rows, clearance, nmax, ymax, rhs, ref = run_parameter_map(
        args.map_points, args.rtol_map, args.atol_map
    )
    print(f"Параметры каната: mc={ref.m_c:g} кг, EA0={ref.EA0:g} Н, c={ref.c:g} Н·с/м, S={ref.S:g} м²")
    print(f"Диапазон запаса высоты: {np.min(clearance):.4f} .. {np.max(clearance):.4f} м")
    print(f"Диапазон n_max: {np.min(nmax):.4f} .. {np.max(nmax):.4f}")
    print(f"Суммарное число вызовов правой части: {sum(int(r['n_rhs_evals']) for r in map_rows)}")
    write_report(elastic_rows, map_rows, clearance, nmax, rhs, ref, args.map_points)
    print("\nСохранено:")
    for name in (
        "participant3_elastic_model_comparison.csv",
        "participant3_elastic_model_comparison.png",
        "participant3_parameter_map_M_L0.csv",
        "participant3_parameter_map_M_L0.png",
    ):
        print(f"  {FIGURES / name}")
    print(f"  {DOCS / 'report_part3_physics.md'}")


if __name__ == "__main__":
    main()

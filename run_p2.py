"""Единый скрипт запуска всех расчётов, проверок, графиков и анимации Участника 2 (проект А1)."""

from __future__ import annotations
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from experiments.study_methods import run_all_p2_studies
from visualization.plots_p2 import generate_all_plots_p2


def main() -> None:
    studies = run_all_p2_studies(verbose=True)
    fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
    paths = generate_all_plots_p2(studies, fig_dir)
    print("\nСгенерированы графики и анимация Участника 2:")
    for p in paths:
        size_kb = os.path.getsize(p) / 1024.0
        print(f"  - {p} ({size_kb:.1f} КБ)")

    if not studies["scipy_check"]["passed"]:
        print("\nВНИМАНИЕ: сверка с SciPy не пройдена!")
        sys.exit(1)
    print("\nИтог Участника 2: ВСЕ РАСЧЁТЫ, СВЕРКИ И ВИЗУАЛИЗАЦИИ УСПЕШНО ВЫПОЛНЕНЫ.")


if __name__ == "__main__":
    main()

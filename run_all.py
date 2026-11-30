"""Последовательный запуск расчётов проекта А1."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_section(title: str, commands: list[list[str]]) -> None:
    print("\n" + "=" * 72, flush=True)
    print(title, flush=True)
    print("=" * 72, flush=True)
    for command in commands:
        print("\n$ " + " ".join(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--participant",
        choices=("all", "1", "2", "3"),
        default="all",
        help="Запустить расчёты одного участника или всего проекта.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Уменьшить сетки исследований участника 3.",
    )
    args = parser.parse_args()
    python = sys.executable

    if args.participant in ("all", "1"):
        run_section(
            "УЧАСТНИК 1 — ФИЗИЧЕСКАЯ МОДЕЛЬ И АДАПТИВНЫЙ RK4",
            [
                [python, "-m", "experiments.verify_model"],
                [python, "-m", "experiments.study_phase1_mass"],
            ],
        )

    if args.participant in ("all", "2"):
        run_section(
            "УЧАСТНИК 2 — ЧИСЛЕННЫЕ СХЕМЫ, РАЗРЫВЫ И ИНЕРЦИЯ КАНАТА",
            [[python, "run_p2.py"]],
        )

    if args.participant in ("all", "3"):
        map_points = "7" if args.quick else "13"
        l_points, ea_points = ("15", "11") if args.quick else ("61", "25")
        starts = "5" if args.quick else "9"
        commands = [
            [python, "-m", "experiments.study_participant3", "--map-points", map_points],
            [python, "-m", "experiments.extended_inverse_study", "--l-points", l_points, "--ea-points", ea_points],
            [python, "-m", "experiments.locate_branch_endpoint"],
            [python, "-m", "experiments.newton_basin", "--l-starts", starts, "--ea-starts", starts],
            [python, "-m", "experiments.plot_existing_csv"],
        ]
        run_section(
            "УЧАСТНИК 3 — ОБРАТНАЯ ЗАДАЧА, МОДЕЛИ УПРУГОСТИ И КАРТА ПАРАМЕТРОВ",
            commands,
        )

    print("\nРасчёты завершены.")
    print(f"Результаты: {ROOT / 'figures'}")
    print(f"Текстовые разделы: {ROOT / 'docs'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

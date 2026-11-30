# -*- coding: utf-8 -*-
"""Построение графиков по сохранённым CSV-таблицам."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def plot_branch(rows: list[dict[str, str]], output: Path) -> None:
    if not rows:
        raise ValueError("Branch CSV is empty")

    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(row.get("branch", "1"), []).append(row)

    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    for branch, points in sorted(groups.items()):
        points.sort(key=lambda r: float(r["L0_m"]))
        lengths = [float(r["L0_m"]) for r in points]
        stiffness = [float(r["EA0_N"]) for r in points]
        clearance = [float(r["clearance_m"]) for r in points]
        axes[0].plot(lengths, stiffness, marker="o", ms=3, label=f"Ветвь {branch}")
        axes[1].plot(lengths, clearance, marker="o", ms=3, label=f"Ветвь {branch}")

    axes[0].set_ylabel(r"$EA_0$, N")
    axes[0].set_title(r"Ветвь решений $n_{max}=3$")
    axes[0].grid(True, alpha=0.3)
    if len(groups) > 1:
        axes[0].legend()

    axes[1].axhline(0.5, linestyle="--", label="Порог обычного прыжка: 0.5 м")
    axes[1].axhline(0.0, linestyle=":", label="Условие диппинга: 0 м")
    axes[1].set_xlabel(r"$L_0$, m")
    axes[1].set_ylabel("Minimum clearance, m")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_newton_basin(rows: list[dict[str, str]], output: Path) -> None:
    if not rows:
        raise ValueError("Newton-basin CSV is empty")

    successful = [r for r in rows if r.get("converged", "").lower() in ("true", "1")]
    failed = [r for r in rows if r not in successful]
    fig, ax = plt.subplots(figsize=(8, 6))

    if failed:
        ax.scatter(
            [float(r["start_L0"]) for r in failed],
            [float(r["start_EA0"]) for r in failed],
            marker="x",
            label="Нет сходимости",
        )
    if successful:
        ax.scatter(
            [float(r["start_L0"]) for r in successful],
            [float(r["start_EA0"]) for r in successful],
            marker="o",
            label="Сходимость",
        )

    norms = [float(r["norm"]) for r in rows if r.get("norm") not in (None, "", "nan")]
    min_norm = min(norms) if norms else float("nan")
    ax.set_xlabel(r"Initial $L_0$, m")
    ax.set_ylabel(r"Initial $EA_0$, N")
    ax.set_title(
        f"Область сходимости метода Ньютона: целевой запас = 0 м\n"
        f"Converged {len(successful)}/{len(rows)}; minimum final norm = {min_norm:.3g}"
    )
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--branch-csv",
        type=Path,
        default=FIGURES / "inverse_branch_extended.csv",
    )
    parser.add_argument(
        "--basin-csv",
        type=Path,
        default=FIGURES / "newton_basin_clearance_0.csv",
    )
    args = parser.parse_args()

    FIGURES.mkdir(parents=True, exist_ok=True)
    branch_rows = read_csv(args.branch_csv)
    basin_rows = read_csv(args.basin_csv)
    branch_png = FIGURES / "inverse_branch_from_csv.png"
    basin_png = FIGURES / "newton_basin_from_csv.png"

    plot_branch(branch_rows, branch_png)
    plot_newton_basin(basin_rows, basin_png)
    print(f"График ветви решений: {branch_png}")
    print(f"Карта сходимости Ньютона: {basin_png}")
    print("Новые прямые расчёты не выполнялись.")


if __name__ == "__main__":
    main()

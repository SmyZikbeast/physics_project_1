"""Визуализация Участника 2 (проект А1):
- fig5_convergence_discontinuities.png: log-log сходимость RK4 на скачке и изломе с треугольниками наклона;
- fig6_rk4_vs_adams4.png: честное сравнение RK4 и Адамса-4 (RHS, время, профиль развала истории);
- fig7_phase2_assumptions_chain.png: вклад delta_w, сходимость цепочки N масс, O(mu) и оценка mu/(3+mu);
- anim_jumper_vs_stone.gif: анимация прыгуна на разматывающемся канате рядом со свободно падающим камнем."""

from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from model.params import BungeeParams
from solvers.rk4_adaptive import run_simulation

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.3,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})


def _plot_slope_triangle(
    ax,
    x_start: float,
    y_start: float,
    order: float,
    dx_decades: float = 0.42,
    invert_text: bool = False,
    color: str = "#222222",
) -> None:
    """Нарисовать наклонный треугольник порядка на log-log графике."""
    x0 = x_start
    x1 = x0 * (10.0 ** dx_decades)
    y0 = y_start
    y1 = y0 * ((x1 / x0) ** order)
    if order >= 0:
        ax.plot([x0, x1, x1, x0], [y0, y0, y1, y0], color=color, lw=1.35)
        ax.text(np.sqrt(x0 * x1), y0 * 0.62, "1", ha="center", va="top", fontsize=8.5, fontweight="bold", color=color)
        ax.text(x1 * 1.12, np.sqrt(y0 * y1), f"{order:.0f}", ha="left", va="center", fontsize=8.5, fontweight="bold", color=color)
    else:
        # Для убывающих кривых (ошибка от числа вызовов RHS: наклон -4)
        ax.plot([x0, x1, x0, x0], [y0, y1, y1, y0], color=color, lw=1.35)
        ax.text(np.sqrt(x0 * x1), y1 * 0.60, "1", ha="center", va="top", fontsize=8.5, fontweight="bold", color=color)
        ax.text(x0 * 0.88, np.sqrt(y0 * y1), f"{abs(order):.0f}", ha="right", va="center", fontsize=8.5, fontweight="bold", color=color)


def plot_fig5_convergence_discontinuities(disc: dict, out_dir: str) -> str:
    """График 5: порядок сходимости RK4 на скачке ускорения и чистом изломе силы."""
    h = disc["h_values"]
    k_ref = disc["refine_substeps"]
    jump = disc["jump"]
    kink = disc["kink"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2))

    styles = {
        "naive": ("s--", "#d62728", "Без детекции (naive)"),
        "refine": ("^:", "#ff7f0e", f"Локальное дробление ({k_ref}x)"),
        "exact": ("o-", "#1f77b4", "Точная детекция + перезапуск (exact)"),
    }

    # Панель 1: Скачок ускорения
    for mode in ("naive", "refine", "exact"):
        fmt, col, name = styles[mode]
        ax1.loglog(
            h,
            jump["errs"][mode],
            fmt,
            color=col,
            lw=1.9,
            ms=5.8,
            label=f"{name} (наклон {jump['slopes'][mode]:.2f})",
        )
    _plot_slope_triangle(ax1, x_start=0.012, y_start=1.2e-11, order=4.0, dx_decades=0.45, color="#1f77b4")
    _plot_slope_triangle(ax1, x_start=0.0028, y_start=2.2e-3, order=1.0, dx_decades=0.45, color="#d62728")
    ax1.set_xlabel(r"Безразмерный шаг по времени $\Delta \tau$")
    ax1.set_ylabel(r"Глобальная ошибка $\|Y(\tau_{\mathrm{end}}) - Y_{\mathrm{ref}}\|_2$")
    ax1.set_title(r"Скачок ускорения ($y=L_0$ и $y=y_*$ при $c=45$ Н·с/м)")
    ax1.set_ylim(3e-14, 5e-2)
    ax1.legend(loc="lower right")

    # Панель 2: Чистый излом силы (c = 0)
    for mode in ("naive", "refine", "exact"):
        fmt, col, name = styles[mode]
        ax2.loglog(
            h,
            kink["errs"][mode],
            fmt,
            color=col,
            lw=1.9,
            ms=5.8,
            label=f"{name} (наклон {kink['slopes'][mode]:.2f})",
        )
    _plot_slope_triangle(ax2, x_start=0.012, y_start=3.0e-11, order=4.0, dx_decades=0.45, color="#1f77b4")
    _plot_slope_triangle(ax2, x_start=0.0026, y_start=3.0e-5, order=2.0, dx_decades=0.45, color="#d62728")
    ax2.set_xlabel(r"Безразмерный шаг по времени $\Delta \tau$")
    ax2.set_ylabel(r"Глобальная ошибка $\|Y(\tau_{\mathrm{end}}) - Y_{\mathrm{ref}}\|_2$")
    ax2.set_title(r"Чистый излом силы ($y=y_*$ при $c=0$, без скачка в $y=L_0$)")
    ax2.set_ylim(3e-14, 5e-2)
    ax2.legend(loc="lower right")

    fig.tight_layout()
    path = os.path.join(out_dir, "fig5_convergence_discontinuities.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def plot_fig6_rk4_vs_adams4(cmp_sch: dict, out_dir: str) -> str:
    """
    График 6: честное сравнение RK4 и Адамса-4 (AB4, ABM4):
      (a) точность от числа вызовов правой части (log-log);
      (b) точность от реального времени расчёта (log-log);
      (c) временной профиль ошибки при проходе через разрывы (демонстрация устаревшей истории).
    """
    methods = cmp_sch["methods"]
    demo = cmp_sch["demo_profile"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))

    style_map = {
        "rk4_exact": ("o-", "#1f77b4", 2.0, "RK4 (перезапуск)"),
        "ab4_restart": ("s-", "#2ca02c", 2.0, "AB4 (перезапуск)"),
        "abm4_restart": ("^-", "#9467bd", 2.0, "ABM4 (перезапуск)"),
        "ab4_norestart": ("s--", "#d62728", 1.7, "AB4 (БЕЗ перезапуска)"),
        "abm4_norestart": ("^:", "#ff7f0e", 1.7, "ABM4 (БЕЗ перезапуска)"),
        "rk4_naive": ("x--", "#7f7f7f", 1.5, "RK4 (без детекции)"),
    }

    # (a) Ошибка vs число вызовов RHS
    ax = axes[0]
    for key, (fmt, col, lw, lbl) in style_map.items():
        d = methods[key]
        ax.loglog(d["rhs"], np.maximum(d["err"], 1e-14), fmt, color=col, lw=lw, ms=5.0, label=lbl)
    ax.axvline(1000, color="#333333", ls=":", lw=1.1, alpha=0.8)
    ax.text(1040, 2e-13, "RHS = 1000", fontsize=8.0, color="#333333")
    _plot_slope_triangle(ax, x_start=300, y_start=4e-9, order=-4.0, dx_decades=0.40, color="#222222")
    ax.set_xlabel("Число вызовов правой части (RHS)")
    ax.set_ylabel(r"Глобальная ошибка $\|Y(\tau_{\mathrm{end}}) - Y_{\mathrm{ref}}\|_2$")
    ax.set_title("Точность при равном числе вызовов RHS")
    ax.set_ylim(2e-14, 5e-2)
    ax.legend(loc="lower left", fontsize=7.6)

    # (b) Ошибка vs время расчёта
    ax = axes[1]
    for key, (fmt, col, lw, lbl) in style_map.items():
        d = methods[key]
        ax.loglog(d["time_ms"], np.maximum(d["err"], 1e-14), fmt, color=col, lw=lw, ms=5.0, label=lbl)
    ax.set_xlabel("Время расчёта, мс")
    ax.set_ylabel(r"Глобальная ошибка $\|Y(\tau_{\mathrm{end}}) - Y_{\mathrm{ref}}\|_2$")
    ax.set_title("Точность при равном времени расчёта")
    ax.set_ylim(2e-14, 5e-2)
    ax.legend(loc="lower left", fontsize=7.6)

    # (c) Временной профиль ошибки около точек разрыва (h = 0.02)
    ax = axes[2]
    ax.semilogy(
        demo["ab4_bad_tau"],
        np.maximum(demo["ab4_bad_err"], 1e-13),
        color="#d62728",
        lw=2.0,
        ls="--",
        label="AB4 (БЕЗ перезапуска)",
    )
    ax.semilogy(
        demo["ab4_ok_tau"],
        np.maximum(demo["ab4_ok_err"], 1e-13),
        color="#2ca02c",
        lw=1.9,
        label="AB4 (с перезапуском)",
    )
    ax.semilogy(
        demo["abm4_ok_tau"],
        np.maximum(demo["abm4_ok_err"], 1e-13),
        color="#9467bd",
        lw=1.7,
        label="ABM4 (с перезапуском)",
    )
    ax.semilogy(
        demo["rk4_ok_tau"],
        np.maximum(demo["rk4_ok_err"], 1e-13),
        color="#1f77b4",
        lw=1.7,
        label="RK4 (перезапуск)",
    )
    ax.axvline(demo["tau_unfold"], color="#555555", ls=":", lw=1.2, label=r"Скачок $y=L_0$")
    ax.axvline(demo["tau_taut"], color="#ff7f0e", ls="-.", lw=1.2, label=r"Скачок $y=y_*$ ($c>0$)")
    ax.set_xlabel(r"Безразмерное время $\tau$")
    ax.set_ylabel(r"Текущая ошибка $\|Y(\tau) - Y_{\mathrm{ref}}(\tau)\|_2$")
    ax.set_title(rf"Разрушение истории на скачке ($\Delta \tau = {demo['h']}$)")
    ax.set_ylim(1e-12, 5e-2)
    ax.legend(loc="lower right", fontsize=7.5)

    fig.tight_layout()
    path = os.path.join(out_dir, "fig6_rk4_vs_adams4.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def plot_fig7_phase2_assumptions_chain(ph2: dict, out_dir: str) -> str:
    """
    График 7: оценка допущений Фазы 2:
      (a) количественный вклад зоны провисания delta_w в y_max от eta;
      (b) сходимость цепочки из N масс по y_max(N) и n_max(N) при mu = 0.25;
      (c) относительная ошибка квазистатической модели (O(mu)) от mu = m_c/M;
      (d) доля волновой энергии цепочки E_wave/K_- vs аналитическая оценка удара mu/(3+mu).
    """
    slack = ph2["slack_data"]
    conv_N = ph2["conv_N"]
    qs_cons = ph2["qs_cons"]
    imp_cons = ph2["imp_cons"]
    mu_st = ph2["mu_study"]

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.2))

    # (a) Вклад зоны провисания delta_w
    ax = axes[0, 0]
    cols_ea = {1000.0: "#d62728", 1500.0: "#1f77b4", 2500.0: "#2ca02c"}
    for ea0, sd in slack.items():
        ax.plot(
            sd["eta"],
            sd["dy"],
            "o-",
            color=cols_ea[ea0],
            lw=1.9,
            ms=4.5,
            label=rf"$EA_0 = {ea0/1e3:.1f}$ кН ($\Delta n_{{\max}}$ до {np.max(sd['dn']):+.3f})",
        )
    # Теоретическая линия delta_w = 0.5 * L0 * eta
    eta_line = np.linspace(0.0, 0.25, 50)
    ax.plot(eta_line, 0.5 * 30.0 * eta_line, "k--", lw=1.4, label=r"Чистая ширина зоны $\delta_w = \frac{1}{2}L_0 \eta$")
    ax.set_xlabel(r"Параметр собственного веса $\eta = m_c g / EA_0$")
    ax.set_ylabel(r"Прирост глубины $\Delta y_{\max} = y_{\max}^{(\delta_w)} - y_{\max}^{(0)}$, м")
    ax.set_title(r"Вклад зоны провисания $\delta_w$ ($M=80$ кг, $L_0=30$ м, $c=45$)")
    ax.legend(loc="upper left", fontsize=8.0)

    # (b) Сходимость цепочки из N масс при mu = 0.25 (C_D = 0, c = 0)
    ax = axes[0, 1]
    N_arr = conv_N["N"]
    y_N = np.array([r.y_max for r in conv_N["cons"]])
    n_N = np.array([r.n_max for r in conv_N["cons"]])

    l1 = ax.plot(N_arr, y_N, "o-", color="#1f77b4", lw=2.0, ms=5.5, label=r"$y_{\max}(N)$ цепочки (левая ось)")
    l2 = ax.axhline(qs_cons.y_max, color="#1f77b4", ls="--", lw=1.4, label=rf"Квазистатика: $y_{{\max}}={qs_cons.y_max:.2f}$ м")
    l3 = ax.axhline(imp_cons["y_max"], color="#2ca02c", ls=":", lw=1.6, label=rf"Мгн. удар ($M+m_c/3$): $y_{{\max}}={imp_cons['y_max']:.2f}$ м")
    ax.set_xlabel(r"Число упругих сегментов (масс) цепочки $N$")
    ax.set_ylabel(r"Максимальная глубина $y_{\max}$, м", color="#1f77b4")
    ax.tick_params(axis="y", labelcolor="#1f77b4")
    ax.set_title(r"Сходимость цепочки из $N$ масс ($\mu=0.25$, $c=0, C_D=0$)")

    ax_r = ax.twinx()
    ax_r.grid(False)
    l4 = ax_r.plot(N_arr, n_N, "s-", color="#d62728", lw=1.9, ms=5.2, label=r"$n_{\max}(N)$ волновая (правая ось)")
    l5 = ax_r.axhline(qs_cons.n_max, color="#d62728", ls="-.", lw=1.3, label=rf"Квазистатика: $n_{{\max}}={qs_cons.n_max:.2f}$")
    ax_r.set_ylabel(r"Пиковая перегрузка $n_{\max}$, ед. $g$", color="#d62728")
    ax_r.tick_params(axis="y", labelcolor="#d62728")

    lines = l1 + [l2, l3] + l4 + [l5]
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc="center right", fontsize=7.6)

    # (c) Погрешность квазистатического приближения от mu (порядок O(mu))
    ax = axes[1, 0]
    mu = mu_st["mu"]
    dy_cons_pct = (mu_st["y_chain_cons"] - mu_st["y_qs_cons"]) / mu_st["y_qs_cons"] * 100.0
    dy_imp_pct = (mu_st["y_imp_cons"] - mu_st["y_qs_cons"]) / mu_st["y_qs_cons"] * 100.0
    dy_air_pct = (mu_st["y_chain_air"] - mu_st["y_qs_air"]) / mu_st["y_qs_air"] * 100.0

    ax.plot(mu, np.abs(dy_cons_pct), "o-", color="#1f77b4", lw=2.0, ms=5.5, label=r"$|\Delta y_{\max}|/y_{\max}$: цепочка ($N=20, C_D=0$)")
    ax.plot(mu, np.abs(dy_imp_pct), "s--", color="#2ca02c", lw=1.8, ms=5.0, label=r"$|\Delta y_{\max}|/y_{\max}$: мгн. удар ($M+m_c/3$)")
    ax.plot(mu, np.abs(dy_air_pct), "^:", color="#ff7f0e", lw=1.8, ms=5.2, label=r"$|\Delta y_{\max}|/y_{\max}$: цепочка ($N=20, C_D=1$)")
    # Показываем линейный тренд O(mu)
    k_lin = float(np.dot(mu, np.abs(dy_cons_pct)) / np.dot(mu, mu))
    ax.plot(mu, k_lin * mu, "k-.", lw=1.2, alpha=0.75, label=rf"Линейный тренд $O(\mu)$ ($\approx {k_lin:.1f}\mu$ %)")
    ax.set_xlabel(r"Отношение масс $\mu = m_c / M$")
    ax.set_ylabel(r"Относительное отклонение глубины $|\Delta y_{\max}|/y_{\max}$, %")
    ax.set_title(r"Масштаб погрешности квазистатической Фазы 2 от $\mu$")
    ax.legend(loc="upper left", fontsize=8.0)

    # (d) Доля волновой энергии цепочки vs оценка мгновенного удара mu/(3+mu)
    ax = axes[1, 1]
    mu_dense = np.linspace(0.0, 0.38, 100)
    ax.plot(
        mu_dense,
        (mu_dense / (3.0 + mu_dense)) * 100.0,
        "k-",
        lw=2.0,
        label=r"Оценка мгновенного удара $\frac{\mu}{3+\mu}$",
    )
    ax.plot(
        mu,
        mu_st["wave_frac_cons"] * 100.0,
        "o-",
        color="#9467bd",
        lw=2.0,
        ms=6.0,
        label=r"Энергия продольных волн $E_{\mathrm{wave}}/K_-$ ($N=20$)",
    )
    ax.set_xlabel(r"Отношение масс $\mu = m_c / M$")
    ax.set_ylabel(r"Доля кинетической энергии входа $K_-$, %")
    ax.set_title(r"Перекачка энергии в волны каната vs мгновенный удар")
    ax.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    path = os.path.join(out_dir, "fig7_phase2_assumptions_chain.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def create_jumper_vs_stone_animation(out_dir: str, fps: int = 24) -> str:
    """
    Анимация прыгуна на разматывающемся канате рядом со свободно падающим камнем.
    Выбран реальный физический сценарий с компактной группировкой (S=0.3 м^2, L0=20 м,
    m_c=25 кг, M=65 кг), где m_c > 2*C_D*rho*S*L0 = 14.7 кг, поэтому прыгун наглядно
    обгоняет камень к концу Фазы 1 (a > g), а затем тормозится канатом во Фазе 2.
    """
    p = BungeeParams(
        M=65.0,
        m_c=25.0,
        H=75.0,
        L0=20.0,
        EA0=1500.0,
        c=35.0,
        S=0.3,
        C_D=1.0,
        rho=1.225,
    )
    t_total = 4.6
    res = run_simulation(p, t_max=t_total, stop_at_lowest=False, rtol=1e-10, atol=1e-12)

    ev_unfold = next((e for e in res.events if e.name == "unfold_end"), None)
    ev_taut = next((e for e in res.events if e.name == "tension_on"), None)

    n_frames = int(t_total * fps)
    t_anim = np.linspace(0.0, t_total, n_frames)

    # Убираем дубликаты времени (на точках разрыва) для корректной интерполяции
    t_u, idx_u = np.unique(res.t, return_index=True)
    y_j = np.interp(t_anim, t_u, res.y[idx_u])
    v_j = np.interp(t_anim, t_u, res.y_dot[idx_u])
    a_j = np.interp(t_anim, t_u, res.a[idx_u])

    # Свободно падающий камень (без сопротивления воздуха: y = 0.5*g*t^2, ограничим водой H)
    y_stone_raw = 0.5 * p.g * (t_anim ** 2)
    y_stone = np.minimum(y_stone_raw, p.H)

    fig = plt.figure(figsize=(11.2, 6.2), dpi=120)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.35], height_ratios=[1.0, 1.0], wspace=0.28, hspace=0.32)

    ax_sc = fig.add_subplot(gs[:, 0])
    ax_y = fig.add_subplot(gs[0, 1])
    ax_a = fig.add_subplot(gs[1, 1])

    # --- Настройка левой сцены (мост, канат, прыгун, камень, вода) ---
    ax_sc.set_xlim(-2.6, 2.8)
    ax_sc.set_ylim(p.H + 4.0, -5.0)  # Ось y направлена вниз!
    ax_sc.set_ylabel(r"Глубина $y$, м")
    ax_sc.set_xticks([-0.6, 1.3])
    ax_sc.set_xticklabels(["Прыгун\n(тарзанка)", "Свободный\nкамень"])
    ax_sc.set_title("Сцена прыжка (реальное время)")

    # Мост и вода
    ax_sc.fill_between([-2.6, 2.8], -5.0, 0.0, color="#8d8d8d", alpha=0.45)
    ax_sc.axhline(0.0, color="#333333", lw=2.2)
    ax_sc.fill_between([-2.6, 2.8], p.H, p.H + 4.0, color="#1f77b4", alpha=0.30)
    ax_sc.axhline(p.H, color="#1f77b4", lw=1.8)
    ax_sc.text(-2.4, p.H - 1.5, f"Вода (H = {p.H:.0f} м)", color="#1f77b4", fontsize=8.5, fontweight="bold")

    # Уровни L0 и y_*
    ax_sc.axhline(p.L0, color="#666666", ls=":", lw=1.1)
    ax_sc.text(2.65, p.L0 - 0.8, rf"$L_0={p.L0:.0f}$ м", ha="right", fontsize=8.0, color="#555555")
    y_star = res.xi_star * p.L0
    ax_sc.axhline(y_star, color="#ff7f0e", ls="--", lw=1.0)
    ax_sc.text(2.65, y_star + 2.8, rf"$y_*={y_star:.1f}$ м", ha="right", fontsize=8.0, color="#d96b00")

    # Динамические элементы сцены
    (cord_line,) = ax_sc.plot([], [], color="#b85a14", lw=2.6, solid_capstyle="round")
    (jumper_dot,) = ax_sc.plot([], [], "o", color="#1f77b4", ms=11, markeredgecolor="#111111", mew=1.2, zorder=6)
    (stone_dot,) = ax_sc.plot([], [], "D", color="#555555", ms=8.5, markeredgecolor="#111111", mew=1.0, zorder=6)
    info_text = ax_sc.text(
        -2.45, 52.0, "", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.94),
        va="top",
        zorder=8,
    )

    # --- Правый верхний график: y(t) ---
    ax_y.plot(t_anim, y_j, color="#1f77b4", alpha=0.25, lw=1.2)
    ax_y.plot(t_anim, y_stone, color="#555555", alpha=0.25, lw=1.2, ls="--")
    (line_yj,) = ax_y.plot([], [], color="#1f77b4", lw=2.1, label="Прыгун $y(t)$")
    (line_ys,) = ax_y.plot([], [], color="#555555", lw=1.8, ls="--", label=r"Камень $\frac{1}{2}gt^2$")
    (pt_yj,) = ax_y.plot([], [], "o", color="#1f77b4", ms=6)
    (pt_ys,) = ax_y.plot([], [], "D", color="#555555", ms=5)
    ax_y.axhline(p.L0, color="#666666", ls=":", lw=1.0)
    if ev_unfold:
        ax_y.axvline(ev_unfold.t, color="#666666", ls=":", lw=1.0)
    ax_y.set_xlim(0.0, t_total)
    ax_y.set_ylim(0.0, p.H + 3.0)
    ax_y.set_ylabel(r"Глубина $y$, м")
    ax_y.set_title(
        rf"Обгон камня в Фазе 1 ($M={p.M:.0f}$ кг, $m_c={p.m_c:.0f}$ кг, $L_0={p.L0:.0f}$ м, $S={p.S}$ м²)"
    )
    ax_y.legend(loc="lower right", fontsize=8.2)

    # --- Правый нижний график: a(t)/g ---
    ax_a.plot(t_anim, a_j, color="#9467bd", alpha=0.25, lw=1.2)
    (line_aj,) = ax_a.plot([], [], color="#9467bd", lw=2.1, label=r"Ускорение прыгуна $\ddot{y}/g$")
    (pt_aj,) = ax_a.plot([], [], "o", color="#9467bd", ms=6)
    ax_a.axhline(1.0, color="#2ca02c", ls="--", lw=1.3, label="Свободное падение камня ($a = g$)")
    if ev_unfold:
        ax_a.axvline(ev_unfold.t, color="#666666", ls=":", lw=1.0)
    if ev_taut:
        ax_a.axvline(ev_taut.t, color="#ff7f0e", ls="-.", lw=1.0)
    ax_a.set_xlim(0.0, t_total)
    ax_a.set_ylim(min(float(np.min(a_j)) - 0.35, -2.5), max(float(np.max(a_j)) + 0.3, 1.4))
    ax_a.set_xlabel("Время $t$, с")
    ax_a.set_ylabel(r"Ускорение $\ddot{y}/g$, ед. $g$")
    ax_a.legend(loc="lower right", fontsize=8.0)

    def _build_cord_xy(y_pos: float) -> tuple[np.ndarray, np.ndarray]:
        """Отрисовать сложенную U-образную петлю каната в Фазе 1 или растянутый канат во Фазе 2."""
        x_anchor = -1.15
        x_jumper = -0.60
        if y_pos < p.L0:
            # Верхняя ветвь неподвижна от 0 до y_bend = (L0 + y)/2,
            # нижняя идёт от y_bend вверх к прыгуну y_pos
            y_bend = 0.5 * (p.L0 + y_pos)
            # Небольшая дуга сгиба радиусом r_loop
            r_x = 0.5 * (x_jumper - x_anchor)
            x_mid = 0.5 * (x_anchor + x_jumper)
            r_y = min(1.2, max(0.2, y_bend - y_pos))
            ang = np.linspace(np.pi, 0.0, 12)
            cx_loop = x_mid + r_x * np.cos(ang)
            cy_loop = (y_bend - r_y) + r_y * np.sin(ang)
            xs = np.concatenate([[x_anchor], cx_loop, [x_jumper]])
            ys = np.concatenate([[0.0], cy_loop, [y_pos]])
            return xs, ys
        else:
            # Прямой/растянутый канат с лёгкой пружинной волной, пропорциональной растяжению
            n_seg = 24
            ys = np.linspace(0.0, y_pos, n_seg)
            xs = np.linspace(x_anchor, x_jumper, n_seg)
            if y_pos > y_star:
                # Натянутый канат — прямая красная/оранжевая линия
                return xs, ys
            # Провисающий участок [L0, y_*] — лёгкий прогиб
            xs_sag = xs - 0.08 * np.sin(np.pi * ys / max(1.0, y_pos))
            return xs_sag, ys

    def _update(frame: int):
        tc = t_anim[frame]
        yj = y_j[frame]
        ys = y_stone[frame]
        aj = a_j[frame]

        cx, cy = _build_cord_xy(yj)
        cord_line.set_data(cx, cy)
        cord_line.set_color("#d62728" if yj > y_star else "#b85a14")
        jumper_dot.set_data([-0.60], [yj])
        stone_dot.set_data([1.30], [ys])

        if yj < p.L0:
            phase_txt = "Фаза 1: разматывание"
        elif yj < y_star:
            phase_txt = "Фаза 2: провисание"
        else:
            phase_txt = "Фаза 2: растяжение"

        dy_lead = yj - y_stone_raw[frame]
        lead_str = f"+{dy_lead:.2f} м (обгон!)" if dy_lead > 0.01 else f"{dy_lead:.2f} м"
        info_text.set_text(
            f"t = {tc:.2f} с\n"
            f"{phase_txt}\n"
            f"a = {aj:.2f} g\n"
            f"y_прыг - y_кам = {lead_str}"
        )

        line_yj.set_data(t_anim[: frame + 1], y_j[: frame + 1])
        line_ys.set_data(t_anim[: frame + 1], y_stone[: frame + 1])
        pt_yj.set_data([tc], [yj])
        pt_ys.set_data([tc], [ys])

        line_aj.set_data(t_anim[: frame + 1], a_j[: frame + 1])
        pt_aj.set_data([tc], [aj])
        return cord_line, jumper_dot, stone_dot, info_text, line_yj, line_ys, pt_yj, pt_ys, line_aj, pt_aj

    anim = FuncAnimation(fig, _update, frames=n_frames, interval=1000.0 / fps, blit=False)
    path = os.path.join(out_dir, "anim_jumper_vs_stone.gif")
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return path


def generate_all_plots_p2(studies: dict, out_dir: str) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = [
        plot_fig5_convergence_discontinuities(studies["discontinuities"], out_dir),
        plot_fig6_rk4_vs_adams4(studies["rk4_vs_adams4"], out_dir),
        plot_fig7_phase2_assumptions_chain(studies["phase2_assumptions"], out_dir),
        create_jumper_vs_stone_animation(out_dir),
    ]
    return paths

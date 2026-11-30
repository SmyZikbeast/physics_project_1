"""Экспериментальные исследования Участника 2 (проект А1):
1. Порядок сходимости на скачке ускорения (y=L0, y=y_* при c>0) и изломе силы (y=y_* при c=0)
   для трёх стратегий RK4 (naive, refine, exact).
2. Честное сравнение RK4 и метода Адамса 4-го порядка (AB4, ABM4) по числу вызовов
   правой части и времени расчёта; демонстрация разрушения точности Адамса без перезапуска.
3. Контрольная сверка собственных решателей с scipy.integrate.solve_ivp.
4. Оценка допущений Фазы 2: вклад зоны провисания delta_w, погрешность O(mu) от
   пренебрежения инерцией каната и дискретная модель цепочки из N масс (бонус)."""

from __future__ import annotations
import numpy as np

from model.params import BungeeParams
from model.physics import REGIME_PHASE2_SLACK
from model.mass_chain import (
    run_instant_impact_model,
    run_simulation_no_slack_zone,
    simulate_mass_chain_phase2,
)
from solvers.rk4_adaptive import run_simulation
from solvers.adams4 import (
    run_adams4_fixed,
    run_rk4_fixed,
    solve_reference_scipy,
    verify_own_solvers_against_scipy,
)


def _fit_log_slope(h_vals: np.ndarray, errs: np.ndarray, floor: float = 1e-12) -> float:
    mask = errs > floor
    if np.sum(mask) < 2:
        mask = errs > 0
    slope, _ = np.polyfit(np.log10(h_vals[mask]), np.log10(errs[mask]), 1)
    return float(slope)


def study_discontinuity_convergence(verbose: bool = True) -> dict:
    """
    Исследование 1: порядок сходимости RK4 для трёх стратегий (naive, refine, exact)
    на двух типах особенностей:
      - Случай A (скачок ускорения, C^1): полный прыжок с m_c > 0, c > 0
        (скачки ускорения в y = L0 и y = y_*);
      - Случай B (чистый излом силы, C^2): старт в Фазе 2 (y = L0, v = v1) при c = 0,
        единственное переключение — излом производной силы T_b(y) в точке y = y_*.
    """
    # Логарифмически равномерная сетка (не кратная строго 2, чтобы снизить биения фазы попадания в разрыв)
    h_values = np.geomspace(0.15, 0.0015, 10)
    refine_k = 8

    # --- Случай A: скачок ускорения (y = L0 и y = y_* при c > 0) ---
    p_jump = BungeeParams(M=80.0, m_c=16.0, L0=30.0, EA0=1500.0, c=45.0, S=0.5, C_D=1.0)
    tau_end_jump = 2.6
    ref_jump = solve_reference_scipy(p_jump, tau_end=tau_end_jump, method="DOP853", rtol=1e-13, atol=1e-15)
    st_ref_jump = ref_jump["final_state"]

    jump_errs = {m: [] for m in ("naive", "refine", "exact")}
    jump_rhs = {m: [] for m in ("naive", "refine", "exact")}
    for mode in ("naive", "refine", "exact"):
        for h in h_values:
            res = run_rk4_fixed(p_jump, h_tau=float(h), tau_end=tau_end_jump, event_mode=mode, refine_substeps=refine_k)
            jump_errs[mode].append(float(np.linalg.norm(res.final_state - st_ref_jump)))
            jump_rhs[mode].append(res.n_rhs_evals)

    jump_errs = {m: np.asarray(v, dtype=float) for m, v in jump_errs.items()}
    jump_rhs = {m: np.asarray(v, dtype=int) for m, v in jump_rhs.items()}
    jump_slopes = {m: _fit_log_slope(h_values, jump_errs[m], floor=1e-12) for m in ("naive", "refine", "exact")}

    # --- Случай B: чистый излом силы (y = y_* при c = 0) ---
    p_kink = BungeeParams(M=80.0, m_c=16.0, L0=30.0, EA0=1500.0, c=0.0, S=0.5, C_D=1.0)
    init_kink = (1.0, 1.4)
    tau_end_kink = 1.2
    ref_kink = solve_reference_scipy(
        p_kink,
        tau_end=tau_end_kink,
        initial_state=init_kink,
        initial_regime=REGIME_PHASE2_SLACK,
        method="DOP853",
        rtol=1e-13,
        atol=1e-15,
    )
    st_ref_kink = ref_kink["final_state"]

    kink_errs = {m: [] for m in ("naive", "refine", "exact")}
    kink_rhs = {m: [] for m in ("naive", "refine", "exact")}
    for mode in ("naive", "refine", "exact"):
        for h in h_values:
            res = run_rk4_fixed(
                p_kink,
                h_tau=float(h),
                tau_end=tau_end_kink,
                event_mode=mode,
                refine_substeps=refine_k,
                initial_state=init_kink,
                initial_regime=REGIME_PHASE2_SLACK,
                allow_phase1=False,
            )
            kink_errs[mode].append(float(np.linalg.norm(res.final_state - st_ref_kink)))
            kink_rhs[mode].append(res.n_rhs_evals)

    kink_errs = {m: np.asarray(v, dtype=float) for m, v in kink_errs.items()}
    kink_rhs = {m: np.asarray(v, dtype=int) for m, v in kink_rhs.items()}
    kink_slopes = {
        "naive": _fit_log_slope(h_values, kink_errs["naive"], floor=1e-12),
        # Для refine на мелких шагах (вторая половина сетки) проявляется асимптотический порядок ~2
        "refine": _fit_log_slope(h_values[3:], kink_errs["refine"][3:], floor=1e-12),
        "exact": _fit_log_slope(h_values, kink_errs["exact"], floor=1e-12),
    }

    if verbose:
        print("\n" + "=" * 74)
        print("ИССЛЕДОВАНИЕ 1: ПОРЯДОК СХОДИМОСТИ RK4 НА СКАЧКЕ И ИЗЛОМЕ")
        print("=" * 74)
        print(f"Скачок ускорения (y=L0 и y=y_* при c=45 Н*с/м, refine={refine_k} подшагов):")
        for m in ("naive", "refine", "exact"):
            print(f"  {m:7s}: наклон = {jump_slopes[m]:.2f} | err(h={h_values[0]:.3f}) = {jump_errs[m][0]:.2e} | err(h={h_values[-1]:.4f}) = {jump_errs[m][-1]:.2e}")
        print(f"Чистый излом силы (y=y_* при c=0, без скачка в y=L0, refine={refine_k} подшагов):")
        for m in ("naive", "refine", "exact"):
            print(f"  {m:7s}: наклон = {kink_slopes[m]:.2f} | err(h={h_values[0]:.3f}) = {kink_errs[m][0]:.2e} | err(h={h_values[-1]:.4f}) = {kink_errs[m][-1]:.2e}")

    return {
        "h_values": h_values,
        "refine_substeps": refine_k,
        "jump": {"errs": jump_errs, "rhs": jump_rhs, "slopes": jump_slopes, "params": p_jump, "tau_end": tau_end_jump},
        "kink": {"errs": kink_errs, "rhs": kink_rhs, "slopes": kink_slopes, "params": p_kink, "tau_end": tau_end_kink},
    }


def study_rk4_vs_adams4(verbose: bool = True) -> dict:
    """
    Исследование 2: честное сравнение RK4 и метода Адамса 4-го порядка (AB4 и ABM4)
    при одинаковых вычислительных затратах (число вызовов правой части и время расчёта),
    плюс демонстрация разрушения точности многошагового метода без перезапуска.
    """
    p = BungeeParams(M=80.0, m_c=16.0, L0=30.0, EA0=1500.0, c=45.0, S=0.5, C_D=1.0)
    tau_end = 3.0
    ref = solve_reference_scipy(p, tau_end=tau_end, method="DOP853", rtol=1e-13, atol=1e-15)
    st_ref = ref["final_state"]

    h_grid = np.geomspace(0.08, 0.002, 10)

    configs = [
        ("rk4_exact", "RK4 (точный перезапуск)"),
        ("ab4_restart", "Адамс-Башфорт AB4 (с перезапуском)"),
        ("abm4_restart", "Адамс-Моултон ABM4 (с перезапуском)"),
        ("ab4_norestart", "Адамс-Башфорт AB4 (БЕЗ перезапуска)"),
        ("abm4_norestart", "Адамс-Моултон ABM4 (БЕЗ перезапуска)"),
        ("rk4_naive", "RK4 (без детекции)"),
    ]

    results = {}
    for key, label in configs:
        errs, rhs_list, time_ms_list = [], [], []
        for h in h_grid:
            best_t = float("inf")
            last_res = None
            n_rep = 3 if h >= 0.005 else 2
            for _ in range(n_rep):
                if key == "rk4_exact":
                    r = run_rk4_fixed(p, h_tau=float(h), tau_end=tau_end, event_mode="exact")
                elif key == "rk4_naive":
                    r = run_rk4_fixed(p, h_tau=float(h), tau_end=tau_end, event_mode="naive")
                elif key == "ab4_restart":
                    r = run_adams4_fixed(p, h_tau=float(h), tau_end=tau_end, variant="ab4", restart=True)
                elif key == "ab4_norestart":
                    r = run_adams4_fixed(p, h_tau=float(h), tau_end=tau_end, variant="ab4", restart=False)
                elif key == "abm4_restart":
                    r = run_adams4_fixed(p, h_tau=float(h), tau_end=tau_end, variant="abm4", restart=True)
                elif key == "abm4_norestart":
                    r = run_adams4_fixed(p, h_tau=float(h), tau_end=tau_end, variant="abm4", restart=False)
                last_res = r
                if r.wall_time_s < best_t:
                    best_t = r.wall_time_s
            errs.append(float(np.linalg.norm(last_res.final_state - st_ref)))
            rhs_list.append(last_res.n_rhs_evals)
            time_ms_list.append(best_t * 1e3)

        errs_arr = np.asarray(errs, dtype=float)
        results[key] = {
            "label": label,
            "h": h_grid,
            "err": errs_arr,
            "rhs": np.asarray(rhs_list, dtype=int),
            "time_ms": np.asarray(time_ms_list, dtype=float),
            "slope": _fit_log_slope(h_grid, errs_arr, floor=1e-12),
        }

    # Детальный профиль ошибки во времени около скачков (h = 0.02)
    h_demo = 0.02
    demo_ab4_ok = run_adams4_fixed(p, h_tau=h_demo, tau_end=2.2, variant="ab4", restart=True, store_history=True)
    demo_ab4_bad = run_adams4_fixed(p, h_tau=h_demo, tau_end=2.2, variant="ab4", restart=False, store_history=True)
    demo_abm4_ok = run_adams4_fixed(p, h_tau=h_demo, tau_end=2.2, variant="abm4", restart=True, store_history=True)
    demo_rk4_ok = run_rk4_fixed(p, h_tau=h_demo, tau_end=2.2, event_mode="exact", store_history=True)

    from solvers.rk4_adaptive import hermite_eval
    ref_dense = run_simulation(p, t_max=2.2 * p.scales.T0, stop_at_lowest=False, rtol=1e-13, atol=1e-15, h_max=0.02)
    ref_starts = np.array([st.tau0 for st in ref_dense.steps], dtype=float)

    def _interp_ref_err(res_obj):
        errs_loc = np.empty(len(res_obj.tau), dtype=float)
        for idx_t, t_val in enumerate(res_obj.tau):
            i_st = int(np.searchsorted(ref_starts, t_val, side="right")) - 1
            i_st = max(0, min(len(ref_dense.steps) - 1, i_st))
            st_ref_loc = ref_dense.steps[i_st]
            h_loc = st_ref_loc.tau1 - st_ref_loc.tau0
            theta = 0.0 if h_loc <= 0.0 else max(0.0, min(1.0, (t_val - st_ref_loc.tau0) / h_loc))
            y_ref_loc = hermite_eval(st_ref_loc, theta)
            errs_loc[idx_t] = np.hypot(res_obj.xi[idx_t] - y_ref_loc[0], res_obj.v[idx_t] - y_ref_loc[1])
        return errs_loc

    demo_profile = {
        "h": h_demo,
        "tau_unfold": next(ev[1] for ev in ref["events"] if ev[0] == "unfold_end"),
        "tau_taut": next(ev[1] for ev in ref["events"] if ev[0] == "tension_on"),
        "ab4_ok_tau": demo_ab4_ok.tau,
        "ab4_ok_err": _interp_ref_err(demo_ab4_ok),
        "abm4_ok_tau": demo_abm4_ok.tau,
        "abm4_ok_err": _interp_ref_err(demo_abm4_ok),
        "ab4_bad_tau": demo_ab4_bad.tau,
        "ab4_bad_err": _interp_ref_err(demo_ab4_bad),
        "rk4_ok_tau": demo_rk4_ok.tau,
        "rk4_ok_err": _interp_ref_err(demo_rk4_ok),
    }

    # Интерполяция ошибки при фиксированном бюджете RHS = 1000 вызовов (для честной таблицы)
    budget_rhs = 1000.0
    at_fixed_rhs = {}
    for key in ("rk4_exact", "ab4_restart", "abm4_restart", "ab4_norestart", "abm4_norestart", "rk4_naive"):
        d = results[key]
        log_r = np.log10(d["rhs"].astype(float))
        log_e = np.log10(np.maximum(d["err"], 1e-16))
        order_idx = np.argsort(log_r)
        err_at_b = 10.0 ** float(np.interp(np.log10(budget_rhs), log_r[order_idx], log_e[order_idx]))
        at_fixed_rhs[key] = err_at_b

    if verbose:
        print("\n" + "=" * 74)
        print("ИССЛЕДОВАНИЕ 2: ЧЕСТНОЕ СРАВНЕНИЕ RK4 И МЕТОДА АДАМСА-4")
        print("=" * 74)
        for key, _ in configs:
            d = results[key]
            print(
                f"  {d['label']:36s} | наклон={d['slope']:.2f} | "
                f"err(RHS=1000)={at_fixed_rhs[key]:.2e} | "
                f"h={d['h'][6]:.4f}: RHS={d['rhs'][6]:4d}, err={d['err'][6]:.2e}, t={d['time_ms'][6]:.2f} мс"
            )

    return {
        "params": p,
        "tau_end": tau_end,
        "methods": results,
        "at_fixed_rhs_1000": at_fixed_rhs,
        "demo_profile": demo_profile,
    }


def study_phase2_assumptions(verbose: bool = True) -> dict:
    """
    Исследование 4: оценка модельных допущений Фазы 2:
      a) Количественный вклад зоны провисания delta_w в y_max и n_max;
      b) Инерция каната во Фазе 2: цепочка из N масс (бонус), сходимость по N
         для упругого каната (без потерь и с сопротивлением воздуха),
         диагностика вязкого удара Кельвина-Фойгта при c > 0,
         зависимость погрешности от mu = m_c/M (масштаб O(mu)) и сравнение
         волновой энергии с оценкой мгновенного удара mu / (3 + mu).
    """
    # --- 4a. Вклад зоны провисания delta_w ---
    M_ref = 80.0
    L0_ref = 30.0
    mc_grid = np.linspace(0.0, 25.0, 11)
    EA0_cases = [1000.0, 1500.0, 2500.0]
    slack_data = {}

    for ea0 in EA0_cases:
        eta_list, dw_list = [], []
        dy_list, dn_list = [], []
        y_with_list, y_no_list = [], []
        n_with_list, n_no_list = [], []
        for mc in mc_grid:
            p = BungeeParams(M=M_ref, m_c=float(mc), L0=L0_ref, EA0=ea0, c=45.0, S=0.5, C_D=1.0)
            res_w = run_simulation(p, t_max=15.0, stop_at_lowest=True, rtol=1e-10, atol=1e-12)
            res_n = run_simulation_no_slack_zone(p, t_max=15.0, stop_at_lowest=True, rtol=1e-10, atol=1e-12)
            eta_list.append(p.dimless.eta)
            dw_list.append(p.delta_w)
            y_with_list.append(res_w.y_max)
            y_no_list.append(res_n["y_max"])
            n_with_list.append(res_w.n_max)
            n_no_list.append(res_n["n_max"])
            dy_list.append(res_w.y_max - res_n["y_max"])
            dn_list.append(res_w.n_max - res_n["n_max"])

        slack_data[ea0] = {
            "mc": mc_grid,
            "eta": np.asarray(eta_list),
            "delta_w": np.asarray(dw_list),
            "y_with": np.asarray(y_with_list),
            "y_without": np.asarray(y_no_list),
            "n_with": np.asarray(n_with_list),
            "n_without": np.asarray(n_no_list),
            "dy": np.asarray(dy_list),
            "dn": np.asarray(dn_list),
        }

    # --- 4b. Цепочка из N масс: сходимость по N (упругий канат: C_D=0 и C_D=1) ---
    N_list = [1, 2, 4, 8, 12, 20, 30, 40]
    p_chain_cons = BungeeParams(M=80.0, m_c=20.0, L0=30.0, EA0=1500.0, c=0.0, S=0.5, C_D=0.0)
    p_chain_air = BungeeParams(M=80.0, m_c=20.0, L0=30.0, EA0=1500.0, c=0.0, S=0.5, C_D=1.0)
    p_chain_damp = BungeeParams(M=80.0, m_c=20.0, L0=30.0, EA0=1500.0, c=45.0, S=0.5, C_D=1.0)

    qs_cons = run_simulation(p_chain_cons, t_max=12.0, stop_at_lowest=True, rtol=1e-10, atol=1e-12)
    qs_air = run_simulation(p_chain_air, t_max=12.0, stop_at_lowest=True, rtol=1e-10, atol=1e-12)
    qs_damp = run_simulation(p_chain_damp, t_max=12.0, stop_at_lowest=True, rtol=1e-10, atol=1e-12)
    imp_cons = run_instant_impact_model(p_chain_cons)
    imp_air = run_instant_impact_model(p_chain_air)

    conv_N = {"N": np.asarray(N_list, dtype=int), "cons": [], "air": [], "damp_y": []}
    for N_val in N_list:
        r_c = simulate_mass_chain_phase2(p_chain_cons, N=N_val, t_max=12.0, cfl=0.25, stop_at_lowest=True)
        r_a = simulate_mass_chain_phase2(p_chain_air, N=N_val, t_max=12.0, cfl=0.25, stop_at_lowest=True)
        conv_N["cons"].append(r_c)
        conv_N["air"].append(r_a)
        if N_val in (1, 4, 12, 20):
            r_d = simulate_mass_chain_phase2(p_chain_damp, N=N_val, t_max=12.0, cfl=0.25, stop_at_lowest=True)
            conv_N["damp_y"].append((N_val, r_d.y_max, r_d.n_max))

    # --- 4c. Зависимость погрешности инерции и волновых потерь от mu = m_c / M (при N = 20) ---
    mu_list = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35], dtype=float)
    mu_study = {
        "mu": mu_list,
        "y_qs_cons": [], "y_chain_cons": [], "y_imp_cons": [],
        "n_qs_cons": [], "n_chain_cons": [],
        "wave_frac_cons": [], "impact_loss": [],
        "y_qs_air": [], "y_chain_air": [],
        "n_qs_air": [], "n_chain_air": [],
    }
    for mu in mu_list:
        mc = M_ref * float(mu)
        pc = BungeeParams(M=M_ref, m_c=mc, L0=L0_ref, EA0=1500.0, c=0.0, S=0.5, C_D=0.0)
        pa = BungeeParams(M=M_ref, m_c=mc, L0=L0_ref, EA0=1500.0, c=0.0, S=0.5, C_D=1.0)

        q_c = run_simulation(pc, t_max=12.0, stop_at_lowest=True, rtol=1e-10, atol=1e-12)
        ch_c = simulate_mass_chain_phase2(pc, N=20, t_max=12.0, cfl=0.25, stop_at_lowest=True)
        im_c = run_instant_impact_model(pc)

        q_a = run_simulation(pa, t_max=12.0, stop_at_lowest=True, rtol=1e-10, atol=1e-12)
        ch_a = simulate_mass_chain_phase2(pa, N=20, t_max=12.0, cfl=0.25, stop_at_lowest=True)

        mu_study["y_qs_cons"].append(q_c.y_max)
        mu_study["y_chain_cons"].append(ch_c.y_max)
        mu_study["y_imp_cons"].append(im_c["y_max"])
        mu_study["n_qs_cons"].append(q_c.n_max)
        mu_study["n_chain_cons"].append(ch_c.n_max)
        mu_study["wave_frac_cons"].append(ch_c.wave_energy_frac)
        mu_study["impact_loss"].append(mu / (3.0 + mu))

        mu_study["y_qs_air"].append(q_a.y_max)
        mu_study["y_chain_air"].append(ch_a.y_max)
        mu_study["n_qs_air"].append(q_a.n_max)
        mu_study["n_chain_air"].append(ch_a.n_max)

    for k in list(mu_study.keys()):
        mu_study[k] = np.asarray(mu_study[k], dtype=float)

    if verbose:
        print("\n" + "=" * 74)
        print("ИССЛЕДОВАНИЕ 4: ОЦЕНКА ДОПУЩЕНИЙ ФАЗЫ 2 (delta_w И ИНЕРЦИЯ КАНАТА)")
        print("=" * 74)
        for ea0 in EA0_cases:
            sd = slack_data[ea0]
            idx20 = int(np.argmin(np.abs(sd["mc"] - 20.0)))
            print(
                f"  delta_w (EA0={ea0:.0f} Н, m_c=20 кг, eta={sd['eta'][idx20]:.3f}, dw={sd['delta_w'][idx20]:.2f} м): "
                f"Delta y_max = +{sd['dy'][idx20]:.2f} м, Delta n_max = {sd['dn'][idx20]:+.3f}"
            )
        print("\nЦепочка из N масс при mu=0.25 (M=80, m_c=20, EA0=1500):")
        print(f"  Вакуум (c=0, C_D=0): квазистатика y_max={qs_cons.y_max:.2f} м, n_max={qs_cons.n_max:.3f} | удар y_max={imp_cons['y_max']:.2f} м, loss={imp_cons['loss_frac']*100:.2f}%")
        for r in conv_N["cons"]:
            print(
                f"    N={r.N:2d}: y_max={r.y_max:.2f} м ({(r.y_max-qs_cons.y_max)/qs_cons.y_max*100:+.2f}%), "
                f"n_max={r.n_max:.3f} ({(r.n_max-qs_cons.n_max)/qs_cons.n_max*100:+.2f}%), "
                f"E_wave/K_-={r.wave_energy_frac*100:.2f}%, drift={r.E_total_drift_rel:.1e}"
            )
        print(f"  С воздухом (c=0, C_D=1): квазистатика y_max={qs_air.y_max:.2f} м, n_max={qs_air.n_max:.3f}")
        for r in conv_N["air"]:
            print(
                f"    N={r.N:2d}: y_max={r.y_max:.2f} м ({(r.y_max-qs_air.y_max)/qs_air.y_max*100:+.2f}%), "
                f"n_max={r.n_max:.3f} ({(r.n_max-qs_air.n_max)/qs_air.n_max*100:+.2f}%)"
            )
        print(f"  С демпфером Кельвина-Фойгта (c=45, C_D=1): квазистатика y_max={qs_damp.y_max:.2f} м, n_max={qs_damp.n_max:.3f}")
        for nv, ym, nm in conv_N["damp_y"]:
            print(f"    N={nv:2d}: y_max={ym:.2f} м (сходится!), но пик n_max={nm:.2f} (вязкий удар O(N) при t=t1+)")
        print("\nЗависимость погрешности инерции от mu (N=20, C_D=0, c=0):")
        for i, mu in enumerate(mu_list):
            dy_pct = (mu_study["y_chain_cons"][i] - mu_study["y_qs_cons"][i]) / mu_study["y_qs_cons"][i] * 100
            dn_pct = (mu_study["n_chain_cons"][i] - mu_study["n_qs_cons"][i]) / mu_study["n_qs_cons"][i] * 100
            print(
                f"  mu={mu:.2f}: dy={dy_pct:+.2f}%, dn={dn_pct:+.1f}%, "
                f"E_wave/K_-={mu_study['wave_frac_cons'][i]*100:.2f}% vs удар mu/(3+mu)={mu_study['impact_loss'][i]*100:.2f}%"
            )

    return {
        "slack_data": slack_data,
        "conv_N": conv_N,
        "qs_cons": qs_cons,
        "qs_air": qs_air,
        "qs_damp": qs_damp,
        "imp_cons": imp_cons,
        "imp_air": imp_air,
        "mu_study": mu_study,
    }


def run_all_p2_studies(verbose: bool = True) -> dict:
    p_ver = BungeeParams(M=80.0, m_c=16.0, L0=30.0, EA0=1500.0, c=45.0, S=0.5, C_D=1.0)
    scipy_check = verify_own_solvers_against_scipy(p_ver, tau_end=3.0)
    if verbose:
        print("=" * 74)
        print("КОНТРОЛЬНАЯ СВЕРКА С SCIPY.INTEGRATE (DOP853 ЭТАЛОН)")
        print("=" * 74)
        for row in scipy_check["rows"]:
            print(
                f"  {row['solver']:45s} | err_state={row['state_err']:.2e} | "
                f"rel_err_ymax={row['y_max_rel_err']:.2e} | RHS={row['n_rhs']}"
            )
        print(f"Статус сверки: {'PASS' if scipy_check['passed'] else 'FAIL'}")

    disc = study_discontinuity_convergence(verbose=verbose)
    cmp_sch = study_rk4_vs_adams4(verbose=verbose)
    ph2 = study_phase2_assumptions(verbose=verbose)
    return {
        "scipy_check": scipy_check,
        "discontinuities": disc,
        "rk4_vs_adams4": cmp_sch,
        "phase2_assumptions": ph2,
    }

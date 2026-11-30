"""Численные схемы Участника 2 (проект А1):
- многошаговый метод Адамса 4-го порядка (AB4 и предиктор-корректор ABM4)
  в двух вариантах: без перезапуска через разрывы и с корректным перезапуском;
- режимы прохождения разрывов для RK4: naive (без детекции), refine (локальное
  дробление шага у переключения) и exact (Эрмит + бисекция + перезапуск);
- контрольная сверка собственных решателей с scipy.integrate.solve_ivp."""

from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
from scipy.integrate import solve_ivp

from model.params import BungeeParams, DimensionlessParams
from model.physics import (
    REGIME_PHASE1,
    REGIME_PHASE2_SLACK,
    REGIME_PHASE2_TAUT_DOWN,
    REGIME_PHASE2_TAUT_UP,
    acceleration_dimless,
    compute_slack_threshold_dimless,
    g_load_from_accel_dimless,
    rhs_dimless,
)
from solvers.rk4_adaptive import (
    HermiteStep,
    _candidate_events,
    _refine_rk4_event_step,
    bisect_hermite_event,
    rk4_step,
    run_simulation,
)


@dataclass
class FixedSolverResult:
    """Результат прогона фиксированного решателя (RK4 или Адамс-4)."""
    method: str
    event_mode: str
    h_tau: float
    tau: np.ndarray
    xi: np.ndarray
    v: np.ndarray
    a: np.ndarray
    n: np.ndarray
    final_state: np.ndarray
    y_max: float
    n_max: float
    n_rhs_evals: int
    n_steps: int
    wall_time_s: float
    events_tau: list[tuple[str, float]]


def detect_regime_from_state(
    state: np.ndarray,
    xi_star: float,
    allow_phase1: bool = True,
) -> str:
    """Определить гладкий режим непосредственно по текущему состоянию [xi, v]."""
    xi, v = float(state[0]), float(state[1])
    if allow_phase1 and xi < 1.0:
        return REGIME_PHASE1
    if xi < xi_star:
        return REGIME_PHASE2_SLACK
    if v >= 0.0:
        return REGIME_PHASE2_TAUT_DOWN
    return REGIME_PHASE2_TAUT_UP


def rhs_piecewise_dimless(
    tau: float,
    state: np.ndarray,
    dp: DimensionlessParams,
    xi_star: float,
    allow_phase1: bool = True,
) -> np.ndarray:
    """Кусочно-гладкая правая часть без отслеживания переключений."""
    reg = detect_regime_from_state(state, xi_star, allow_phase1=allow_phase1)
    return rhs_dimless(tau, state, dp, reg)


def _crossed_any_boundary(
    s0: np.ndarray,
    s1: np.ndarray,
    xi_star: float,
    allow_phase1: bool = True,
) -> bool:
    """Проверить, пересекла ли траектория на шаге какую-либо границу переключения."""
    if allow_phase1 and (s0[0] - 1.0) * (s1[0] - 1.0) <= 0.0 and (s0[0] != s1[0]):
        if (s0[0] < 1.0 <= s1[0]) or (s0[0] > 1.0 >= s1[0]):
            return True
    if (s0[0] - xi_star) * (s1[0] - xi_star) <= 0.0 and (s0[0] != s1[0]):
        if (s0[0] < xi_star <= s1[0]) or (s0[0] > xi_star >= s1[0]):
            return True
    # Смена знака скорости в натянутом состоянии (включение/выключение демпфера)
    if (s0[0] >= xi_star or s1[0] >= xi_star) and (s0[1] * s1[1] <= 0.0) and (s0[1] != s1[1]):
        return True
    return False


def _rk4_refined_substeps(
    f_pw,
    tau0: float,
    y0: np.ndarray,
    h: float,
    xi_star: float,
    allow_phase1: bool,
    substeps: int = 16,
    depth: int = 1,
) -> tuple[np.ndarray, int]:
    """
    Локальное дробление шага в окрестности переключения.
    При depth == 1 шаг делится на `substeps` равных подшагов RK4;
    при depth > 1 подшаг, содержащий разрыв, дополнительно рекурсивно дробится.
    """
    h_sub = h / substeps
    t_loc = tau0
    y_loc = y0.copy()
    rhs_cnt = 0
    for _ in range(substeps):
        y_next, c = rk4_step(f_pw, t_loc, y_loc, h_sub)
        rhs_cnt += c
        if depth > 1 and _crossed_any_boundary(y_loc, y_next, xi_star, allow_phase1):
            y_next, c_rec = _rk4_refined_substeps(
                f_pw, t_loc, y_loc, h_sub, xi_star, allow_phase1, substeps=substeps, depth=depth - 1
            )
            rhs_cnt += c_rec
        t_loc += h_sub
        y_loc = y_next
    return y_loc, rhs_cnt


def run_rk4_fixed(
    params: BungeeParams,
    h_tau: float,
    tau_end: float,
    event_mode: str = "exact",
    refine_substeps: int = 16,
    refine_depth: int = 1,
    initial_state: tuple[float, float] = (0.0, 0.0),
    initial_regime: str | None = None,
    allow_phase1: bool = True,
    store_history: bool = False,
) -> FixedSolverResult:
    """
    Фиксированный шаг RK4 в трёх режимах прохождения разрывов:
      - 'naive':  шагать, не замечая излома/скачка (кусочная правая часть внутри стадий);
      - 'refine': локальное дробление шага при пересечении границы переключения;
      - 'exact':  точная детекция событий (Эрмит + бисекция + уточнение) и перезапуск.
    """
    if event_mode not in ("naive", "refine", "exact"):
        raise ValueError("event_mode должен быть 'naive', 'refine' или 'exact'.")

    t_wall0 = time.perf_counter()
    dp = params.dimless
    sc = params.scales
    xi_star = compute_slack_threshold_dimless(dp)

    tau = 0.0
    state = np.array(initial_state, dtype=float)
    regime = initial_regime if initial_regime is not None else detect_regime_from_state(
        state, xi_star, allow_phase1=allow_phase1
    )

    f_pw = lambda t_loc, s_loc: rhs_piecewise_dimless(t_loc, s_loc, dp, xi_star, allow_phase1=allow_phase1)

    a0 = acceleration_dimless(state[0], state[1], dp, regime)
    n_max = g_load_from_accel_dimless(a0)
    xi_max = float(state[0])
    n_rhs = 0
    n_steps = 0
    events_tau: list[tuple[str, float]] = []

    tau_hist = [tau] if store_history else []
    xi_hist = [state[0]] if store_history else []
    v_hist = [state[1]] if store_history else []
    a_hist = [a0] if store_history else []
    n_hist = [n_max] if store_history else []

    while tau < tau_end - 1e-14:
        h = min(h_tau, tau_end - tau)

        if event_mode == "exact":
            f_reg = lambda t_loc, s_loc, reg=regime: rhs_dimless(t_loc, s_loc, dp, reg)
            k1 = f_reg(tau, state)
            k2 = f_reg(tau + 0.5 * h, state + 0.5 * h * k1)
            k3 = f_reg(tau + 0.5 * h, state + 0.5 * h * k2)
            k4 = f_reg(tau + h, state + h * k3)
            y_next = state + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            n_rhs += 4

            # Интерполянт Эрмита строится только на шаге, где обнаружена смена знака события
            triggered = []
            h_step = None
            for ev_name, ev_fn, ev_grad, next_reg in _candidate_events(regime, xi_star):
                g0 = ev_fn(state)
                g1 = ev_fn(y_next)
                if g0 < -1e-15 and g1 >= 0.0:
                    if h_step is None:
                        f1_ev = f_reg(tau + h, y_next)
                        n_rhs += 1
                        h_step = HermiteStep(tau, tau + h, state.copy(), y_next.copy(), k1.copy(), f1_ev, regime)
                    theta_star, _ = bisect_hermite_event(h_step, ev_fn)
                    triggered.append((theta_star, ev_name, ev_fn, ev_grad, next_reg))
                elif abs(g0) <= 1e-15 and g1 > 0.0:
                    triggered.append((0.0, ev_name, ev_fn, ev_grad, next_reg))

            if triggered:
                triggered.sort(key=lambda item: item[0])
                theta_star, ev_name, ev_fn, ev_grad, next_reg = triggered[0]
                if theta_star > 1e-14:
                    h_ev, y_ev, c_ref = _refine_rk4_event_step(
                        f_reg, tau, state, theta_star * h, h, ev_fn, ev_grad
                    )
                    n_rhs += c_ref
                    tau += h_ev
                    state = y_ev
                    n_steps += 1
                events_tau.append((ev_name, tau))
                a_m = acceleration_dimless(state[0], state[1], dp, regime)
                a_p = acceleration_dimless(state[0], state[1], dp, next_reg)
                n_max = max(n_max, g_load_from_accel_dimless(a_m), g_load_from_accel_dimless(a_p))
                xi_max = max(xi_max, float(state[0]))
                if store_history:
                    for a_val in (a_m, a_p):
                        tau_hist.append(tau)
                        xi_hist.append(float(state[0]))
                        v_hist.append(float(state[1]))
                        a_hist.append(a_val)
                        n_hist.append(g_load_from_accel_dimless(a_val))
                regime = next_reg
                continue

            tau += h
            state = y_next
            n_steps += 1
            a_curr = float(k4[1]) if not store_history else acceleration_dimless(state[0], state[1], dp, regime)
        else:
            y_next, c = rk4_step(f_pw, tau, state, h)
            n_rhs += c
            if event_mode == "refine" and _crossed_any_boundary(state, y_next, xi_star, allow_phase1):
                y_next, c_ref = _rk4_refined_substeps(
                    f_pw, tau, state, h, xi_star, allow_phase1,
                    substeps=refine_substeps, depth=refine_depth,
                )
                n_rhs += c_ref
            tau += h
            state = y_next
            n_steps += 1
            regime = detect_regime_from_state(state, xi_star, allow_phase1=allow_phase1)
            a_curr = acceleration_dimless(state[0], state[1], dp, regime)

        n_curr = g_load_from_accel_dimless(a_curr)
        n_max = max(n_max, n_curr)
        xi_max = max(xi_max, float(state[0]))
        if store_history:
            tau_hist.append(tau)
            xi_hist.append(float(state[0]))
            v_hist.append(float(state[1]))
            a_hist.append(a_curr)
            n_hist.append(n_curr)

    wall_s = time.perf_counter() - t_wall0
    return FixedSolverResult(
        method="rk4",
        event_mode=event_mode,
        h_tau=h_tau,
        tau=np.asarray(tau_hist, dtype=float),
        xi=np.asarray(xi_hist, dtype=float),
        v=np.asarray(v_hist, dtype=float),
        a=np.asarray(a_hist, dtype=float),
        n=np.asarray(n_hist, dtype=float),
        final_state=state.copy(),
        y_max=xi_max * sc.Y0,
        n_max=n_max,
        n_rhs_evals=n_rhs,
        n_steps=n_steps,
        wall_time_s=wall_s,
        events_tau=events_tau,
    )


def run_adams4_fixed(
    params: BungeeParams,
    h_tau: float,
    tau_end: float,
    variant: str = "ab4",
    restart: bool = True,
    initial_state: tuple[float, float] = (0.0, 0.0),
    initial_regime: str | None = None,
    allow_phase1: bool = True,
    store_history: bool = False,
) -> FixedSolverResult:
    """
    Многошаговый метод Адамса 4-го порядка с разгоном первыми 3 шагами RK4:
      - variant='ab4':  явный Адамс-Башфорт 4-го порядка (1 вызов RHS на шаг);
      - variant='abm4': предиктор-корректор Адамса-Башфорта-Моултона PECE (2 вызова RHS на шаг);
      - restart=True:   точная детекция событий (Эрмит + бисекция + уточнение),
                        сброс истории и новый разгон RK4 в новой фазе;
      - restart=False:  проход через точки разрыва без перезапуска, с использованием
                        «устаревшей» истории производных из предыдущего режима.
    """
    if variant not in ("ab4", "abm4"):
        raise ValueError("variant должен быть 'ab4' или 'abm4'.")

    t_wall0 = time.perf_counter()
    dp = params.dimless
    sc = params.scales
    xi_star = compute_slack_threshold_dimless(dp)

    tau = 0.0
    state = np.array(initial_state, dtype=float)
    regime = initial_regime if initial_regime is not None else detect_regime_from_state(
        state, xi_star, allow_phase1=allow_phase1
    )
    f_pw = lambda t_loc, s_loc: rhs_piecewise_dimless(t_loc, s_loc, dp, xi_star, allow_phase1=allow_phase1)

    if restart:
        f_curr = rhs_dimless(tau, state, dp, regime)
    else:
        f_curr = f_pw(tau, state)
    n_rhs = 1

    # Кольцевой буфер истории производных [f_{n-3}, f_{n-2}, f_{n-1}, f_n] для постоянного шага h_tau
    f_history: list[np.ndarray] = [f_curr.copy()]

    a0 = float(f_curr[1])
    n_max = g_load_from_accel_dimless(a0)
    xi_max = float(state[0])
    n_steps = 0
    events_tau: list[tuple[str, float]] = []

    tau_hist = [tau] if store_history else []
    xi_hist = [state[0]] if store_history else []
    v_hist = [state[1]] if store_history else []
    a_hist = [a0] if store_history else []
    n_hist = [n_max] if store_history else []

    while tau < tau_end - 1e-14:
        rem = tau_end - tau
        is_tail = rem < h_tau - 1e-13
        h = rem if is_tail else h_tau

        if restart:
            f_reg = lambda t_loc, s_loc, reg=regime: rhs_dimless(t_loc, s_loc, dp, reg)

            if len(f_history) < 4 or is_tail:
                # Разгонный шаг RK4 или точный финальный подшаг до tau_end
                y_next, c = rk4_step(f_reg, tau, state, h)
                n_rhs += c
                f_next = f_reg(tau + h, y_next)
                n_rhs += 1
            else:
                f_m3, f_m2, f_m1, f_0 = f_history[-4], f_history[-3], f_history[-2], f_history[-1]
                # Предиктор AB4
                y_pred = state + (h / 24.0) * (
                    55.0 * f_0 - 59.0 * f_m1 + 37.0 * f_m2 - 9.0 * f_m3
                )
                if variant == "ab4":
                    y_next = y_pred
                    f_next = f_reg(tau + h, y_next)
                    n_rhs += 1
                else:
                    # PECE корректор AM4
                    f_pred = f_reg(tau + h, y_pred)
                    y_next = state + (h / 24.0) * (
                        9.0 * f_pred + 19.0 * f_0 - 5.0 * f_m1 + f_m2
                    )
                    f_next = f_reg(tau + h, y_next)
                    n_rhs += 2

            # Проверка событий на принятом гладком шаге (без лишних вызовов RHS: f_curr и f_next уже известны)
            h_step = HermiteStep(tau, tau + h, state.copy(), y_next.copy(), f_curr.copy(), f_next.copy(), regime)
            triggered = []
            for ev_name, ev_fn, ev_grad, next_reg in _candidate_events(regime, xi_star):
                g0 = ev_fn(state)
                g1 = ev_fn(y_next)
                if g0 < -1e-15 and g1 >= 0.0:
                    theta_star, _ = bisect_hermite_event(h_step, ev_fn)
                    triggered.append((theta_star, ev_name, ev_fn, ev_grad, next_reg))
                elif abs(g0) <= 1e-15 and g1 > 0.0:
                    triggered.append((0.0, ev_name, ev_fn, ev_grad, next_reg))

            if triggered:
                triggered.sort(key=lambda item: item[0])
                theta_star, ev_name, ev_fn, ev_grad, next_reg = triggered[0]
                if theta_star > 1e-14:
                    h_ev, y_ev, c_ref = _refine_rk4_event_step(
                        f_reg, tau, state, theta_star * h, h, ev_fn, ev_grad
                    )
                    n_rhs += c_ref
                    tau += h_ev
                    state = y_ev
                    n_steps += 1
                events_tau.append((ev_name, tau))
                a_m = acceleration_dimless(state[0], state[1], dp, regime)
                a_p = acceleration_dimless(state[0], state[1], dp, next_reg)
                n_max = max(n_max, g_load_from_accel_dimless(a_m), g_load_from_accel_dimless(a_p))
                xi_max = max(xi_max, float(state[0]))
                if store_history:
                    for a_val in (a_m, a_p):
                        tau_hist.append(tau)
                        xi_hist.append(float(state[0]))
                        v_hist.append(float(state[1]))
                        a_hist.append(a_val)
                        n_hist.append(g_load_from_accel_dimless(a_val))

                # Корректный перезапуск: переключаем режим и полностью сбрасываем историю
                regime = next_reg
                f_curr = rhs_dimless(tau, state, dp, regime)
                n_rhs += 1
                f_history = [f_curr.copy()]
                continue

            tau += h
            state = y_next
            f_curr = f_next
            f_history.append(f_curr.copy())
            if len(f_history) > 4:
                f_history.pop(0)
            n_steps += 1
            a_curr = float(f_curr[1])
        else:
            # Режим БЕЗ перезапуска: история f_history тянется прямо через разрывы
            if len(f_history) < 4 or is_tail:
                y_next, c = rk4_step(f_pw, tau, state, h)
                n_rhs += c
                f_next = f_pw(tau + h, y_next)
                n_rhs += 1
            else:
                f_m3, f_m2, f_m1, f_0 = f_history[-4], f_history[-3], f_history[-2], f_history[-1]
                y_pred = state + (h / 24.0) * (
                    55.0 * f_0 - 59.0 * f_m1 + 37.0 * f_m2 - 9.0 * f_m3
                )
                if variant == "ab4":
                    y_next = y_pred
                    f_next = f_pw(tau + h, y_next)
                    n_rhs += 1
                else:
                    f_pred = f_pw(tau + h, y_pred)
                    y_next = state + (h / 24.0) * (
                        9.0 * f_pred + 19.0 * f_0 - 5.0 * f_m1 + f_m2
                    )
                    f_next = f_pw(tau + h, y_next)
                    n_rhs += 2

            tau += h
            state = y_next
            f_curr = f_next
            f_history.append(f_curr.copy())
            if len(f_history) > 4:
                f_history.pop(0)
            n_steps += 1
            a_curr = float(f_curr[1])

        n_curr = g_load_from_accel_dimless(a_curr)
        n_max = max(n_max, n_curr)
        xi_max = max(xi_max, float(state[0]))
        if store_history:
            tau_hist.append(tau)
            xi_hist.append(float(state[0]))
            v_hist.append(float(state[1]))
            a_hist.append(a_curr)
            n_hist.append(n_curr)

    wall_s = time.perf_counter() - t_wall0
    return FixedSolverResult(
        method=variant,
        event_mode="restart" if restart else "no_restart",
        h_tau=h_tau,
        tau=np.asarray(tau_hist, dtype=float),
        xi=np.asarray(xi_hist, dtype=float),
        v=np.asarray(v_hist, dtype=float),
        a=np.asarray(a_hist, dtype=float),
        n=np.asarray(n_hist, dtype=float),
        final_state=state.copy(),
        y_max=xi_max * sc.Y0,
        n_max=n_max,
        n_rhs_evals=n_rhs,
        n_steps=n_steps,
        wall_time_s=wall_s,
        events_tau=events_tau,
    )


def solve_reference_scipy(
    params: BungeeParams,
    tau_end: float,
    initial_state: tuple[float, float] = (0.0, 0.0),
    initial_regime: str | None = None,
    method: str = "DOP853",
    rtol: float = 1e-13,
    atol: float = 1e-15,
) -> dict:
    """
    Эталонное решение через scipy.integrate.solve_ivp с точным перезапуском по событиям.
    Используется исключительно для контрольной сверки и оценки ошибок схем.
    """
    dp = params.dimless
    sc = params.scales
    xi_star = compute_slack_threshold_dimless(dp)

    tau = 0.0
    state = np.array(initial_state, dtype=float)
    regime = initial_regime if initial_regime is not None else detect_regime_from_state(state, xi_star)

    tau_all = [tau]
    y_all = [state.copy()]
    events_out = []
    n_rhs = 0

    while tau < tau_end - 1e-14:
        cands = _candidate_events(regime, xi_star)
        ev_funcs = []
        for idx, (ev_name, ev_fn, _, _) in enumerate(cands):
            def _make_ev(fn):
                def _ev(t_loc, y_loc):
                    return fn(y_loc)
                _ev.terminal = True
                _ev.direction = 1
                return _ev
            ev_funcs.append(_make_ev(ev_fn))

        sol = solve_ivp(
            lambda t_loc, y_loc, reg=regime: rhs_dimless(t_loc, y_loc, dp, reg),
            [tau, tau_end],
            state,
            method=method,
            events=ev_funcs if ev_funcs else None,
            rtol=rtol,
            atol=atol,
            max_step=0.05,
        )
        n_rhs += sol.nfev

        if sol.t.size > 1:
            tau_all.extend(sol.t[1:].tolist())
            y_all.extend(sol.y[:, 1:].T.tolist())

        # Определяем, сработало ли какое-либо событие до tau_end
        hit = []
        if sol.t_events:
            for idx, t_ev_arr in enumerate(sol.t_events):
                if len(t_ev_arr) > 0 and t_ev_arr[0] > tau + 1e-13 and t_ev_arr[0] < tau_end - 1e-14:
                    hit.append((float(t_ev_arr[0]), sol.y_events[idx][0].copy(), cands[idx][0], cands[idx][3]))

        if hit:
            hit.sort(key=lambda item: item[0])
            tau_ev, y_ev, ev_name, next_reg = hit[0]
            events_out.append((ev_name, tau_ev, y_ev.copy(), regime, next_reg))
            tau = tau_ev
            state = y_ev
            regime = next_reg
        else:
            tau = float(sol.t[-1])
            state = sol.y[:, -1].copy()
            break

    y_arr = np.asarray(y_all, dtype=float)
    return {
        "method": method,
        "tau": np.asarray(tau_all, dtype=float),
        "xi": y_arr[:, 0],
        "v": y_arr[:, 1],
        "final_state": state.copy(),
        "y_max": float(np.max(y_arr[:, 0]) * sc.Y0),
        "events": events_out,
        "n_rhs_evals": n_rhs,
    }


def verify_own_solvers_against_scipy(params: BungeeParams, tau_end: float = 3.0) -> dict:
    """
    Контрольная сверка собственных решателей (адаптивный RK4, фиксированный RK4,
    AB4 и ABM4 с перезапуском) против scipy.integrate.solve_ivp (DOP853 и RK45).
    """
    ref_dop = solve_reference_scipy(params, tau_end=tau_end, method="DOP853", rtol=1e-13, atol=1e-15)
    ref_rk45 = solve_reference_scipy(params, tau_end=tau_end, method="RK45", rtol=1e-11, atol=1e-13)
    ref_state = ref_dop["final_state"]

    res_adapt = run_simulation(params, t_max=tau_end * params.scales.T0, stop_at_lowest=False, rtol=1e-11, atol=1e-13)
    st_adapt = np.array([res_adapt.xi[-1], res_adapt.v[-1]], dtype=float)

    h_test = 0.005
    res_rk4 = run_rk4_fixed(params, h_tau=h_test, tau_end=tau_end, event_mode="exact")
    res_ab4 = run_adams4_fixed(params, h_tau=h_test, tau_end=tau_end, variant="ab4", restart=True)
    res_abm4 = run_adams4_fixed(params, h_tau=h_test, tau_end=tau_end, variant="abm4", restart=True)

    rows = [
        {
            "solver": "scipy.solve_ivp (RK45, rtol=1e-11)",
            "state_err": float(np.linalg.norm(ref_rk45["final_state"] - ref_state)),
            "y_max_rel_err": abs(ref_rk45["y_max"] - ref_dop["y_max"]) / ref_dop["y_max"],
            "n_rhs": ref_rk45["n_rhs_evals"],
        },
        {
            "solver": "Свой RK4 адаптивный (Рунге, rtol=1e-11)",
            "state_err": float(np.linalg.norm(st_adapt - ref_state)),
            "y_max_rel_err": abs(res_adapt.y_max - ref_dop["y_max"]) / ref_dop["y_max"],
            "n_rhs": res_adapt.n_rhs_evals,
        },
        {
            "solver": f"Свой RK4 фикс. (exact, h={h_test})",
            "state_err": float(np.linalg.norm(res_rk4.final_state - ref_state)),
            "y_max_rel_err": abs(res_rk4.y_max - ref_dop["y_max"]) / ref_dop["y_max"],
            "n_rhs": res_rk4.n_rhs_evals,
        },
        {
            "solver": f"Свой Адамс-Башфорт AB4 (restart, h={h_test})",
            "state_err": float(np.linalg.norm(res_ab4.final_state - ref_state)),
            "y_max_rel_err": abs(res_ab4.y_max - ref_dop["y_max"]) / ref_dop["y_max"],
            "n_rhs": res_ab4.n_rhs_evals,
        },
        {
            "solver": f"Свой Адамс-Моултон ABM4 (restart, h={h_test})",
            "state_err": float(np.linalg.norm(res_abm4.final_state - ref_state)),
            "y_max_rel_err": abs(res_abm4.y_max - ref_dop["y_max"]) / ref_dop["y_max"],
            "n_rhs": res_abm4.n_rhs_evals,
        },
    ]

    passed = all(r["state_err"] < 1e-6 for r in rows)
    return {
        "ref_y_max": ref_dop["y_max"],
        "ref_state": ref_state,
        "rows": rows,
        "passed": passed,
    }

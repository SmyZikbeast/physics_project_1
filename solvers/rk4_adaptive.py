"""Собственный интегратор RK4 (адаптивный по правилу Рунге и фиксированный)
с кубическим эрмитовым интерполянтом и детектором событий методом деления пополам."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import numpy as np

from model.params import BungeeParams
from model.physics import (
    REGIME_PHASE1,
    REGIME_PHASE2_SLACK,
    REGIME_PHASE2_TAUT_DOWN,
    REGIME_PHASE2_TAUT_UP,
    compute_slack_threshold_dimless,
    acceleration_dimless,
    g_load_from_accel_dimless,
    rhs_dimless,
    rhs_dimensional,
)


@dataclass
class HermiteStep:
    tau0: float
    tau1: float
    y0: np.ndarray
    y1: np.ndarray
    f0: np.ndarray
    f1: np.ndarray
    regime: str


@dataclass
class EventRecord:
    name: str
    tau: float
    t: float
    xi: float
    v: float
    y: float
    y_dot: float
    regime_before: str
    regime_after: str
    a_minus: float
    a_plus: float
    n_minus: float
    n_plus: float


@dataclass
class SimulationResult:
    params: BungeeParams
    tau: np.ndarray
    t: np.ndarray
    xi: np.ndarray
    v: np.ndarray
    a: np.ndarray
    n: np.ndarray
    y: np.ndarray
    y_dot: np.ndarray
    y_ddot: np.ndarray
    regimes: list[str]
    steps: list[HermiteStep]
    events: list[EventRecord]
    n_rhs_evals: int
    n_steps_accepted: int
    n_steps_rejected: int
    y_max: float
    n_max: float
    t_lowest: float
    min_clearance: float
    xi_star: float


def rk4_step(
    f: Callable[[float, np.ndarray], np.ndarray],
    t: float,
    y: np.ndarray,
    h: float,
) -> tuple[np.ndarray, int]:
    k1 = f(t, y)
    k2 = f(t + 0.5 * h, y + 0.5 * h * k1)
    k3 = f(t + 0.5 * h, y + 0.5 * h * k2)
    k4 = f(t + h, y + h * k3)
    y_next = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return y_next, 4


def hermite_eval(step: HermiteStep, theta: float) -> np.ndarray:
    h = step.tau1 - step.tau0
    t2 = theta * theta
    t3 = t2 * theta
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + theta
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    return h00 * step.y0 + h10 * h * step.f0 + h01 * step.y1 + h11 * h * step.f1


def bisect_hermite_event(
    step: HermiteStep,
    event_func: Callable[[np.ndarray], float],
    tol: float = 1e-14,
    max_iter: int = 100,
) -> tuple[float, np.ndarray]:
    lo, hi = 0.0, 1.0
    f_lo = event_func(step.y0)
    f_hi = event_func(step.y1)
    if abs(f_lo) == 0.0:
        return 0.0, step.y0.copy()
    if abs(f_hi) == 0.0:
        return 1.0, step.y1.copy()
    if f_lo * f_hi > 0.0:
        raise ValueError("Функция события не меняет знак на концах шага.")
    mid = 0.5
    y_mid = hermite_eval(step, mid)
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        y_mid = hermite_eval(step, mid)
        f_mid = event_func(y_mid)
        if abs(f_mid) <= tol or (hi - lo) <= tol:
            break
        if f_lo * f_mid <= 0.0:
            hi = mid
            f_hi = f_mid
        else:
            lo = mid
            f_lo = f_mid
    return mid, y_mid


def _refine_rk4_event_step(
    f_reg: Callable[[float, np.ndarray], np.ndarray],
    tau0: float,
    state0: np.ndarray,
    h_guess: float,
    h_max: float,
    ev_fn: Callable[[np.ndarray], float],
    ev_grad: np.ndarray,
) -> tuple[float, np.ndarray, int]:
    h_ev = max(0.0, min(h_max, h_guess))
    rhs_used = 0
    y_ev, c = rk4_step(f_reg, tau0, state0, h_ev)
    rhs_used += c
    for _ in range(4):
        g_val = ev_fn(y_ev)
        if abs(g_val) < 1e-14:
            break
        f_ev = f_reg(tau0 + h_ev, y_ev)
        rhs_used += 1
        dg_dh = float(np.dot(ev_grad, f_ev))
        if abs(dg_dh) < 1e-14:
            break
        dh = g_val / dg_dh
        h_new = max(0.0, min(h_max, h_ev - dh))
        y_ev, c = rk4_step(f_reg, tau0, state0, h_new)
        rhs_used += c
        if abs(h_new - h_ev) < 1e-15 * max(1.0, h_max):
            h_ev = h_new
            break
        h_ev = h_new
    return h_ev, y_ev, rhs_used


def _candidate_events(
    regime: str, xi_star: float
) -> list[tuple[str, Callable[[np.ndarray], float], np.ndarray, str]]:
    if regime == REGIME_PHASE1:
        next_reg = REGIME_PHASE2_TAUT_DOWN if xi_star <= 1.0 + 1e-15 else REGIME_PHASE2_SLACK
        return [("unfold_end", lambda s: s[0] - 1.0, np.array([1.0, 0.0]), next_reg)]
    if regime == REGIME_PHASE2_SLACK:
        return [("tension_on", lambda s: s[0] - xi_star, np.array([1.0, 0.0]), REGIME_PHASE2_TAUT_DOWN)]
    if regime == REGIME_PHASE2_TAUT_DOWN:
        return [("lowest_point", lambda s: -s[1], np.array([0.0, -1.0]), REGIME_PHASE2_TAUT_UP)]
    if regime == REGIME_PHASE2_TAUT_UP:
        return [
            ("tension_off", lambda s: xi_star - s[0], np.array([-1.0, 0.0]), REGIME_PHASE2_SLACK),
            ("upper_turn", lambda s: s[1], np.array([0.0, 1.0]), REGIME_PHASE2_TAUT_DOWN),
        ]
    return []


def run_simulation(
    params: BungeeParams,
    t_max: float = 15.0,
    stop_at_lowest: bool = False,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    h_init: float = 0.01,
    h_min: float = 1e-9,
    h_max: float = 0.25,
    y0: float = 0.0,
    v0: float = 0.0,
) -> SimulationResult:
    sc = params.scales
    dp = params.dimless
    xi_star = compute_slack_threshold_dimless(dp)
    tau_max = t_max / sc.T0
    tau = 0.0
    state = np.array([y0 / sc.Y0, v0 / sc.V0], dtype=float)
    if state[0] < 1.0:
        regime = REGIME_PHASE1
    elif state[0] < xi_star - 1e-15:
        regime = REGIME_PHASE2_SLACK
    elif state[1] >= 0.0:
        regime = REGIME_PHASE2_TAUT_DOWN
    else:
        regime = REGIME_PHASE2_TAUT_UP

    tau_list = [tau]
    xi_list = [state[0]]
    v_list = [state[1]]
    a0 = acceleration_dimless(state[0], state[1], dp, regime)
    a_list = [a0]
    n_list = [g_load_from_accel_dimless(a0)]
    reg_list = [regime]
    steps: list[HermiteStep] = []
    events: list[EventRecord] = []
    n_rhs = 1
    n_acc = 0
    n_rej = 0
    h = min(h_init, h_max, tau_max)
    p_order = 4.0
    safety = 0.9
    y_max_dim = state[0]
    n_max = g_load_from_accel_dimless(a0)
    t_lowest = 0.0
    found_first_lowest = False

    while tau < tau_max - 1e-14:
        if tau + h > tau_max:
            h = tau_max - tau
        f_reg = lambda t_loc, s_loc, reg=regime: rhs_dimless(t_loc, s_loc, dp, reg)
        y_full, c1 = rk4_step(f_reg, tau, state, h)
        y_mid, c2 = rk4_step(f_reg, tau, state, 0.5 * h)
        y_half, c3 = rk4_step(f_reg, tau + 0.5 * h, y_mid, 0.5 * h)
        n_rhs += c1 + c2 + c3
        err_vec = (y_half - y_full) / (2.0**p_order - 1.0)
        scale = atol + rtol * np.maximum(np.abs(state), np.abs(y_half))
        err_norm = float(np.max(np.abs(err_vec) / scale))

        if err_norm <= 1.0 or h <= h_min * 1.01:
            tau_next = tau + h
            y_next = y_half
            f0 = rhs_dimless(tau, state, dp, regime)
            f1 = rhs_dimless(tau_next, y_next, dp, regime)
            n_rhs += 2
            h_step = HermiteStep(tau, tau_next, state.copy(), y_next.copy(), f0, f1, regime)

            triggered = []
            for ev_name, ev_fn, ev_grad, next_reg in _candidate_events(regime, xi_star):
                g0 = ev_fn(state)
                g1 = ev_fn(y_next)
                if g0 < -1e-15 and g1 >= 0.0:
                    theta_star, _ = bisect_hermite_event(h_step, ev_fn)
                    triggered.append((theta_star, ev_name, ev_fn, ev_grad, next_reg))
                elif abs(g0) <= 1e-15 and g1 > 0.0 and h > 0.0:
                    triggered.append((0.0, ev_name, ev_fn, ev_grad, next_reg))

            if regime == REGIME_PHASE2_SLACK and state[0] > 1.0 + 1e-15 and y_next[0] <= 1.0:
                fn_re = lambda s: 1.0 - s[0]
                theta_star, _ = bisect_hermite_event(h_step, fn_re)
                triggered.append((theta_star, "reenter_phase1", fn_re, np.array([-1.0, 0.0]), REGIME_PHASE1))

            if triggered:
                triggered.sort(key=lambda item: item[0])
                theta_star, ev_name, ev_fn, ev_grad, next_reg = triggered[0]
                if theta_star > 1e-14:
                    h_ev, y_ev, c_ref = _refine_rk4_event_step(
                        f_reg, tau, state, theta_star * h, h, ev_fn, ev_grad
                    )
                    n_rhs += c_ref
                    tau_ev = tau + h_ev
                    f_ev_minus = rhs_dimless(tau_ev, y_ev, dp, regime)
                    n_rhs += 1
                    steps.append(
                        HermiteStep(tau, tau_ev, state.copy(), y_ev.copy(), f0, f_ev_minus, regime)
                    )
                    n_acc += 1
                else:
                    tau_ev = tau
                    y_ev = state.copy()

                a_minus = acceleration_dimless(y_ev[0], y_ev[1], dp, regime)
                a_plus = acceleration_dimless(y_ev[0], y_ev[1], dp, next_reg)
                n_minus = g_load_from_accel_dimless(a_minus)
                n_plus = g_load_from_accel_dimless(a_plus)
                n_max = max(n_max, n_minus, n_plus)

                if y_ev[0] > y_max_dim:
                    y_max_dim = float(y_ev[0])
                if ev_name == "lowest_point" and not found_first_lowest:
                    t_lowest = tau_ev * sc.T0
                    found_first_lowest = True

                events.append(
                    EventRecord(
                        name=ev_name, tau=tau_ev, t=tau_ev * sc.T0,
                        xi=float(y_ev[0]), v=float(y_ev[1]),
                        y=float(y_ev[0] * sc.Y0), y_dot=float(y_ev[1] * sc.V0),
                        regime_before=regime, regime_after=next_reg,
                        a_minus=a_minus, a_plus=a_plus, n_minus=n_minus, n_plus=n_plus,
                    )
                )

                for reg_k, a_k, n_k in ((regime, a_minus, n_minus), (next_reg, a_plus, n_plus)):
                    tau_list.append(tau_ev)
                    xi_list.append(float(y_ev[0]))
                    v_list.append(float(y_ev[1]))
                    a_list.append(a_k)
                    n_list.append(n_k)
                    reg_list.append(reg_k)

                tau = tau_ev
                state = y_ev.copy()
                regime = next_reg

                if stop_at_lowest and ev_name == "lowest_point":
                    break
                h = min(h_init, h_max, max(h_min, 0.5 * h))
                continue

            steps.append(h_step)
            n_acc += 1
            tau = tau_next
            state = y_next
            a_curr = float(f1[1])
            n_curr = g_load_from_accel_dimless(a_curr)
            if state[0] > y_max_dim:
                y_max_dim = float(state[0])
            if n_curr > n_max:
                n_max = n_curr

            tau_list.append(tau)
            xi_list.append(float(state[0]))
            v_list.append(float(state[1]))
            a_list.append(a_curr)
            n_list.append(n_curr)
            reg_list.append(regime)

            factor = 2.0 if err_norm == 0.0 else safety * (err_norm ** (-1.0 / (p_order + 1.0)))
            factor = min(2.0, max(0.2, factor))
            h = min(h_max, max(h_min, h * factor))
        else:
            n_rej += 1
            factor = safety * (err_norm ** (-1.0 / (p_order + 1.0)))
            factor = min(0.5, max(0.1, factor))
            h = max(h_min, h * factor)

    tau_arr = np.asarray(tau_list, dtype=float)
    xi_arr = np.asarray(xi_list, dtype=float)
    v_arr = np.asarray(v_list, dtype=float)
    a_arr = np.asarray(a_list, dtype=float)
    n_arr = np.asarray(n_list, dtype=float)
    y_max_m = y_max_dim * sc.Y0
    min_clearance = params.H - (y_max_m + params.l_b)

    return SimulationResult(
        params=params, tau=tau_arr, t=tau_arr * sc.T0,
        xi=xi_arr, v=v_arr, a=a_arr, n=n_arr,
        y=xi_arr * sc.Y0, y_dot=v_arr * sc.V0, y_ddot=a_arr * sc.A0,
        regimes=reg_list, steps=steps, events=events,
        n_rhs_evals=n_rhs, n_steps_accepted=n_acc, n_steps_rejected=n_rej,
        y_max=y_max_m, n_max=n_max, t_lowest=t_lowest,
        min_clearance=min_clearance, xi_star=xi_star,
    )

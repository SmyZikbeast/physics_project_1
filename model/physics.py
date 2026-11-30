"""Уравнения движения, законы упругости, энергии и аналитические решения для проекта А1."""

from __future__ import annotations
import math
import numpy as np
from .params import BungeeParams, DimensionlessParams

REGIME_PHASE1 = "phase1"
REGIME_PHASE2_SLACK = "phase2_slack"
REGIME_PHASE2_TAUT_DOWN = "phase2_taut_down"
REGIME_PHASE2_TAUT_UP = "phase2_taut_up"


def compute_slack_threshold_dimless(dp: DimensionlessParams) -> float:
    if dp.mu == 0.0:
        return 1.0
    if dp.elastic_model == "linear":
        return 1.0 + 0.5 * dp.eta
    target = 1.5 * dp.eta
    lam = 1.0 + 0.5 * dp.eta
    for _ in range(50):
        val = lam - 1.0 / (lam * lam) - target
        dval = 1.0 + 2.0 / (lam * lam * lam)
        step = val / dval
        lam -= step
        if abs(step) < 1e-15 * max(1.0, abs(lam)):
            break
    return lam


def elastic_force_dimless(xi: float, dp: DimensionlessParams) -> float:
    if xi <= 1.0:
        return 0.0
    if dp.elastic_model == "linear":
        return dp.kappa * (xi - 1.0)
    return (dp.kappa / 3.0) * (xi - 1.0 / (xi * xi))


def bottom_tension_dimless(xi: float, dp: DimensionlessParams) -> float:
    if xi <= 1.0:
        return 0.0
    val = elastic_force_dimless(xi, dp) - 0.5 * dp.mu
    return val if val > 0.0 else 0.0


def effective_potential_dimless(xi: float, dp: DimensionlessParams) -> float:
    xi_star = compute_slack_threshold_dimless(dp)
    if xi <= xi_star:
        return 0.0
    if dp.elastic_model == "linear":
        return 0.5 * dp.kappa * (xi - xi_star) ** 2
    term_el = (dp.kappa / 3.0) * (
        0.5 * (xi * xi - xi_star * xi_star) + (1.0 / xi - 1.0 / xi_star)
    )
    term_w = 0.5 * dp.mu * (xi - xi_star)
    return term_el - term_w


def acceleration_dimless(xi: float, v: float, dp: DimensionlessParams, regime: str) -> float:
    drag = dp.gamma_D * v * abs(v)
    if regime == REGIME_PHASE1:
        m_eff = 1.0 + 0.5 * dp.mu * (1.0 - xi)
        if dp.phase1_model == "conservative":
            return 1.0 + (0.25 * dp.mu * v * v - drag) / m_eff
        else:
            return 1.0 - drag / m_eff
    if regime == REGIME_PHASE2_SLACK:
        return 1.0 - drag
    t_b = bottom_tension_dimless(xi, dp)
    if regime == REGIME_PHASE2_TAUT_DOWN:
        return 1.0 - t_b - dp.zeta * v - drag
    if regime == REGIME_PHASE2_TAUT_UP:
        return 1.0 - t_b - drag
    raise ValueError(f"Неизвестный режим: {regime}")


def rhs_dimless(tau: float, state: np.ndarray, dp: DimensionlessParams, regime: str) -> np.ndarray:
    xi, v = float(state[0]), float(state[1])
    a = acceleration_dimless(xi, v, dp, regime)
    return np.array([v, a], dtype=float)


def rhs_dimensional(t: float, state: np.ndarray, params: BungeeParams, regime: str) -> np.ndarray:
    y, y_dot = float(state[0]), float(state[1])
    drag = 0.5 * params.C_D * params.rho * params.S * y_dot * abs(y_dot)
    if regime == REGIME_PHASE1:
        m_eff = params.M + params.m_c * (params.L0 - y) / (2.0 * params.L0)
        if params.phase1_model == "conservative":
            y_ddot = params.g + (params.m_c / (4.0 * params.L0) * y_dot * y_dot - drag) / m_eff
        else:
            y_ddot = params.g - drag / m_eff
        return np.array([y_dot, y_ddot], dtype=float)
    if regime == REGIME_PHASE2_SLACK:
        y_ddot = params.g - drag / params.M
        return np.array([y_dot, y_ddot], dtype=float)
    lam = y / params.L0
    if lam <= 1.0:
        f_el = 0.0
    elif params.elastic_model == "linear":
        f_el = params.EA0 * (lam - 1.0)
    else:
        f_el = (params.EA0 / 3.0) * (lam - 1.0 / (lam * lam))
    t_b = max(0.0, f_el - 0.5 * params.m_c * params.g)
    if regime == REGIME_PHASE2_TAUT_DOWN:
        y_ddot = params.g - (t_b + params.c * y_dot + drag) / params.M
    elif regime == REGIME_PHASE2_TAUT_UP:
        y_ddot = params.g - (t_b + drag) / params.M
    else:
        raise ValueError(f"Неизвестный режим: {regime}")
    return np.array([y_dot, y_ddot], dtype=float)


def g_load_from_accel_dimless(a_dimless: float) -> float:
    return abs(a_dimless - 1.0)


def energy_phase1_dimless(xi: float, v: float, dp: DimensionlessParams) -> dict[str, float]:
    K_jumper = 0.5 * v * v
    K_cord = 0.25 * dp.mu * (1.0 - xi) * v * v
    K_total = K_jumper + K_cord
    U_jumper = -xi
    U_cord = -0.25 * dp.mu * (1.0 + 2.0 * xi - xi * xi)
    U_total = U_jumper + U_cord
    return {
        "K_jumper": K_jumper, "K_cord": K_cord, "K_total": K_total,
        "U_jumper": U_jumper, "U_cord": U_cord, "U_eff": 0.0,
        "E_total": K_total + U_total,
    }


def energy_phase2_dimless(xi: float, v: float, dp: DimensionlessParams) -> dict[str, float]:
    K_jumper = 0.5 * v * v
    U_jumper = -xi
    U_eff = effective_potential_dimless(xi, dp)
    return {
        "K_jumper": K_jumper, "K_cord": 0.0, "K_total": K_jumper,
        "U_jumper": U_jumper, "U_cord": -0.5 * dp.mu, "U_eff": U_eff,
        "E_total": K_jumper + U_jumper + U_eff,
    }


def dissipation_power_dimless(v: float, dp: DimensionlessParams, regime: str) -> tuple[float, float]:
    p_drag = dp.gamma_D * abs(v) ** 3
    p_damp = dp.zeta * v * v if regime == REGIME_PHASE2_TAUT_DOWN else 0.0
    return p_drag, p_damp


def analytical_phase1_end_accel_dimless(mu: float) -> float:
    return 1.0 + 0.5 * mu + (mu * mu) / 8.0


def analytical_zero_mass_limits(params: BungeeParams) -> tuple[float, float]:
    kappa = params.EA0 / (params.M * params.g)
    n_max = 1.0 + math.sqrt(1.0 + 2.0 * kappa)
    xi_max = 1.0 + n_max / kappa
    return xi_max * params.L0, n_max


def stone_overtake_critical_mass(L0: float, C_D: float = 1.0, rho: float = 1.225, S: float = 0.5) -> float:
    return 2.0 * C_D * rho * S * L0

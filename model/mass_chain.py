"""Модель каната во Фазе 2 как цепочки из N масс на пружинах (бонус Участника 2)
и вспомогательные модели для оценки допущений Фазы 2:
- модель без учёта зоны провисания delta_w;
- предельная модель мгновенного удара (инерция M + m_c/3, потеря энергии mu/(3+mu));
- дискретная волновая цепочка из N упругих элементов (сосредоточенные массы МКЭ)."""

from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np

from model.params import BungeeParams
from model.physics import (
    REGIME_PHASE1,
    REGIME_PHASE2_TAUT_DOWN,
    REGIME_PHASE2_TAUT_UP,
    g_load_from_accel_dimless,
)
from solvers.rk4_adaptive import rk4_step, run_simulation


@dataclass
class MassChainResult:
    """Результат моделирования Фазы 2 цепочкой из N масс."""
    N: int
    params: BungeeParams
    t: np.ndarray              # Время [с] (с учётом t_unfold)
    y_jumper: np.ndarray       # Координата прыгуна [м]
    v_jumper: np.ndarray       # Скорость прыгуна [м/с]
    a_jumper_g: np.ndarray     # Ускорение прыгуна в ед. g
    n_jumper: np.ndarray       # Перегрузка |a/g - 1|
    y_max: float               # Максимальная глубина падения [м]
    t_lowest: float            # Момент нижней точки [с]
    n_max: float               # Пиковая перегрузка [-]
    K_entry_J: float           # Кинетическая энергия прыгуна на входе в Фазу 2 [Дж]
    E_total_drift_rel: float   # Относительный дрейф полной энергии (для C_D=0, c=0)
    wave_energy_frac: float    # Доля энергии в продольных колебаниях каната в нижней точке / K_entry
    dissipated_frac: float     # Доля энергии, рассеянная внутренним демпфером и воздухом / K_entry
    instant_impact_loss: float # Аналитическая оценка мгновенного удара mu / (3 + mu)
    dt: float                  # Использованный шаг по времени [с]
    n_steps: int


def run_simulation_no_slack_zone(
    params: BungeeParams,
    t_max: float = 15.0,
    stop_at_lowest: bool = True,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> dict[str, float]:
    """
    Упрощённая модель БЕЗ учёта зоны провисания delta_w:
    Фаза 1 идёт до y = L0 точно так же, но во Фазе 2 натяжение считается как
    T_b = F_el(y) без вычитания m_c*g/2 (т.е. y_* = L0).
    Позволяет изолированно измерить количественный вклад delta_w в y_max и n_max.
    """
    # 1. Фаза 1 до y = L0 (идентична основной модели)
    res_base = run_simulation(params, t_max=t_max, stop_at_lowest=stop_at_lowest, rtol=rtol, atol=atol)
    ev1 = next((e for e in res_base.events if e.name == "unfold_end"), None)
    if ev1 is None:
        return {"y_max": res_base.y_max, "n_max": res_base.n_max, "t_lowest": res_base.t_lowest}

    # 2. Фаза 2 с тем же начальным состоянием (y=L0, v=v1), но с m_c = 0 в законе натяжения
    p_noslack = params.with_updates(m_c=0.0)
    res2 = run_simulation(
        p_noslack,
        t_max=max(0.5, t_max - ev1.t),
        stop_at_lowest=stop_at_lowest,
        rtol=rtol,
        atol=atol,
        y0=ev1.y,
        v0=ev1.y_dot,
    )
    # Учитываем также перегрузку из Фазы 1 (если она была ненулевой)
    p1_nmax = max(ev1.n_minus, float(np.max(res_base.n[res_base.t <= ev1.t])))
    return {
        "y_max": res2.y_max,
        "n_max": max(p1_nmax, res2.n_max),
        "t_lowest": ev1.t + res2.t_lowest,
    }


def run_instant_impact_model(
    params: BungeeParams,
    t_max: float = 15.0,
) -> dict[str, float]:
    """
    Предельная модель мгновенного удара во Фазе 2:
    в момент y = L0 канат мгновенно приобретает линейный профиль скорости v(s) = (s/L0)*v_jumper.
    Из сохранения обобщённого импульса:
        M * v_- = (M + m_c / 3) * v_+,
    что даёт потерю доли кинетической энергии Delta K / K_- = mu / (3 + mu).
    Дальнейшее движение во Фазе 2 идёт с эффективной массой M_eff = M + m_c / 3
    (для гравитации на прыгуна действует M*g, а вес каната учтён в T_b = max(0, F_el - m_c*g/2)).
    Примечание: ускорение в момент удара бесконечно, поэтому перегрузку по этой модели
    оценивать нельзя — она даёт оценку y_max и потерь энергии.
    """
    res1 = run_simulation(params, t_max=t_max, stop_at_lowest=True, rtol=1e-10, atol=1e-12)
    ev1 = next((e for e in res1.events if e.name == "unfold_end"), None)
    if ev1 is None:
        return {"y_max": res1.y_max, "loss_frac": 0.0}

    mu = params.m_c / params.M
    M_eff = params.M + params.m_c / 3.0
    v_plus = ev1.y_dot * (params.M / M_eff)
    loss_frac = mu / (3.0 + mu)

    # Интегрируем Фазу 2 фиксированным мелким RK4 до нижней точки (v = 0)
    y = ev1.y
    v = v_plus
    t = ev1.t
    dt = 0.001
    L0 = params.L0
    EA0 = params.EA0
    mc_g_half = 0.5 * params.m_c * params.g
    drag_coeff = 0.5 * params.C_D * params.rho * params.S

    def f_imp(_t, st):
        yy, vv = st[0], st[1]
        lam = yy / L0
        if lam <= 1.0:
            f_el = 0.0
        elif params.elastic_model == "linear":
            f_el = EA0 * (lam - 1.0)
        else:
            f_el = (EA0 / 3.0) * (lam - 1.0 / (lam * lam))
        tb = max(0.0, f_el - mc_g_half)
        f_damp = params.c * vv if (tb > 0.0 and vv > 0.0) else 0.0
        f_drag = drag_coeff * vv * abs(vv)
        # M_eff * y_ddot = M*g - T_b - F_damp - F_drag
        # (вес каната уже скомпенсирован в статическом натяжении T_b = F_el - m_c*g/2)
        acc = (params.M * params.g - tb - f_damp - f_drag) / M_eff
        return np.array([vv, acc], dtype=float)

    st = np.array([y, v], dtype=float)
    y_max = y
    while t < t_max:
        st_next, _ = rk4_step(f_imp, t, st, dt)
        if st[1] > 0.0 >= st_next[1]:
            # Линейная/квадратичная интерполяция нижней точки
            alpha = st[1] / (st[1] - st_next[1])
            st_low, _ = rk4_step(f_imp, t, st, alpha * dt)
            y_max = max(y_max, float(st_low[0]))
            t += alpha * dt
            break
        st = st_next
        t += dt
        y_max = max(y_max, float(st[0]))

    return {
        "y_max": y_max,
        "t_lowest": t,
        "v_minus": ev1.y_dot,
        "v_plus": v_plus,
        "loss_frac": loss_frac,
    }


def simulate_mass_chain_phase2(
    params: BungeeParams,
    N: int = 10,
    t_max: float = 12.0,
    cfl: float = 0.25,
    stop_at_lowest: bool = True,
    sample_stride: int | None = None,
) -> MassChainResult:
    """
    Дискретная модель каната во Фазе 2 как цепочки из N упругих элементов (сосредоточенные массы):
      - Узел 0 закреплён: y_0 = 0.
      - Внутренние узлы i = 1..N-1 имеют массу m_i = m_c / N.
      - Нижний узел i = N (прыгун) имеет массу m_N = M + m_c / (2*N).
      - Каждый из N сегментов имеет нерастянутую длину l0 = L0 / N,
        жёсткость k_seg = N * EA0 / L0 (суммарная жёсткость ровно EA0 / L0)
        и демпфирование c_seg = N * c (действует при растяжении сегмента и d(dl)/dt > 0).
    Такое разбиение (метод сосредоточенных масс) точно воспроизводит статическое
    провисание delta_w = m_c*g*L0/(2*EA0) при любом N >= 1 и стремится к континуальной
    волновой модели упругого тяжёлого каната при N -> inf.
    """
    if N < 1:
        raise ValueError("Число сегментов N должно быть >= 1.")
    if params.m_c <= 0.0:
        raise ValueError("Для модели цепочки масс требуется m_c > 0.")

    # 1. Получаем точное состояние в конце Фазы 1 (y = L0)
    res1 = run_simulation(params, t_max=t_max, stop_at_lowest=True, rtol=1e-10, atol=1e-12)
    ev1 = next((e for e in res1.events if e.name == "unfold_end"), None)
    if ev1 is None:
        raise RuntimeError("Событие окончания разматывания y = L0 не достигнуто.")

    t1 = ev1.t
    v1 = ev1.y_dot
    L0 = params.L0
    l0 = L0 / N
    EA0 = params.EA0
    k_seg = EA0 / l0
    c_seg = N * params.c
    g = params.g
    drag_coeff = 0.5 * params.C_D * params.rho * params.S
    is_linear = (params.elastic_model == "linear")

    # Массы узлов i = 1..N (длина массива N)
    masses = np.full(N, params.m_c / N, dtype=float)
    masses[-1] = params.M + 0.5 * params.m_c / N
    inv_masses = 1.0 / masses

    # Максимальная собственная частота цепочки (и условие устойчивости с учётом демпфирования)
    m_min = params.m_c / N
    omega_max = 2.0 * math.sqrt(k_seg / m_min)
    dt_el = cfl / omega_max
    if c_seg > 0.0:
        # Для диффузионного члена 4 * c_seg / m_min * dt <= 2 (явный RK4 устойчив до ~2.78)
        dt_damp = 0.5 * m_min / (4.0 * c_seg)
        dt = min(dt_el, dt_damp, 0.002)
    else:
        dt = min(dt_el, 0.002)

    # Начальное состояние в момент t1: все внутренние узлы покоятся на y_i = i * l0,
    # нижний узел (прыгун) движется со скоростью v1.
    y_vec = np.arange(1, N + 1, dtype=float) * l0
    v_vec = np.zeros(N, dtype=float)
    v_vec[-1] = v1
    state = np.concatenate([y_vec, v_vec])

    def _segment_tensions(yv: np.ndarray, vv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Вычислить упругие силы и полные натяжения в N сегментах (0..N-1)."""
        dl = np.empty(N, dtype=float)
        dl[0] = yv[0]
        if N > 1:
            dl[1:] = yv[1:] - yv[:-1]
        lam = dl / l0

        dv = np.empty(N, dtype=float)
        dv[0] = vv[0]
        if N > 1:
            dv[1:] = vv[1:] - vv[:-1]

        taut = lam > 1.0
        f_el = np.zeros(N, dtype=float)
        if np.any(taut):
            lam_t = lam[taut]
            if is_linear:
                f_el[taut] = EA0 * (lam_t - 1.0)
            else:
                f_el[taut] = (EA0 / 3.0) * (lam_t - 1.0 / (lam_t * lam_t))

        f_damp = np.zeros(N, dtype=float)
        if c_seg > 0.0:
            damp_mask = taut & (dv > 0.0)
            if np.any(damp_mask):
                f_damp[damp_mask] = c_seg * dv[damp_mask]

        T_seg = np.maximum(0.0, f_el + f_damp)
        return f_el, T_seg

    def _rhs(_t: float, st: np.ndarray) -> np.ndarray:
        yv = st[:N]
        vv = st[N:]
        _, T_seg = _segment_tensions(yv, vv)

        # Суммарная сила на узел i (i = 0..N-1 соответствует узлам 1..N):
        # F_i = m_i * g - T_i + T_{i+1} (для последнего узла T_{N+1} = 0 и добавляется воздух)
        forces = masses * g - T_seg
        if N > 1:
            forces[:-1] += T_seg[1:]
        # Сопротивление воздуха действует на прыгуна (нижний узел)
        forces[-1] -= drag_coeff * vv[-1] * abs(vv[-1])

        acc = forces * inv_masses
        out = np.empty(2 * N, dtype=float)
        out[:N] = vv
        out[N:] = acc
        return out

    def _energies(yv: np.ndarray, vv: np.ndarray) -> dict[str, float]:
        dl = np.empty(N, dtype=float)
        dl[0] = yv[0]
        if N > 1:
            dl[1:] = yv[1:] - yv[:-1]
        lam = dl / l0
        taut = lam > 1.0
        u_el = 0.0
        if np.any(taut):
            lam_t = lam[taut]
            if is_linear:
                u_el = float(np.sum(0.5 * EA0 * l0 * (lam_t - 1.0) ** 2))
            else:
                u_el = float(np.sum((EA0 * l0 / 3.0) * (0.5 * (lam_t**2 - 1.0) + (1.0 / lam_t - 1.0))))
        k_nodes = 0.5 * masses * (vv ** 2)
        u_grav = -float(np.sum(masses * g * yv))
        # Квазистатическая энергия упругой деформации при том же положении прыгуна y_N:
        # считаем энергию продольных волн как (K_внутр + U_el - U_el_static(y_N))
        k_cord = float(np.sum(k_nodes[:-1])) if N > 1 else 0.0
        k_jumper = float(k_nodes[-1])
        return {
            "E_total": k_cord + k_jumper + u_grav + u_el,
            "K_cord": k_cord,
            "K_jumper": k_jumper,
            "U_el": u_el,
            "U_grav": u_grav,
        }

    # Начальная энергия
    e0 = _energies(y_vec, v_vec)
    E0_total = e0["E_total"]
    K_entry_J = 0.5 * params.M * v1 * v1

    # Определяем шаг записи истории, чтобы не перегружать память при мелком dt
    n_max_steps = int(math.ceil((t_max - t1) / dt))
    if sample_stride is None:
        sample_stride = max(1, n_max_steps // 2000)

    t_curr = t1
    st = state.copy()
    acc0 = _rhs(t_curr, st)[N:]
    a_j0 = float(acc0[-1]) / g
    n_j0 = g_load_from_accel_dimless(a_j0)

    t_list = [t_curr]
    y_list = [float(st[N - 1])]
    v_list = [float(st[2 * N - 1])]
    a_list = [a_j0]
    n_list = [n_j0]

    y_max = float(st[N - 1])
    t_lowest = t_curr
    n_max = max(ev1.n_minus, n_j0)
    max_E_drift = 0.0
    wave_energy_at_lowest = 0.0
    diss_at_lowest = 0.0
    passed_lowest = False
    n_steps = 0

    while t_curr < t_max - 1e-12:
        h = min(dt, t_max - t_curr)
        k1 = _rhs(t_curr, st)
        k2 = _rhs(t_curr + 0.5 * h, st + 0.5 * h * k1)
        k3 = _rhs(t_curr + 0.5 * h, st + 0.5 * h * k2)
        k4 = _rhs(t_curr + h, st + h * k3)
        st_next = st + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t_next = t_curr + h
        n_steps += 1

        # Текущее ускорение прыгуна
        rhs_next = _rhs(t_next, st_next)
        a_j = float(rhs_next[2 * N - 1]) / g
        n_j = g_load_from_accel_dimless(a_j)
        if n_j > n_max:
            n_max = n_j

        y_j = float(st_next[N - 1])
        v_j = float(st_next[2 * N - 1])

        if y_j > y_max:
            y_max = y_j
            t_lowest = t_next

        # Проверяем проход через первую нижнюю точку (v_jumper меняет знак с + на -)
        if (not passed_lowest) and st[2 * N - 1] > 0.0 >= v_j:
            passed_lowest = True
            t_lowest = t_next
            e_low = _energies(st_next[:N], st_next[N:])
            # Квазистатическое равновесие цепочки при фиксированном y_N:
            # находим минимальную возможную потенциальную энергию (U_grav + U_el)
            # при заданном y_N, чтобы отделить чистую энергию продольных волн каната!
            u_qs_min = _quasistatic_chain_potential(
                y_N=y_j, N=N, l0=l0, EA0=EA0, masses=masses, g=g, is_linear=is_linear
            )
            e_actual_pot_and_cord = e_low["K_cord"] + e_low["U_el"] + e_low["U_grav"]
            wave_energy_at_lowest = max(0.0, e_actual_pot_and_cord - u_qs_min)
            diss_at_lowest = max(0.0, E0_total - e_low["E_total"])

        if n_steps % sample_stride == 0 or (stop_at_lowest and passed_lowest):
            t_list.append(t_next)
            y_list.append(y_j)
            v_list.append(v_j)
            a_list.append(a_j)
            n_list.append(n_j)
            e_cur = _energies(st_next[:N], st_next[N:])
            max_E_drift = max(max_E_drift, abs(e_cur["E_total"] - E0_total))

        st = st_next
        t_curr = t_next
        if stop_at_lowest and passed_lowest:
            break

    mu = params.m_c / params.M
    return MassChainResult(
        N=N,
        params=params,
        t=np.asarray(t_list, dtype=float),
        y_jumper=np.asarray(y_list, dtype=float),
        v_jumper=np.asarray(v_list, dtype=float),
        a_jumper_g=np.asarray(a_list, dtype=float),
        n_jumper=np.asarray(n_list, dtype=float),
        y_max=y_max,
        t_lowest=t_lowest,
        n_max=n_max,
        K_entry_J=K_entry_J,
        E_total_drift_rel=max_E_drift / max(1.0, K_entry_J),
        wave_energy_frac=wave_energy_at_lowest / max(1.0, K_entry_J),
        dissipated_frac=diss_at_lowest / max(1.0, K_entry_J),
        instant_impact_loss=mu / (3.0 + mu),
        dt=dt,
        n_steps=n_steps,
    )


def _quasistatic_chain_potential(
    y_N: float,
    N: int,
    l0: float,
    EA0: float,
    masses: np.ndarray,
    g: float,
    is_linear: bool,
) -> float:
    """
    Найти минимальную потенциальную энергию (U_el + U_grav) дискретной цепочки
    при фиксированном положении нижнего узла y_N (квазистатическое равновесие).
    Для линейного каната при полностью натянутых сегментах это точная СЛАУ,
    но в общем случае решаем быстро релаксацией/Ньютоном по натяжению нижнего сегмента T_N >= 0.
    """
    if N == 1:
        dl = y_N
        lam = dl / l0
        u_el = 0.0
        if lam > 1.0:
            u_el = 0.5 * EA0 * l0 * (lam - 1.0) ** 2 if is_linear else (
                (EA0 * l0 / 3.0) * (0.5 * (lam**2 - 1.0) + (1.0 / lam - 1.0))
            )
        return u_el - masses[0] * g * y_N

    # Накопленная масса ниже сегмента i (без узла N, т.к. его натяжение T_N — свободный параметр):
    # T_i = T_N + W_below[i], где W_below[i] = sum_{j=i}^{N-2} m_j * g (узлы 1..N-1 в 0-индексации 0..N-2)
    w_nodes = masses[:-1] * g
    w_below = np.zeros(N, dtype=float)
    w_below[:-1] = np.cumsum(w_nodes[::-1])[::-1]

    def _total_length(T_N: float) -> tuple[float, np.ndarray]:
        T_seg = T_N + w_below
        if is_linear:
            lam = 1.0 + T_seg / EA0
        else:
            # lam - lam^-2 = 3 * T_seg / EA0
            target = 3.0 * T_seg / EA0
            lam = 1.0 + T_seg / EA0
            for _ in range(25):
                val = lam - 1.0 / (lam * lam) - target
                dval = 1.0 + 2.0 / (lam * lam * lam)
                lam -= val / dval
        return float(np.sum(lam * l0)), lam

    L_min, lam_min = _total_length(0.0)
    if y_N <= L_min:
        # Нижний конец провисает; равновесная конфигурация близка к T_N = 0
        lam = lam_min
    else:
        # Находим T_N > 0 бисекцией так, чтобы sum(lam * l0) == y_N
        lo, hi = 0.0, EA0 * max(1.0, (y_N / (N * l0) - 1.0) * 3.0 + 1.0)
        while _total_length(hi)[0] < y_N:
            hi *= 2.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            L_mid, _ = _total_length(mid)
            if L_mid < y_N:
                lo = mid
            else:
                hi = mid
        _, lam = _total_length(0.5 * (lo + hi))

    dl = lam * l0
    yv = np.cumsum(dl)
    yv[-1] = y_N
    taut = lam > 1.0
    u_el = 0.0
    if np.any(taut):
        lam_t = lam[taut]
        if is_linear:
            u_el = float(np.sum(0.5 * EA0 * l0 * (lam_t - 1.0) ** 2))
        else:
            u_el = float(np.sum((EA0 * l0 / 3.0) * (0.5 * (lam_t**2 - 1.0) + (1.0 / lam_t - 1.0))))
    u_grav = -float(np.sum(masses * g * yv))
    return u_el + u_grav

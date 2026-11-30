import numpy as np

from model.params import BungeeParams
from solvers.rk4_adaptive import run_simulation


def evaluate_design(params, rtol=1e-7, atol=1e-9):
    """Выполняет прямое моделирование для заданных параметров."""
    result = run_simulation(
        params,
        stop_at_lowest=True,
        rtol=rtol,
        atol=atol,
    )

    return {
        "n_max": result.n_max,
        "y_max": result.y_max,
        "min_clearance": result.min_clearance,
        "n_rhs_evals": result.n_rhs_evals,
    }


def calculate_residuals(
    L0,
    EA0,
    base_params,
    target_n=3.0,
    target_clearance=None,
):
    """Вычисляет невязки условий обратной задачи."""
    if target_clearance is None:
        target_clearance = base_params.delta_h

    params = base_params.with_updates(L0=L0, EA0=EA0)
    result = evaluate_design(params)

    return np.array([
        result["n_max"] - target_n,
        result["min_clearance"] - target_clearance,
    ])


def newton_solve(
    base_params,
    initial_L0=30.0,
    initial_EA0=None,
    target_n=3.0,
    target_clearance=None,
    max_iter=20,
    tol=1e-3,
):
    """Решает обратную задачу методом Ньютона с конечными разностями."""
    if initial_EA0 is None:
        initial_EA0 = 1.5 * base_params.M * base_params.g

    if target_clearance is None:
        target_clearance = base_params.delta_h

    lower_bounds = np.array([15.0, 500.0])
    upper_bounds = np.array([60.0, 4000.0])
    scales = np.array([30.0, 1200.0])
    z = np.array([initial_L0, initial_EA0]) / scales

    if np.any(z * scales < lower_bounds) or np.any(z * scales > upper_bounds):
        raise ValueError("Начальное приближение вне допустимых диапазонов.")

    residual_scales = np.array([1.0, 10.0])
    simulation_count = 0
    total_rhs_evals = 0

    def evaluate(z_value):
        nonlocal simulation_count, total_rhs_evals

        L0, EA0 = z_value * scales
        params = base_params.with_updates(L0=L0, EA0=EA0)
        result = evaluate_design(params)

        simulation_count += 1
        total_rhs_evals += result["n_rhs_evals"]

        residual = np.array([
            result["n_max"] - target_n,
            result["min_clearance"] - target_clearance,
        ])
        return residual / residual_scales

    converged = False
    message = "Достигнуто максимальное число итераций."
    iteration = 0

    for iteration in range(max_iter + 1):
        f = evaluate(z)
        norm_f = np.linalg.norm(f)

        print(
            f"Итерация {iteration}: "
            f"L0 = {z[0] * scales[0]:.4f} м, "
            f"EA0 = {z[1] * scales[1]:.4f} Н, "
            f"||F|| = {norm_f:.6e}"
        )

        if norm_f < tol:
            converged = True
            message = "Сходимость достигнута."
            break

        if iteration == max_iter:
            break

        h = 1e-2
        jacobian = np.zeros((2, 2))
        for j in range(2):
            dz = np.zeros(2)
            dz[j] = h
            f_plus = evaluate(z + dz)
            f_minus = evaluate(z - dz)
            jacobian[:, j] = (f_plus - f_minus) / (2.0 * h)

        try:
            delta = np.linalg.solve(jacobian, -f)
        except np.linalg.LinAlgError:
            message = "Матрица Якоби вырождена."
            break

        damping = 1.0
        accepted = False
        while damping >= 1.0 / 128.0:
            candidate = z + damping * delta
            candidate_params = candidate * scales
            inside_bounds = (
                np.all(candidate_params >= lower_bounds)
                and np.all(candidate_params <= upper_bounds)
            )

            if inside_bounds:
                candidate_f = evaluate(candidate)
                candidate_norm = np.linalg.norm(candidate_f)
                if candidate_norm < norm_f:
                    z = candidate
                    accepted = True
                    break

            damping /= 2.0

        if not accepted:
            message = "Не удалось найти улучшающий шаг Ньютона."
            break

    final_L0, final_EA0 = z * scales
    final_params = base_params.with_updates(L0=final_L0, EA0=final_EA0)
    final_result = evaluate_design(final_params, rtol=1e-10, atol=1e-12)
    simulation_count += 1
    total_rhs_evals += final_result["n_rhs_evals"]

    final_residuals = np.array([
        final_result["n_max"] - target_n,
        final_result["min_clearance"] - target_clearance,
    ])

    return {
        "converged": converged,
        "message": message,
        "L0": final_L0,
        "EA0": final_EA0,
        "n_max": final_result["n_max"],
        "min_clearance": final_result["min_clearance"],
        "residuals": final_residuals,
        "iterations": iteration,
        "simulation_count": simulation_count,
        "n_rhs_evals": total_rhs_evals,
    }

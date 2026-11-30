"""Конфигурация параметров и обезразмеривание модели А1 (Прыжок с тарзанки)."""

from __future__ import annotations
from dataclasses import dataclass, replace
import math


@dataclass(frozen=True)
class DimensionlessScales:
    """Характерные масштабы для перехода к безразмерным переменным."""
    Y0: float
    T0: float
    V0: float
    A0: float
    F0: float
    E0: float


@dataclass(frozen=True)
class DimensionlessParams:
    """Безразмерные комплексы задачи."""
    mu: float
    kappa: float
    eta: float
    gamma_D: float
    zeta: float
    H_dim: float
    l_b_dim: float
    delta_h_dim: float
    n_limit: float
    elastic_model: str
    phase1_model: str


@dataclass(frozen=True)
class BungeeParams:
    """Физические параметры задачи (все в СИ, без вшитых констант в решателях)."""
    M: float = 80.0
    m_c: float = 15.0
    H: float = 100.0
    L0: float = 30.0
    EA0: float = 1500.0
    c: float = 40.0
    S: float = 0.5
    C_D: float = 1.0
    rho: float = 1.225
    g: float = 9.81
    l_b: float = 2.2
    delta_h: float = 0.5
    n_limit: float = 3.5
    elastic_model: str = "linear"
    phase1_model: str = "conservative"

    def __post_init__(self) -> None:
        if self.M <= 0:
            raise ValueError("Масса прыгуна M должна быть > 0.")
        if self.m_c < 0:
            raise ValueError("Масса каната m_c должна быть >= 0.")
        if self.L0 <= 0:
            raise ValueError("Длина каната L0 должна быть > 0.")
        if self.EA0 <= 0:
            raise ValueError("Жёсткость EA0 должна быть > 0.")
        if self.c < 0:
            raise ValueError("Коэффициент демпфирования c должен быть >= 0.")
        if self.S < 0 or self.C_D < 0 or self.rho < 0:
            raise ValueError("Аэродинамические параметры должны быть >= 0.")
        if self.g <= 0:
            raise ValueError("Ускорение свободного падения g должно быть > 0.")
        if self.elastic_model not in ("linear", "neohookean"):
            raise ValueError("elastic_model должен быть 'linear' или 'neohookean'.")
        if self.phase1_model not in ("conservative", "inelastic"):
            raise ValueError("phase1_model должен быть 'conservative' или 'inelastic'.")

    def with_updates(self, **kwargs) -> "BungeeParams":
        return replace(self, **kwargs)

    @property
    def scales(self) -> DimensionlessScales:
        Y0 = self.L0
        T0 = math.sqrt(self.L0 / self.g)
        V0 = math.sqrt(self.g * self.L0)
        A0 = self.g
        F0 = self.M * self.g
        E0 = self.M * self.g * self.L0
        return DimensionlessScales(Y0=Y0, T0=T0, V0=V0, A0=A0, F0=F0, E0=E0)

    @property
    def dimless(self) -> DimensionlessParams:
        sc = self.scales
        mu = self.m_c / self.M
        kappa = self.EA0 / sc.F0
        eta = (self.m_c * self.g) / self.EA0
        gamma_D = 0.5 * self.C_D * self.rho * self.S * self.L0 / self.M
        zeta = (self.c / self.M) * sc.T0
        return DimensionlessParams(
            mu=mu,
            kappa=kappa,
            eta=eta,
            gamma_D=gamma_D,
            zeta=zeta,
            H_dim=self.H / self.L0,
            l_b_dim=self.l_b / self.L0,
            delta_h_dim=self.delta_h / self.L0,
            n_limit=self.n_limit,
            elastic_model=self.elastic_model,
            phase1_model=self.phase1_model,
        )

    @property
    def delta_w(self) -> float:
        return self.m_c * self.g * self.L0 / (2.0 * self.EA0)

    @property
    def k_linear(self) -> float:
        return self.EA0 / self.L0

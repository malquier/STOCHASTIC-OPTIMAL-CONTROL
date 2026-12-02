from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Params:
    theta: float = 1.0  # mean-reversion speed
    b: float = 1.0  # diffusion coefficient
    C: float = 1.0  # control-cost weight
    eps: float = 0.9  # observation variance
    T: float = 1.0  # horizon
    m0: float = 1.0  # initial mean
    z0: float = 1.0  # initial variance
    t_obs: tuple = (0.25, 0.5, 0.75)  # observation times
    dt_obs: float = 0.0125
    terminal_cost: float = 0.0


dt_paper = 0.0125
dt_obs = 20 * dt_paper
T = 1.0
t_obs = tuple(np.arange(dt_obs, T - 1e-12, dt_obs))  # (0.25, 0.5, 0.75)
PAPER_PARAMS = Params(
    theta=0.25, b=0.5, C=1.0, eps=0.9, T=T, m0=1.0, z0=1.0, t_obs=t_obs, dt_obs=dt_obs
)


def running_cost(m, z, alpha, p: Params):
    return m**2 + z + p.C * alpha**2


def terminal_cost(m, z):
    return m**2 + z


def drift_m(m, alpha, p: Params):
    return -p.theta * m + alpha


def drift_z(z, p: Params):
    return p.b**2 - 2.0 * p.theta * z

from scipy.integrate import solve_ivp, cumulative_trapezoid
from problem import PAPER_PARAMS
import numpy as np
import matplotlib.pyplot as plt


def full_observation_value(p, t_grid, m_grid, z_grid):
    sol = solve_ivp(
        lambda t, P: P**2 / p.C + 2 * p.theta * P - 1.0,
        (p.T, 0.0),
        [p.terminal_cost],
        t_eval=t_grid[::-1],
        rtol=1e-10,
        atol=1e-12,
    )
    P = sol.y[0][::-1]
    int_P = cumulative_trapezoid(P[::-1], -t_grid[::-1], initial=0.0)[::-1]
    U_full = np.empty((len(t_grid), len(m_grid), len(z_grid)))
    for k in range(len(t_grid)):
        for i in range(len(m_grid)):
            for j in range(len(z_grid)):
                U_full[k, i, j] = (
                    P[k] * (m_grid[i] ** 2 + z_grid[j]) + p.b**2 * int_P[k]
                )
    return U_full, P, int_P


def _simulate_full(p, t_grid, n_paths, seed=0):

    rng = np.random.default_rng(seed)
    n_t = len(t_grid) - 1
    dt = p.T / n_t
    sol = solve_ivp(
        lambda s, P: P**2 / p.C + 2 * p.theta * P - 1.0,
        (p.T, 0.0),
        [1.0],
        t_eval=t_grid[::-1],
        rtol=1e-10,
        atol=1e-12,
    )
    P = sol.y[0][::-1]
    X = p.m0 + np.sqrt(p.z0) * rng.standard_normal(n_paths)
    cost = np.zeros(n_paths)
    e = np.exp(-p.theta * dt)
    ou_std = p.b * np.sqrt((1 - e**2) / (2 * p.theta))
    for k in range(n_t):
        alpha = -P[k] * X / p.C
        X_new = (
            X * e + alpha * (1 - e) / p.theta + ou_std * rng.standard_normal(n_paths)
        )
        cost += (0.5 * (X**2 + X_new**2) + p.C * alpha**2) * dt
        X = X_new
    cost += X**2
    return dict(cost=cost)


def main():
    p = PAPER_PARAMS

    # Grids
    m_grid = np.linspace(-4.0, 4.0, 81)
    z_grid = np.linspace(0.0, 1.0, 11)
    n_t = int(round(20 * p.T / p.dt_obs))
    t_grid = np.linspace(0, p.T, n_t + 1)
    n_paths = 50000

    res, f, g = full_observation_value(p, t_grid, m_grid, z_grid)

    plt.plot(t_grid, g)
    plt.grid(True)
    plt.show()
    return ()


if __name__ == "__main__":
    main()

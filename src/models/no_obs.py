import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from scipy.interpolate import RectBivariateSpline
from scipy.integrate import solve_ivp
import time

"""

Problem objects/methods

"""


@dataclass(frozen=True)
class Params:
    theta: float = 1.0  # mean-reversion speed
    b: float = 1.0  # diffusion coefficient
    C: float = 1.0  # control-cost weight
    T: float = 1.0  # horizon
    m0: float = 1.0  # initial mean
    z0: float = 1.0  # initial variance


def running_cost(m, z, alpha, p: Params):
    return m**2 + z + p.C * alpha**2


def terminal_cost(m, z):
    return m**2 + z


def drift_m(m, alpha, p: Params):
    return -p.theta * m + alpha


def drift_z(z, p: Params):
    return p.b**2 - 2.0 * p.theta * z


def hamiltonian(m, z, pm, pz, p: Params):
    """Minimised Hamiltonian H = inf_alpha {p.drift + l}, from the proof of Lemma 4.3."""
    return m**2 + z - p.theta * m * pm + drift_z(z, p) * pz - pm**2 / (4.0 * p.C)


def optimal_alpha_from_pm(pm, p: Params):
    """argmin_alpha {alpha * pm + C alpha^2} = -pm / (2C)."""
    return -pm / (2.0 * p.C)


""""

Analytics

"""


def P_closed_form(t, p: Params):
    kappa = np.sqrt(p.theta**2 + 1.0 / p.C)
    Pp = p.C * (-p.theta + kappa)  # positive root
    Pm = p.C * (-p.theta - kappa)  # negative root
    R = (1.0 - Pp) / (1.0 - Pm)
    E = R * np.exp(-2.0 * kappa * (p.T - np.asarray(t, dtype=float)))
    return (Pp - Pm * E) / (1.0 - E)


def zeta_closed_form(t, p: Params):
    t = np.asarray(t, dtype=float)
    if abs(p.theta) < 1e-12:
        return 1.0 + (p.T - t)
    a = 1.0 / (2.0 * p.theta)
    return a + (1.0 - a) * np.exp(-2.0 * p.theta * (p.T - t))


def xi_closed_form(t, p: Params):
    """xi(t) = b^2 * int_t^T zeta(s) ds."""
    t = np.asarray(t, dtype=float)
    if abs(p.theta) < 1e-12:
        tau = p.T - t
        return p.b**2 * (tau + 0.5 * tau**2)
    a = 1.0 / (2.0 * p.theta)
    tau = p.T - t
    integral = a * tau + (1.0 - a) * (1.0 - np.exp(-2.0 * p.theta * tau)) / (
        2.0 * p.theta
    )
    return p.b**2 * integral


def P_ode(t_eval, p: Params):
    """Same Riccati solved numerically backward (sanity check of the closed form)."""
    sol = solve_ivp(
        lambda t, P: P**2 / p.C + 2 * p.theta * P - 1.0,
        (p.T, 0.0),
        [1.0],
        t_eval=np.sort(t_eval)[::-1],
        rtol=1e-12,
        atol=1e-12,
    )
    return sol.t[::-1], sol.y[0][::-1]


def value_func(t, m, z, p: Params):
    return (
        P_closed_form(t, p) * m**2 + zeta_closed_form(t, p) * z + xi_closed_form(t, p)
    )


def optimal_alpha(t, m, p: Params):
    return -P_closed_form(t, p) * m / p.C


def optimal_paths(t_grid, p: Params):
    """Optimal mean, variance and control on t_grid."""
    sol = solve_ivp(
        lambda t, m: -(p.theta + P_closed_form(t, p) / p.C) * m,
        (0.0, p.T),
        [p.m0],
        t_eval=t_grid,
        rtol=1e-12,
        atol=1e-12,
    )
    m = sol.y[0]
    if abs(p.theta) < 1e-12:
        z = p.z0 + p.b**2 * t_grid
    else:
        s = p.b**2 / (2 * p.theta)
        z = p.z0 * np.exp(-2 * p.theta * t_grid) + s * (
            1 - np.exp(-2 * p.theta * t_grid)
        )
    alpha = optimal_alpha(t_grid, m, p)
    return m, z, alpha


"""

HJB solver

"""


def solve_hjb(
    p: Params, m_grid, z_grid, n_t, method="foc", alpha_grid=None, store_every=1
):
    dt = p.T / n_t
    M, Z = np.meshgrid(m_grid, z_grid, indexing="ij")
    U = terminal_cost(M, Z)

    t_store, U_store = [p.T], [U.copy()]
    z_foot = np.clip(Z + drift_z(Z, p) * dt, z_grid[0], z_grid[-1])

    for n in range(n_t - 1, -1, -1):
        spline = RectBivariateSpline(m_grid, z_grid, U, kx=3, ky=3)

        if method == "foc":
            Um = spline.ev(M, Z, dx=1)
            alpha = -Um / (2.0 * p.C)
            m_foot = np.clip(M + drift_m(M, alpha, p) * dt, m_grid[0], m_grid[-1])
            U = running_cost(M, Z, alpha, p) * dt + spline.ev(m_foot, z_foot)

        elif method == "grid":
            best = np.full_like(U, np.inf)
            for a in alpha_grid:
                m_foot = np.clip(M + drift_m(M, a, p) * dt, m_grid[0], m_grid[-1])
                cand = running_cost(M, Z, a, p) * dt + spline.ev(m_foot, z_foot)
                best = np.minimum(best, cand)
            U = best
        else:
            raise ValueError(f"The method is not correct : {method}")

        if n % store_every == 0:
            t_store.append(n * dt)
            U_store.append(U.copy())

    t_store = np.array(t_store[::-1])
    U_store = np.array(U_store[::-1])
    return t_store, U_store


def feedback_from_value(U, m_grid, z_grid, p: Params):
    """alpha*(m, z) = -dU/dm / (2C) via the spline derivative."""
    spline = RectBivariateSpline(m_grid, z_grid, U, kx=3, ky=3)
    M, Z = np.meshgrid(m_grid, z_grid, indexing="ij")
    return -spline.ev(M, Z, dx=1) / (2.0 * p.C)


def main():
    p = Params(theta=0.25, b=0.5, C=1.0, T=1.0, m0=1.0, z0=1.0)

    """ Analytics parameters + values """

    t_chk = np.linspace(0, p.T, 11)
    _, P_num = P_ode(t_chk, p)
    print(
        f"\n[analytic] max |P_closed - P_ode| = {np.max(np.abs(P_closed_form(t_chk, p) - P_num)):.2e}"
    )
    U_exact0 = value_func(0.0, p.m0, p.z0, p)
    print(f"[analytic] U(0, m0, z0) = {U_exact0:.8f}")

    """ HJB solver """

    m_min, m_max = -1.0, 1.0
    N_m = 21
    z_min, z_max = 0, 1.0
    N_z = 11
    m_grid = np.linspace(m_min, m_max, N_m)
    z_grid = np.linspace(z_min, z_max, N_z)
    t0 = time.time()

    t_hjb, U_hjb = solve_hjb(p, m_grid, z_grid, n_t=80, method="foc", store_every=1)
    print(f"\n[HJB foc ] solved in {time.time() - t0:.1f}s")

    """ Comparaison between HJB solver and true value """

    M, Z = np.meshgrid(m_grid, z_grid, indexing="ij")
    inner = np.abs(M) <= 2.0  # away from the artificial m-boundary
    err = np.abs(U_hjb[0] - value_func(0.0, M, Z, p))
    print(f"[HJB foc ] max error at t=0 on |m|<=2: {err[inner].max():.2e}")
    U0_hjb = RectBivariateSpline(m_grid, z_grid, U_hjb[0]).ev(p.m0, p.z0)
    print(f"[HJB foc ] U(0, m0, z0) = {U0_hjb:.8f}   (exact {U_exact0:.8f})")

    alpha_hjb = feedback_from_value(U_hjb[0], m_grid, z_grid, p)
    alpha_ex = optimal_alpha(0.0, M, p)
    print(
        f"[HJB foc ] max feedback error at t=0 on |m|<=2: "
        f"{np.abs(alpha_hjb - alpha_ex)[inner].max():.2e}"
    )
    print(
        f"[HJB foc ] feedback spread across z (should be ~0): "
        f"{np.abs(alpha_hjb - alpha_hjb[:, [0]])[inner].max():.2e}"
    )

    print("\n[HJB foc ] convergence in time step (error of U(0, m0, z0)):")
    for n_t in [25, 50, 100, 200, 400, 800]:
        _, U_c = solve_hjb(p, m_grid, z_grid, n_t=n_t, method="foc", store_every=n_t)
        e = abs(RectBivariateSpline(m_grid, z_grid, U_c[0]).ev(p.m0, p.z0) - U_exact0)
        print(f"    n_t = {n_t:4d}   error = {e:.3e}")

    """ Plotting the results """

    view = dict(elev=30, azim=-127.5)
    fig = plt.figure(figsize=(15, 4.2))

    ax = fig.add_subplot(1, 3, 1, projection="3d")
    ax.plot_surface(M, Z, U_hjb[0], cmap="viridis", edgecolor="k", lw=0.3)
    ax.set(
        xlabel="m",
        ylabel="z",
        zlabel="U",
        title="HJB value at t = 0",
        xticks=[-1, 0, 1],
        yticks=[0, 0.5, 1],
        zlim=(0, 3),
    )
    ax.view_init(**view)

    ax = fig.add_subplot(1, 3, 2, projection="3d")
    iz = np.argmin(np.abs(z_grid - 1.0))
    TT, MM = np.meshgrid(t_hjb, m_grid, indexing="ij")
    ax.plot_surface(TT, MM, U_hjb[:, :, iz], cmap="viridis", edgecolor="k", lw=0.1)
    ax.set(
        xlabel="t",
        ylabel="m",
        zlabel="U",
        title="slice z = 1",
        xticks=[0, 0.5, 1],
        yticks=[-1, 0, 1],
        zlim=(1, 2.5),
    )
    ax.view_init(**view)

    ax = fig.add_subplot(1, 3, 3, projection="3d")
    im = np.argmin(np.abs(m_grid - 1.0))
    TT, ZZ = np.meshgrid(t_hjb, z_grid, indexing="ij")
    ax.plot_surface(TT, ZZ, U_hjb[:, im, :], cmap="viridis", edgecolor="k", lw=0.1)
    ax.set(
        xlabel="t",
        ylabel="z",
        zlabel="U",
        title="slice m =1",
        xticks=[0, 0.5, 1],
        yticks=[0, 0.5, 1],
        zlim=(1, 2.5),
    )
    ax.view_init(**view)

    plt.show()
    return ()


if __name__ == "__main__":
    main()

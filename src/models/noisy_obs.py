from dataclasses import dataclass, field

import numpy as np
from problem import Params, drift_m, drift_z, running_cost
from numpy.polynomial.hermite_e import hermegauss
from scipy.interpolate import RectBivariateSpline
from scipy.integrate import solve_ivp, cumulative_trapezoid
import matplotlib.pyplot as plt


def solve_hjb(p, m_grid, z_grid, n_t, n_gh=30):

    ### Time grid construction
    dt = p.T / n_t
    t_grid = np.linspace(0, p.T, n_t + 1)
    obs_idx = {int(round(ti / dt)) for ti in p.t_obs}
    for ti in p.t_obs:
        assert abs(round(ti / dt) * dt - ti) < 1e-12, "t_obs doit tomber sur la grille"

    ### Meshgrid
    M, Z = np.meshgrid(m_grid, z_grid, indexing="ij")
    clip_m = lambda x: np.clip(x, m_grid[0], m_grid[-1])
    clip_z = lambda x: np.clip(x, z_grid[0], z_grid[-1])

    z_upgrade = clip_z(Z + drift_z(Z, p) * dt)

    w, wt = hermegauss(n_gh)
    wt = wt / np.sqrt(2 * np.pi)
    z_post = Z * p.eps**2 / (Z + p.eps**2)
    shift = Z / np.sqrt(Z + p.eps**2)

    ### Terminal condition
    U_post = np.empty((n_t + 1,) + M.shape)
    U_pre = np.empty_like(U_post)
    U_post[n_t] = M**2 + Z

    ### Dynamic programming
    for k in range(n_t, -1, -1):

        if k < n_t:
            sp = RectBivariateSpline(m_grid, z_grid, U_pre[k + 1])  # interpolation
            alpha = -sp.ev(M, Z, dx=1) / (2 * p.C)
            m_upgrade = clip_m(M + drift_m(M, alpha, p) * dt)
            U_post[k] = running_cost(M, Z, alpha, p) * dt + sp.ev(m_upgrade, z_upgrade)

        # Jump due to observation
        if k in obs_idx:
            sp = RectBivariateSpline(m_grid, z_grid, U_post[k])
            U_pre[k] = sum(
                wi * sp.ev(clip_m(M + shift * xi), z_post) for xi, wi in zip(w, wt)
            )
        else:
            U_pre[k] = U_post[k]

    return t_grid, U_post, U_pre


def full_observation_value(p, t_grid, m_grid, z_grid):
    sol = solve_ivp(
        lambda t, P: P**2 / p.C + 2 * p.theta * P - 1.0,
        (p.T, 0.0),
        [1.0],
        t_eval=t_grid[::-1],
        rtol=1e-10,
        atol=1e-12,
    )
    P = sol.y[0][::-1]  # P on t_grid (increasing t)
    int_P = cumulative_trapezoid(P[::-1], -t_grid[::-1], initial=0.0)[::-1]  # int_t^T P
    M, Z = np.meshgrid(m_grid, z_grid, indexing="ij")
    return P[:, None, None] * (M**2 + Z)[None] + (p.b**2 * int_P)[:, None, None]


def _with_jumps(t_grid, U_post, U_pre):
    """Time axis where each observation time appears twice (t^- then t), so the
    jumps of the value function are drawn as vertical segments."""
    ts, Us = [], []
    for k, t in enumerate(t_grid):
        if not np.allclose(U_pre[k], U_post[k]):
            ts.append(t)
            Us.append(U_pre[k])
        ts.append(t)
        Us.append(U_post[k])
    return np.array(ts), np.array(Us)


def plot_results(p, m_grid, z_grid, n_t, m_window=(-1.0, 1.0), m_fix=1.0, z_fix=1.0):

    ### Computing the 3 cases
    t_grid, U_noisy, U_noisy_pre = solve_hjb(p, m_grid, z_grid, n_t)  # noisy
    p_none = Params(
        theta=p.theta, b=p.b, C=p.C, eps=p.eps, T=p.T, m0=p.m0, z0=p.z0, t_obs=()
    )
    _, U_none, _ = solve_hjb(p_none, m_grid, z_grid, n_t)  # none
    U_full = full_observation_value(p, t_grid, m_grid, z_grid)  # full

    w = (m_grid >= m_window[0] - 1e-12) & (m_grid <= m_window[1] + 1e-12)
    mg = m_grid[w]
    im = np.argmin(np.abs(m_grid - m_fix))
    iz = np.argmin(np.abs(z_grid - z_fix))
    ts, Us = _with_jumps(t_grid, U_noisy, U_noisy_pre)
    view = dict(elev=30, azim=-127.5)

    def at0(U):
        from scipy.interpolate import RegularGridInterpolator

        return float(RegularGridInterpolator((m_grid, z_grid), U[0])((p.m0, p.z0)))

    v_full, v_noisy, v_none = at0(U_full), at0(U_noisy), at0(U_none)
    print(f"U(0, m0={p.m0}, z0={p.z0}):")
    print(f"  full observation  : {v_full:.4f}")
    print(f"  noisy observations: {v_noisy:.4f}   (t_obs = {p.t_obs}, eps = {p.eps})")
    print(f"  no observation    : {v_none:.4f}")
    print(
        f"  share of the value of perfect information captured: "
        f"{(v_none - v_noisy) / (v_none - v_full):.1%}"
    )
    ok = np.all(U_full[0][w] <= U_noisy[0][w] + 1e-6) and np.all(
        U_noisy[0][w] <= U_none[0][w] + 1e-6
    )
    print(f"  ordering full <= noisy <= none on the window at t=0: {ok}")

    # ------------------------------------------------------------ figure 1: noisy value (paper Fig. 3)
    fig1 = plt.figure(figsize=(15, 4.2))
    Mw, Zw = np.meshgrid(mg, z_grid, indexing="ij")

    ax = fig1.add_subplot(1, 3, 1, projection="3d")
    ax.plot_surface(Mw, Zw, U_noisy[0][w], cmap="viridis", edgecolor="k", lw=0.1)
    ax.set(xlabel="m", ylabel="z", zlabel="U", title="(A) U(0, m, z)")
    ax.view_init(**view)

    ax = fig1.add_subplot(1, 3, 2, projection="3d")
    TT, MM = np.meshgrid(ts, mg, indexing="ij")
    ax.plot_surface(TT, MM, Us[:, w, iz], cmap="viridis", edgecolor="k", lw=0.1)
    ax.set(xlabel="t", ylabel="m", zlabel="U", title=f"(B) slice z = {z_grid[iz]:.2f}")
    ax.view_init(**view)

    ax = fig1.add_subplot(1, 3, 3, projection="3d")
    TT, ZZ = np.meshgrid(ts, z_grid, indexing="ij")
    ax.plot_surface(TT, ZZ, Us[:, im, :], cmap="viridis", edgecolor="k", lw=0.1)
    ax.set(xlabel="t", ylabel="z", zlabel="U", title=f"(C) slice m = {m_grid[im]:.2f}")
    ax.view_init(**view)
    fig1.suptitle("Value function under noisy observations")
    fig1.tight_layout()

    ### Comparaison of the 3 cases
    fig2, axs = plt.subplots(1, 3, figsize=(16, 4.2))
    styles = dict(
        full=dict(color="C0", label="full observation"),
        noisy=dict(color="C1", label="noisy observations"),
        none=dict(color="C2", label="no observation"),
    )

    # (a) U(0, m, z_fix) versus m
    axs[0].plot(mg, U_full[0][w, iz], **styles["full"])
    axs[0].plot(mg, U_noisy[0][w, iz], **styles["noisy"])
    axs[0].plot(mg, U_none[0][w, iz], **styles["none"])
    axs[0].set(title=f"U(0, m, z = {z_grid[iz]:.2f})", xlabel="m")

    # (b) U(t, m_fix, z_fix) versus t  (jumps at the observation times)
    axs[1].plot(t_grid, U_full[:, im, iz], **styles["full"])
    axs[1].plot(ts, Us[:, im, iz], **styles["noisy"])
    axs[1].plot(t_grid, U_none[:, im, iz], **styles["none"])
    for ti in p.t_obs:
        axs[1].axvline(ti, color="grey", ls=":", lw=0.8)
    axs[1].set(title=f"U(t, m = {m_grid[im]:.2f}, z = {z_grid[iz]:.2f})", xlabel="t")

    # (c) U(0, m_fix, z) versus z  (the cost of uncertainty)
    axs[2].plot(z_grid, U_full[0][im, :], **styles["full"])
    axs[2].plot(z_grid, U_noisy[0][im, :], **styles["noisy"])
    axs[2].plot(z_grid, U_none[0][im, :], **styles["none"])
    axs[2].set(title=f"U(0, m = {m_grid[im]:.2f}, z)", xlabel="z")

    for a in axs:
        a.grid(alpha=0.3)
        a.legend()
    fig2.suptitle("Full vs noisy vs no observation")
    fig2.tight_layout()

    plt.show()
    return dict(
        t_grid=t_grid,
        U_full=U_full,
        U_noisy=U_noisy,
        U_noisy_pre=U_noisy_pre,
        U_none=U_none,
    )


def simulate_paths(
    p, t_grid, U_post, m_grid, z_grid, n_paths=10_000, t_obs=None, seed=0
):
    if t_obs is None:
        t_obs = p.t_obs
    rng = np.random.default_rng(seed)
    n_t = len(t_grid) - 1
    dt = p.T / n_t
    obs_idx = {int(round(ti / dt)) for ti in t_obs}

    m = np.full(n_paths, p.m0)
    z = np.full(n_paths, p.z0)
    X = p.m0 + np.sqrt(p.z0) * rng.standard_normal(n_paths)  # X_0 ~ N(m0, z0)
    cost = np.zeros(n_paths)

    m_path = np.empty((n_t + 1, n_paths))
    z_path = np.empty_like(m_path)
    a_path = np.empty_like(m_path)
    X_path = np.empty_like(m_path)

    e = np.exp(-p.theta * dt)  # exact OU step
    ou_std = p.b * np.sqrt((1 - e**2) / (2 * p.theta))

    m_pre = np.empty((n_t + 1, n_paths))  # belief just before t_k (= after, if no obs)
    z_pre = np.empty_like(m_pre)

    for k in range(n_t + 1):
        m_pre[k], z_pre[k] = m, z
        # ---- observation at t_k: Bayesian (Kalman) update, Lemma 4.1
        if k in obs_idx:
            y = X + p.eps * rng.standard_normal(n_paths)
            gain = z / (z + p.eps**2)
            m = m + gain * (y - m)
            z = (1 - gain) * z

        m_path[k], z_path[k], X_path[k] = m, z, X
        if k == n_t:
            break

        # ---- optimal feedback from the value function after the observation
        sp = RectBivariateSpline(m_grid, z_grid, U_post[k])
        alpha = -sp.ev(
            np.clip(m, m_grid[0], m_grid[-1]), np.clip(z, z_grid[0], z_grid[-1]), dx=1
        ) / (2 * p.C)
        a_path[k] = alpha

        # ---- hidden state: exact OU step with alpha frozen on [t_k, t_{k+1}]
        X_new = (
            X * e + alpha * (1 - e) / p.theta + ou_std * rng.standard_normal(n_paths)
        )
        cost += (0.5 * (X**2 + X_new**2) + p.C * alpha**2) * dt
        X = X_new

        # ---- belief between observations (moment ODEs, exact for frozen alpha)
        m = m * e + alpha * (1 - e) / p.theta
        z = p.b**2 / (2 * p.theta) + (z - p.b**2 / (2 * p.theta)) * e**2

    a_path[n_t] = a_path[n_t - 1]
    cost += X**2
    return dict(
        m=m_path,
        z=z_path,
        alpha=a_path,
        X=X_path,
        cost=cost,
        m_pre=m_pre,
        z_pre=z_pre,
        obs_idx=sorted(obs_idx),
    )


def _jumps(t, post, pre, obs_idx):
    ts, vs = [], []
    for k in range(len(t)):
        if k in obs_idx:
            ts.append(t[k])
            vs.append(pre[k])
        ts.append(t[k])
        vs.append(post[k])
    return np.array(ts), np.array(vs)


def plot_paths(p, res, m_grid, z_grid, n_paths=10_000, n_show=8, seed=0):
    t = res["t_grid"]
    noisy = simulate_paths(p, t, res["U_noisy"], m_grid, z_grid, n_paths, seed=seed)
    none = simulate_paths(
        p, t, res["U_none"], m_grid, z_grid, n_paths, t_obs=(), seed=seed
    )

    full = _simulate_full(p, t, n_paths, seed=seed)

    def at0(U):
        return float(RectBivariateSpline(m_grid, z_grid, U[0]).ev(p.m0, p.z0))

    print("Monte Carlo cost vs value function at (0, m0, z0):")
    for name, sim, U in [
        ("noisy", noisy, res["U_noisy"]),
        ("none ", none, res["U_none"]),
        ("full ", full, res["U_full"]),
    ]:
        c = sim["cost"]
        half = 1.96 * c.std(ddof=1) / np.sqrt(c.size)
        print(f"  {name}: MC = {c.mean():.4f} +- {half:.4f}   HJB/exact = {at0(U):.4f}")

    ### Plot
    fig, axs = plt.subplots(2, 2, figsize=(14, 8))
    obs_lines = lambda ax: [
        ax.axvline(ti, color="grey", ls=":", lw=0.8) for ti in p.t_obs
    ]

    oi = noisy["obs_idx"]
    tm, m_j = _jumps(t, noisy["m"], noisy["m_pre"], oi)
    tz, z_j = _jumps(t, noisy["z"], noisy["z_pre"], oi)
    a_before = np.vstack(
        [noisy["alpha"][:1], noisy["alpha"][:-1]]
    )  # control just before t_k
    ta, a_j = _jumps(t, noisy["alpha"], a_before, oi)

    # (A) mean m*(t): a few scenarios + average over all paths
    ax = axs[0, 0]
    for j in range(n_show):
        ax.plot(tm, m_j[:, j], lw=1, alpha=0.8)
    ax.plot(t, noisy["m"].mean(axis=1), "k", lw=2.5, label="noisy: average over paths")
    ax.plot(t, none["m"][:, 0], "C2--", lw=2.5, label="no observation")
    ax.set(title=r"(A) belief mean $m^*(t)$ (thin lines: scenarios)", xlabel="t")

    # (B) variance z*(t): deterministic, the same on every path
    ax = axs[0, 1]
    ax.plot(tz, z_j[:, 0], "C1", lw=2.5, label="noisy observations")
    ax.plot(t, none["z"][:, 0], "C2--", lw=2.5, label="no observation")
    ax.plot(t, np.zeros_like(t), "C0", lw=2.5, label="full observation (z = 0)")
    ax.set(title=r"(B) belief variance $z^*(t)$", xlabel="t")

    # (C) optimal control alpha*(t)
    ax = axs[1, 0]
    for j in range(n_show):
        ax.plot(ta, a_j[:, j], lw=1, alpha=0.8)
    ax.plot(
        t, noisy["alpha"].mean(axis=1), "k", lw=2.5, label="noisy: average over paths"
    )
    ax.plot(t, none["alpha"][:, 0], "C2--", lw=2.5, label="no observation")
    ax.set(title=r"(C) optimal control $\alpha^*(t)$", xlabel="t")

    # (D) one scenario: hidden state X vs belief m +- 2 sqrt(z), with the observations
    ax = axs[1, 1]
    m0_, s0_ = m_j[:, 0], np.sqrt(z_j[:, 0])
    ax.fill_between(
        tm,
        m0_ - 2 * s0_,
        m0_ + 2 * s0_,
        color="C1",
        alpha=0.25,
        label=r"belief $m \pm 2\sqrt{z}$",
    )
    ax.plot(tm, m0_, "C1", lw=2, label="belief mean m")
    j = 0
    ax.plot(t, noisy["X"][:, j], "k", lw=1, label="hidden state X")
    ax.set(title="(D) one scenario: hidden state vs belief", xlabel="t")

    for ax in axs.flat:
        obs_lines(ax)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    plt.show()
    return dict(noisy=noisy, none=none, full=full)


def _simulate_full(p, t_grid, n_paths, seed=0):
    """Full observation benchmark: alpha = -P(t) X / C, with X seen at all times."""
    from scipy.integrate import solve_ivp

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
    # ------------------------------------------------------------------ paper parameters (5.27)
    dt_paper = 0.0125  # paper's time step
    dt_obs = 20 * dt_paper  # observation every 20 steps -> 0.25
    T = 1.0
    t_obs = tuple(np.arange(dt_obs, T - 1e-12, dt_obs))  # (0.25, 0.5, 0.75)

    p = Params(theta=0.25, b=0.5, C=1.0, eps=0.9, T=T, m0=1.0, z0=1.0, t_obs=t_obs)

    # ------------------------------------------------------------------ grids
    # The paper uses dm = dz = 0.1 on m in [-1, 1], z in [0, 1].
    # The observation jump shifts m by up to ~3, so we compute on a wider m-grid
    # (same dm = 0.1) and only plot the paper's window [-1, 1].
    m_grid = np.linspace(-4.0, 4.0, 81)  # dm = 0.1
    z_grid = np.linspace(0.0, 1.0, 11)  # dz = 0.1  (contains b^2/(2 theta) = 0.5)
    n_t = int(round(T / dt_paper))  # 80 steps, as in the paper
    # n_t = 400                                  # finer time step: error ~1e-3 instead of ~1e-2

    print(p)
    print(f"grid: {m_grid.size} x {z_grid.size} nodes, n_t = {n_t}, t_obs = {t_obs}\n")

    # ------------------------------------------------------------------ solve and plot
    res = plot_results(
        p, m_grid, z_grid, n_t, m_window=(-1.0, 1.0), m_fix=1.0, z_fix=1.0
    )
    sims = plot_paths(p, res, m_grid, z_grid, n_paths=50_000)
    return res, sims


if __name__ == "__main__":
    main()

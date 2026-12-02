"""Axial force balance check (Appendix B, Table B.7).

Independent quasi-static bilayer model on a fine through-thickness grid:
  substrate z in [-h2, 0] (elastic E2), coating z in [0, h1] (standard linear solid),
  analytic Fickian concentration in the coating (C = Cs at z = h1, no flux at z = 0),
  same exponential SLS update as the beam FE code.
Two kinematic variants:
  FULL  : eps = eps0 + kappa*z, with N = 0 and M = 0 (eps0 and kappa unknown),
  FIXED : eps = kappa*(z - zR), zR the E_R-weighted neutral axis, M about zR = 0
          (the paper's formulation: fixed axis, eps0 omitted).
Outputs: steady-state curvature, overshoot ratio, and the instantaneous (unrelaxed,
uniform-uptake) response versus m = h1/h2, written to axial_check_results.csv.
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), 'data')
h2, E2, ER, EU = 3e-6, 170e9, 0.85e9, 1.70e9
E1 = EU - ER
tau_r, D, lam, Cs = 10.0, 1e-12, 0.01, 100.0       # eps_c = lam*Cs = 1 (linear problem)
EPS_C = lam * Cs


def conc(z, t, h1, nterms=200):
    """Fickian uptake, C(h1) = Cs, dC/dz(0) = 0, C(t=0) = 0."""
    if t <= 0:
        out = np.zeros_like(z); out[np.isclose(z, h1)] = Cs; return out
    n = np.arange(nterms)[:, None]
    k = (2 * n + 1) * np.pi / (2 * h1)
    s = (4 * (-1.0)**n / ((2 * n + 1) * np.pi)) * np.exp(-D * k**2 * t) * np.cos(k * z[None, :])
    return Cs * (1 - s.sum(axis=0))


def grids(h1, ns=200, nc=400):
    zs = np.linspace(-h2, 0, ns + 1)
    zc = np.linspace(0, h1, nc + 1)
    ws = np.full(zs.size, zs[1] - zs[0]); ws[[0, -1]] *= 0.5
    wc = np.full(zc.size, zc[1] - zc[0]); wc[[0, -1]] *= 0.5
    return zs, ws, zc, wc


def solve_step(variant, zs, ws, zc, wc, Ec, sig0_c, zR):
    """Equilibrium for one step. Coating stress = Ec*eps + sig0_c (sig0_c holds -Ec*lam*C,
    the history part of q, etc.). Substrate stress = E2*eps. Returns (eps0, kappa)."""
    if variant == 'full':
        # unknowns a = [eps0, kappa]; N = sum(w*sig), M = sum(w*sig*z)
        A = np.array([
            [E2 * ws.sum() + (Ec * wc).sum(), E2 * (ws * zs).sum() + (Ec * wc * zc).sum()],
            [E2 * (ws * zs).sum() + (Ec * wc * zc).sum(),
             E2 * (ws * zs**2).sum() + (Ec * wc * zc**2).sum()]])
        b = -np.array([(wc * sig0_c).sum(), (wc * sig0_c * zc).sum()])
        e0, k = np.linalg.solve(A, b)
        return e0, k
    # fixed axis: eps = kappa*(z - zR); moment about zR
    a = E2 * (ws * (zs - zR)**2).sum() + (Ec * wc * (zc - zR)**2).sum()
    b = -(wc * sig0_c * (zc - zR)).sum()
    k = b / a
    return -k * zR, k


def transient(h1, variant):
    zs, ws, zc, wc = grids(h1)
    zR = (E2 * h2 * (-h2 / 2) + ER * h1 * (h1 / 2)) / (E2 * h2 + ER * h1)
    tau0 = 4 * h1**2 / (np.pi**2 * D)
    t_end = 10 * max(tau0, tau_r)
    dt = 0.1 * min(tau_r / 5, h1**2 / (6 * D))
    nsteps = int(round(t_end / dt))
    alpha = np.exp(-dt / tau_r)
    gam = E1 * tau_r * (1 - alpha) / dt
    Ec = np.full(zc.size, ER + gam)
    q = np.zeros(zc.size)
    em_prev = np.zeros(zc.size)
    kap = np.zeros(nsteps + 1)
    # sample concentration on a log-spaced time set and interpolate per step (cheap, smooth)
    for n in range(1, nsteps + 1):
        t = n * dt
        C = conc(zc, t, h1)
        # q_new = alpha*q + gam*(em_new - em_prev);  sigma_c = ER*em_new + q_new
        #       = (ER+gam)*eps + [ -(ER+gam)*lam*C + alpha*q - gam*em_prev ]
        sig0 = -(ER + gam) * lam * C + alpha * q - gam * em_prev
        e0, k = solve_step(variant, zs, ws, zc, wc, Ec, sig0, zR)
        eps = e0 + k * zc
        em = eps - lam * C
        q = alpha * q + gam * (em - em_prev)
        em_prev = em
        kap[n] = k
    ka = np.abs(kap) * h2 / EPS_C
    return ka[-1], ka.max() / ka[-1]


def instantaneous(h1, variant):
    """Unrelaxed coating (E_U) with uniform eigenstrain: the elastic E_U response."""
    zs, ws, zc, wc = grids(h1)
    zR = (E2 * h2 * (-h2 / 2) + ER * h1 * (h1 / 2)) / (E2 * h2 + ER * h1)
    Ec = np.full(zc.size, EU)
    sig0 = -EU * EPS_C * np.ones(zc.size)
    _, k = solve_step(variant, zs, ws, zc, wc, Ec, sig0, zR)
    return abs(k) * h2 / EPS_C


if __name__ == '__main__':
    rows = []
    for m in [0.2, 0.5, 1.0, 2.0, 4.2, 10.0]:
        h1 = m * h2
        kf, of = transient(h1, 'full')
        kx, ox = transient(h1, 'fixed')
        i_f, i_x = instantaneous(h1, 'full'), instantaneous(h1, 'fixed')
        rows.append((m, kf, kx, of, ox, i_f, i_x))
        print(f"m={m:5.1f}  kss full={kf:.5f} fixed={kx:.5f} ({(kx/kf-1)*100:+.2f}%)  "
              f"osr full={of:.4f} fixed={ox:.4f} ({(ox/of-1)*100:+.2f}%)  "
              f"inst E_U full={i_f:.5f} fixed={i_x:.5f} ({(i_x/i_f-1)*100:+.2f}%)", flush=True)
    np.savetxt(os.path.join(DATA, 'axial_check_results.csv'), np.array(rows), delimiter=',',
               header='m,kss_full,kss_fixed,osr_full,osr_fixed,inst_full,inst_fixed', comments='')

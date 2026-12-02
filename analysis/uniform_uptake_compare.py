"""Through-thickness model versus uniform-uptake viscoelastic models (Section 8, Table 5).

Same constitutive law (SLS), same bilayer kinematics with full axial and moment equilibrium
(the 'full' variant of axial_check.py, which reproduces the beam FE steady state to 5 digits);
only the concentration field differs:
  TT : Fickian through-thickness profile (present model),
  U1 : spatially uniform, first-order uptake C = Cs (1 - exp(-t/tau0))  (Wenzel-type),
  U2 : spatially uniform with the exact Fickian mean uptake M(t)/M_inf (best uniform model).
Fig. 4 parameter set; reports overshoot ratio, peak time, and the largest deviation of the
normalized transient from TT. Writes uniform_uptake_results.csv.
"""
import os

import numpy as np

import axial_check as ac

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), 'data')


def uptake_fick(t, h1, n=300):
    k = np.arange(n)
    lam2 = ((2 * k + 1) * np.pi / (2 * h1))**2
    return 1 - (8 / ((2 * k + 1)**2 * np.pi**2) * np.exp(-ac.D * lam2 * t)).sum()


def run(h1, mode):
    zs, ws, zc, wc = ac.grids(h1)
    zR = 0.0                                  # unused by the 'full' variant
    tau0 = 4 * h1**2 / (np.pi**2 * ac.D)
    t_end = 10 * max(tau0, ac.tau_r)
    dt = 0.1 * min(ac.tau_r / 5, h1**2 / (6 * ac.D))
    nsteps = int(round(t_end / dt))
    alpha = np.exp(-dt / ac.tau_r)
    gam = ac.E1 * ac.tau_r * (1 - alpha) / dt
    Ec = np.full(zc.size, ac.ER + gam)
    q = np.zeros(zc.size); em_prev = np.zeros(zc.size)
    t = np.arange(1, nsteps + 1) * dt
    kap = np.zeros(nsteps)
    for n in range(nsteps):
        if mode == 'TT':
            C = ac.conc(zc, t[n], h1)
        elif mode == 'U1':
            C = np.full(zc.size, ac.Cs * (1 - np.exp(-t[n] / tau0)))
        else:
            C = np.full(zc.size, ac.Cs * uptake_fick(t[n], h1))
        sig0 = -(ac.ER + gam) * ac.lam * C + alpha * q - gam * em_prev
        e0, k = ac.solve_step('full', zs, ws, zc, wc, Ec, sig0, zR)
        em = e0 + k * zc - ac.lam * C
        q = alpha * q + gam * (em - em_prev)
        em_prev = em
        kap[n] = abs(k)
    return t, kap / kap[-1]


rows = []
for m in [0.2, 0.5, 1.0, 2.0, 4.2, 10.0]:
    h1 = m * ac.h2
    res = {mode: run(h1, mode) for mode in ['TT', 'U1', 'U2']}
    t, kt = res['TT']
    line = [m, kt.max(), t[np.argmax(kt)] / ac.tau_r]
    msg = f"m={m:5.1f}  TT osr={kt.max():.3f} tpk={t[np.argmax(kt)]/ac.tau_r:.3f}"
    for mode in ['U1', 'U2']:
        tu, ku = res[mode]
        dev = np.max(np.abs(ku - kt))
        line += [ku.max(), tu[np.argmax(ku)] / ac.tau_r, dev]
        msg += (f" | {mode} osr={ku.max():.3f} tpk={tu[np.argmax(ku)]/ac.tau_r:.3f}"
                f" maxdev={dev:.3f}")
    rows.append(line)
    print(msg, flush=True)
np.savetxt(os.path.join(DATA, 'uniform_uptake_results.csv'), np.array(rows), delimiter=',',
           header='m,osr_TT,tpk_TT,osr_U1,tpk_U1,maxdev_U1,osr_U2,tpk_U2,maxdev_U2', comments='')

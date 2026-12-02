"""Discretization convergence of the coupled model (Section 4.4, Table 4).

Fig. 4 parameter set. For the overshoot ratio at m = 0.5 and m = 2 and for the
overshoot threshold m_os, refine one discretization parameter at a time:
  N_z (through-thickness diffusion elements), beam elements, and time step
  dt = s * min(tau_r/5, h1^2/(6D)).
Baseline used in the paper: N_z = 8, 10 beam elements, s = 0.1.
Writes convergence_results.csv and prints a summary table.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, 'data')
sys.path.insert(0, os.path.join(ROOT, 'fem'))
from analytical import run_fem_curvature  # noqa: E402

h2, E2, ER, EU = 3e-6, 170e9, 0.85e9, 1.70e9
tau_r, D, lam, eps_eq = 10.0, 1e-12, 0.01, 1.0
C_s = eps_eq / lam
BASE = dict(Nz=8, ne=10, s=0.1)


def response(m, Nz, ne, s):
    h1 = m * h2
    tau0 = 4 * h1**2 / (np.pi**2 * D)
    t, k = run_fem_curvature(h_v=h1, h_b=h2, E_b=E2, E_inf=ER, E1=EU - ER, tau=tau_r,
                             D=D, lam=lam, C_s=C_s, L=0.2, num_elements=ne, N_z=Nz,
                             t_end=10 * max(tau0, tau_r),
                             dt=s * min(tau_r / 5, h1**2 / (6 * D)))
    ka = np.abs(k)
    return ka[-1] * h2 / eps_eq, ka.max() / ka[-1]


def m_os(Nz, ne, s, thr=1.02):
    # root of ratio(m) = thr (2026-11-04: replaces linear interpolation on a 16-point m grid,
    # which overestimated m_os by about 0.02 because the ratio is convex near the threshold)
    from scipy.optimize import brentq
    f = lambda lm: response(np.exp(lm), Nz, ne, s)[1] - thr
    return float(np.exp(brentq(f, np.log(1.5), np.log(3.0), xtol=2e-4)))


sweeps = {
    'Nz': [4, 8, 16, 32],
    'ne': [5, 10, 20, 40],
    's': [0.5, 0.2, 0.1, 0.05, 0.02],
}
rows = []
for key, vals in sweeps.items():
    for v in vals:
        p = dict(BASE); p[key] = v
        t0 = time.time()
        kss05, osr05 = response(0.5, p['Nz'], p['ne'], p['s'])
        kss2, osr2 = response(2.0, p['Nz'], p['ne'], p['s'])
        mos = m_os(p['Nz'], p['ne'], p['s'])
        rows.append((key, v, kss05, osr05, kss2, osr2, mos))
        print(f"{key}={v:<5} kss(0.5)={kss05:.5f} osr(0.5)={osr05:.4f} "
              f"kss(2)={kss2:.5f} osr(2)={osr2:.4f} m_os={mos:.4f}  [{time.time()-t0:.0f}s]",
              flush=True)

np.savetxt(os.path.join(DATA, 'convergence_results.csv'),
           np.array([r[1:] for r in rows], dtype=float), delimiter=',',
           header='param_value,kss_m0.5,osr_m0.5,kss_m2,osr_m2,m_os  (rows: Nz x4, ne x4, s x5)',
           comments='')

"""Beam-FE counterparts of the COMSOL 2D cross-check cases (Fig. 4 parameters).

Writes data/beam_m<m>.csv with t [s] and kappa*h2/eps_c for m = 0.5, 2, 5.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, 'data')
sys.path.insert(0, os.path.join(ROOT, 'fem'))
from analytical import run_fem_curvature  # noqa: E402

h2, E2, ER, EU = 3e-6, 170e9, 0.85e9, 1.70e9
tau_r, D, lam, eps_eq = 10.0, 1e-12, 0.01, 1.0
C_s = eps_eq / lam

for m in [0.5, 2.0, 5.0]:
    h1 = m * h2
    tau0 = 4 * h1**2 / (np.pi**2 * D)
    t, k = run_fem_curvature(h_v=h1, h_b=h2, E_b=E2, E_inf=ER, E1=EU - ER, tau=tau_r,
                             D=D, lam=lam, C_s=C_s, L=0.2, num_elements=10, N_z=8,
                             t_end=10 * max(tau0, tau_r),
                             dt=0.1 * min(tau_r / 5, h1**2 / (6 * D)))
    kn = np.abs(k) * h2 / eps_eq
    out = os.path.join(DATA, 'beam_m%s.csv' % str(m).replace('.', 'p'))
    np.savetxt(out, np.column_stack([t, kn]), delimiter=',',
               header='t_s,kappa_h2_over_epsc', comments='')
    print(f'm={m}: final {kn[-1]:.4f}, peak/final {kn.max() / kn[-1]:.4f}, rows {len(t)}')

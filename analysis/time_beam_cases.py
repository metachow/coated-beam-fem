"""Wall-clock time of the beam FE solver for the three COMSOL cross-check cases (Fig. 4,
m = 0.5, 2, 5), to compare the cost with the COMSOL runs on the same PC.
Prints best-of-3 time per case, the result (steady state, overshoot ratio) as a sanity check
against beam_m*.csv, and the machine description. Usage: python time_beam_cases.py
"""
import os
import platform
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

print(platform.platform(), '|', platform.processor(), '| cpus', os.cpu_count(),
      '| python', platform.python_version(), '| numpy', np.__version__, flush=True)
for m in [0.5, 2.0, 5.0]:
    h1 = m * h2
    tau0 = 4 * h1**2 / (np.pi**2 * D)
    kw = dict(h_v=h1, h_b=h2, E_b=E2, E_inf=ER, E1=EU - ER, tau=tau_r, D=D, lam=lam,
              C_s=eps_eq / lam, L=0.2, num_elements=10, N_z=8, t_end=10 * max(tau0, tau_r),
              dt=0.1 * min(tau_r / 5, h1**2 / (6 * D)))
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        t, k = run_fem_curvature(**kw)
        times.append(time.perf_counter() - t0)
    ka = np.abs(k)
    print(f'm={m:3.1f}  steps={len(t) - 1:6d}  best={min(times):.3f} s  all={np.round(times, 3)}  '
          f'kss={ka[-1] * h2 / eps_eq:.5f}  osr={ka.max() / ka[-1]:.4f}', flush=True)

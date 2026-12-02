"""Overshoot threshold m_os by root finding (ratio = 1.02) instead of interpolation on the
16-point m grid of Fig. 7b, for the beam FEM and the Appendix B bilayer model (full axial
balance / fixed axis); and the crossing E_U/E_R at which m_os = m_opt, solved directly
from ratio(m_opt, E_U/E_R) = 1.02. Results in data/threshold_rootfind.txt / .npz (read by figures/fig_overshoot_map.py)."""
import os, sys
from multiprocessing import Pool
import numpy as np
from scipy.optimize import brentq
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, 'data')
sys.path.insert(0, os.path.join(ROOT, 'fem'))
sys.path.insert(0, HERE)
import axial_map_check as amc

THR = 1.02
Q = [1.25, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0]
H2, D, TAU_R = 3e-6, 1e-12, 10.0


def osr(variant, q, m):
    if variant == 'fem':
        from analytical import run_fem_curvature
        h1 = m * H2
        tau0 = 4 * h1**2 / (np.pi**2 * D)
        _, k = run_fem_curvature(h_v=h1, h_b=H2, E_b=170e9, E_inf=0.85e9, E1=(q - 1) * 0.85e9,
                                 tau=TAU_R, D=D, lam=0.01, C_s=100.0, L=0.2, num_elements=10,
                                 N_z=8, t_end=10 * max(tau0, TAU_R),
                                 dt=0.1 * min(TAU_R / 5, h1**2 / (6 * D)))
        ka = np.abs(k)
        return ka.max() / ka[-1]
    return amc.transient_q((q, m, variant))[4]


def m_os(args):
    v, q, lo, hi = args
    f = lambda lm: osr(v, q, np.exp(lm)) - THR
    return v, q, float(np.exp(brentq(f, np.log(lo), np.log(hi), xtol=2e-3)))


def q_cross(args):
    v, mopt = args
    f = lambda q: osr(v, q, mopt) - THR
    return v, 'cross', float(brentq(f, 9.0, 13.0, xtol=5e-3))


def job(a):
    return q_cross(a) if len(a) == 2 else m_os(a)


if __name__ == '__main__':
    mopt = amc.m_opt()
    old = np.loadtxt(os.path.join(DATA, 'axial_map_check.csv'), delimiter=',', skiprows=1)
    jobs = []
    for v in ('fem', 'fixed', 'full'):
        jobs.append((v, mopt))
        for q in Q:
            # bracket: every E_U/E_R overshoots at m = 0.8 and is monotonic at m = 6
            jobs.append((v, q, 0.8, 6.0))
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        res = pool.map(job, jobs, chunksize=1)
    lines = [f'm_opt = {mopt:.3f}  (threshold ratio {THR})']
    for v in ('fem', 'fixed', 'full'):
        r = {q: x for vv, q, x in res if vv == v}
        lines.append(f'{v:5s} m_os: ' + ' '.join(f'{q:g}:{r[q]:.3f}' for q in Q) +
                     f'   m_os = m_opt at E_U/E_R = {r["cross"]:.2f}')
    print('\n'.join(lines))
    with open(os.path.join(DATA, 'threshold_rootfind.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    np.savez(os.path.join(DATA, 'threshold_rootfind.npz'), q=np.array(Q), mopt=mopt,
             **{v: np.array([x for vv, q, x in res if vv == v and q != 'cross']) for v in ('fem', 'fixed', 'full')},
             **{v + '_cross': [x for vv, q, x in res if vv == v and q == 'cross'][0] for v in ('fem', 'fixed', 'full')})

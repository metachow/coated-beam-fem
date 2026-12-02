"""Fixed-axis check over the overshoot map of Fig. 7(b) (Appendix B, Table B.8).

Repeats the Appendix B comparison (axial_check.py: FULL = eps0 + kappa*z with N = M = 0,
FIXED = paper's fixed E_R axis) on the Fig. 7(b) grid, i.e. for E_U/E_R up to 10 and
m = h1/h2 up to 10, where E_U h1/(E2 h2) reaches 0.5. For each E_U/E_R it reports the
overshoot ratio of both variants, the overshoot threshold m_os (ratio = 1.02, same
log-interpolation as fig_overshoot_map.py), the crossing E_U/E_R at which m_os = m_opt,
and the instantaneous E_U response. Results: axial_map_check.csv / axial_map_check_summary.txt.
"""
import os
from multiprocessing import Pool

import numpy as np

import axial_check as ac

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), 'data')
THR = 1.02
M_LIST = np.geomspace(0.2, 10, 16)
Q_LIST = np.array([1.25, 1.5, 2.0, 3.0, 5.0, 10.0])


def transient_q(args):
    q, m, variant = args
    h2, E2, ER, tau_r, D, lam = ac.h2, ac.E2, ac.ER, ac.tau_r, ac.D, ac.lam
    E1 = (q - 1) * ER
    h1 = m * h2
    zs, ws, zc, wc = ac.grids(h1)
    zR = (E2 * h2 * (-h2 / 2) + ER * h1 * (h1 / 2)) / (E2 * h2 + ER * h1)
    tau0 = 4 * h1**2 / (np.pi**2 * D)
    t_end = 10 * max(tau0, tau_r)
    dt = 0.1 * min(tau_r / 5, h1**2 / (6 * D))
    nsteps = int(round(t_end / dt))
    alpha = np.exp(-dt / tau_r)
    gam = E1 * tau_r * (1 - alpha) / dt
    Ec = np.full(zc.size, ER + gam)
    qv = np.zeros(zc.size)
    em_prev = np.zeros(zc.size)
    kap = np.zeros(nsteps + 1)
    for n in range(1, nsteps + 1):
        C = ac.conc(zc, n * dt, h1)
        sig0 = -(ER + gam) * lam * C + alpha * qv - gam * em_prev
        e0, k = ac.solve_step(variant, zs, ws, zc, wc, Ec, sig0, zR)
        em = e0 + k * zc - lam * C
        qv = alpha * qv + gam * (em - em_prev)
        em_prev = em
        kap[n] = k
    ka = np.abs(kap)
    return q, m, variant, ka[-1] * h2 / ac.EPS_C, ka.max() / ka[-1]


def instantaneous_q(q, m, variant):
    h2, E2, ER = ac.h2, ac.E2, ac.ER
    h1 = m * h2
    zs, ws, zc, wc = ac.grids(h1)
    zR = (E2 * h2 * (-h2 / 2) + ER * h1 * (h1 / 2)) / (E2 * h2 + ER * h1)
    EU = q * ER
    _, k = ac.solve_step(variant, zs, ws, zc, wc, np.full(zc.size, EU),
                         -EU * ac.EPS_C * np.ones(zc.size), zR)
    return abs(k) * h2 / ac.EPS_C


def m_threshold(row):
    i = np.where(row < THR)[0]
    if i.size == 0 or i[0] == 0:
        return np.nan
    i = i[0]
    return float(np.exp(np.log(M_LIST[i-1]) + (THR - row[i-1]) *
                        (np.log(M_LIST[i]) - np.log(M_LIST[i-1])) / (row[i] - row[i-1])))


def m_opt():
    """Static optimum of the full-balance bilayer (exact Timoshenko), on a fine m grid."""
    best, kbest = None, -1
    for x in np.geomspace(1, 10, 2000):
        kx = instantaneous_like_static(x)
        if kx > kbest:
            best, kbest = x, kx
    return best


def instantaneous_like_static(m):
    """Steady-state curvature = elastic E_R response with uniform eigenstrain (full balance)."""
    h2, E2, ER = ac.h2, ac.E2, ac.ER
    h1 = m * h2
    zs, ws, zc, wc = ac.grids(h1, ns=100, nc=100)
    _, k = ac.solve_step('full', zs, ws, zc, wc, np.full(zc.size, ER),
                         -ER * ac.EPS_C * np.ones(zc.size), 0.0)
    return abs(k)


if __name__ == '__main__':
    jobs = [(q, m, v) for q in Q_LIST for m in M_LIST for v in ('full', 'fixed')]
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        res = pool.map(transient_q, jobs, chunksize=1)
    table = {}
    for q, m, v, kss, osr in res:
        table[(q, m, v)] = (kss, osr)
    rows = []
    for q in Q_LIST:
        for m in M_LIST:
            kf, of = table[(q, m, 'full')]
            kx, ox = table[(q, m, 'fixed')]
            i_f, i_x = instantaneous_q(q, m, 'full'), instantaneous_q(q, m, 'fixed')
            rows.append((q, m, q * ac.ER * m / ac.E2, kf, kx, of, ox, i_f, i_x))
    rows = np.array(rows)
    np.savetxt(os.path.join(DATA, 'axial_map_check.csv'), rows, delimiter=',',
               header='EU_over_ER,m,EUh1_over_E2h2,kss_full,kss_fixed,osr_full,osr_fixed,'
                      'inst_full,inst_fixed', comments='')

    mo = m_opt()
    lines = [f'm_opt (full balance, E_R elastic) = {mo:.3f}']
    mos = {'full': [], 'fixed': []}
    for q in Q_LIST:
        sel = rows[rows[:, 0] == q]
        for v, col in (('full', 5), ('fixed', 6)):
            mos[v].append(m_threshold(sel[:, col]))
        d_osr = np.max(np.abs(sel[:, 6] - sel[:, 5]))
        d_osr_rel = np.max(np.abs(sel[:, 6] / sel[:, 5] - 1)) * 100
        d_inst = np.max(np.abs(sel[:, 8] / sel[:, 7] - 1)) * 100
        lines.append(f'E_U/E_R={q:5.2f}  m_os full={mos["full"][-1]:.3f} fixed={mos["fixed"][-1]:.3f}'
                     f'  max|d osr|={d_osr:.4f} ({d_osr_rel:.2f}%)  max inst diff={d_inst:.2f}%'
                     f'  (at m=10: EUh1/E2h2={q*ac.ER*10/ac.E2:.3f})')
    for v in ('full', 'fixed'):
        a = np.array(mos[v])
        qc = np.exp(np.interp(np.log(mo), np.log(a), np.log(Q_LIST)))
        lines.append(f'{v:5s}: m_os = m_opt at E_U/E_R = {qc:.3f}')
    txt = '\n'.join(lines)
    print(txt)
    with open(os.path.join(DATA, 'axial_map_check_summary.txt'), 'w') as f:
        f.write(txt + '\n')

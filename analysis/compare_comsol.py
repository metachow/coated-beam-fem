"""Compare the COMSOL 2D plane-stress cross-check with the beam FE model.

Inputs : data/comsol_out/<case>_kappa.txt (t, kappa*h2/eps_c, uptake), beam_m<m>.csv.
Prints steady state, peak ratio, peak time, max |difference| / kappa_ss over the
transient (t >= 0.05 tau_r and all t), and checks COMSOL uptake against the
analytic Fickian M(t)/M_inf.
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), 'data')
h2, D, tau_r = 3e-6, 1e-12, 10.0


def load_comsol(tag):
    a = np.loadtxt(os.path.join(DATA, 'comsol_out', tag + '_kappa.txt'), comments='%')
    return a[:, 0], a[:, 2], a[:, 3]          # t, kapn, uptake (col 1 duplicates t)


def load_beam(m):
    a = np.loadtxt(os.path.join(DATA, 'beam_m%s.csv' % str(m).replace('.', 'p')),
                   delimiter=',', skiprows=1)
    return a[:, 0], a[:, 1]


def uptake_exact(t, h1, n=400):
    k = np.arange(n)[:, None]
    lam2 = ((2 * k + 1) * np.pi / (2 * h1))**2
    return 1 - (8 / ((2 * k + 1)**2 * np.pi**2) * np.exp(-D * lam2 * t[None, :])).sum(0)


rows = []
for tag, m in [('m0p5_rf1', 0.5), ('m2p0_rf1', 2.0), ('m2p0_rf2', 2.0), ('m5p0_rf1', 5.0)]:
    tc, kc, uc = load_comsol(tag)
    tb, kb = load_beam(m)
    kss_c, kss_b = kc[-1], kb[-1]
    kb_i = np.interp(tc, tb, kb)
    d = np.abs(kc - kb_i) / kss_b
    late = tc >= 0.05 * tau_r
    ue = uptake_exact(tc[1:], m * h2)
    du = np.max(np.abs(uc[1:] - ue))
    r = dict(case=tag, kss_comsol=kss_c, kss_beam=kss_b, dss=(kss_c / kss_b - 1) * 100,
             osr_comsol=kc.max() / kss_c, osr_beam=kb.max() / kss_b,
             tpk_comsol=tc[np.argmax(kc)] / tau_r, tpk_beam=tb[np.argmax(kb)] / tau_r,
             dmax_late=d[late].max(), dmax_all=d[1:].max(), duptake=du)
    rows.append(r)
    print(f"{tag}: kss C={kss_c:.6f} B={kss_b:.6f} ({r['dss']:+.3f}%)  "
          f"osr C={r['osr_comsol']:.4f} B={r['osr_beam']:.4f}  "
          f"tpeak/tau_r C={r['tpk_comsol']:.3f} B={r['tpk_beam']:.3f}  "
          f"max|dk|/kss late={r['dmax_late']:.4f} all={r['dmax_all']:.4f}  "
          f"uptake err={du:.2e}")

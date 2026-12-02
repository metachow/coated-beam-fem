"""Fig. 4: beam FE model versus an independent COMSOL 2D plane-stress continuum (Section 4.4).

Normalized curvature kappa*h2/eps_c versus t/tau_r for m = 0.5, 2, 5 (Fig. 4 set).
COMSOL: lines (2D continuum, full axial and moment equilibrium, no beam kinematics).
Beam FE: open markers. The m = 2 refined COMSOL mesh is shown dashed.
Inputs: data/comsol_out/*_kappa.txt (comsol/BilayerXcheck.java), data/beam_m*.csv (analysis/beam_xcheck.py).
"""
import os
import sys

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paper_figures import DATA, FIGDIR, C_FEM, C_ALT, REF, LW, mc, savefig  # noqa: E402

tau_r = 10.0


def comsol(tag):
    a = np.loadtxt(os.path.join(DATA, 'comsol_out', tag + '_kappa.txt'), comments='%')
    return a[1:, 0] / tau_r, a[1:, 2]


def beam(m):
    a = np.loadtxt(os.path.join(DATA, 'beam_m%s.csv' % str(m).replace('.', 'p')),
                   delimiter=',', skiprows=1)
    return a[1:, 0] / tau_r, a[1:, 1]


fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.4), gridspec_kw={'wspace': 0.32})
cases = [(0.5, 'm0p5_rf1', 'a'), (2.0, 'm2p0_rf1', 'b'), (5.0, 'm5p0_rf1', 'c')]
for ax, (m, tag, lab) in zip(axs, cases):
    tc, kc = comsol(tag)
    tb, kb = beam(m)
    kss = kc[-1]
    ax.plot(tc, kc / kss, lw=LW, label='COMSOL', zorder=2, **REF)
    if m == 2.0:
        tr, kr = comsol('m2p0_rf2')
        ax.plot(tr, kr / kr[-1], '--', color=C_ALT, lw=1.0, label=r'COMSOL, mesh $\times$2', zorder=3)
    xm = np.geomspace(max(tb[0], 2e-3), tb[-1], 14)
    ax.plot(xm, np.interp(xm, tb, kb) / kss, 'o', color=C_FEM, label='beam FE', zorder=4)
    ax.axhline(1.0, color=mc.LINE, lw=0.6, zorder=1)
    ax.set_xscale('log')
    ax.set_xlim(2e-3, tc[-1])
    ax.set_ylim(0, 1.12 * max(kc.max() / kss, 1.0))
    ax.set_xlabel(r'$t/\tau_r$')
    ax.text(0.95, 0.06, f'$m = {m:g}$', transform=ax.transAxes, ha='right', va='bottom')
    ax.text(-0.2, 1.05, lab, transform=ax.transAxes, fontsize=mpl.rcParams['axes.titlesize'], fontweight='bold',
            va='top', ha='right')
axs[0].set_ylabel(r'$|\kappa|/\kappa_\mathrm{ss}$')
# one legend for all panels, in the empty upper-left corner of (c)
h, l = axs[1].get_legend_handles_labels()
axs[2].legend(h, l, loc='upper left')
fig.subplots_adjust(left=0.09, right=0.99, bottom=0.2, top=0.9, wspace=0.5)
savefig(fig, 'fig20_comsol_xcheck')

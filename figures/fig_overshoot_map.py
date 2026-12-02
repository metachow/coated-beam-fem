"""Fig. 7: overshoot map (Section 6).

(a) Thin-film limit: overshoot ratio kappa_peak/kappa_ss over tau0/tau_r and E_U/E_R,
    from Yang's thin-film solution (verified against the FEM in Fig. 3). In this limit
    the ratio depends on these two groups only.
(b) Finite thickness (Fig. 4 set: h2 = 3 um, D = 1e-12 m^2/s, tau_r = 10 s, E_R fixed):
    FEM overshoot ratio over m = h1/h2 and E_U/E_R, with the overshoot threshold m_os
    (ratio = 1.02) and the static optimum m_opt (set by E_R/E2 only).
The panel (b) FEM sweep is cached in data/overshoot_map_data_v3.npz (delete it to recompute, ~1 h
on 8 cores); the root-found thresholds come from data/threshold_rootfind.npz
(analysis/threshold_rootfind.py).
"""
import os
import sys

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paper_figures import (DATA, C_FEM, C_ALT, LW, mc, savefig, run_fem_curvature, yang_curvature,  # noqa: E402
                              analytical_steady_state, timoshenko_kappa_ss)

THR = 1.02
CACHE = os.path.join(DATA, 'overshoot_map_data_v3.npz')


def thin_film_map():
    h1, h2, E2, ER, tau_r, eps = 1e-6, 500e-6, 170e9, 0.85e9, 10.0, 1.0
    r_list = np.geomspace(0.01, 10, 49)
    q_list = np.geomspace(1.1, 10, 41)
    kss = abs(analytical_steady_state(h1, h2, E2, ER, eps))
    osr = np.zeros((q_list.size, r_list.size))
    for j, r in enumerate(r_list):
        tau0 = r * tau_r
        Df = 4 * h1**2 / (np.pi**2 * tau0)
        t = np.geomspace(1e-4 * min(tau0, tau_r), 20 * max(tau0, tau_r), 2500)
        for i, q in enumerate(q_list):
            k = np.abs(yang_curvature(t, h1, h2, E2, q * ER, ER, tau_r, Df, eps)) / kss
            osr[i, j] = max(k.max(), 1.0)
    return r_list, q_list, osr


def _fem_osr(args):
    q, m = args
    h2, E2, ER, tau_r, D, lam, eps = 3e-6, 170e9, 0.85e9, 10.0, 1e-12, 0.01, 1.0
    h1 = m * h2
    tau0 = 4 * h1**2 / (np.pi**2 * D)
    t, k = run_fem_curvature(h_v=h1, h_b=h2, E_b=E2, E_inf=ER, E1=(q - 1) * ER,
                             tau=tau_r, D=D, lam=lam, C_s=eps / lam, L=0.2,
                             num_elements=10, N_z=8, t_end=10 * max(tau0, tau_r),
                             dt=0.1 * min(tau_r / 5, h1**2 / (6 * D)))
    ka = np.abs(k)
    return ka.max() / ka[-1]


def thickness_map():
    from multiprocessing import Pool
    h2, E2, ER, eps = 3e-6, 170e9, 0.85e9, 1.0
    # 49 m values (2026-11-04, was 16) so that the contours resolve the 1.02 level
    m_list = np.geomspace(0.2, 10, 49)
    q_list = np.array([1.25, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0])
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        res = pool.map(_fem_osr, [(q, m) for q in q_list for m in m_list], chunksize=2)
    osr = np.array(res).reshape(q_list.size, m_list.size)
    mm = np.geomspace(0.2, 10, 400)
    m_opt = mm[np.argmax([timoshenko_kappa_ss(x * h2, h2, E2, ER, eps) for x in mm])]
    return m_list, q_list, osr, m_opt


def m_threshold(m_list, row):
    i = np.where(row < THR)[0]
    if i.size == 0 or i[0] == 0:
        return np.nan
    i = i[0]
    return float(np.exp(np.log(m_list[i-1]) + (THR - row[i-1]) *
                        (np.log(m_list[i]) - np.log(m_list[i-1])) / (row[i] - row[i-1])))


def main():
    if os.path.exists(CACHE):
        d = np.load(CACHE)
        r_list, qa, osr_a, m_list, qb, osr_b, m_opt = (d['r'], d['qa'], d['osra'], d['m'],
                                                        d['qb'], d['osrb'], float(d['mopt']))
    else:
        print('thin-film map ...', flush=True)
        r_list, qa, osr_a = thin_film_map()
        print('thickness map (FEM) ...', flush=True)
        m_list, qb, osr_b, m_opt = thickness_map()
        np.savez(CACHE, r=r_list, qa=qa, osra=osr_a, m=m_list, qb=qb, osrb=osr_b, mopt=m_opt)

    m_os = np.array([m_threshold(m_list, row) for row in osr_b])
    for q, mo in zip(qb, m_os):
        print(f'grid-interpolated: E_U/E_R={q:5.2f}  m_os={mo:.3f}   (m_opt={m_opt:.2f})')
    # m_os and the crossing found by root finding on the FEM (threshold_rootfind.py); the
    # linear interpolation on the 16-point m grid overestimates m_os where the ratio is convex.
    RF = os.path.join(DATA, 'threshold_rootfind.npz')
    if os.path.exists(RF):
        rf = np.load(RF)
        q_os, m_os_line, q_cross = rf['q'], rf['fem'], float(rf['fem_cross'])
        m_opt = float(rf['mopt'])
    else:
        q_os, m_os_line, q_cross = qb, m_os, None
    for q, mo in zip(q_os, m_os_line):
        print(f'root-found: E_U/E_R={q:5.2f}  m_os={mo:.3f}')

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={'wspace': 0.42})
    R, Q = np.meshgrid(r_list, qa)
    levels = [1.02, 1.1, 1.25, 1.5, 2, 3, 5]
    cf = axa.contourf(R, Q, osr_a, levels=[1.0] + levels + [osr_a.max() + 1e-9],
                      cmap='metachow', extend='neither')
    cs = axa.contour(R, Q, osr_a, levels=levels[1:], colors=mc.INK, linewidths=0.5)
    axa.clabel(cs, fmt='%g', fontsize=6)
    axa.contour(R, Q, osr_a, levels=[THR], colors=[mc.SEAL], linewidths=1.4)
    axa.set_xscale('log'); axa.set_yscale('log')
    axa.set_xlabel(r'Diffusion-to-relaxation ratio $\tau_0/\tau_r$')
    axa.set_ylabel(r'Modulus ratio $E_U/E_R$')
    axa.text(0.97, 0.05, r'overshoot $\leq 2\%$', transform=axa.transAxes, ha='right', va='bottom')
    axa.text(0.04, 0.95, 'overshoot', transform=axa.transAxes, ha='left', va='top',
             color='white')
    axa.text(-0.2, 1.06, 'a', transform=axa.transAxes, fontsize=mpl.rcParams['axes.titlesize'], fontweight='bold',
             va='top', ha='right')
    # Measured overshoots of Wenzel et al. (2008), Fig. 6: cyclodextrin-coated cantilever,
    # fitted E_U/E_R = 1/(1-0.75), 1/(1-0.87) and sorption/relaxation times 1.2/1.9 s, 4.3/1.7 s
    wz = [(1.2 / 1.9, 1 / (1 - 0.75), 'W1'), (4.3 / 1.7, 1 / (1 - 0.87), 'W2')]
    for x, y, lab in wz:
        axa.plot(x, y, marker='^', ms=6, color=C_ALT, mec=mc.INK, mew=0.7, zorder=6)
        axa.annotate(lab, (x, y), xytext=(-17, 1) if lab == 'W1' else (4, -9), textcoords='offset points',
                     fontweight='bold')
    # overshoot boundary (ratio = THR) versus E_U/E_R, for the text
    for qq in [1.25, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0]:
        row = np.array([np.interp(np.log(qq), np.log(qa), osr_a[:, j]) for j in range(r_list.size)])
        k = np.where(row < THR)[0]
        rb = (np.exp(np.interp(THR, row[[k[0], k[0]-1]], np.log(r_list[[k[0], k[0]-1]])))
              if k.size and k[0] > 0 else np.nan)
        print(f'thin film: E_U/E_R={qq:5.2f}  overshoot lost at tau0/tau_r ~ {rb:.3g}')

    M, QB = np.meshgrid(m_list, qb)
    axb.contourf(M, QB, osr_b, levels=[1.0] + levels + [osr_b.max() + 1e-9], cmap='metachow')
    cs2 = axb.contour(M, QB, osr_b, levels=levels[1:], colors=mc.INK, linewidths=0.5)
    axb.clabel(cs2, fmt='%g', fontsize=6)
    axb.plot(m_os_line, q_os, 'o-', color=mc.SEAL, ms=3, lw=1.4, label=r'overshoot threshold $m_\mathrm{os}$')
    axb.axvline(m_opt, color=mc.INK, ls='--', lw=1.2, label=r'static optimum $m_\mathrm{opt}$')
    axb.set_xscale('log'); axb.set_yscale('log')
    axb.set_xlabel(r'Thickness ratio $m=h_1/h_2$')
    axb.set_ylabel(r'Modulus ratio $E_U/E_R$')
    # framed (unlike the style default) because the legend sits on the filled map
    axb.legend(loc='lower right', framealpha=0.9, frameon=True, edgecolor='none')
    # crossing of m_os and m_opt: their order is material specific
    qc = q_cross if q_cross is not None else np.exp(np.interp(np.log(m_opt), np.log(m_os_line), np.log(q_os)))
    print(f'm_os = m_opt at E_U/E_R = {qc:.2f}')
    axb.plot([m_opt], [qc], marker='*', ms=9, color=C_ALT, mec=mc.INK, mew=0.6, zorder=5)
    axb.annotate(r'$m_\mathrm{os}=m_\mathrm{opt}$', xy=(m_opt, qc), xytext=(1.6, 7.6),
                 textcoords='data', ha='right', va='center', bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85),
                 arrowprops=dict(arrowstyle='->', lw=0.6, color=mc.INK))
    axb.text(-0.2, 1.06, 'b', transform=axb.transAxes, fontsize=mpl.rcParams['axes.titlesize'], fontweight='bold',
             va='top', ha='right')
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    for ax in (axa, axb):
        ax.yaxis.set_major_locator(FixedLocator([1.25, 1.5, 2, 3, 5, 10]))
        ax.yaxis.set_major_formatter(FixedFormatter(['1.25', '1.5', '2', '3', '5', '10']))
        ax.yaxis.set_minor_locator(NullLocator())
    axb.set_xlim(m_list[0], m_list[-1])
    for ax in (axa, axb):
        ax.set_axisbelow(False)   # inward ticks must stay visible above the filled map
    cb = fig.colorbar(cf, ax=[axa, axb], shrink=0.9, pad=0.02, ticks=[1.0] + levels)
    cb.ax.set_yticklabels(['1'] + ['%g' % v for v in levels])
    cb.set_label(r'Overshoot ratio $\kappa_\mathrm{peak}/\kappa_\mathrm{ss}$')
    savefig(fig, 'fig21_overshoot_map')


if __name__ == '__main__':
    main()

"""Figures of the paper produced by the beam FE model, plus shared plot style and helpers.

Run `python figures/paper_figures.py` to write Figs. 1-3, 5, 6, 8 and A.9-A.11 to figures/output/.
Figs. 4, 7 and C.12 come from fig_comsol_xcheck.py, fig_overshoot_map.py and fig_static_dynamic.py,
which import the style and helpers from this module.
"""

import sys
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'fem'))
DATA = os.path.join(ROOT, 'data')

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LW = 1.5

plt.rcParams.update({
    "text.usetex": False,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "cm",   # Computer Modern math symbols (classic LaTeX look)
    "svg.fonttype": "none",
    "lines.linewidth": LW,
    "lines.solid_capstyle": "round",
    "font.size": 9,
    "axes.linewidth": 0.5,
    "axes.labelsize": 9,
    "axes.labelpad": 3.0,
    "axes.titlesize": 9,
    "axes.axisbelow": True,             # data drawn above grid/ticks
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.8,
    "xtick.major.size": 4,
    "xtick.minor.width": 0.6,
    "xtick.minor.size": 2,
    "xtick.minor.visible": True,
    "ytick.major.width": 0.8,
    "ytick.major.size": 4,
    "ytick.minor.width": 0.6,
    "ytick.minor.size": 2,
    "ytick.minor.visible": True,
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "legend.handletextpad": 0.5,
    "legend.labelspacing": 0.3,
    "legend.borderaxespad": 0.4,
    # subtle, MAJOR-only grid (kills the busy minor gridlines on log axes)
    "axes.grid": False,
    "axes.grid.which": "major",
    "grid.linewidth": 0.4,
    "grid.alpha": 0.4,
    "grid.color": "0.85",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

from scipy.linalg import eigh
from mesh import BeamMesh
from material import Material
from assembly import (assemble_global, assemble_Kq, assemble_fC, reduce_system,
                      reduce_vector, expand_vector)
from time_integrator import NewmarkSolver, SLSNewmarkSolver, CoupledSolver
from diffusion_element import DiffusionSolver1D
from analytical import (analytical_steady_state,
                                   yang_curvature,
                                   run_fem_curvature, timoshenko_kappa_ss)
from boundary_conditions import (DiffusionRobinBC, DiffusionRampDirichletBC,
                                      run_coupled_with_diff)
from verification import fourier_diffusion


FIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')
os.makedirs(FIGDIR, exist_ok=True)

COLORS = plt.cm.tab10.colors
C_FEM = '#2c3e50'   # house FEM color (navy), unified across figures
C_REF = '#c0392b'   # house reference/analytical color (red)


def seq_colors(n, lo=0.12, hi=0.86):
    """Ordered colors from a perceptually-uniform sequential map, for a parameter
    sweep. Replaces categorical tab10 rainbows so a sweep reads as a gradient."""
    return plt.cm.viridis(np.linspace(lo, hi, n))


# internal figure names -> figure numbers in the published article
PAPER_NAMES = {
    'fig_mesh_schematic': 'Fig01_mesh_schematic',
    'fig4_static_coupling': 'Fig02_static_coupling',
    'fig5_transient_coupling': 'Fig03_transient_coupling',
    'fig20_comsol_xcheck': 'Fig04_comsol_crosscheck',
    'fig18_thickness_crossover': 'Fig05_thickness_dependence',
    'fig19_transient_shape': 'Fig06_transient_shape',
    'fig21_overshoot_map': 'Fig07_overshoot_map',
    'fig16_bc_overshoot': 'Fig08_boundary_conditions',
    'fig1_natural_freq': 'FigA09_natural_frequencies',
    'fig2_sls_creep': 'FigA10_sls_creep',
    'fig3_diffusion_profiles': 'FigA11_diffusion_profiles',
    'fig22_static_dynamic': 'FigC12_static_dynamic',
}


def savefig(fig, name):
    name = PAPER_NAMES.get(name, name)
    for ext in ['pdf', 'png']:
        fig.savefig(os.path.join(FIGDIR, f'{name}.{ext}'),
                    dpi=300, bbox_inches='tight')
    print(f"  Saved {name}.pdf/.png")


def panel_label(ax, label, x=-0.12, y=1.05):
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=10, fontweight='bold', va='top', ha='right')


# ============================================================
# Fig. A.9: natural frequencies (Appendix A)
# ============================================================

def fig1_natural_freq():
    print("Figure 1: Natural frequency verification...")

    L, h_b, b_width = 0.2, 1e-3, 10e-3
    E_b, rho_b = 200e9, 7800
    num_elements = 10

    mat = Material(E_b=E_b, rho_b=rho_b, h_b=h_b, b=b_width)
    mesh = BeamMesh(L=L, num_elements=num_elements)
    K_g, M_g = assemble_global(mesh, mat)
    free = mesh.free_dofs()
    K_r, M_r = reduce_system(K_g, M_g, free)

    eigvals, eigvecs = eigh(K_r, M_r)
    omega_fem = np.sqrt(eigvals[:3])

    beta_n = np.array([1.8751, 4.6941, 7.8548])
    omega_ref = beta_n**2 * np.sqrt(mat.EI_eff / (mat.rho_A * L**4))

    errors = [(omega_fem[i] - omega_ref[i]) / omega_ref[i] * 100 for i in range(3)]

    # --- Free vibration time integration ---
    phi1 = eigvecs[:, 0]
    tip_r = mesh.tip_w_dof_reduced()
    w0 = L / 100
    d0 = (w0 / phi1[tip_r]) * phi1

    omega1 = omega_fem[0]
    T1 = 2 * np.pi / omega1
    dt = T1 / 200
    t_end = 10 * T1
    num_steps = int(round(t_end / dt))

    solver = NewmarkSolver(M_r, K_r, dt)
    f0 = np.zeros(len(free))
    a0 = solver.initial_acceleration(d0, f0)
    d, v, a = d0.copy(), np.zeros_like(d0), a0.copy()

    t_arr = np.zeros(num_steps + 1)
    w_arr = np.zeros(num_steps + 1)
    KE = np.zeros(num_steps + 1)
    PE = np.zeros(num_steps + 1)

    t_arr[0] = 0.0
    w_arr[0] = d[tip_r]
    KE[0] = 0.5 * v @ M_r @ v
    PE[0] = 0.5 * d @ K_r @ d

    for n in range(num_steps):
        d, v, a = solver.step(d, v, a, f0)
        t_arr[n + 1] = (n + 1) * dt
        w_arr[n + 1] = d[tip_r]
        KE[n + 1] = 0.5 * v @ M_r @ v
        PE[n + 1] = 0.5 * d @ K_r @ d

    w_ref = w0 * np.cos(omega1 * t_arr)
    TE = KE + PE
    energy_err = np.max(np.abs(TE - TE[0])) / TE[0]
    print(f"  Max energy variation: {energy_err:.2e}")

    # --- Plot: 2 panels ---
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.7))

    # (a) modal frequency accuracy: relative error per mode (the real information)
    ax = axes[0]
    modes = np.arange(1, 4)
    abs_err = np.abs(errors)
    ax.vlines(modes, 2e-4, abs_err, color=C_FEM, linewidth=1.0, zorder=2)
    ax.plot(modes, abs_err, 'o', color=C_FEM, markersize=6, zorder=4)
    for i, m in enumerate(modes):
        ax.annotate(fr'$f_{{{m}}} = {omega_fem[i]/(2*np.pi):.1f}$ Hz',
                    xy=(m, abs_err[i]), xytext=(0, 7),
                    textcoords='offset points', ha='center', fontsize=6,
                    color='0.3')
    ax.axhline(0.1, color='0.6', linestyle=':', linewidth=0.8)
    ax.text(0.68, 0.1, '0.1%', fontsize=6, color='0.45', va='bottom', ha='left')
    ax.set_yscale('log')
    ax.set_xticks(modes)
    ax.set_xlim(0.5, 3.5)
    ax.set_ylim(2e-4, 0.4)
    ax.set_xlabel('Mode')
    ax.set_ylabel(r'Relative error in $f$ [%]')
    panel_label(ax, '(a)')

    # (b) first-mode free vibration: show a few periods (clear overlap), state the
    # long-time result (no decay, energy conserved) as an annotation instead of a
    # second cluttered panel of 10-period oscillation
    ax = axes[1]
    t_norm = t_arr / T1
    win = t_norm <= 3.0
    ax.plot(t_norm[win], w_arr[win] * 1e3, color=C_FEM, linewidth=LW, label='FEM')
    ax.plot(t_norm[win], w_ref[win] * 1e3, color=C_REF, linewidth=LW,
            linestyle=(0, (5, 4)), label='Analytical')
    ax.axhline(0, color='0.8', linewidth=0.6, zorder=0)
    ax.set_xlabel(r'$t / T_1$')
    ax.set_ylabel('Tip deflection [mm]')
    ax.set_xlim(0, 3)
    ax.set_ylim(-2.6, 3.0)
    ax.legend(frameon=False, fontsize=7, loc='upper center', ncol=2,
              bbox_to_anchor=(0.5, 1.0))

    # inset: total-energy drift over the full 10-period run (one flat line = conservation)
    E0 = TE[0]
    drift = (TE - E0) / E0
    axin = ax.inset_axes([0.615, 0.145, 0.355, 0.26])
    axin.axhline(0, color='0.8', linewidth=0.5, zorder=1)
    axin.plot(t_norm, drift, color=C_FEM, linewidth=0.8, zorder=2)
    axin.set_xlim(0, 10)
    axin.set_ylim(-3e-12, 3e-12)
    axin.set_yticks([-2e-12, 0, 2e-12])
    axin.set_yticklabels(['$-2$', '0', '$2$'], fontsize=5)
    axin.set_xticks([0, 5, 10])
    axin.set_title(r'energy drift $\Delta E/E_0\;[\times 10^{-12}]$',
                   fontsize=5.5, pad=2)
    axin.tick_params(labelsize=5, length=2, width=0.5)
    axin.minorticks_off()
    for s in axin.spines.values():
        s.set_linewidth(0.5)
    panel_label(ax, '(b)')

    plt.tight_layout(pad=0.4)
    savefig(fig, 'fig1_natural_freq')
    plt.close(fig)


# ============================================================
# Fig. A.10: SLS creep (Appendix A)
# ============================================================

def fig2_sls_creep():
    print("Figure 2: SLS creep verification...")

    L, b_width, h = 0.2, 0.01, 0.001
    E_inf = 1e9
    tau = 1.0
    rho = 7800.0
    P0 = 0.01
    num_elements = 10
    I = b_width * h**3 / 12

    h_b_dummy = h * 1e-6
    E_b_dummy = E_inf * 1e-12

    e1_ratios = [0.5, 2.0, 10.0]
    cols = seq_colors(len(e1_ratios))

    def run_creep(e1_ratio, dt_ratio):
        """Return (t_hist, w_hist, w_exact_fn, tau_prime, w_final) for one case."""
        E1 = e1_ratio * E_inf
        E0 = E_inf + E1
        tau_prime = tau * E0 / E_inf
        w_instant = P0 * L**3 / (3 * E0 * I)
        w_final = P0 * L**3 / (3 * E_inf * I)

        def w_exact(t, _E1=E1, _tp=tau_prime, _wi=w_instant):
            return _wi * (1 + (_E1 / E_inf) * (1 - np.exp(-t / _tp)))

        dt = dt_ratio * tau
        t_end = 10 * tau_prime
        num_steps = int(round(t_end / dt))
        mat = Material(E_b=E_b_dummy, rho_b=rho, h_b=h_b_dummy, b=b_width,
                       E_inf=E_inf, E_1=E1, tau=tau, rho_v=rho, h_v=h)
        mesh = BeamMesh(L=L, num_elements=num_elements)
        free = mesh.free_dofs()
        K_g, M_g = assemble_global(mesh, mat)
        alpha_sls = np.exp(-dt / tau)
        gamma_q = E1 * tau * (1 - alpha_sls) / dt
        Kq_g = assemble_Kq(mesh, gamma_q * mat.I_v)
        K_total_r, M_r = reduce_system(K_g + Kq_g, M_g, free)
        f_ext_g = np.zeros(mesh.num_dofs)
        f_ext_g[mesh.tip_w_dof_full()] = P0
        f_ext_r = reduce_vector(f_ext_g, free)
        solver = SLSNewmarkSolver(np.zeros_like(M_r), K_total_r, dt, mesh, mat, free)
        d_r = np.zeros(len(free)); v_r = np.zeros(len(free)); a_r = np.zeros(len(free))
        tip_r = mesh.tip_w_dof_reduced()
        rec = max(1, num_steps // 400)
        t_hist, w_hist = [0.0], [0.0]
        for step in range(num_steps):
            d_r, v_r, a_r = solver.step(d_r, v_r, a_r, f_ext_r)
            if (step + 1) % rec == 0:
                t_hist.append((step + 1) * dt)
                w_hist.append(d_r[tip_r])
        return np.array(t_hist), np.array(w_hist), w_exact, tau_prime, w_final

    fig, ax = plt.subplots(figsize=(3.7, 3.1))

    # main panel: creep curves at dt/tau = 0.1 (a demanding step); analytical solid,
    # FEM as sparse open markers so the two do not overlap into clutter
    for ic, e1_ratio in enumerate(e1_ratios):
        t_h, w_h, w_ex, tp, wf = run_creep(e1_ratio, 0.1)
        t_ref = np.linspace(0, 10 * tp, 400)
        ax.plot(t_ref / tp, w_ex(t_ref) / wf, color=cols[ic], linewidth=LW,
                label=fr'$E_1/E_\infty = {e1_ratio:g}$', zorder=2)
        sl = slice(1, None, max(1, (len(t_h) - 1) // 11))
        ax.plot(t_h[sl] / tp, w_h[sl] / wf, 'o', color=cols[ic], markersize=3.2,
                markerfacecolor='white', markeredgewidth=0.9, zorder=3)
    ax.plot([], [], 'o', color='0.35', markerfacecolor='white', markeredgewidth=0.9,
            markersize=3.2, label='FEM')
    ax.axhline(1.0, color='gray', linestyle='-.', linewidth=0.5)
    ax.set_xlabel(r"$t / \tau'$")
    ax.set_ylabel(r'$w_{\mathrm{tip}} / w_{\mathrm{final}}$')
    ax.set_ylim(-0.03, 1.08)
    ax.legend(frameon=False, fontsize=7, loc='lower right')
    ax.grid(True)

    # inset: temporal convergence — max relative error vs time step, all ratios
    dt_ratios = np.array([0.01, 0.02, 0.05, 0.1, 0.2])
    worst = []
    for dr in dt_ratios:
        e = []
        for r in e1_ratios:
            t_h, w_h, w_ex, tp, wf = run_creep(r, dr)
            e.append(np.max(np.abs(w_h[1:] - w_ex(t_h[1:])) / wf) * 100)
        worst.append(max(e))
    worst = np.array(worst)
    axin = ax.inset_axes([0.46, 0.32, 0.40, 0.40])
    axin.plot(dt_ratios, worst, 'o-', color=C_FEM, markersize=2.8,
              linewidth=1.0, markeredgewidth=0, zorder=3)
    # first-order (slope 1) reference guide
    ref = worst[0] * (dt_ratios / dt_ratios[0])
    axin.plot(dt_ratios, ref * 1.35, ':', color='0.5', linewidth=0.8)
    axin.text(dt_ratios[-2], ref[-2] * 1.7, r'$\propto\Delta t$',
              fontsize=5.5, color='0.4', ha='left', va='bottom')
    axin.set_xscale('log'); axin.set_yscale('log')
    axin.set_ylim(worst.min() * 0.5, worst.max() * 2.4)
    axin.set_xlabel(r'$\Delta t/\tau$', fontsize=6, labelpad=1)
    axin.set_ylabel(r'max error [%]', fontsize=6, labelpad=1)
    axin.tick_params(labelsize=5.5, length=2, width=0.5)
    axin.set_title('temporal convergence', fontsize=6, pad=2)
    axin.minorticks_off()
    for s in axin.spines.values():
        s.set_linewidth(0.5)

    plt.tight_layout(pad=0.3)
    savefig(fig, 'fig2_sls_creep')
    plt.close(fig)


# ============================================================
# Fig. A.11: through-thickness diffusion (Appendix A)
# ============================================================

def fig3_diffusion_profiles():
    print("Figure 3: Diffusion verification...")

    h_v = 1e-4
    D = 1e-12
    C_s = 1.0
    t_D = h_v**2 / D
    dt = t_D / 200

    check_fracs = [0.1, 0.5, 1.0, 5.0]
    cols = seq_colors(len(check_fracs))

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))

    # (a) concentration profiles: FEM (N_z=8) vs Fourier series
    ax = axes[0]
    solver = DiffusionSolver1D(h_v, 8, D, dt, C_top=C_s)
    z = solver.z_nodes
    t_current = 0.0
    for i, frac in enumerate(check_fracs):
        tc = frac * t_D
        for _ in range(int(round((tc - t_current) / dt))):
            solver.step()
        t_current = tc
        ax.plot(z / h_v, solver.C / C_s, color=cols[i], linewidth=LW,
                label=fr'$t = {frac}\,t_D$', zorder=2)
        z_fine = np.linspace(0, h_v, 100)
        C_ref = fourier_diffusion(z_fine, t_current, h_v, D, C_s)
        ax.plot(z_fine[::3] / h_v, C_ref[::3] / C_s, 'o', color=cols[i],
                markersize=2.3, markerfacecolor='white', markeredgewidth=0.7,
                zorder=3)
    ax.plot([], [], 'o', color='0.4', markersize=2.3, markerfacecolor='white',
            markeredgewidth=0.7, label='Fourier')
    ax.set_xlabel(r'$z / h_v$')
    ax.set_ylabel(r'$C / C_s$')
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.03, 1.05)
    ax.legend(frameon=False, fontsize=6, loc='lower right')
    ax.grid(True)
    panel_label(ax, '(a)')

    # (b) absolute error profile vs z at each time (makes the <0.02 C_s claim visible)
    ax = axes[1]
    solver = DiffusionSolver1D(h_v, 8, D, dt, C_top=C_s)
    zc = solver.z_nodes
    t_current = 0.0
    for i, frac in enumerate(check_fracs):
        tc = frac * t_D
        for _ in range(int(round((tc - t_current) / dt))):
            solver.step()
        t_current = tc
        err = np.abs(solver.C - fourier_diffusion(zc, tc, h_v, D, C_s)) / C_s
        ax.plot(zc / h_v, err, 'o-', color=cols[i], linewidth=0.9, markersize=2,
                markeredgewidth=0, label=fr'$t = {frac}\,t_D$')
    ax.axhline(0.02, color='0.5', linestyle=':', linewidth=0.8)
    ax.text(0.02, 0.022, r'$0.02\,C_s$', fontsize=6, color='0.4', va='bottom')
    ax.set_yscale('log')
    ax.set_xlabel(r'$z / h_v$')
    ax.set_ylabel(r'$|C_\mathrm{FEM} - C_\mathrm{ref}| / C_s$')
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(1e-7, 5e-2)
    ax.grid(True)
    panel_label(ax, '(b)')

    # (c) mass uptake M(t)/M_inf vs sqrt(t/t_D): Fickian sqrt(t) signature
    ax = axes[2]

    def M_analytic(t):
        s = 0.0
        for nn in range(200):
            lam = (2*nn + 1) * np.pi / (2 * h_v)
            s += 8 / ((2*nn + 1)**2 * np.pi**2) * np.exp(-D * lam**2 * t)
        return 1 - s

    t_line = np.linspace(1e-4, 3.0, 300) * t_D
    ax.plot(np.sqrt(t_line / t_D), [M_analytic(t) for t in t_line],
            color=C_REF, linewidth=LW, label='analytical', zorder=2)
    ts = np.array([0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]) * t_D
    sv = DiffusionSolver1D(h_v, 16, D, dt, C_top=C_s)
    tcur = 0.0
    Mfem = []
    for t in ts:
        for _ in range(int(round((t - tcur) / dt))):
            sv.step()
        tcur = t
        Mfem.append(np.trapezoid(sv.C, sv.z_nodes) / (C_s * h_v))
    ax.plot(np.sqrt(ts / t_D), Mfem, 'o', color=C_FEM, markersize=3.5,
            markerfacecolor='white', markeredgewidth=1.0, label='FEM', zorder=3)
    ax.set_xlabel(r'$\sqrt{t / t_D}$')
    ax.set_ylabel(r'$M(t) / M_\infty$')
    ax.set_xlim(0, 1.75)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=6.5, loc='lower right')
    ax.grid(True)
    panel_label(ax, '(c)')

    plt.tight_layout(pad=0.4)
    savefig(fig, 'fig3_diffusion_profiles')
    plt.close(fig)


# ============================================================
# Fig. 2: static coupling (Section 4.2)
# ============================================================

def fig4_static_coupling():
    print("Figure 4: Static coupling verification...")

    L, b_width = 0.2, 0.01
    E_b = 200e9
    E_inf_val = 1e9
    n = E_inf_val / E_b  # 0.005
    lam, C_s = 0.01, 1.0
    eps_c = lam * C_s
    num_elements = 20
    h_b = 1e-3

    # --- Continuous analytical curves (wide range to show non-monotonic Timoshenko) ---
    m_cont = np.logspace(-3, 2, 500)
    denom_cont = 1 + 4*n*m_cont + 6*n*m_cont**2 + 4*n*m_cont**3 + n**2*m_cont**4
    kn_timo = 6*n*m_cont*(1 + m_cont) / denom_cont
    kn_stoney = 6*n*m_cont

    # Find Timoshenko peak
    i_peak = np.argmax(kn_timo)
    m_peak = m_cont[i_peak]
    kn_peak = kn_timo[i_peak]
    print(f"  Timoshenko peak at m = {m_peak:.2f}, kn = {kn_peak:.4f}")

    # Stoney error (only meaningful where Timoshenko > 0)
    stoney_rel_err = np.abs(kn_stoney - kn_timo) / kn_timo * 100

    # --- FEM discrete points (extended range to cover peak and decay) ---
    m_fem_values = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5,
                    1.0, 2.0, 4.0, 5.0, 8.0, 10.0, 20.0, 50.0]
    kn_fem_list = []
    for m_ratio in m_fem_values:
        h_v = m_ratio * h_b
        mat = Material(E_b=E_b, rho_b=0.0, h_b=h_b, b=b_width,
                       E_inf=E_inf_val, E_1=0.0, tau=1.0, rho_v=0.0, h_v=h_v,
                       lam=lam)
        mesh = BeamMesh(L=L, num_elements=num_elements)
        free = mesh.free_dofs()
        K_g, _ = assemble_global(mesh, mat)
        K_r = K_g[np.ix_(free, free)]
        M_C = lam * mat.E_inf * C_s * mat.S_v
        fC_g = assemble_fC(mesh, M_C)
        fC_r = reduce_vector(fC_g, free)
        d_r = np.linalg.solve(K_r, -fC_r)
        w_fem = abs(d_r[mesh.tip_w_dof_reduced()])
        kappa_fem = 2 * w_fem / L**2
        kn_fem_list.append(kappa_fem * h_b / eps_c)
        print(f"    m={m_ratio:6.3f}  kn_fem={kappa_fem * h_b / eps_c:.6f}")
    m_fem_arr = np.array(m_fem_values)
    kn_fem_arr = np.array(kn_fem_list)

    # --- Find Stoney error thresholds ---
    # Use only the ascending branch (before Timoshenko peak) for the 5%/10% thresholds
    asc = m_cont < m_peak
    idx_5 = np.argmin(np.abs(stoney_rel_err[asc] - 5.0))
    m_5pct = m_cont[asc][idx_5]
    idx_10 = np.argmin(np.abs(stoney_rel_err[asc] - 10.0))
    m_10pct = m_cont[asc][idx_10]
    print(f"  Stoney 5% error at m = {m_5pct:.4f}")
    print(f"  Stoney 10% error at m = {m_10pct:.3f}")

    # --- Plot: single panel, normalized curvature vs m (log-log) ---
    fig, ax = plt.subplots(figsize=(4.3, 3.2))
    ax.plot(m_cont, kn_stoney, color=COLORS[3], linewidth=LW, linestyle='--',
            label='Stoney')
    ax.plot(m_cont, kn_timo, color=COLORS[1], linewidth=LW, label='Timoshenko')
    ax.plot(m_fem_arr, kn_fem_arr, 'o', color=C_FEM, markersize=4,
            markeredgewidth=0.8, zorder=5, label='FEM')
    ax.annotate(f'peak $m \\approx {m_peak:.1f}$',
                xy=(m_peak, kn_peak), xytext=(m_peak * 0.05, kn_peak * 2.2),
                fontsize=7, arrowprops=dict(arrowstyle='->', lw=0.6),
                ha='left')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'$m = h_v / h_b$')
    ax.set_ylabel(r'$\kappa \, h_b / \varepsilon_c$')
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    ax.grid(True)

    plt.tight_layout(pad=0.3)
    savefig(fig, 'fig4_static_coupling')
    plt.close(fig)


# ============================================================
# Fig. 3: transient coupling (Section 4.3)
# ============================================================

def fig5_transient_coupling():
    """Coupled transient verified against Yang (2017) Eq. 77 across a family of
    diffusion-to-relaxation ratios.

    One thin-film coating, six analyte diffusivities spanning tau_0/tau_r from 0.01
    to 10. This single dimensionless group controls the transient shape: it morphs
    continuously from a pronounced overshoot (fast diffusion) to a monotonic rise
    (slow diffusion). The FEM (no thin-film assumption) reproduces Yang's analytical
    transient at every point along the transition.
    """
    print("Figure 5: Transient coupling -- Yang-verification series...")

    # Shared thin-film coating (n*m = 1e-5 -> Yang Eq.77 valid throughout).
    h1, h2 = 1e-6, 500e-6
    E2 = 170e9
    EU, ER = 1.7e9, 0.85e9      # E_U/E_R = 2
    E_inf, E1 = ER, EU - ER
    tau_r = 38.0
    eps_eq = 1.0
    lam = 0.01
    C_s = eps_eq / lam
    L, num_elements, N_z = 0.2, 10, 8

    ratios = [0.01, 0.1, 0.5, 1.0, 3.0, 10.0]

    def run_ratio(r):
        Df = 4 * h1**2 / (np.pi**2 * (r * tau_r))   # tune D so tau_0/tau_r = r
        tau_0 = 4 * h1**2 / (np.pi**2 * Df)
        t_end = 10 * max(tau_0, tau_r)
        # dt fine enough to resolve BOTH the diffusion fill (tau_0) and the
        # relaxation (tau_r); the diffusion cap alone lags at intermediate ratios.
        dt = min(tau_r / 20, tau_0 / 20, h1**2 / (6 * Df))
        kappa_ss = analytical_steady_state(h1, h2, E2, ER, eps_eq)
        t_an = np.linspace(0, t_end, 3000)
        k_an = np.abs(yang_curvature(t_an, h1, h2, E2, EU, ER, tau_r, Df,
                                     eps_eq)) / abs(kappa_ss)
        t_fe, k_fe = run_fem_curvature(
            h_v=h1, h_b=h2, E_b=E2, E_inf=E_inf, E1=E1, tau=tau_r,
            D=Df, lam=lam, C_s=C_s, L=L, num_elements=num_elements,
            N_z=N_z, t_end=t_end, dt=dt)
        k_fe = np.abs(k_fe) / timoshenko_kappa_ss(h1, h2, E2, ER, eps_eq)
        return dict(r=r, t_an=t_an / tau_r, k_an=k_an,
                    t_fe=t_fe / tau_r, k_fe=k_fe, peak=k_an.max())

    runs = [run_ratio(r) for r in ratios]
    colors = seq_colors(len(ratios))

    fig, ax = plt.subplots(figsize=(4.7, 3.5))
    worst = 0.0
    for R, c in zip(runs, colors):
        ax.plot(R['t_an'], R['k_an'], color=c, linewidth=1.3,
                label=r'$%s$' % _fmt_ratio(R['r']), zorder=3)
        # sparse FEM markers (log-spaced) confirming agreement point-by-point
        xm = np.logspace(np.log10(max(R['t_fe'][1], 2e-2)),
                         np.log10(R['t_fe'][-1]), 11)
        ym = np.interp(xm, R['t_fe'], R['k_fe'])
        ax.plot(xm, ym, 'o', color=c, markersize=3.2, markerfacecolor='white',
                markeredgewidth=0.9, zorder=4)
        # honest worst-case error over the visible window
        k_fe_i = np.interp(R['t_an'], R['t_fe'], R['k_fe'])
        vis = R['t_an'] > 0.05
        worst = max(worst, float(np.max(np.abs(k_fe_i - R['k_an'])[vis])))
        print(f"    tau_0/tau_r={R['r']:<5} peak={R['peak']:.3f}")
    print(f"    worst-case |FEM-Yang| over visible window = {worst:.4f} kappa_ss")

    ax.axhline(1.0, color='0.4', linestyle=':', linewidth=0.8, zorder=1)
    ax.set_xscale('log')
    ax.set_xlim(2e-2, 1.2e2)
    ax.set_ylim(0, 2.05)
    ax.set_xlabel(r'$t / \tau_r$')
    ax.set_ylabel(r'$|\kappa| / \kappa_{\mathrm{ss}}$')
    leg = ax.legend(title=r'$\tau_0/\tau_r$', frameon=False, fontsize=7.5,
                    ncol=2, loc='upper right', handlelength=1.4,
                    columnspacing=1.0, labelspacing=0.3)
    leg.get_title().set_fontsize(8)
    ax.grid(True)

    plt.tight_layout(pad=0.3)
    savefig(fig, 'fig5_transient_coupling')
    plt.close(fig)


def _fmt_ratio(r):
    """Compact tau_0/tau_r label."""
    if r < 1:
        return f'{r:.2f}'
    return f'{r:.0f}'


# ============================================================
# Fig. 8: surface boundary conditions (Section 7)
# ============================================================

def fig_bc_overshoot():
    print("Figure 16: BC effect on overshoot response...")

    h1, h2 = 1e-6, 500e-6
    E2 = 170e9
    EU, ER = 0.4e9, 0.2e9
    E_inf = ER
    E1 = EU - ER
    tau_r = 38.0
    Df = 1e-12
    lam, C_s = 0.01, 100.0
    eps_eq = lam * C_s

    L = 0.2
    num_elements = 10
    N_z = 8
    tau_0 = 4 * h1**2 / (np.pi**2 * Df)
    t_end = 10 * max(tau_0, tau_r)
    dt = min(tau_r / 5, h1**2 / (6 * Df))
    num_steps = int(round(t_end / dt))
    rec = max(1, num_steps // 500)

    mat = Material(E_b=E2, rho_b=7800.0, h_b=h2, b=0.01,
                   E_inf=E_inf, E_1=E1, tau=tau_r, rho_v=1000.0, h_v=h1,
                   D=Df, lam=lam)
    kappa_ss = timoshenko_kappa_ss(h1, h2, E2, ER, eps_eq)

    # Dirichlet baseline
    print("  Dirichlet baseline...")
    diff_dir = DiffusionSolver1D(h1, N_z, Df, dt, C_top=C_s)
    t_dir, k_dir = run_coupled_with_diff(diff_dir, mat, L, num_elements,
                                          dt, num_steps, rec)
    k_dir_norm = np.abs(k_dir) / kappa_ss

    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))

    # (a) Robin BC
    ax = axes[0]
    ax.plot(t_dir, k_dir_norm, color='black', linewidth=1.3, linestyle='--',
            alpha=0.9, zorder=10, label='Dirichlet')

    Bi_values = [10, 1, 0.1, 0.03, 0.01]
    cols = seq_colors(len(Bi_values))
    for i, Bi in enumerate(Bi_values):
        k_s = Bi * Df / h1
        print(f"  Robin Bi={Bi}...")
        diff_rob = DiffusionRobinBC(h1, N_z, Df, dt, C_s, k_s)
        t_r, k_r = run_coupled_with_diff(diff_rob, mat, L, num_elements,
                                          dt, num_steps, rec)
        ax.plot(t_r, np.abs(k_r) / kappa_ss, color=cols[i], linewidth=LW,
                label=f'Bi = {Bi:g}')

    ax.axhline(1.0, color='k', linestyle=':', linewidth=0.8, alpha=0.5)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel(r'$|\kappa| / \kappa_{\mathrm{ss}}$')
    ax.legend(frameon=False, fontsize=6, loc='best')
    ax.grid(True)
    panel_label(ax, '(a)')

    # (b) Ramp Dirichlet
    ax = axes[1]
    ax.plot(t_dir, k_dir_norm, color='black', linewidth=1.3, linestyle='--',
            alpha=0.9, zorder=10, label='Dirichlet')

    # Span tau_bc from near-instant up past the relaxation time (tau_r = 38 s),
    # so the overshoot is seen to vanish (near tau_bc ~ 2 tau_r), mirroring the
    # Bi sweep in (a). Normalization is by the analytical steady state, so the
    # slow ramps need not run fully to plateau for the peak to be resolved.
    tau_bc_values = [1, 10, 20, 40, 80]
    # Warm (plasma) series for the ramp panel, distinct from the viridis Robin
    # series in (a), so the two sweeps are not read as a shared scale.
    cols = plt.cm.plasma(np.linspace(0.1, 0.78, len(tau_bc_values)))
    for i, tau_bc in enumerate(tau_bc_values):
        print(f"  Ramp tau_bc={tau_bc}...")
        diff_ramp = DiffusionRampDirichletBC(h1, N_z, Df, dt, C_s, tau_bc)
        t_rr, k_rr = run_coupled_with_diff(diff_ramp, mat, L, num_elements,
                                             dt, num_steps, rec)
        ax.plot(t_rr, np.abs(k_rr) / kappa_ss, color=cols[i], linewidth=LW,
                label=fr'$\tau_{{\mathrm{{bc}}}} = {tau_bc}$ s')

    ax.axhline(1.0, color='k', linestyle=':', linewidth=0.8, alpha=0.5)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel(r'$|\kappa| / \kappa_{\mathrm{ss}}$')
    ax.legend(frameon=False, fontsize=6, loc='best')
    ax.grid(True)
    panel_label(ax, '(b)')

    plt.tight_layout(pad=0.3)
    savefig(fig, 'fig16_bc_overshoot')
    plt.close(fig)


# ============================================================
# Fig. 1: FEM mesh schematic (Section 3.1)
# ============================================================

def fig_mesh_schematic():
    print("Figure: FEM mesh schematic...")
    from matplotlib.patches import Rectangle, Arc

    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5),
                             gridspec_kw={'width_ratios': [2.2, 1]})

    # Shared geometry (consistent z-scale between panels)
    h_b = 2.5
    h_v = 1.0

    # --- Panel (a): front view (side view of cantilever) ---
    ax = axes[0]
    ax.set_aspect('equal')

    n_elem = 5
    L = 10.0
    Le = L / n_elem
    nodes_x = np.linspace(0, L, n_elem + 1)

    # Substrate (bottom layer)
    sub = Rectangle((0, 0), L, h_b, linewidth=0.8,
                     edgecolor='black', facecolor=COLORS[0], alpha=0.15)
    ax.add_patch(sub)
    # Coating (top layer)
    coat = Rectangle((0, h_b), L, h_v, linewidth=0.8,
                      edgecolor='black', facecolor=COLORS[1], alpha=0.2)
    ax.add_patch(coat)

    # Element boundaries (vertical dashed lines)
    for x in nodes_x[1:-1]:
        ax.plot([x, x], [0, h_b + h_v], color='gray', linewidth=0.5,
                linestyle='--', alpha=0.6)

    # Nodes on neutral axis
    for i, x in enumerate(nodes_x):
        ax.plot(x, h_b / 2, 'ko', markersize=5, zorder=5)

    # DOF arrows at a representative node (node 2)
    nd = 2
    xn = nodes_x[nd]
    yn = h_b / 2
    # w arrow (downward = positive deflection direction)
    ax.annotate('', xy=(xn, yn - 1.2), xytext=(xn, yn - 0.25),
                arrowprops=dict(arrowstyle='->', color=COLORS[0], lw=1.5))
    ax.text(xn + 0.2, yn - 1.0, r'$w_i$', fontsize=7, color=COLORS[0],
            va='center')
    # theta arrow (clockwise arc with arrowhead at end)
    theta_start = 60  # arc start angle (degrees)
    theta_end = -60   # arc end angle
    arc = Arc((xn, yn), 1.4, 1.4, angle=0,
              theta1=theta_end, theta2=theta_start,
              color=COLORS[3], linewidth=1.2)
    ax.add_patch(arc)
    # arrowhead: short arrow along the arc at the CW end (theta_end)
    r_arc = 0.7
    a_end = np.radians(theta_end)
    a_before = np.radians(theta_end + 8)  # slightly before end in CW direction
    ax.annotate('',
                xy=(xn + r_arc * np.cos(a_end), yn + r_arc * np.sin(a_end)),
                xytext=(xn + r_arc * np.cos(a_before), yn + r_arc * np.sin(a_before)),
                arrowprops=dict(arrowstyle='->', color=COLORS[3], lw=1.2))
    ax.text(xn + 0.85, yn - 0.7, r'$\theta_i$', fontsize=7, color=COLORS[3],
            va='center')

    # Element labels
    for ie in range(n_elem):
        xc = (nodes_x[ie] + nodes_x[ie + 1]) / 2
        ax.text(xc, h_b * 0.5, f'$e_{ie+1}$', fontsize=5.5, ha='center',
                va='center', color='gray')

    # Gauss point markers (2 per element)
    xi_gp = [-1 / np.sqrt(3), 1 / np.sqrt(3)]
    for ie in range(n_elem):
        for xi in xi_gp:
            xg = (nodes_x[ie] + nodes_x[ie + 1]) / 2 + xi * Le / 2
            ax.plot(xg, h_b + h_v / 2, 'x', color=COLORS[3],
                    markersize=4, markeredgewidth=0.9, zorder=5)

    # Fixed end hatching
    hatch_w = 0.5
    hatch_rect = Rectangle((-hatch_w, -0.2), hatch_w, h_b + h_v + 0.4,
                            linewidth=0.8, edgecolor='black', facecolor='lightgray',
                            hatch='///')
    ax.add_patch(hatch_rect)
    ax.plot([0, 0], [-0.2, h_b + h_v + 0.2], 'k-', linewidth=1.2)

    # Layer labels
    ax.text(L / 2, h_b * 0.82, 'Substrate ($E_2$)',
            fontsize=6, ha='center', va='center', style='italic')
    ax.text(L / 2, h_b + h_v + 0.2, 'Coating ($E_R$, $E_U$, $\\tau_r$, $D$)',
            fontsize=6, ha='center', va='bottom', style='italic')

    # Dimension annotations
    xdim = L + 0.6
    ax.annotate('', xy=(xdim, 0), xytext=(xdim, h_b),
                arrowprops=dict(arrowstyle='<->', color='black', lw=0.8))
    ax.text(xdim + 0.25, h_b / 2, '$h_2$', fontsize=7, va='center')
    ax.annotate('', xy=(xdim, h_b), xytext=(xdim, h_b + h_v),
                arrowprops=dict(arrowstyle='<->', color='black', lw=0.8))
    ax.text(xdim + 0.25, h_b + h_v / 2, '$h_1$', fontsize=7, va='center')
    ax.annotate('', xy=(0, -0.8), xytext=(L, -0.8),
                arrowprops=dict(arrowstyle='<->', color='black', lw=0.8))
    ax.text(L / 2, -1.1, '$L$', fontsize=7, ha='center', va='top')

    # Legend
    ax.plot([], [], 'x', color=COLORS[3], markersize=4, markeredgewidth=0.9,
            label='Gauss points')
    ax.plot([], [], 'ko', markersize=5, label='Beam nodes')
    ax.legend(frameon=False, fontsize=5.5, loc='upper right',
              handletextpad=0.3, borderpad=0.2)

    # Top surface BC
    ax.annotate(r'$C = C_s$', xy=(L * 0.82, h_b + h_v),
                xytext=(L * 0.82, h_b + h_v + 0.7),
                fontsize=6, ha='center', va='bottom', color=COLORS[1],
                arrowprops=dict(arrowstyle='->', color=COLORS[1], lw=0.8))

    yl = (-1.5, h_b + h_v + 1.3)
    xl_a = (-0.9, L + 1.8)
    ax.set_xlim(*xl_a)
    ax.set_ylim(*yl)
    ax.axis('off')
    panel_label(ax, '(a)', x=-0.03, y=1.02)

    # --- Panel (b): cross-section view (end view) ---
    ax = axes[1]
    ax.set_aspect('equal')

    N_z = 8
    b_vis = 3.0  # visual beam width

    # Substrate block
    sub2 = Rectangle((-b_vis / 2, 0), b_vis, h_b, linewidth=0.8,
                      edgecolor='black', facecolor=COLORS[0], alpha=0.15)
    ax.add_patch(sub2)
    ax.text(0, h_b / 2, 'Substrate', fontsize=6, ha='center',
            va='center', style='italic', color='gray')

    # Coating with diffusion element boundaries
    z_nodes_vis = np.linspace(h_b, h_b + h_v, N_z + 1)
    for ie in range(N_z):
        c_alpha = 0.12 + 0.10 * (ie / N_z)
        elem = Rectangle((-b_vis / 2, z_nodes_vis[ie]), b_vis,
                          z_nodes_vis[ie + 1] - z_nodes_vis[ie],
                          linewidth=0.4, edgecolor='black',
                          facecolor=COLORS[1], alpha=c_alpha)
        ax.add_patch(elem)

    # Diffusion nodes (centered column)
    for iz, z in enumerate(z_nodes_vis):
        ax.plot(0, z, 's', color=COLORS[1], markersize=4, zorder=5,
                markeredgecolor='black', markeredgewidth=0.4)

    # Node labels
    ax.text(0.35, z_nodes_vis[0], '$C_0$', fontsize=5.5, va='center')
    ax.text(0.35, z_nodes_vis[N_z // 2], f'$C_{{{N_z // 2}}}$', fontsize=5.5,
            va='center')
    ax.text(0.35, z_nodes_vis[-1], f'$C_{{N_z}} = C_s$', fontsize=5.5,
            va='center')

    # Neumann BC at bottom of coating
    ax.annotate(r'$\partial C / \partial z = 0$',
                xy=(0, z_nodes_vis[0]),
                xytext=(0, z_nodes_vis[0] - 0.7),
                fontsize=5.5, ha='center', va='top', color='gray',
                arrowprops=dict(arrowstyle='->', color='gray', lw=0.6))

    # Dirichlet BC at top
    ax.annotate(r'$C = C_s$',
                xy=(0, z_nodes_vis[-1]),
                xytext=(0, z_nodes_vis[-1] + 0.6),
                fontsize=6, ha='center', va='bottom', color=COLORS[1],
                arrowprops=dict(arrowstyle='->', color=COLORS[1], lw=0.8))

    # N_z dimension
    xd = b_vis / 2 + 0.4
    ax.annotate('', xy=(xd, z_nodes_vis[0]), xytext=(xd, z_nodes_vis[-1]),
                arrowprops=dict(arrowstyle='<->', color='black', lw=0.8))
    ax.text(xd + 0.2, (z_nodes_vis[0] + z_nodes_vis[-1]) / 2,
            f'$N_z$', fontsize=6, va='center')

    # b dimension
    ax.annotate('', xy=(-b_vis / 2, -0.5), xytext=(b_vis / 2, -0.5),
                arrowprops=dict(arrowstyle='<->', color='black', lw=0.8))
    ax.text(0, -0.75, '$b$', fontsize=7, ha='center', va='top')

    # z-axis arrow: diffusion coordinate, z=0 at the interface (bottom),
    # increasing UP to z=h_v at the free surface (matches the solver convention,
    # node 0 = interface/Neumann, node N_z = surface/Dirichlet).
    zx = -b_vis / 2 - 0.6
    z0_vis, zt_vis = z_nodes_vis[0], z_nodes_vis[-1]
    ax.annotate('', xy=(zx, zt_vis), xytext=(zx, z0_vis),
                arrowprops=dict(arrowstyle='->', color='black', lw=0.6))
    ax.text(zx - 0.25, (z0_vis + zt_vis) / 2, '$z$', fontsize=7,
            ha='center', va='center', rotation=90)

    # Legend
    ax.plot([], [], 's', color=COLORS[1], markersize=4,
            markeredgecolor='black', markeredgewidth=0.4,
            label='Diffusion nodes')
    ax.legend(frameon=False, fontsize=5.5, loc='upper right',
              handletextpad=0.3, borderpad=0.2)

    # Match x range ratio to width_ratios so z-scale is identical to panel (a)
    x_range_a = xl_a[1] - xl_a[0]
    x_range_b = x_range_a / 2.2  # width_ratios = [2.2, 1]
    ax.set_xlim(-x_range_b / 2, x_range_b / 2)
    ax.set_ylim(*yl)
    ax.axis('off')
    panel_label(ax, '(b)', x=-0.08, y=1.02)

    plt.tight_layout(pad=0.5)
    savefig(fig, 'fig_mesh_schematic')
    plt.close(fig)


# ============================================================
# Figs. 5 and 6: thickness dependence (Section 5)
# ============================================================

def fig18_thickness_crossover():
    print("Figure 18: thin-to-thick crossover...")
    h2, E2, ER, EU = 3e-6, 170e9, 0.85e9, 1.70e9
    E1 = EU - ER
    tau_r = 10.0
    D = 1e-12
    lam = 0.01
    eps_eq = 1.0
    C_s = eps_eq / lam
    L, ne, Nz = 0.2, 10, 8
    C_STAT = '#c0392b'
    C_OS = '#2c3e50'

    h1_list = np.geomspace(0.6e-6, 30e-6, 16)
    ms, kss_n, osr = [], [], []
    for h1 in h1_list:
        tau0 = 4 * h1**2 / (np.pi**2 * D)
        t_end = 10 * max(tau0, tau_r)
        # 10x finer than min(tau_r/5, h1^2/6D): the overshoot ratio is converged
        # to < 0.003 here (the coarse step underestimated it by up to 0.03).
        dt = 0.1 * min(tau_r / 5, h1**2 / (6 * D))
        t, k = run_fem_curvature(h_v=h1, h_b=h2, E_b=E2, E_inf=ER, E1=E1, tau=tau_r,
                                 D=D, lam=lam, C_s=C_s, L=L, num_elements=ne, N_z=Nz,
                                 t_end=t_end, dt=dt)
        ka = np.abs(k)
        ms.append(h1 / h2)
        kss_n.append(ka[-1] * h2 / eps_eq)
        osr.append(ka.max() / ka[-1])
    ms, kss_n, osr = np.array(ms), np.array(kss_n), np.array(osr)

    mm = np.geomspace(ms.min(), ms.max(), 400)
    kt = np.array([timoshenko_kappa_ss(m * h2, h2, E2, ER, eps_eq) * h2 / eps_eq
                   for m in mm])
    # Yang zeroth-order steady state (Eq. 77 limit): it neglects the coating's
    # own bending stiffness, so it follows the full Timoshenko result for thin
    # coatings but diverges as the coating thickens. This departure is the static
    # signature of the zeroth-order breakdown the FEM avoids.
    k_yang_ss = np.array([np.abs(analytical_steady_state(m * h2, h2, E2, ER,
                          eps_eq)) * h2 / eps_eq for m in mm])
    # Yang zeroth-order overshoot ratio across thickness, Eq. 77 evaluated on a
    # smooth m-grid (outside its thin-film validity at large m on purpose).
    mo = np.geomspace(ms.min(), ms.max(), 40)
    osr_yang = []
    for m in mo:
        h1 = m * h2
        tau0 = 4 * h1**2 / (np.pi**2 * D)
        t_an = np.linspace(0, 10 * max(tau0, tau_r), 6000)
        k_an = np.abs(yang_curvature(t_an, h1, h2, E2, EU, ER, tau_r, D, eps_eq))
        osr_yang.append(k_an.max() / abs(analytical_steady_state(h1, h2, E2, ER,
                                                                 eps_eq)))
    osr_yang = np.array(osr_yang)
    m_stat = mm[np.argmax(kt)]
    C_YANG = '#2980b9'
    thr = 1.02
    i = np.where(osr < thr)[0][0]
    m_os = np.exp(np.log(ms[i-1]) + (thr - osr[i-1]) *
                  (np.log(ms[i]) - np.log(ms[i-1])) / (osr[i] - osr[i-1]))

    fig, (axa, axb) = plt.subplots(2, 1, figsize=(4.0, 4.6), sharex=True,
                                   gridspec_kw={'hspace': 0.12})

    def span(ax):
        ax.axvspan(m_os, m_stat, color='0.85', alpha=0.5, zorder=0)
        ax.axvline(m_os, color=C_OS, ls=':', lw=0.9)
        ax.axvline(m_stat, color=C_STAT, ls=':', lw=0.9)

    span(axa)
    axa.plot(mm, kt, '-', color=C_STAT, lw=LW, label='Timoshenko')
    axa.plot(mm, k_yang_ss, '--', color=C_YANG, lw=LW, label='Yang, Eq. (77)')
    axa.plot(ms, kss_n, 'o', color=C_FEM, ms=4, mfc='white', mew=1.0, label='FEM')
    axa.set_ylim(0, 1.35 * kt.max())
    axa.set_ylabel(r'Static signal  $\kappa_\mathrm{ss}\,h_2/\varepsilon_c$')
    axa.legend(frameon=False, fontsize=7, loc='upper left')
    # The red dotted line already marks the optimum; a text label (no arrow)
    # in the open lower-right corner avoids crowding the peak.
    axa.text(0.97, 0.06, f'static optimum\n$m_\\mathrm{{opt}}\\approx{m_stat:.1f}$',
             transform=axa.transAxes, ha='right', va='bottom', fontsize=7,
             color=C_STAT)
    panel_label(axa, '(a)')

    span(axb)
    axb.plot(mo, osr_yang, '--', color=C_YANG, lw=LW, label='Yang, Eq. (77)')
    axb.plot(ms, osr, 's', color=C_OS, ms=4, mfc='white', mew=1.0, label='FEM')
    axb.axhline(1.0, color='k', ls=':', lw=0.6, alpha=0.5)
    axb.legend(frameon=False, fontsize=7, loc='upper right')
    axb.set_ylim(0.95, max(2.08, 1.05 * max(osr.max(), osr_yang.max())))
    axb.set_xscale('log')
    axb.set_xlabel(r'Thickness ratio $m=h_1/h_2$')
    axb.set_ylabel(r'Overshoot ratio  $\kappa_\mathrm{peak}/\kappa_\mathrm{ss}$')
    axb.annotate(f'overshoot\nthreshold\n$m_\\mathrm{{os}}\\approx{m_os:.0f}$', xy=(m_os, 1.0),
                 xytext=(m_os * 2.4, 1.32), fontsize=7, color=C_OS,
                 arrowprops=dict(arrowstyle='->', lw=0.7, color=C_OS))
    axb.text(0.52, 0.60, 'trade-off\nband', transform=axb.transAxes, fontsize=6.5,
             color='0.35', ha='center', va='center')
    panel_label(axb, '(b)')

    fig.tight_layout()
    savefig(fig, 'fig18_thickness_crossover')
    plt.close(fig)


def fig19_transient_shape():
    """Full-transient comparison of FEM and Yang's zeroth-order solution across
    the Fig. 18 thickness sweep. Each curve is normalized by its OWN steady state,
    so the static stiffness bias of Fig. 18a drops out and only the difference in
    the time course remains. (a) largest and RMS deviation versus m, (b) and (c)
    time traces for a thin coating and for one inside the trade-off band."""
    print("Figure 19: transient shape, FEM vs zeroth-order...")
    h2, E2, ER, EU = 3e-6, 170e9, 0.85e9, 1.70e9
    tau_r, D, lam, eps_eq = 10.0, 1e-12, 0.01, 1.0
    C_s = eps_eq / lam
    C_YANG = '#2980b9'
    C_STAT = '#c0392b'

    def pair(h1):
        tau0 = 4 * h1**2 / (np.pi**2 * D)
        t, k = run_fem_curvature(h_v=h1, h_b=h2, E_b=E2, E_inf=ER, E1=EU - ER,
                                 tau=tau_r, D=D, lam=lam, C_s=C_s, L=0.2,
                                 num_elements=10, N_z=8,
                                 t_end=10 * max(tau0, tau_r),
                                 dt=0.1 * min(tau_r / 5, h1**2 / (6 * D)))
        kf = np.abs(k)
        ky = np.abs(yang_curvature(t, h1, h2, E2, EU, ER, tau_r, D, eps_eq))
        ky /= abs(analytical_steady_state(h1, h2, E2, ER, eps_eq))
        w = t > 0
        return t[w] / tau_r, kf[w] / kf[-1], ky[w]

    h1_list = np.geomspace(0.6e-6, 30e-6, 16)
    ms, dmax, drms, osr = [], [], [], []
    for h1 in h1_list:
        t, kf, ky = pair(h1)
        d = np.abs(ky - kf)
        ms.append(h1 / h2)
        dmax.append(d.max())
        drms.append(np.sqrt(np.mean(d**2)))
        osr.append(kf.max())
        print(f"    m={h1/h2:6.3f}  max={d.max():.4f}  rms={drms[-1]:.4f}")
    ms, dmax, drms, osr = map(np.array, (ms, dmax, drms, osr))
    # trade-off band, same definitions as Fig. 18
    mm = np.geomspace(ms.min(), ms.max(), 400)
    m_opt = mm[np.argmax([timoshenko_kappa_ss(m * h2, h2, E2, ER, eps_eq)
                          for m in mm])]
    thr = 1.02
    i = np.where(osr < thr)[0][0]
    m_os = np.exp(np.log(ms[i-1]) + (thr - osr[i-1]) *
                  (np.log(ms[i]) - np.log(ms[i-1])) / (osr[i] - osr[i-1]))
    print(f"    m_os={m_os:.3f}  m_opt={m_opt:.3f}")

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.35),
                            gridspec_kw={'width_ratios': [1.1, 1, 1],
                                         'wspace': 0.38})
    ax = axs[0]
    ax.axvspan(m_os, m_opt, color='0.85', alpha=0.5, zorder=0)
    ax.axvline(m_os, color=C_FEM, ls=':', lw=0.9)
    ax.axvline(m_opt, color=C_STAT, ls=':', lw=0.9)
    ax.plot(ms, dmax, 'o-', color=C_FEM, ms=3.5, mfc='white', mew=0.9, lw=1.0,
            label='largest')
    ax.plot(ms, drms, 's-', color='0.5', ms=3.2, mfc='white', mew=0.9, lw=1.0,
            label='RMS')
    ax.set_xscale('log')
    ax.set_ylim(0, 1.35 * dmax.max())
    ax.set_xlabel(r'Thickness ratio $m=h_1/h_2$')
    ax.set_ylabel(r'Deviation  $|\Delta(\kappa/\kappa_\mathrm{ss})|$')
    ax.legend(loc='upper left', fontsize=6.5)
    panel_label(ax, '(a)', x=-0.2)

    for ax, m, lab in [(axs[1], 0.5, '(b)'), (axs[2], 3.0, '(c)')]:
        t, kf, ky = pair(m * h2)
        # mark this case on the deviation curve of panel (a)
        dm = np.abs(ky - kf).max()
        axs[0].plot(m, dm, 'o', color=C_FEM, ms=4.5, zorder=5)
        axs[0].annotate(lab.strip('()'), xy=(m, dm), xytext=(0, 6),
                        textcoords='offset points', ha='center', va='bottom',
                        fontsize=8, fontweight='bold', color=C_FEM)
        ax.plot(t, ky, '--', color=C_YANG, lw=LW, label='Yang, Eq. (77)', zorder=3)
        ax.plot(t, kf, '-', color=C_FEM, lw=LW, label='FEM', zorder=2)
        ax.axhline(1.0, color='0.4', ls=':', lw=0.8, zorder=1)
        ax.set_xscale('log')
        ax.set_xlim(1e-2, t[-1])
        ax.set_ylim(0, 1.15 * max(kf.max(), ky.max()))
        ax.set_xlabel(r'$t/\tau_r$')
        ax.text(0.95, 0.06, f'$m = {m:g}$', transform=ax.transAxes, ha='right',
                va='bottom', fontsize=8)
        panel_label(ax, lab, x=-0.24)
    axs[1].set_ylabel(r'$|\kappa|/\kappa_\mathrm{ss}$')
    axs[1].legend(loc='upper left', fontsize=6.5)

    fig.tight_layout()
    savefig(fig, 'fig19_transient_shape')
    plt.close(fig)


if __name__ == '__main__':
    print("Figures of the paper from the beam FE model -> figures/output/\n")
    fig_mesh_schematic()          # Fig. 1
    fig4_static_coupling()        # Fig. 2
    fig5_transient_coupling()     # Fig. 3
    fig18_thickness_crossover()   # Fig. 5
    fig19_transient_shape()       # Fig. 6
    fig_bc_overshoot()            # Fig. 8
    fig1_natural_freq()           # Fig. A.9
    fig2_sls_creep()              # Fig. A.10
    fig3_diffusion_profiles()     # Fig. A.11
    print("\nFigs. 4, 7 and C.12: run fig_comsol_xcheck.py, fig_overshoot_map.py, fig_static_dynamic.py")

"""Fig. C.12: static versus dynamic behavior of the coated cantilever (Appendix C).

(a) First bending resonance f1 of the bilayer relative to the bare substrate versus m = h1/h2.
    At kHz frequencies the coating responds with its unrelaxed modulus E_U (omega*tau_r >> 1).
    Analytical composite Euler-Bernoulli value (lines) checked against the FE eigenvalues
    (markers) of the same beam code used throughout the paper. Also shown: the static steady-
    state signal (Timoshenko, relaxed E_R) normalized to its maximum, for comparison.
(b) Transient of the two read-outs for one coating (m = 0.5, Fig. 4 set): static curvature
    (stress-driven, FE) versus the mass-loading frequency shift, which follows the uptake
    M(t)/M_inf (no stress relaxation enters at first order), so it has no overshoot.
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paper_figures import DATA, C_FEM, C_REF, LW, savefig, timoshenko_kappa_ss  # noqa: E402
from mesh import BeamMesh                                                   # noqa: E402
from material import Material                                               # noqa: E402
from assembly import assemble_global, reduce_system                         # noqa: E402

h2, E2, rho2 = 3e-6, 170e9, 2330.0
ER, EU, rho1 = 0.85e9, 1.7e9, 1000.0
Lb, b = 500e-6, 100e-6
BETA1 = 1.875104


def composite(m, E1):
    h1 = m * h2
    zs, zc = h2 / 2, h2 + h1 / 2
    zn = (E2 * h2 * zs + E1 * h1 * zc) / (E2 * h2 + E1 * h1)
    EI = b * (E2 * (h2**3 / 12 + h2 * (zs - zn)**2) + E1 * (h1**3 / 12 + h1 * (zc - zn)**2))
    mu = b * (rho2 * h2 + rho1 * h1)
    return BETA1**2 / (2 * np.pi * Lb**2) * np.sqrt(EI / mu)


def fe_f1(m, E1):
    mat = Material(E_b=E2, rho_b=rho2, h_b=h2, b=b, E_inf=E1, E_1=0.0, tau=1.0,
                   rho_v=rho1, h_v=m * h2)
    mesh = BeamMesh(L=Lb, num_elements=20)
    K, M = assemble_global(mesh, mat)
    Kr, Mr = reduce_system(K, M, mesh.free_dofs())
    lam = eigh(Kr, Mr, eigvals_only=True, subset_by_index=[0, 0])[0]
    return np.sqrt(lam) / (2 * np.pi)


f0 = composite(0.0, EU)
mm = np.geomspace(0.05, 10, 200)
fU = np.array([composite(m, EU) for m in mm]) / f0
fmass = np.array([composite(m, 0.0) for m in mm]) / f0            # mass only, no coating stiffness
mfe = np.array([0.1, 0.3, 1.0, 3.0, 10.0])
ffe = np.array([fe_f1(m, EU) for m in mfe]) / fe_f1(1e-9, EU)
for m, a, f in zip(mfe, [composite(x, EU) / f0 for x in mfe], ffe):
    print(f'm={m:5.2f}  f1/f1,bare analytic={a:.4f}  FE={f:.4f}  ({(f/a-1)*100:+.3f}%)')
kss = np.array([timoshenko_kappa_ss(m * h2, h2, E2, ER, 1.0) for m in mm])
print(f'bare f1 = {f0/1e3:.2f} kHz (L={Lb*1e6:.0f} um, h2={h2*1e6:.0f} um)')

fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={'wspace': 0.35})
axa.plot(mm, fU, '-', color=C_FEM, lw=LW, label=r'$f_1/f_{1,0}$, coating $E_U$')
axa.plot(mm, fmass, '--', color='0.5', lw=1.0, label=r'$f_1/f_{1,0}$, mass only')
axa.plot(mfe, ffe, 'o', color=C_FEM, ms=4, mfc='white', mew=1.0, label='FE eigenvalue')
axa.plot(mm, kss / kss.max(), '-', color=C_REF, lw=1.2, label=r'static $\kappa_\mathrm{ss}$ (norm.)')
axa.set_xscale('log')
axa.set_ylim(0, 3.1)
axa.set_xlabel(r'Thickness ratio $m=h_1/h_2$')
axa.set_ylabel('Normalized value')
axa.legend(loc="upper left", fontsize=6.5)
axa.text(-0.2, 1.06, '(a)', transform=axa.transAxes, fontsize=10, fontweight='bold',
         va='top', ha='right')

# (b) m = 0.5: static curvature (beam FE, saved for the COMSOL check) vs uptake
a = np.loadtxt(os.path.join(DATA, 'beam_m0p5.csv'), delimiter=',', skiprows=1)
t, k = a[1:, 0], a[1:, 1]
h1, D, tau_r = 0.5 * h2, 1e-12, 10.0
n = np.arange(400)[:, None]
up = 1 - (8 / ((2 * n + 1)**2 * np.pi**2) *
          np.exp(-D * ((2 * n + 1) * np.pi / (2 * h1))**2 * t[None, :])).sum(0)
axb.plot(t / tau_r, k / k[-1], '-', color=C_FEM, lw=LW, label=r'static: $|\kappa|/\kappa_\mathrm{ss}$')
axb.plot(t / tau_r, up, '--', color='#2980b9', lw=LW,
         label=r'dynamic: $\Delta f/\Delta f_\mathrm{ss}$')
axb.axhline(1.0, color='0.4', ls=':', lw=0.8)
axb.set_xscale('log')
axb.set_xlim(2e-3, t[-1] / tau_r)
axb.set_ylim(0, 1.95)
axb.set_xlabel(r'$t/\tau_r$')
axb.set_ylabel('Normalized signal')
axb.legend(loc="upper left", fontsize=6.5)
axb.text(0.95, 0.06, '$m = 0.5$', transform=axb.transAxes, ha='right', va='bottom', fontsize=8)
axb.text(-0.2, 1.06, '(b)', transform=axb.transAxes, fontsize=10, fontweight='bold',
         va='top', ha='right')
fig.tight_layout()
savefig(fig, 'fig22_static_dynamic')

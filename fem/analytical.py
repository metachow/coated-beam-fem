"""Analytical reference solutions and the FEM curvature driver used by the figure scripts.

- yang_curvature: zeroth-order transient of Yang (2017), Int. J. Mech. Sci. 131-132, 137-145,
  Eq. (77), evaluated in closed form (thin-coating benchmark, Sections 2.3 and 4.3 of the paper).
- analytical_steady_state: its thin-film steady state.
- timoshenko_kappa_ss: full Timoshenko bilayer steady-state curvature (Section 4.2).
- run_fem_curvature: runs the coupled beam FE model and returns the curvature history.
"""

import numpy as np

from mesh import BeamMesh
from material import Material
from assembly import assemble_global, assemble_Kq, reduce_system
from time_integrator import CoupledSolver


def analytical_steady_state(h1, h2, E2, ER, lam_Hs_Cg):
    """Thin-film (Stoney-type) steady-state curvature, the t -> inf limit of yang_curvature()."""
    eps_eq = lam_Hs_Cg
    sigma0_ss = ER * eps_eq
    sigma1_ss = ER * eps_eq
    return -6 / (E2 * h2**3) * (h1 * h2 * sigma0_ss + h1**2 * sigma1_ss)


def yang_curvature(t, h1, h2, E2, EU, ER, tau_r, Df, lam_Hs_Cg, N_terms=200):
    """Direct evaluation of Yang (2017) Eq. (77), the zeroth-order integral
    solution for diffusion-induced bending of a viscoelastic beam.

    All integrals in Eq. (77) are evaluated in closed form: the through-thickness
    concentration moments are exact moments of the Fickian Fourier series, and the
    hereditary (viscoelastic) convolution is the elementary integral of a sum of
    exponentials (resonance-safe). Precision is controlled solely by the Fourier
    truncation N_terms.

    Symbol map (this text -> Yang): E_R=Y1, E_U=Y1+Y2, tau_r=eta/Y2, lambda=Omega/3.
    """
    eps_eq = lam_Hs_Cg
    Y1 = ER
    Y2 = EU - ER
    eta = tau_r * Y2                      # tau_r = eta / Y2
    Omega_Cs = 3.0 * eps_eq              # Omega/3 = lambda, so Omega*C_s = 3*eps_eq
    C_s = 1.0                             # absolute scale cancels in Omega*C_s
    t = np.asarray(t, dtype=float)

    lam_n = np.array([(2*n+1)*np.pi/(2*h1) for n in range(N_terms)])
    tau_n = 1.0 / (Df * lam_n**2)
    A_n = np.array([4*(-1)**n/((2*n+1)*np.pi) for n in range(N_terms)])
    # exact film moments of each Fourier mode cos(lam_n z), z in [0, h1]
    I_n = np.array([h1*(-1)**n/lam_n[n] - 1.0/lam_n[n]**2 for n in range(N_terms)])
    J_n = np.array([(-1)**n/(h1*lam_n[n]) for n in range(N_terms)])
    D_n = A_n * (I_n + (h1*h2/2.0)*J_n)  # coeff of C_s e^{-t/tau_n} in M(t)

    M_ss = C_s * h1 * (h1 + h2) / 2.0
    E_tn = np.exp(-np.outer(t, 1.0/tau_n))
    M = M_ss - C_s * (E_tn @ D_n)

    e_tr = np.exp(-t / tau_r)
    Rn = np.zeros((len(t), N_terms))
    for n in range(N_terms):
        d = 1.0/tau_r - 1.0/tau_n[n]
        if abs(d) < 1e-12:               # resonance tau_n == tau_r
            Rn[:, n] = t * e_tr
        else:
            Rn[:, n] = (np.exp(-t/tau_n[n]) - e_tr) / d
    Conv = M_ss * tau_r * (1 - e_tr) - C_s * (Rn @ D_n)

    return -(4.0 * (Omega_Cs / C_s) / (E2 * h2**3)) * ((Y1 + Y2) * M
                                                        - (Y2**2 / eta) * Conv)


def run_fem_curvature(h_v, h_b, E_b, E_inf, E1, tau, D, lam, C_s,
                      L, num_elements, N_z, t_end, dt):
    """Run coupled FEM and return (t_array, curvature_array)."""
    mat = Material(E_b=E_b, rho_b=7800.0, h_b=h_b, b=0.01,
                   E_inf=E_inf, E_1=E1, tau=tau, rho_v=1000.0, h_v=h_v,
                   D=D, lam=lam)
    mesh = BeamMesh(L=L, num_elements=num_elements)
    free = mesh.free_dofs()

    K_g, M_g = assemble_global(mesh, mat)
    alpha_sls = np.exp(-dt / tau)
    gamma_q = E1 * tau * (1 - alpha_sls) / dt
    Kq_g = assemble_Kq(mesh, gamma_q * mat.I_v)
    K_total_g = K_g + Kq_g
    K_total_r, M_r = reduce_system(K_total_g, M_g, free)
    M_r_zero = np.zeros_like(M_r)

    solver = CoupledSolver(M_r_zero, K_total_r, dt, mesh, mat, free,
                           N_z, C_top=C_s)

    n_free = len(free)
    d_r = np.zeros(n_free)
    v_r = np.zeros(n_free)
    a_r = np.zeros(n_free)
    f_ext_r = np.zeros(n_free)
    tip_dof = mesh.tip_w_dof_reduced()

    num_steps = int(round(t_end / dt))
    rec = max(1, num_steps // 1000)

    t_hist = [0.0]
    w_hist = [0.0]

    for step in range(num_steps):
        d_r, v_r, a_r = solver.step(d_r, v_r, a_r, f_ext_r)
        if (step + 1) % rec == 0:
            t_hist.append((step + 1) * dt)
            w_hist.append(d_r[tip_dof])

    t_arr = np.array(t_hist)
    w_arr = np.array(w_hist)
    kappa_arr = 2 * w_arr / L**2
    return t_arr, kappa_arr


def timoshenko_kappa_ss(h1, h2, E2, ER, eps_eq):
    """Full Timoshenko bilayer steady-state curvature."""
    m = h1 / h2
    n = ER / E2
    denom = 1 + 4*n*m + 6*n*m**2 + 4*n*m**3 + n**2*m**4
    return 6*n*m*(1+m) / denom * eps_eq / h2

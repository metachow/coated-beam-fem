"""Newmark time integration: elastic, standard linear solid, and the staggered diffusion-viscoelastic coupled solver (Algorithm 1)."""
import numpy as np
from scipy.linalg import lu_factor, lu_solve


class NewmarkSolver:
    def __init__(self, M, K, dt, beta=0.25, gamma=0.5):
        self.M = M
        self.K = K
        self.dt = dt
        self.beta = beta
        self.gamma = gamma
        self.K_eff_lu = lu_factor(M + beta * dt**2 * K)

    def initial_acceleration(self, d0, f0):
        return np.linalg.solve(self.M, f0 - self.K @ d0)

    def step(self, d, v, a, f_ext):
        dt = self.dt
        beta, gamma = self.beta, self.gamma

        d_pred = d + dt * v + dt**2 * (0.5 - beta) * a
        a_new = lu_solve(self.K_eff_lu, f_ext - self.K @ d_pred)

        d_new = d_pred + beta * dt**2 * a_new
        v_new = v + dt * ((1 - gamma) * a + gamma * a_new)

        return d_new, v_new, a_new


class SLSNewmarkSolver:
    """Newmark solver with SLS viscoelastic internal variable tracking.

    Tracks M_q (integrated moment from q) and kappa at each Gauss point.
    At each step: compute history force -> Newmark solve -> update q state.
    """

    def __init__(self, M_r, K_total_r, dt, mesh, material,
                 free_dofs, beta=0.25, gamma=0.5):
        self.M_r = M_r
        self.K_total_r = K_total_r
        self.dt = dt
        self.mesh = mesh
        self.mat = material
        self.free_dofs = free_dofs
        self.beta = beta
        self.gamma = gamma
        self.num_dofs_full = mesh.num_dofs

        alpha = np.exp(-dt / material.tau)
        self.gamma_q = material.E_1 * material.tau * (1 - alpha) / dt

        self.K_eff_lu = lu_factor(M_r + beta * dt**2 * K_total_r)

        ne = mesh.num_elements
        self.Mq = np.zeros((ne, 2))
        self.kappa = np.zeros((ne, 2))

    def initial_acceleration(self, d0_r, f0_r):
        return np.linalg.solve(self.M_r, f0_r - self.K_total_r @ d0_r)

    def step(self, d_r, v_r, a_r, f_ext_r):
        from assembly import assemble_fq_hist, compute_gauss_kappa
        from assembly import reduce_vector, expand_vector

        dt = self.dt
        beta, gamma = self.beta, self.gamma
        alpha = np.exp(-dt / self.mat.tau)
        gq = self.gamma_q
        Iv = self.mat.I_v

        # History term: M_q_hist = alpha * M_q^n + gamma_q * I_v * kappa^n
        Mq_hist = alpha * self.Mq + gq * Iv * self.kappa

        # Assemble global history force and reduce to free DOFs
        fq_hist_global = assemble_fq_hist(self.mesh, Mq_hist)
        fq_hist_r = reduce_vector(fq_hist_global, self.free_dofs)

        # Newmark step with RHS = f_ext + f_q_hist
        f_rhs = f_ext_r + fq_hist_r
        d_pred = d_r + dt * v_r + dt**2 * (0.5 - beta) * a_r
        a_new = lu_solve(self.K_eff_lu, f_rhs - self.K_total_r @ d_pred)
        d_new = d_pred + beta * dt**2 * a_new
        v_new = v_r + dt * ((1 - gamma) * a_r + gamma * a_new)

        # Expand to full DOF and compute curvature at Gauss points
        d_full = expand_vector(d_new, self.num_dofs_full, self.free_dofs)
        kappa_new = compute_gauss_kappa(self.mesh, d_full)

        # Update M_q: M_q^{n+1} = alpha*M_q^n - gamma_q*I_v*(kappa^{n+1} - kappa^n)
        self.Mq = alpha * self.Mq - gq * Iv * (kappa_new - self.kappa)
        self.kappa = kappa_new

        return d_new, v_new, a_new


def compute_SC(C_vec, z_beam_nodes, b):
    """Compute S_C = b * integral(C(z) * z dz) using linear element quadrature.

    C_vec: concentration at z_beam_nodes (N_z+1 values)
    z_beam_nodes: node positions in beam (neutral axis) coordinates
    b: beam width
    """
    SC = 0.0
    for i in range(len(C_vec) - 1):
        he = z_beam_nodes[i + 1] - z_beam_nodes[i]
        z_i = z_beam_nodes[i]
        # Exact integral of linear C * linear z over element
        SC += he * (C_vec[i] * (z_i / 2 + he / 6)
                    + C_vec[i + 1] * (z_i / 2 + he / 3))
    return b * SC


class CoupledSolver:
    """Full diffusion-viscoelastic coupled solver.

    Combines: backward Euler diffusion, SLS internal variable, Newmark beam dynamics.
    Uses a single diffusion solver (uniform BC along beam span).
    """

    def __init__(self, M_r, K_total_r, dt, mesh, material, free_dofs,
                 N_z, C_top, beta=0.25, gamma=0.5):
        from diffusion_element import DiffusionSolver1D

        self.M_r = M_r
        self.K_total_r = K_total_r
        self.dt = dt
        self.mesh = mesh
        self.mat = material
        self.free_dofs = free_dofs
        self.beta = beta
        self.gamma = gamma
        self.num_dofs_full = mesh.num_dofs

        alpha = np.exp(-dt / material.tau)
        self.gamma_q = material.E_1 * material.tau * (1 - alpha) / dt

        self.K_eff_lu = lu_factor(M_r + beta * dt**2 * K_total_r)

        ne = mesh.num_elements
        self.Mq = np.zeros((ne, 2))
        self.kappa = np.zeros((ne, 2))

        self.diff = DiffusionSolver1D(material.h_v, N_z, material.D, dt, C_top)

        z_diff = self.diff.z_nodes
        self.z_beam = z_diff + material.z_v_bot
        self.SC = compute_SC(self.diff.C, self.z_beam, material.b)

    def step(self, d_r, v_r, a_r, f_ext_r):
        from assembly import assemble_fq_hist, compute_gauss_kappa
        from assembly import reduce_vector, expand_vector

        dt = self.dt
        beta, gamma = self.beta, self.gamma
        mat = self.mat
        alpha = np.exp(-dt / mat.tau)
        gq = self.gamma_q
        Iv = mat.I_v
        lam = mat.lam

        # 1. Advance diffusion
        self.diff.step()
        SC_new = compute_SC(self.diff.C, self.z_beam, mat.b)
        delta_SC = SC_new - self.SC

        # 2. Combined history + chemical moment at each Gauss point (uniform)
        #    M_hist = alpha*M_q^n + gq*Iv*kappa^n - gq*lam*delta_SC - E_inf*lam*SC_new
        M_hist = (alpha * self.Mq + gq * Iv * self.kappa
                  - gq * lam * delta_SC - mat.E_inf * lam * SC_new)

        fhist_global = assemble_fq_hist(self.mesh, M_hist)
        fhist_r = reduce_vector(fhist_global, self.free_dofs)

        # 3. Newmark solve
        f_rhs = f_ext_r + fhist_r
        d_pred = d_r + dt * v_r + dt**2 * (0.5 - beta) * a_r
        a_new = lu_solve(self.K_eff_lu, f_rhs - self.K_total_r @ d_pred)
        d_new = d_pred + beta * dt**2 * a_new
        v_new = v_r + dt * ((1 - gamma) * a_r + gamma * a_new)

        # 4. Extract new curvature
        d_full = expand_vector(d_new, self.num_dofs_full, self.free_dofs)
        kappa_new = compute_gauss_kappa(self.mesh, d_full)

        # 5. Update M_q: includes both kappa and C changes
        self.Mq = (alpha * self.Mq
                    - gq * Iv * (kappa_new - self.kappa)
                    - gq * lam * delta_SC)
        self.kappa = kappa_new
        self.SC = SC_new

        return d_new, v_new, a_new

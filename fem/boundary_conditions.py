"""Surface boundary conditions for the coating diffusion problem (Section 7 of the paper).

- DiffusionRobinBC: finite surface mass transfer, -D dC/dz = k_s (C_s - C) at the free surface.
- DiffusionRampDirichletBC: exponentially rising surface concentration C_s (1 - exp(-t/tau_bc)).
- run_coupled_with_diff: coupled diffusion-viscoelastic beam run with a pluggable diffusion solver.
"""

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from mesh import BeamMesh
from material import Material
from assembly import (assemble_global, assemble_Kq, reduce_system,
                      reduce_vector, expand_vector, compute_gauss_kappa,
                      assemble_fq_hist)
from time_integrator import compute_SC


# ============================================================
# Diffusion solvers with different BCs
# ============================================================

class DiffusionRobinBC:
    """1D diffusion with Robin BC at top: -D dC/dz = k_s*(C_s - C).

    Bottom: zero flux (natural BC).
    All nodes are free (no elimination).
    """

    def __init__(self, h_v, N_z, D, dt, C_s, k_s):
        self.N_z = N_z
        self.D = D
        self.dt = dt
        self.C_s = C_s
        self.k_s = k_s
        self.n_nodes = N_z + 1
        self.he = h_v / N_z
        self.z_nodes = np.linspace(0.0, h_v, self.n_nodes)

        M, K = self._assemble_global()

        # Robin BC adds k_s to K at top node, k_s*C_s to RHS
        K[-1, -1] += k_s

        A = M + dt * K
        self.A_lu = lu_factor(A)
        self.M = M
        self.rhs_bc = np.zeros(self.n_nodes)
        self.rhs_bc[-1] = dt * k_s * C_s

        self.C = np.zeros(self.n_nodes)

    def _assemble_global(self):
        n = self.n_nodes
        he = self.he
        D = self.D
        M = np.zeros((n, n))
        K = np.zeros((n, n))
        for e in range(self.N_z):
            i, j = e, e + 1
            M[i, i] += he / 3
            M[i, j] += he / 6
            M[j, i] += he / 6
            M[j, j] += he / 3
            K[i, i] += D / he
            K[i, j] -= D / he
            K[j, i] -= D / he
            K[j, j] += D / he
        return M, K

    def step(self):
        rhs = self.M @ self.C + self.rhs_bc
        self.C = lu_solve(self.A_lu, rhs)


class DiffusionRampDirichletBC:
    """1D diffusion with time-varying Dirichlet BC: C_top(t) = C_s*(1-exp(-t/tau_bc)).

    Uses elimination like the standard solver, but updates C_top each step.
    """

    def __init__(self, h_v, N_z, D, dt, C_s, tau_bc):
        self.N_z = N_z
        self.D = D
        self.dt = dt
        self.C_s = C_s
        self.tau_bc = tau_bc
        self.n_nodes = N_z + 1
        self.he = h_v / N_z
        self.z_nodes = np.linspace(0.0, h_v, self.n_nodes)
        self.time = 0.0

        M, K = self._assemble_global()

        self.free_dofs = np.arange(N_z)
        self.dir_dof = N_z

        self.M_f = M[np.ix_(self.free_dofs, self.free_dofs)]
        self.K_f = K[np.ix_(self.free_dofs, self.free_dofs)]
        self.M_fd = M[self.free_dofs, self.dir_dof]
        self.K_fd = K[self.free_dofs, self.dir_dof]

        A = self.M_f + dt * self.K_f
        self.A_lu = lu_factor(A)

        self.C = np.zeros(self.n_nodes)

    def _assemble_global(self):
        n = self.n_nodes
        he = self.he
        D = self.D
        M = np.zeros((n, n))
        K = np.zeros((n, n))
        for e in range(self.N_z):
            i, j = e, e + 1
            M[i, i] += he / 3
            M[i, j] += he / 6
            M[j, i] += he / 6
            M[j, j] += he / 3
            K[i, i] += D / he
            K[i, j] -= D / he
            K[j, i] -= D / he
            K[j, j] += D / he
        return M, K

    def step(self):
        self.time += self.dt
        C_d_old = self.C[self.dir_dof]
        C_d_new = self.C_s * (1.0 - np.exp(-self.time / self.tau_bc))

        C_f = self.C[self.free_dofs]
        rhs = (self.M_f @ C_f
               + self.M_fd * C_d_old
               - (self.M_fd + self.dt * self.K_fd) * C_d_new)

        self.C[self.free_dofs] = lu_solve(self.A_lu, rhs)
        self.C[self.dir_dof] = C_d_new


# ============================================================
# Generic coupled runner with pluggable diffusion solver
# ============================================================

def run_coupled_with_diff(diff_solver, mat, L, num_elements, dt, num_steps,
                          record_interval=1):
    """Run the coupled diffusion-viscoelastic beam with a given diffusion solver."""
    mesh = BeamMesh(L=L, num_elements=num_elements)
    free = mesh.free_dofs()

    K_g, M_g = assemble_global(mesh, mat)
    alpha_sls = np.exp(-dt / mat.tau)
    gamma_q = mat.E_1 * mat.tau * (1 - alpha_sls) / dt
    Kq_g = assemble_Kq(mesh, gamma_q * mat.I_v)
    K_total_g = K_g + Kq_g
    K_total_r, M_r = reduce_system(K_total_g, M_g, free)
    M_r_zero = np.zeros_like(M_r)

    K_eff_lu = lu_factor(M_r_zero + 0.25 * dt**2 * K_total_r)

    z_beam = diff_solver.z_nodes + mat.z_v_bot
    SC = compute_SC(diff_solver.C, z_beam, mat.b)

    ne = mesh.num_elements
    Mq = np.zeros((ne, 2))
    kappa = np.zeros((ne, 2))

    n_free = len(free)
    d_r = np.zeros(n_free)
    v_r = np.zeros(n_free)
    a_r = np.zeros(n_free)
    f_ext_r = np.zeros(n_free)
    tip_dof = mesh.tip_w_dof_reduced()

    beta_nm, gamma_nm = 0.25, 0.5
    gq = gamma_q
    Iv = mat.I_v
    lam = mat.lam
    num_dofs_full = mesh.num_dofs

    t_hist = [0.0]
    w_hist = [0.0]

    for step in range(num_steps):
        alpha = np.exp(-dt / mat.tau)

        # 1. Advance diffusion
        diff_solver.step()
        SC_new = compute_SC(diff_solver.C, z_beam, mat.b)
        delta_SC = SC_new - SC

        # 2. History + chemical moment
        M_hist = (alpha * Mq + gq * Iv * kappa
                  - gq * lam * delta_SC - mat.E_inf * lam * SC_new)

        fhist_global = assemble_fq_hist(mesh, M_hist)
        fhist_r = reduce_vector(fhist_global, free)

        # 3. Newmark solve
        f_rhs = f_ext_r + fhist_r
        d_pred = d_r + dt * v_r + dt**2 * (0.5 - beta_nm) * a_r
        a_new = lu_solve(K_eff_lu, f_rhs - K_total_r @ d_pred)
        d_new = d_pred + beta_nm * dt**2 * a_new
        v_new = v_r + dt * ((1 - gamma_nm) * a_r + gamma_nm * a_new)

        # 4. Curvature
        d_full = expand_vector(d_new, num_dofs_full, free)
        kappa_new = compute_gauss_kappa(mesh, d_full)

        # 5. Update internal variables
        Mq = (alpha * Mq
              - gq * Iv * (kappa_new - kappa)
              - gq * lam * delta_SC)
        kappa = kappa_new
        SC = SC_new
        d_r, v_r, a_r = d_new, v_new, a_new

        if (step + 1) % record_interval == 0:
            t_hist.append((step + 1) * dt)
            w_hist.append(d_r[tip_dof])

    t_arr = np.array(t_hist)
    w_arr = np.array(w_hist)
    kappa_arr = 2 * w_arr / L**2
    return t_arr, kappa_arr

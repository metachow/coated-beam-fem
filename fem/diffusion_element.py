"""Linear finite elements for 1D Fickian diffusion through the coating thickness (implicit Euler)."""
import numpy as np
from scipy.linalg import lu_factor, lu_solve


class DiffusionSolver1D:
    """1D diffusion in the thickness direction using linear FEM + backward Euler.

    Domain: z in [0, h_v], N_z elements, N_z+1 nodes.
    Node 0 = bottom (Neumann, no flux). Node N_z = top (Dirichlet, C = C_top).
    """

    def __init__(self, h_v, N_z, D, dt, C_top=0.0):
        self.h_v = h_v
        self.N_z = N_z
        self.D = D
        self.dt = dt
        self.C_top = C_top
        self.n_nodes = N_z + 1
        self.he = h_v / N_z

        self.z_nodes = np.linspace(0.0, h_v, self.n_nodes)

        M_g, K_g = self._assemble_global()

        self.free_dofs = np.arange(N_z)  # all except last node
        self.dir_dof = N_z

        self.M_f = M_g[np.ix_(self.free_dofs, self.free_dofs)]
        self.K_f = K_g[np.ix_(self.free_dofs, self.free_dofs)]
        self.M_fd = M_g[self.free_dofs, self.dir_dof]
        self.K_fd = K_g[self.free_dofs, self.dir_dof]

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
        f = self.free_dofs
        C_f = self.C[f]
        C_d_old = self.C[self.dir_dof]
        C_d_new = self.C_top

        rhs = (self.M_f @ C_f
               + self.M_fd * C_d_old
               - (self.M_fd + self.dt * self.K_fd) * C_d_new)

        C_f_new = lu_solve(self.A_lu, rhs)
        self.C[f] = C_f_new
        self.C[self.dir_dof] = C_d_new

    def set_C_top(self, C_top):
        self.C_top = C_top

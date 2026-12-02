"""Bilayer material and section properties: elastic substrate, standard-linear-solid coating, neutral axis."""
import numpy as np


class Material:
    def __init__(self, E_b, rho_b, h_b, b,
                 E_inf=0.0, E_1=0.0, tau=1.0, rho_v=0.0, h_v=0.0,
                 D=0.0, lam=0.0):
        self.E_b = E_b
        self.rho_b = rho_b
        self.h_b = h_b
        self.b = b
        self.E_inf = E_inf
        self.E_1 = E_1
        self.tau = tau
        self.rho_v = rho_v
        self.h_v = h_v
        self.D = D
        self.lam = lam
        self.E_0 = E_inf + E_1
        self._compute_section_properties()

    def _compute_section_properties(self):
        E_b, h_b, b = self.E_b, self.h_b, self.b
        E_inf, h_v = self.E_inf, self.h_v

        z_b_center = h_b / 2
        z_v_center = h_b + h_v / 2

        if h_v > 0 and E_inf > 0:
            self.z_n = (E_b * h_b * z_b_center + E_inf * h_v * z_v_center) / \
                       (E_b * h_b + E_inf * h_v)
        else:
            self.z_n = z_b_center

        self.z_b_bot = -self.z_n
        self.z_b_top = h_b - self.z_n
        self.z_v_bot = h_b - self.z_n
        self.z_v_top = h_b + h_v - self.z_n

        self.I_b = b * (self.z_b_top**3 - self.z_b_bot**3) / 3
        self.I_v = b * (self.z_v_top**3 - self.z_v_bot**3) / 3 if h_v > 0 else 0.0
        self.S_v = b * (self.z_v_top**2 - self.z_v_bot**2) / 2 if h_v > 0 else 0.0

        self.EI_eff = E_b * self.I_b + E_inf * self.I_v

        self.A = b * (h_b + h_v)
        self.rho_A = self.rho_b * b * h_b + self.rho_v * b * h_v

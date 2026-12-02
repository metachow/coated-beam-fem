"""Uniform cantilever mesh of Hermite beam elements (clamped at x = 0, free at x = L)."""
import numpy as np


class BeamMesh:
    def __init__(self, L, num_elements):
        self.L = L
        self.num_elements = num_elements
        self.num_nodes = num_elements + 1
        self.num_dofs = 2 * self.num_nodes
        self.node_coords = np.linspace(0, L, self.num_nodes)
        self.Le = L / num_elements

    def element_dofs(self, e):
        return np.array([2 * e, 2 * e + 1, 2 * (e + 1), 2 * (e + 1) + 1])

    def free_dofs(self):
        return np.arange(2, self.num_dofs)

    def tip_w_dof_full(self):
        return 2 * (self.num_nodes - 1)

    def tip_w_dof_reduced(self):
        return self.tip_w_dof_full() - 2

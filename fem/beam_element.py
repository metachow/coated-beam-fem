"""Hermite (Euler-Bernoulli) beam element: shape functions, curvature operator, stiffness and mass matrices."""
import numpy as np

GAUSS_XI = np.array([(1 - 1 / np.sqrt(3)) / 2, (1 + 1 / np.sqrt(3)) / 2])
GAUSS_W = np.array([0.5, 0.5])


def hermite_shape(xi, Le):
    return np.array([
        1 - 3 * xi**2 + 2 * xi**3,
        Le * xi * (1 - xi)**2,
        3 * xi**2 - 2 * xi**3,
        Le * xi**2 * (xi - 1),
    ])


def hermite_B_kappa(xi, Le):
    return np.array([
        (-6 + 12 * xi) / Le**2,
        (-4 + 6 * xi) / Le,
        (6 - 12 * xi) / Le**2,
        (-2 + 6 * xi) / Le,
    ])


def element_stiffness(EI, Le):
    L = Le
    return EI / L**3 * np.array([
        [12,      6 * L,    -12,      6 * L],
        [6 * L,   4 * L**2, -6 * L,   2 * L**2],
        [-12,    -6 * L,     12,     -6 * L],
        [6 * L,   2 * L**2, -6 * L,   4 * L**2],
    ])


def element_mass(rho_A, Le):
    L = Le
    return rho_A * L / 420 * np.array([
        [156,      22 * L,    54,     -13 * L],
        [22 * L,   4 * L**2,  13 * L, -3 * L**2],
        [54,       13 * L,    156,    -22 * L],
        [-13 * L, -3 * L**2, -22 * L,  4 * L**2],
    ])


def element_stiffness_Kq(E1_Iv, Le):
    return element_stiffness(E1_Iv, Le)

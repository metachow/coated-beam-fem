"""Global assembly of beam matrices and chemical/viscoelastic load vectors, and reduction to free DOFs."""
import numpy as np
from beam_element import (element_stiffness, element_mass, element_stiffness_Kq,
                          hermite_B_kappa, GAUSS_XI)


def assemble_global(mesh, material):
    n = mesh.num_dofs
    K = np.zeros((n, n))
    M = np.zeros((n, n))

    Le = mesh.Le
    Ke = element_stiffness(material.EI_eff, Le)
    Me = element_mass(material.rho_A, Le)

    for e in range(mesh.num_elements):
        dofs = mesh.element_dofs(e)
        ix = np.ix_(dofs, dofs)
        K[ix] += Ke
        M[ix] += Me

    return K, M


def assemble_Kq(mesh, E1_Iv):
    n = mesh.num_dofs
    Kq = np.zeros((n, n))
    Le = mesh.Le
    Kq_e = element_stiffness_Kq(E1_Iv, Le)

    for e in range(mesh.num_elements):
        dofs = mesh.element_dofs(e)
        Kq[np.ix_(dofs, dofs)] += Kq_e

    return Kq


def assemble_fq_hist(mesh, Mq_hist):
    """Assemble history force from M_q_hist at each (element, gauss_point).

    Mq_hist: shape (num_elements, 2)
    Returns global force vector (num_dofs,).
    """
    n = mesh.num_dofs
    f = np.zeros(n)
    Le = mesh.Le

    for e in range(mesh.num_elements):
        dofs = mesh.element_dofs(e)
        fe = np.zeros(4)
        for gp in range(2):
            B = hermite_B_kappa(GAUSS_XI[gp], Le)
            fe += Mq_hist[e, gp] * B * (Le / 2)
        f[dofs] += fe

    return f


def assemble_fC(mesh, M_C):
    """Assemble equivalent nodal force from uniform chemical bending moment M_C.

    Returns global force vector f_C such that the weak form gives
    integral(M_C * delta_kappa dx) = f_C^T * delta_d.
    """
    n = mesh.num_dofs
    f = np.zeros(n)
    Le = mesh.Le

    for e in range(mesh.num_elements):
        dofs = mesh.element_dofs(e)
        fe = np.zeros(4)
        for gp in range(2):
            B = hermite_B_kappa(GAUSS_XI[gp], Le)
            fe += M_C * B * (Le / 2)
        f[dofs] += fe

    return f


def compute_gauss_kappa(mesh, d_full):
    """Compute curvature at each (element, gauss_point) from global displacement.

    Returns shape (num_elements, 2).
    """
    Le = mesh.Le
    kappa = np.zeros((mesh.num_elements, 2))

    for e in range(mesh.num_elements):
        dofs = mesh.element_dofs(e)
        de = d_full[dofs]
        for gp in range(2):
            B = hermite_B_kappa(GAUSS_XI[gp], Le)
            kappa[e, gp] = B @ de

    return kappa


def reduce_system(K, M, free_dofs):
    ix = np.ix_(free_dofs, free_dofs)
    return K[ix], M[ix]


def reduce_vector(f, free_dofs):
    return f[free_dofs]


def expand_vector(u_red, num_dofs, free_dofs):
    u = np.zeros(num_dofs)
    u[free_dofs] = u_red
    return u

"""Verification against standard solutions (Appendix A and Sections 4.2-4.3 of the paper).

Run: python fem/verification.py   (exit code 0 if every check passes)
"""
import numpy as np
from scipy.linalg import eigh
from mesh import BeamMesh
from material import Material
from assembly import (assemble_global, assemble_Kq, assemble_fC, reduce_system,
                      reduce_vector, expand_vector)
from time_integrator import NewmarkSolver, SLSNewmarkSolver
from postprocess import plot_tip_displacement, plot_energy
from diffusion_element import DiffusionSolver1D


def verify_elastic_cantilever():
    """Appendix A (Fig. A.9): Pure elastic cantilever beam free vibration."""
    print("=" * 60)
    print("  Appendix A (Fig. A.9) Pure Elastic Cantilever Free Vibration")
    print("=" * 60)

    L = 0.2
    h_b = 1e-3
    b_width = 10e-3
    E_b = 200e9
    rho_b = 7800
    num_elements = 10

    mat = Material(E_b=E_b, rho_b=rho_b, h_b=h_b, b=b_width)
    mesh = BeamMesh(L=L, num_elements=num_elements)

    K_g, M_g = assemble_global(mesh, mat)
    free = mesh.free_dofs()
    K_r, M_r = reduce_system(K_g, M_g, free)

    # ---- Test 1: Natural frequencies ----
    eigvals, eigvecs = eigh(K_r, M_r)
    omega_fem = np.sqrt(eigvals)

    beta_n = np.array([1.8751, 4.6941, 7.8548])
    omega_ref = beta_n**2 * np.sqrt(mat.EI_eff / (mat.rho_A * L**4))

    print("\n--- Natural Frequencies ---")
    all_pass = True
    for i in range(3):
        err = abs(omega_fem[i] - omega_ref[i]) / omega_ref[i]
        ok = err < 0.01
        if not ok:
            all_pass = False
        print(f"  Mode {i+1}: FEM = {omega_fem[i]:12.4f} rad/s, "
              f"Ref = {omega_ref[i]:12.4f} rad/s, "
              f"Err = {err*100:.4f}%  [{'PASS' if ok else 'FAIL'}]")

    # ---- Test 2: Free vibration time history ----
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
    disp_err = np.max(np.abs(w_arr - w_ref)) / w0

    ok = disp_err < 0.01
    if not ok:
        all_pass = False
    print(f"\n--- Free Vibration Time History ---")
    print(f"  Max tip displacement error: {disp_err*100:.4f}%  [{'PASS' if ok else 'FAIL'}]")

    # ---- Test 3: Energy conservation ----
    TE = KE + PE
    energy_err = np.max(np.abs(TE - TE[0])) / TE[0]

    ok = energy_err < 1e-3
    if not ok:
        all_pass = False
    print(f"\n--- Energy Conservation ---")
    print(f"  Max relative energy variation: {energy_err:.2e}  [{'PASS' if ok else 'FAIL'}]")

    plot_tip_displacement(t_arr, w_arr, w_ref, 'phase1_tip_displacement.png')
    plot_energy(t_arr, KE, PE, 'phase1_energy.png')

    print(f"\n{'='*60}")
    print(f"  Appendix A (Fig. A.9) Overall: [{'PASS' if all_pass else 'FAIL'}]")
    print(f"{'='*60}")
    return all_pass


def test_sls_creep():
    """Appendix A (Fig. A.10): SLS creep under constant tip load."""
    print("\n" + "=" * 60)
    print("  Appendix A (Fig. A.10) SLS Creep Verification")
    print("=" * 60)

    L = 0.2
    b_width = 0.01
    h = 0.001
    E_inf = 1e9
    E1 = 2e9
    tau = 1.0
    rho = 7800.0
    P0 = 0.01
    num_elements = 10

    E0 = E_inf + E1
    I = b_width * h**3 / 12
    tau_prime = tau * E0 / E_inf

    w_instant = P0 * L**3 / (3 * E0 * I)
    w_final = P0 * L**3 / (3 * E_inf * I)

    def w_exact(t):
        return w_instant * (1 + (E1 / E_inf) * (1 - np.exp(-t / tau_prime)))

    # Use single-layer SLS beam: set E_b very small so elastic layer is negligible
    # The viscoelastic layer IS the beam: h_v = h, E_inf, E1, tau as given
    # Set E_b = E_inf * 1e-12 and h_b = h * 1e-6 to make elastic layer negligible
    h_b_dummy = h * 1e-6
    E_b_dummy = E_inf * 1e-12

    check_times = [0.5 * tau_prime, tau_prime, 3 * tau_prime]
    all_pass = True

    for dt_ratio in [0.01, 0.1]:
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
        K_total_g = K_g + Kq_g
        K_total_r, M_r = reduce_system(K_total_g, M_g, free)

        # Quasi-static: zero mass matrix to suppress inertia
        M_r_zero = np.zeros_like(M_r)

        # External force: constant tip load P0 at tip w-DOF
        f_ext_g = np.zeros(mesh.num_dofs)
        f_ext_g[mesh.tip_w_dof_full()] = P0
        f_ext_r = reduce_vector(f_ext_g, free)

        solver = SLSNewmarkSolver(M_r_zero, K_total_r, dt, mesh, mat, free)

        # Zero initial conditions (quasi-static: a=0)
        n_free = len(free)
        d_r = np.zeros(n_free)
        v_r = np.zeros(n_free)
        a_r = np.zeros(n_free)

        tip_r = mesh.tip_w_dof_reduced()
        t_hist = [0.0]
        w_hist = [d_r[tip_r]]

        for step in range(num_steps):
            d_r, v_r, a_r = solver.step(d_r, v_r, a_r, f_ext_r)
            t_hist.append((step + 1) * dt)
            w_hist.append(d_r[tip_r])

        t_hist = np.array(t_hist)
        w_hist = np.array(w_hist)

        print(f"\n--- dt/tau = {dt_ratio} ({num_steps} steps) ---")

        # Tolerance scales with dt/tau (O(dt/tau) temporal discretization error)
        tol = max(0.01, 0.5 * dt_ratio)

        # Check first-step response against analytical w(dt)
        w_ref_dt = w_exact(dt)
        err_inst = abs(w_hist[1] - w_ref_dt) / w_ref_dt
        ok = err_inst < tol
        if not ok:
            all_pass = False
        print(f"  w(dt)   : FEM = {w_hist[1]:.6e}, Ref = {w_ref_dt:.6e}, "
              f"Err = {err_inst*100:.4f}%  [{'PASS' if ok else 'FAIL'}]")

        # Check long-time response
        err_final = abs(w_hist[-1] - w_final) / w_final
        ok = err_final < 0.01
        if not ok:
            all_pass = False
        print(f"  w(inf)  : FEM = {w_hist[-1]:.6e}, Ref = {w_final:.6e}, "
              f"Err = {err_final*100:.4f}%  [{'PASS' if ok else 'FAIL'}]")

        # Check intermediate times
        for tc in check_times:
            idx = int(round(tc / dt))
            if idx >= len(w_hist):
                idx = len(w_hist) - 1
            w_fem_tc = w_hist[idx]
            w_ref_tc = w_exact(t_hist[idx])
            err_tc = abs(w_fem_tc - w_ref_tc) / w_ref_tc
            ok = err_tc < tol
            if not ok:
                all_pass = False
            label = f"t={t_hist[idx]:.2f}s"
            print(f"  w({label}): FEM = {w_fem_tc:.6e}, Ref = {w_ref_tc:.6e}, "
                  f"Err = {err_tc*100:.4f}%  [{'PASS' if ok else 'FAIL'}]")

        # Plot for finer dt
        if dt_ratio == 0.01:
            w_ref_arr = w_exact(t_hist)
            plot_tip_displacement(t_hist, w_hist, w_ref_arr,
                                  'phase2_sls_creep.png')

    print(f"\n{'='*60}")
    print(f"  Appendix A (Fig. A.10) Overall: [{'PASS' if all_pass else 'FAIL'}]")
    print(f"{'='*60}")
    return all_pass


def fourier_diffusion(z, t, h_v, D, C_s, n_terms=50):
    """Fourier series solution for 1D diffusion.

    Bottom Neumann, top Dirichlet C_s, initial C=0.
    z measured from bottom (z=0) to top (z=h_v).
    """
    C = np.ones_like(z) * C_s
    for k in range(n_terms):
        n = 2 * k + 1
        coeff = 4 * (-1)**k / (n * np.pi)
        decay = np.exp(-n**2 * np.pi**2 * D * t / (4 * h_v**2))
        C -= C_s * coeff * decay * np.cos(n * np.pi * z / (2 * h_v))
    return C


def test_diffusion():
    """Appendix A (Fig. A.11): Thickness-direction diffusion verification."""
    print("\n" + "=" * 60)
    print("  Appendix A (Fig. A.11) Diffusion Verification")
    print("=" * 60)

    h_v = 1e-4       # 0.1 mm
    D = 1e-12         # m^2/s
    C_s = 1.0         # mol/m^3
    t_D = h_v**2 / D  # 10 s

    check_times = [0.1 * t_D, 0.5 * t_D, t_D, 5 * t_D]
    all_pass = True

    # --- Mesh convergence test at t=0.1*t_D (strong spatial gradients) ---
    t_conv = 0.1 * t_D
    print(f"\n--- Mesh convergence at t=0.1*t_D ---")
    prev_max_err = None
    for N_z in [4, 8, 16]:
        dt = t_D / 500
        solver = DiffusionSolver1D(h_v, N_z, D, dt, C_top=C_s)
        num_steps = int(round(t_conv / dt))
        for _ in range(num_steps):
            solver.step()

        z = solver.z_nodes
        C_fem = solver.C.copy()
        C_ref = fourier_diffusion(z, t_conv, h_v, D, C_s)
        max_err = np.max(np.abs(C_fem - C_ref))

        ok = max_err < 0.02 * C_s
        if not ok:
            all_pass = False
        print(f"  N_z={N_z:2d}: max|err| = {max_err:.4e}"
              f"  [{'PASS' if ok else 'FAIL'}]")

        if prev_max_err is not None:
            if max_err >= prev_max_err:
                print(f"  WARNING: error did not decrease (prev={prev_max_err:.2e})")
                all_pass = False
            else:
                ratio = prev_max_err / max_err
                print(f"  (ratio = {ratio:.1f}x)")
        prev_max_err = max_err

    # --- Profile accuracy at multiple times with N_z=8 ---
    print("\n--- Concentration profiles (N_z=8) ---")
    N_z = 8
    dt = t_D / 200
    solver = DiffusionSolver1D(h_v, N_z, D, dt, C_top=C_s)
    z = solver.z_nodes

    t_current = 0.0
    for tc in check_times:
        steps_needed = int(round((tc - t_current) / dt))
        for _ in range(steps_needed):
            solver.step()
        t_current += steps_needed * dt

        C_fem = solver.C.copy()
        C_ref = fourier_diffusion(z, t_current, h_v, D, C_s)
        max_err = np.max(np.abs(C_fem - C_ref))

        ok = max_err < 0.02 * C_s
        if not ok:
            all_pass = False
        print(f"  t={tc/t_D:.1f}*t_D: max|err| = {max_err:.4e}"
              f"  (limit={0.02*C_s:.4e})  [{'PASS' if ok else 'FAIL'}]")

    # --- Steady-state convergence ---
    C_fem_ss = solver.C.copy()
    ss_err = np.max(np.abs(C_fem_ss - C_s)) / C_s
    ok = ss_err < 0.001
    if not ok:
        all_pass = False
    print(f"\n  Steady-state max relative error: {ss_err:.2e}"
          f"  [{'PASS' if ok else 'FAIL'}]")

    print(f"\n{'='*60}")
    print(f"  Appendix A (Fig. A.11) Overall: [{'PASS' if all_pass else 'FAIL'}]")
    print(f"{'='*60}")
    return all_pass


def test_static_coupling():
    """Section 4.2: Static chemical bending moment (Timoshenko formula)."""
    print("\n" + "=" * 60)
    print("  Section 4.2 Static Coupling Verification")
    print("=" * 60)

    L = 0.2
    b_width = 0.01
    E_b = 200e9
    lam = 0.01
    C_s = 1.0
    eps_c = lam * C_s
    num_elements = 20
    all_pass = True

    for m_ratio in [0.1, 1.0]:
        h_b = 1e-3
        h_v = m_ratio * h_b
        n_ratio = 1e9 / E_b  # E_inf / E_b

        mat = Material(E_b=E_b, rho_b=0.0, h_b=h_b, b=b_width,
                       E_inf=1e9, E_1=0.0, tau=1.0, rho_v=0.0, h_v=h_v,
                       lam=lam)
        mesh = BeamMesh(L=L, num_elements=num_elements)
        free = mesh.free_dofs()

        K_g, _ = assemble_global(mesh, mat)
        K_r = K_g[np.ix_(free, free)]

        M_C = lam * mat.E_inf * C_s * mat.S_v
        fC_g = assemble_fC(mesh, M_C)
        fC_r = reduce_vector(fC_g, free)

        d_r = np.linalg.solve(K_r, -fC_r)

        tip_dof = mesh.tip_w_dof_reduced()
        w_fem = d_r[tip_dof]

        n = n_ratio
        m = m_ratio
        denom = 1 + 4*n*m + 6*n*m**2 + 4*n*m**3 + n**2*m**4
        kappa_ss = 6*n*m*(1+m) / denom * eps_c / h_b
        w_ref = kappa_ss * L**2 / 2

        err = abs(abs(w_fem) - w_ref) / w_ref
        ok = err < 0.005
        if not ok:
            all_pass = False
        print(f"  m={m_ratio}: |w_fem|={abs(w_fem):.6e}, w_ref={w_ref:.6e}, "
              f"Err={err*100:.4f}%  [{'PASS' if ok else 'FAIL'}]")

    print(f"\n{'='*60}")
    print(f"  Section 4.2 Overall: [{'PASS' if all_pass else 'FAIL'}]")
    print(f"{'='*60}")
    return all_pass


def test_coupled_transient():
    """Section 4.3: Full diffusion-viscoelastic transient coupling."""
    from time_integrator import CoupledSolver
    print("\n" + "=" * 60)
    print("  Section 4.3 Coupled Transient Verification")
    print("=" * 60)

    L = 0.2
    b_width = 0.01
    h_b = 1e-3
    E_b = 200e9
    E_inf = 1e9
    E1 = 2e9
    tau = 1.0
    D_coeff = 1e-9
    lam = 0.01
    C_s = 100.0
    eps_c = lam * C_s
    num_elements = 10
    N_z = 8
    all_pass = True

    for m_ratio in [0.01, 0.1, 0.5, 1.0]:
        h_v = m_ratio * h_b
        t_D = h_v**2 / D_coeff
        t_end = 10 * max(t_D, tau)
        dt = min(tau / 5, h_v**2 / (6 * D_coeff))
        num_steps = int(round(t_end / dt))

        mat = Material(E_b=E_b, rho_b=7800.0, h_b=h_b, b=b_width,
                       E_inf=E_inf, E_1=E1, tau=tau, rho_v=1000.0, h_v=h_v,
                       D=D_coeff, lam=lam)
        mesh = BeamMesh(L=L, num_elements=num_elements)
        free = mesh.free_dofs()

        K_g, M_g = assemble_global(mesh, mat)
        alpha_sls = np.exp(-dt / tau)
        gamma_q = E1 * tau * (1 - alpha_sls) / dt
        Kq_g = assemble_Kq(mesh, gamma_q * mat.I_v)
        K_total_g = K_g + Kq_g
        K_total_r, M_r = reduce_system(K_total_g, M_g, free)

        # Quasi-static
        M_r_zero = np.zeros_like(M_r)

        solver = CoupledSolver(M_r_zero, K_total_r, dt, mesh, mat, free,
                               N_z, C_top=C_s)

        n_free = len(free)
        d_r = np.zeros(n_free)
        v_r = np.zeros(n_free)
        a_r = np.zeros(n_free)

        tip_dof = mesh.tip_w_dof_reduced()

        for step in range(num_steps):
            d_r, v_r, a_r = solver.step(d_r, v_r, a_r, np.zeros(n_free))

        w_fem = abs(d_r[tip_dof])

        n = E_inf / E_b
        m = m_ratio
        denom = 1 + 4*n*m + 6*n*m**2 + 4*n*m**3 + n**2*m**4
        kappa_ss = 6*n*m*(1+m) / denom * eps_c / h_b
        w_ref = kappa_ss * L**2 / 2

        err = abs(w_fem - w_ref) / w_ref
        ok = err < 0.005
        if not ok:
            all_pass = False
        print(f"  m={m_ratio}: |w_tip|={w_fem:.6e}, w_ref={w_ref:.6e}, "
              f"Err={err*100:.4f}%  ({num_steps} steps, t_D={t_D:.1f}s)  "
              f"[{'PASS' if ok else 'FAIL'}]")

    print(f"\n{'='*60}")
    print(f"  Section 4.3 Overall: [{'PASS' if all_pass else 'FAIL'}]")
    print(f"{'='*60}")
    return all_pass


if __name__ == '__main__':
    p1 = verify_elastic_cantilever()
    p2 = test_sls_creep()
    p3 = test_diffusion()
    p4a = test_static_coupling()
    p4b = test_coupled_transient()
    passed = p1 and p2 and p3 and p4a and p4b
    raise SystemExit(0 if passed else 1)

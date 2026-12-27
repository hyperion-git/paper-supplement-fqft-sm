"""S50 -- Eulerian energy density before the redefinition (Sec. IV C "Eulerian energy density as an observable").

Claims:
  (a) With the printed symmetric tensor
          T^{mu nu} = (i hbar c/4) psibar(gamma^mu D<->^nu + gamma^nu D<->^mu) psi - g^{mu nu} L/sqrt(-g),   D<->^mu = g^{mu nu} D<->_nu
      and L of Eq. (LagOriginal), the coordinate density eps_E = (sqrt(-g)/N) n_mu n_nu T^{mu nu} equals
          (sqrt(-g)/N) psibar[ -(i hbar c/2)(gamma^(y)i + N^(y)i gamma_t) D<->^(y)_i + m c^2 ] psi
      with gamma^(y)i = gamma^mu d_mu y^i, gamma_t = n_mu gamma^mu/N, N^(y)i = N^mu d_mu y^i, D<->^(y)_i = (d_i x^nu) D<->_nu (Eq. (LagADM));
      the contributions with normal derivatives cancel.  Checked OFF SHELL (no Dirac equation used).
  (d) E_E = int dSigma rho_E = int dsigma eps_E with dSigma = dsigma sqrt(-g)/N (Sec. II C 2), and
      sqrt(-g)/N -> sqrt(-h) in hypersurface-adapted coordinates; consistent with CONVENTIONS.md "Measures".

Representation:
  * generic vierbein jet (common.test_jet), Christoffel and the paper's (slot-J) spin connection;
  * foliation: (i) S38-type rational data (rational lapse N0 != 1, nonzero shift, generic d_mu y^i) and
    (ii) S11-type fully generic Jacobian (irrational lapse);
  * spinor side, route GEN: the 16 + 16 components D_nu psi_a, D_nu psibar_a and psi_a, psibar_a are independent symbols.
    The identity is pointwise and linear in them, so this covers ANY gauge field and spin connection and is off shell
    by construction; route EXPL: D built explicitly from independent d_nu psi symbols, symbolic A_mu and the jet's Gamma_mu.
Invariants first: e^T E = 1, {gamma^mu, gamma^nu} = 2 g^{mu nu}, nabla_mu gamma^nu = 0 (all mu, nu), n_mu n^mu = 1, ADM completeness.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # steps/
from _energy50 import *                                                             # noqa: F401,F403

L = Ledger("S50", "Eulerian energy density before redefinition (Sec. IV C) + measures (Sec. IV C)")

CASES = [
    # (label, vierbein seed, foliation builder)
    ("seed 1, rational lapse 3/2", 1, lambda V: foliation_jet(V, rational_hyperboloid(Rational(3, 4), (Rational(2, 7), Rational(3, 7), Rational(6, 7))), Rational(3, 2), 1)),
    ("seed 2, rational lapse 2/5", 2, lambda V: foliation_jet(V, rational_hyperboloid(Rational(4, 3), (Rational(2, 3), -Rational(1, 3), Rational(2, 3))), Rational(2, 5), 2)),
    ("seed 4, generic Jacobian (irrational lapse)", 4, lambda V: generic_foliation(V, 4)),
]

for label, seed, build in CASES:
    V = test_jet(seed)
    F = build(V)
    E, e, g, ginv, gam = V.E0, V.e0, V.g0, V.ginv0, V.gam
    n_lo, n_up, N, Ny, dct, dy, dx, tau = F["n_lo"], F["n_up"], F["N"], F["Ny"], F["dct"], F["dy"], F["dx"], F["tau"]
    tag = f"[{label}]"
    # ---------------- invariants
    L.check(f"{tag} invariant e^T E = 1", is_zero(e.T * E - I4))
    L.check(f"{tag} invariant {{gamma^mu, gamma^nu}} = 2 g^{{mu nu}}",
            all(is_zero(acomm(gam[a], gam[b]) - 2 * ginv[a, b] * I4) for a in IDX for b in IDX))
    Gsp = Gamma_spinor(V.om, +1)
    L.check(f"{tag} invariant nabla_mu gamma^nu = 0 for all mu, nu (Gamma_mu = +omega[g,g]/8, slot-J omega)",
            is_zero(nabla_gamma(gam, V.dgam, V.Gam, Gsp)))
    L.check(f"{tag} invariant n_mu n^mu = 1", is_zero((n_lo.T * n_up)[0, 0] - 1))
    compl = tau * dct.T + sum((dx[i] * dy[i].T for i in range(3)), zeros(4))
    L.check(f"{tag} invariant completeness delta^mu_nu = tau^mu d_nu ct + d_i x^mu d_nu y^i", is_zero(compl - I4))
    L.check(f"{tag} data: lapse N != 1 and shift N^(y)i != 0 (both exercised)", bool(sp.expand(N**2) != 1) and any(sp.expand(v) != 0 for v in Ny))
    L.note(f"{tag} N = {N}, N^(y)i = {[sp.expand(v) for v in Ny]}")

    gamma_t = sum((dct[mu] * gam[mu] for mu in IDX), zeros(4))                            # = n_mu gamma^mu / N
    L.check(f"{tag} gamma_t = n_mu gamma^mu / N = gamma^mu d_mu(ct)", is_zero(gamma_t - sum((n_lo[mu] * gam[mu] for mu in IDX), zeros(4)) / N))
    gam_y = [sum((dy[i][mu] * gam[mu] for mu in IDX), zeros(4)) for i in range(3)]

    def rho_printed(psi, psib, Dpsi, Dpsib, shift_sign=+1, with_shift=True, kin_sign=-1, mass_sign=+1, matrices=None):
        """bracket of Sec. IV C without the prefactor sqrt(-g)/N:  psibar[-(i hbar c/2)(g^(y)i + N^(y)i g_t) D<->^(y)_i + m c^2] psi."""
        tot = 0
        for i in range(3):
            Gy = matrices[i] if matrices is not None else gam_y[i] + (shift_sign * Ny[i] * gamma_t if with_shift else zeros(4))
            tot += sum(dx[i][nu] * sbil(psib, Gy, Dpsi[nu], Dpsib[nu], psi) for nu in IDX)
        return kin_sign * (i_unit * hbar * c / 2) * tot + mass_sign * m * c**2 * (psib * psi)[0, 0]

    # ---------------- route GEN: D_nu psi, D_nu psibar independent symbols
    psi, psib, Dpsi, Dpsib = spinor_symbols("p")           # here dpsi-symbols play the role of D_nu psi directly
    T, Lsc = T_upper(gam, ginv, psi, psib, Dpsi, Dpsib)
    rhoE = contract_nn(T, n_lo)
    rhoP = rho_printed(psi, psib, Dpsi, Dpsib)
    L.check(f"{tag} (a) n_mu n_nu T^{{mu nu}} = Sec. IV C bracket, generic D_nu psi, D_nu psibar (off shell, any A_mu, any Gamma_mu)",
            is_zero(rhoE - rhoP))
    # explicit statement of Sec. IV C: rho_E does not depend on the normal derivative n^nu D_nu psi
    X = Matrix(symbols("X0:4")); Y = Matrix(symbols("Y0:4")).T
    Dpsi_s = [Dpsi[nu] + n_lo[nu] * X for nu in IDX]       # adds X to n^nu D_nu psi, leaves h_mu^nu D_nu psi unchanged
    Dpsib_s = [Dpsib[nu] + n_lo[nu] * Y for nu in IDX]
    T_s, _ = T_upper(gam, ginv, psi, psib, Dpsi_s, Dpsib_s)
    L.check(f"{tag} (a) Sec. IV C: rho_E is independent of the normal derivatives n^nu D_nu psi, n^nu D_nu psibar (shift by n_nu X, n_nu Y)",
            is_zero(contract_nn(T_s, n_lo) - rhoE))
    L.check(f"{tag} (a) the shift n_nu X does change the Lagrangian (so the Sec. IV C test is not vacuous)",
            nz(T_upper(gam, ginv, psi, psib, Dpsi_s, Dpsib_s)[1] - Lsc))
    # projected-gamma form: (gamma^(y)i + N^(y)i gamma_t) = h^mu_nu gamma^nu d_mu y^i
    h_mix = I4 - n_up * n_lo.T                                                            # h^mu_nu  [mu, nu]
    L.check(f"{tag} (a) gamma^(y)i + N^(y)i gamma_t = h^mu_nu gamma^nu d_mu y^i (spatially projected gamma)",
            all(is_zero(gam_y[i] + Ny[i] * gamma_t - sum((dy[i][mu] * h_mix[mu, nu] * gam[nu] for mu in IDX for nu in IDX), zeros(4))) for i in range(3)))

    # ---------------- route EXPL: d_nu psi symbols, explicit A_mu and the jet's spin connection
    psi2, psib2, dpsi2, dpsib2 = spinor_symbols("s")
    Dpsi2, Dpsib2 = covariant(psi2, psib2, dpsi2, dpsib2, Gsp)
    T2, _ = T_upper(gam, ginv, psi2, psib2, Dpsi2, Dpsib2)
    L.check(f"{tag} (a) same identity with D_mu = d_mu + (i/hbar) q A_mu + Gamma_mu built from the jet (A_mu symbolic)",
            is_zero(contract_nn(T2, n_lo) - rho_printed(psi2, psib2, Dpsi2, Dpsib2)))
    L.check(f"{tag} (a) Gamma_mu contributes to rho_E on this data (route EXPL is not Gamma-blind)",
            nz(contract_nn(T2, n_lo) - contract_nn(T_upper(gam, ginv, psi2, psib2, *covariant(psi2, psib2, dpsi2, dpsib2, [zeros(4)] * 4))[0], n_lo)))

    # ---------------- controls (each must give a nonzero residual)
    control(L, f"{tag} opposite sign of the shift admixture, (gamma^(y)i - N^(y)i gamma_t)",
            nz(rhoE - rho_printed(psi, psib, Dpsi, Dpsib, shift_sign=-1)))
    control(L, f"{tag} gamma^(y)i without the shift admixture",
            nz(rhoE - rho_printed(psi, psib, Dpsi, Dpsib, with_shift=False)))
    control(L, f"{tag} N^(y)i n_mu gamma^mu instead of N^(y)i gamma_t (normalization of gamma_t off by the lapse)",
            nz(rhoE - rho_printed(psi, psib, Dpsi, Dpsib, matrices=[gam_y[i] + Ny[i] * N * gamma_t for i in range(3)])))
    control(L, f"{tag} kinetic sign +(i hbar c/2) in the Sec. IV C bracket",
            nz(rhoE - rho_printed(psi, psib, Dpsi, Dpsib, kin_sign=+1)))
    control(L, f"{tag} mass term -m c^2 in the Sec. IV C bracket",
            nz(rhoE - rho_printed(psi, psib, Dpsi, Dpsib, mass_sign=-1)))
    for Lc in (0, Rational(1, 2), -1):
        Tc, _ = T_upper(gam, ginv, psi, psib, Dpsi, Dpsib, Lcoef=Lc)
        control(L, f"{tag} tensor with {Lc} * g^{{mu nu}} L/sqrt(-g) instead of 1 * (normal derivatives then survive)",
                nz(contract_nn(Tc, n_lo) - rhoP))
        Tcs, _ = T_upper(gam, ginv, psi, psib, Dpsi_s, Dpsib_s, Lcoef=Lc)
        control(L, f"{tag} ... and with {Lc} * g L the rho_E DOES depend on the normal derivative",
                nz(contract_nn(Tcs, n_lo) - contract_nn(Tc, n_lo)))
    Tk, _ = T_upper(gam, ginv, psi, psib, Dpsi, Dpsib, kin=Rational(1, 2))
    control(L, f"{tag} tensor with kinetic prefactor i hbar c/2 instead of i hbar c/4",
            nz(contract_nn(Tk, n_lo) - rhoP))
    Tu, _ = T_upper(gam, ginv, psi, psib, Dpsi, Dpsib, symmetrize=False)
    control(L, f"{tag} unsymmetrized tensor (i hbar c/2) psibar gamma^mu D<->^nu psi - g L: n_mu n_nu sees only the symmetric part",
            nz(contract_nn(Tu, n_lo) - rhoP), discriminating=False)

    # ---------------- (d) measures on the same foliation data
    hy_lo = F["hy_lo"]; Jvec = F["Jvec"]
    gy_lo = Jvec.T * g * Jvec                                                             # metric in adapted coordinates y^Omega = (ct, y^i)
    sg = sp.sqrt(-g.det())
    L.check(f"{tag} (d) invariant sqrt(-g) = |det e|", is_zero(sg - sp.Abs(e.det())))
    L.check(f"{tag} (d) -det g^(y) = N^2 (-det h^(y)_ij)  =>  sqrt(-g^(y)) = N sqrt(-h)", is_zero(-gy_lo.det() - N**2 * (-hy_lo.det())))
    L.check(f"{tag} (d) -det h^(y)_ij > 0 (h^(y)_ij negative definite, sqrt(-h) real)", bool(sp.expand(-hy_lo.det()) > 0))
    # d sigma = d^3y |det dx/dy| (from int d sigma G = int d^4x delta(ct(x) - ct) G);  d Sigma = d sigma sqrt(-g)/N
    L.check(f"{tag} (d) dSigma = dsigma sqrt(-g)/N = d^3y |det(dx/dy)| sqrt(-g)/N = d^3y sqrt(-h)  (squares, both sides > 0)",
            is_zero((Jvec.det()**2 * (-g.det())) / N**2 - (-hy_lo.det())))
    # Sec. IV C: in hypersurface-adapted coordinates the world metric IS g^(y); there sqrt(-g)/N = sqrt(-h)
    gyinv = gy_lo.inv()
    N_adapted = 1 / sp.sqrt(gyinv[0, 0])                                                  # N = (g^{0bar 0bar})^{-1/2} for t = y^0/c
    L.check(f"{tag} (d) lapse is a scalar: N from g^(y)^{{00}} in adapted coordinates equals N", is_zero(N_adapted**2 - N**2))
    L.check(f"{tag} (d) Sec. IV C: in adapted coordinates sqrt(-g)/N = sqrt(-h)  (squares)", is_zero(-gy_lo.det() / N_adapted**2 - (-hy_lo.det())))
    # dsigma eps_E = dSigma rho_E is then definitional (eps_E := (sqrt(-g)/N) rho_E); not re-checked as a tautology.
    control(L, f"{tag} (d) control: dSigma = dsigma sqrt(-g) (lapse dropped) does not give d^3y sqrt(-h)",
            nz(Jvec.det()**2 * (-g.det()) - (-hy_lo.det())))

L.finish()

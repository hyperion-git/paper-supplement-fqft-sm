"""S51 -- Eulerian energy density after the redefinition, Eq. (EnergyAfterRed) (Sec. IV C).

Claim (b): with psi = (-g)^{-1/4} sqrt(N) T_{gamma0}^{-1} chi (Sec. III A), the density eps_E = (sqrt(-g)/N) n_mu n_nu T^{mu nu}
equals Eq. (EnergyAfterRed),
      chibar[ -(i hbar c/2) chiE^{i(y)}_ihat gamma^ihat Dfrak<->^(y)_i + m c^2 ] chi,   chiE^{i(y)}_ihat = chiE^mu_ihat d_mu y^i,
with Dfrak_mu = d_mu + (i/hbar) q A_mu + Gamma^(chi)_mu, Gamma^(chi)_mu = omega^(chi)_{mu IJ}[g^I,g^J]/8 and omega^(chi) of Eq. (modSpin)
evaluated on the boosted vierbein chiE = E Lambda (Sec. III A); facts used in the text: n_mu gamma_chi^mu = gamma^0, n_mu chiE^mu_ihat = 0.

The redefinition depends on position: d_mu of the rescaling f = (-g)^{-1/4} sqrt(N) and of T_{gamma0}^{-1} (through E^(n)_I(x) = n_mu(x) E^mu_I(x))
are tracked on an exact first-order jet:
  * vierbein jet (E0, dE) generic rational (common.test_jet);
  * foliation: n_mu = e_mu^J E^(n)_J at the point with a rational hyperboloid point (rational C^+), d_mu(ct) = n_mu/N0 (rational lapse),
    generic rational d_mu y^i (nonzero shift), and a rational symmetric Hessian d_mu d_nu(ct) -> d_mu N, d_mu n_nu, d_mu E^(n)_I.
    (n_mu = N d_mu ct is hypersurface-orthogonal by construction; the identity itself is pointwise and would not need it.)
  * d_mu f enters as 4 independent symbols df_mu (f0^2 = N/sqrt(-g) exact); chi, chibar and their first derivatives are independent symbols;
    psibar is built as psi^dagger gamma^0 from psi^dagger = f chi^dagger (T^{-1})^dagger (asserting gamma^0 (T^{-1})^dagger gamma^0 = T).
Route A (end-to-end): printed T^{mu nu} with the ORIGINAL D_mu (Gamma_mu from E) on psi(chi), contracted with n n, times sqrt(-g)/N.
Route B: the bracket of the density before the redefinition (S50) on psi(chi).   Oracle: Eq. (EnergyAfterRed) with Gamma^(chi) from Eq. (modSpin) on the boosted-vierbein jet
(independent of the substitution formula T Gamma T^-1 + T d(T^-1) of S35(g); the latter is checked separately as the decomposition).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # steps/
from _energy50 import *                                                             # noqa: F401,F403

L = Ledger("S51", "Eulerian energy density after redefinition, Eq. (EnergyAfterRed) (Sec. IV C)")

CASES = [
    ("seed 1", 1, rational_hyperboloid(Rational(3, 4), (Rational(2, 7), Rational(3, 7), Rational(6, 7))), Rational(9, 4)),
    ("seed 2", 2, rational_hyperboloid(Rational(4, 3), (Rational(2, 3), -Rational(1, 3), Rational(2, 3))), Rational(16, 25)),
]

df = list(symbols("df0:4"))

for label, seed, En, N0 in CASES:
    tag = f"[{label}]"
    V = test_jet(seed)
    E, e, g, ginv, gam = V.E0, V.e0, V.g0, V.ginv0, V.gam
    F = foliation_jet(V, En, N0, seed)
    n_lo, n_up, N, Ny, dct, dy, dx, tau, dEn = F["n_lo"], F["n_up"], F["N"], F["Ny"], F["dct"], F["dy"], F["dx"], F["tau"], F["dEn"]
    Gsp = Gamma_spinor(V.om, +1)
    # ---------------- invariants
    L.check(f"{tag} invariant e^T E = 1", is_zero(e.T * E - I4))
    L.check(f"{tag} invariant nabla_mu gamma^nu = 0 (all mu, nu) for (E, Gamma)", is_zero(nabla_gamma(gam, V.dgam, V.Gam, Gsp)))
    L.check(f"{tag} invariant n_mu n^mu = 1 and E^(n)_I = n_mu E^mu_I", is_zero((n_lo.T * n_up)[0, 0] - 1) and is_zero(E.T * n_lo - En))
    L.check(f"{tag} invariant completeness delta = tau d(ct) + d_i x d y^i", is_zero(tau * dct.T + sum((dx[i] * dy[i].T for i in range(3)), zeros(4)) - I4))
    L.check(f"{tag} data: lapse N = {N0} (!= 1) exactly, shift N^(y)i != 0", is_zero(N - N0) and any(sp.expand(v) != 0 for v in Ny))
    L.check(f"{tag} invariant: the jet keeps E^(n) on the unit hyperboloid, E^(n) eta d_mu E^(n) = 0", is_zero(Matrix([(En.T * eta * dEn[mu])[0, 0] for mu in IDX])))
    L.check(f"{tag} data: d_mu E^(n)_I != 0 (position-dependent boost exercised)", any(nz(dEn[mu]) for mu in IDX))
    # ---------------- redefinition jet
    S0, dS = K_jet(En, dEn)                                                   # S = T_{gamma0}^{-1}
    T0 = S0.inv()
    dT = [-(T0 * dS[mu] * T0) for mu in IDX]
    L.check(f"{tag} T^-1 rational and equal to common.K_matrix(E^(n), +)", is_zero(S0 - K_matrix(En, +1)[0]) and all(sp.re(x).is_Rational and sp.im(x).is_Rational for x in S0))
    L.check(f"{tag} gamma^0 (T^-1)^dagger gamma^0 = T and gamma^0 d(T^-1)^dagger gamma^0 = dT  (=> psibar = f chibar T)",
            is_zero(gamma[0] * dagger(S0) * gamma[0] - T0) and all(is_zero(gamma[0] * dagger(dS[mu]) * gamma[0] - dT[mu]) for mu in IDX))
    sg = sp.Abs(e.det())                                                      # sqrt(-g), rational
    f0 = sqrt(N0 / sg)
    L.check(f"{tag} invariant sqrt(-g) K gamma^0 gamma_t K = 1 (defining equation of K, Sec. III)",
            is_zero(sg * (f0 * S0) * gamma[0] * sum((dct[mu] * gam[mu] for mu in IDX), zeros(4)) * (f0 * S0) - I4))
    chi, chib, dchi, dchib = spinor_symbols("x")
    psi = f0 * S0 * chi
    dpsi = [df[mu] * S0 * chi + f0 * dS[mu] * chi + f0 * S0 * dchi[mu] for mu in IDX]
    # psi^dagger = f chi^dagger S^dagger; psibar = psi^dagger gamma^0, chibar = chi^dagger gamma^0  =>  psibar = f chibar (gamma^0 S^dagger gamma^0)
    psib = f0 * chib * gamma[0] * dagger(S0) * gamma[0]
    dpsib = [df[mu] * chib * gamma[0] * dagger(S0) * gamma[0] + f0 * dchib[mu] * gamma[0] * dagger(S0) * gamma[0]
             + f0 * chib * gamma[0] * dagger(dS[mu]) * gamma[0] for mu in IDX]
    # ---------------- route A: printed tensor on psi(chi), original D
    Dpsi, Dpsib = covariant(psi, psib, dpsi, dpsib, Gsp)
    T, _ = T_upper(gam, ginv, psi, psib, Dpsi, Dpsib)
    epsA = sp.expand(sg / N * contract_nn(T, n_lo))
    # ---------------- boosted vierbein jet and Eq. (modSpin)
    M = Lambda_of(T0, S0)
    dM = []
    for mu in IDX:
        Mm = zeros(4)
        for I in IDX:
            A_ = (dT[mu] * gamma[I] * S0 + T0 * gamma[I] * dS[mu]).applyfunc(sp.expand)
            for J in IDX:
                Mm[I, J] = sp.expand((A_ * eta[J, J] * gamma[J]).trace() / 4)
        dM.append(Mm)
    chiE = E * M
    dchiE = [V.dE[mu] * M + E * dM[mu] for mu in IDX]
    gam_chi = gamma_world(chiE)
    dgam_chi = [[sum((dchiE[mu][nu, I] * gamma[I] for I in IDX), zeros(4)) for nu in IDX] for mu in IDX]
    om_chi = V.spin_connection(chiE, dchiE)
    Gchi = Gamma_spinor(om_chi, +1)
    L.check(f"{tag} invariant chiE eta chiE^T = g^{{mu nu}}", is_zero(chiE * eta * chiE.T - ginv))
    L.check(f"{tag} invariant nabla_mu gamma_chi^nu = 0 (all mu, nu) for (chiE, Gamma^(chi) from modSpin)", is_zero(nabla_gamma(gam_chi, dgam_chi, V.Gam, Gchi)))
    L.check(f"{tag} gamma_chi^mu = T gamma^mu T^-1 = chiE^mu_J gamma^J", all(is_zero(T0 * gam[mu] * S0 - gam_chi[mu]) for mu in IDX))
    L.check(f"{tag} Sec. IV C: n_mu gamma_chi^mu = gamma^0", is_zero(sum((n_lo[mu] * gam_chi[mu] for mu in IDX), zeros(4)) - gamma[0]))
    L.check(f"{tag} Sec. IV C: n_mu chiE^mu_ihat = 0 and chiE^mu_0 = n^mu", is_zero(n_lo.T * chiE[:, 1:]) and is_zero(chiE[:, 0] - n_up))
    chiEy = [[sum(chiE[mu, I] * dy[i][mu] for mu in IDX) for I in IDX] for i in range(3)]   # chiE^{i(y)}_I
    L.check(f"{tag} chiE^{{i(y)}}_0 = n^mu d_mu y^i = -N^(y)i/N (nonzero: the gamma^0 admixture of gamma_chi^(y)i)",
            all(is_zero(chiEy[i][0] + Ny[i] / N) for i in range(3)))
    Msp = [sum((chiEy[i][I] * gamma[I] for I in (1, 2, 3)), zeros(4)) for i in range(3)]     # chiE^{i(y)}_ihat gamma^ihat

    def eps_printed(Gc, mass_factor=1, matrices=None):
        """Eq. (EnergyAfterRed): chibar[-(i hbar c/2) chiE^{i(y)}_ihat gamma^ihat Dfrak<->^(y)_i + m c^2] chi  with connection Gc."""
        Dchi, Dchib = covariant(chi, chib, dchi, dchib, Gc)
        mats = matrices if matrices is not None else Msp
        tot = sum(dx[i][nu] * sbil(chib, mats[i], Dchi[nu], Dchib[nu], chi) for i in range(3) for nu in IDX)
        return sp.expand(-(i_unit * hbar * c / 2) * tot + mass_factor * m * c**2 * (chib * chi)[0, 0])

    epsP = eps_printed(Gchi)
    # ---------------- main claims
    L.check(f"{tag} (b) derivative of the rescaling cancels: d eps_E / d(df_mu) = 0 for all mu (symmetrized bilinear)",
            all(is_zero(sp.diff(epsA, df[mu])) for mu in IDX))
    L.check(f"{tag} (b) MAIN: (sqrt(-g)/N) n n T^{{mu nu}}[psi(chi)] = Eq.(EnergyAfterRed) with Gamma^(chi) from Eq.(modSpin)", is_zero(epsA - epsP))
    gamma_t = sum((dct[mu] * gam[mu] for mu in IDX), zeros(4))
    gam_y = [sum((dy[i][mu] * gam[mu] for mu in IDX), zeros(4)) for i in range(3)]
    rho_before = -(i_unit * hbar * c / 2) * sum(dx[i][nu] * sbil(psib, gam_y[i] + Ny[i] * gamma_t, Dpsi[nu], Dpsib[nu], psi) for i in range(3) for nu in IDX) \
        + m * c**2 * (psib * psi)[0, 0]
    L.check(f"{tag} (b) route B: Sec. IV C form on psi(chi) = Eq.(EnergyAfterRed)", is_zero(sg / N * rho_before - epsP))
    L.check(f"{tag} (b) prefactors: (sqrt(-g)/N) f^2 = 1 and the mass term -> m c^2 chibar chi", is_zero(sg / N * f0**2 - 1))
    L.check(f"{tag} (b) shift cancels algebraically: T (gamma^(y)i + N^(y)i gamma_t) T^-1 = chiE^{{i(y)}}_ihat gamma^ihat",
            all(is_zero(T0 * (gam_y[i] + Ny[i] * gamma_t) * S0 - Msp[i]) for i in range(3)))
    # ---------------- which part of d(T^-1) survives: the boosted spin connection
    G_conj = [T0 * Gsp[mu] * S0 for mu in IDX]                               # T Gamma T^-1 (no derivative of the boost)
    L.check(f"{tag} (b) decomposition: Gamma^(chi)_mu[modSpin] - T Gamma_mu T^-1 = T d_mu(T^-1) for all mu (boost derivative = connection change)",
            all(is_zero(Gchi[mu] - G_conj[mu] - T0 * dS[mu]) for mu in IDX))
    Delta = sp.expand(epsP - eps_printed(G_conj))
    Delta_formula = sp.expand(-(i_unit * hbar * c / 2) * sum(dx[i][nu] * (chib * acomm(Msp[i], T0 * dS[nu]) * chi)[0, 0] for i in range(3) for nu in IDX))
    L.check(f"{tag} (b) the boost-derivative part enters only as -(i hbar c/2) chibar {{chiE^{{i(y)}}_ihat gamma^ihat, T d^(y)_i(T^-1)}} chi", is_zero(Delta - Delta_formula))
    L.check(f"{tag} (b) and it is nonzero on this data (so the redefinition's derivative matters)", nz(Delta))
    # generator content of T d_mu(T^-1): boost part (gamma^0 gamma^ihat) and Thomas-Wigner rotation part ([gamma^ihat, gamma^jhat])
    rot = any(nz((T0 * dS[mu] * comm(gamma[a], gamma[b])).trace()) for mu in IDX for a in (1, 2, 3) for b in (1, 2, 3) if a < b)
    bst = any(nz((T0 * dS[mu] * gamma[0] * gamma[a]).trace()) for mu in IDX for a in (1, 2, 3))
    L.note(f"{tag} T d_mu(T^-1) contains boost generators: {bst}; rotation generators: {rot}")
    # ---------------- controls
    control(L, f"{tag} Gamma^(chi) -> T Gamma T^-1 (derivative of the position-dependent boost dropped)", nz(epsA - eps_printed(G_conj)))
    control(L, f"{tag} Dfrak with the ORIGINAL Gamma_mu (vierbein not boosted in the spin connection)", nz(epsA - eps_printed(Gsp)))
    control(L, f"{tag} Gamma^(chi) = -omega^(chi)[g,g]/8 (alternative slot-I omega)", nz(epsA - eps_printed([-G for G in Gchi])))
    control(L, f"{tag} full gamma_chi^(y)i = chiE^{{i(y)}}_J gamma^J (keeping the gamma^0 admixture) instead of chiE^{{i(y)}}_ihat gamma^ihat",
            nz(epsA - eps_printed(Gchi, matrices=[Msp[i] + chiEy[i][0] * gamma[0] for i in range(3)])))
    control(L, f"{tag} lapse-redshifted rest energy N m c^2 instead of m c^2", nz(epsA - eps_printed(Gchi, mass_factor=N)))
    # one-sided bilinear keeps d f: psibar M (D psi) only
    one_sided = sum(dx[i][nu] * (psib * (gam_y[i] + Ny[i] * gamma_t) * Dpsi[nu])[0, 0] for i in range(3) for nu in IDX)
    control(L, f"{tag} one-sided (unsymmetrized) bilinear psibar M D psi: d f terms do NOT cancel", any(nz(sp.diff(sp.expand(one_sided), df[mu])) for mu in IDX))
    # rescaling without sqrt(N): psi = (-g)^{-1/4} T^{-1} chi
    f0b = 1 / sqrt(sg)
    psi_b = f0b * S0 * chi
    dpsi_b = [df[mu] * S0 * chi + f0b * dS[mu] * chi + f0b * S0 * dchi[mu] for mu in IDX]
    psib_b = f0b * chib * T0
    dpsib_b = [df[mu] * chib * T0 + f0b * dchib[mu] * T0 + f0b * chib * dT[mu] for mu in IDX]
    Tb, _ = T_upper(gam, ginv, psi_b, psib_b, *covariant(psi_b, psib_b, dpsi_b, dpsib_b, Gsp))
    control(L, f"{tag} rescaling (-g)^(-1/4) without sqrt(N): lapse prefactor does not drop out", nz(sg / N * contract_nn(Tb, n_lo) - epsP))

L.finish()

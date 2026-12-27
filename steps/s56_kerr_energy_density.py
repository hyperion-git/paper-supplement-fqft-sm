"""S56 -- Kerr worked example, Eulerian energy density and Hamiltonian density (Sec. IV C, Appendix A 1).

 (e) For the boosted (ZAMO) vierbein, the spin-connection part of Eq. (EnergyAfterRed), chiE^mu_k chibar {gamma^k, Gamma^(chi)_mu} chi,
     vanishes identically, so eps_E^Kerr is the printed expression (Eq. (EnergyKerr)) with ordinary partial derivatives.
     Sub-steps of the argument in Sec. IV C: {g^k,[g^0,g^j]} = -2 g^0 [g^k,g^j]; omega^(chi)_{k0j} = -K_kj with K symmetric;
     totally antisymmetric spatial part eps^{kij} omega^(chi)_{kij} = 0.
     Route 1 (chi side): Eq. (EnergyAfterRed) with chiE and omega^(chi) (slot J, Eq. (modSpin)).
     Route 2 (psi side): the density before the redefinition, which S50 shows to equal (sqrt(-g)/N) n_mu n_nu T^{mu nu}, with Carter's
     tetrad and its own omega, substituted psi = (-g)^(-1/4) sqrt(N) T^{-1} chi -- independent of chiE, Eq. (modSpin) and
     Eq. (EnergyAfterRed).
 (h) N n^mu omega^(chi)_{mu ihat jhat} for Kerr, closed form; shift and spin-rotation terms in H (Sec. IV C) non-zero, zero for a = 0.
     Seam: H = (i hbar/2) chi^dag d<->_t chi - L with L from Eq. (LagAfterADM) equals the printed decomposition of Sec. IV C.
Invariants first: chiE jets reproduce the Kerr metric jets, omega antisymmetric, nabla_mu gamma^nu = 0.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _kerr55 import *   # noqa: F401,F403

L = Ledger("S56", "Kerr: eps_E without spin-connection term, H = N eps_E + shift + spin-rotation, closed form of N n.omega")
ii = sp.I
ginv = ginv_sym(g)
n_up = ginv * n_lo
EC, EZ = carter_E(), zamo_E()
chiE_sym = chiE_of(EC)
th = symbols("theta", real=True)
_expl = {S: sp.sin(th), C: sp.cos(th), sD: sp.sqrt(Delta), rho: sp.sqrt(r**2 + a**2 * sp.cos(th)**2),
         sA: sp.sqrt((r**2 + a**2)**2 - a**2 * Delta * sp.sin(th)**2)}


def chain_rule_ok(Esym, pt):
    """chain-rule derivative of a symbolic vierbein = plain sp.diff of its explicit sin/cos/sqrt form (exact at pt)."""
    for mu in (1, 2):
        Dc = at_point(Dmat(Esym, mu), pt)
        De = Esym.applyfunc(lambda x: (sp.diff(x.xreplace(_expl), r if mu == 1 else th))
                            .xreplace({sp.sin(th): pt.S, sp.cos(th): pt.C}).xreplace({r: pt.r, rS: pt.rS, a: pt.a}))
        if not is_zero_exact(Dc - De):
            return False
    return True


def jet_checks(label, Esym, pt):
    V = vierbein_jet(Esym, pt)
    g0, dg, _ = metric_jets(g, pt)
    ok_metric = is_zero_exact(V.g0 - g0) and all(is_zero_exact(V.dg[mu] - dg[mu]) for mu in IDX)
    ok_anti = all(sp.expand(V.om[mu][I_][J_] + V.om[mu][J_][I_]) == 0 for mu in IDX for I_ in IDX for J_ in IDX)
    ok_nab = all(is_zero_exact(x) for row in nabla_gamma_residual(V, +1) for x in row)
    L.check(f"[{pt.label}] invariants for {label}: jets reproduce Kerr (g, dg); omega_{{mu IJ}} antisymmetric; nabla_mu gamma^nu = 0",
            ok_metric and ok_anti and ok_nab)
    return V


def contraction(V, Gs=None):
    """sum_{k=1..3} sum_mu E^mu_k {gamma^k, Gamma_mu}  (the spin-connection part of EnergyAfterRed)."""
    Gs = Gs if Gs is not None else Gamma_spinor(V.om, +1)
    return sum((V.E0[mu, k] * acomm(gamma[k], Gs[mu]) for k in (1, 2, 3) for mu in IDX), zeros(4))


# ----------------------------------------------------------------------------- bilinear densities
# B = sum_mu chi^dag P_mu d_mu chi + sum_mu (d_mu chi^dag) Q_mu chi + chi^dag R chi
def bil(P=None, Q=None, R=None):
    return ([P[mu] if P else zeros(4) for mu in IDX], [Q[mu] if Q else zeros(4) for mu in IDX], R if R is not None else zeros(4))


def bil_gamma(X, Gs):
    """chibar X^mu Dfrak<->_mu chi = chibar X^mu (d chi + Gamma chi) - (d chibar - chibar Gamma) X^mu chi."""
    return bil([gamma[0] * X[mu] for mu in IDX], [-gamma[0] * X[mu] for mu in IDX],
               gamma[0] * sum((X[mu] * Gs[mu] + Gs[mu] * X[mu] for mu in IDX), zeros(4)))


def bil_add(*terms):
    out = bil()
    for cf, B in terms:
        out = ([out[0][mu] + cf * B[0][mu] for mu in IDX], [out[1][mu] + cf * B[1][mu] for mu in IDX], out[2] + cf * B[2])
    return out


def bil_eq(A, B):
    return all(is_zero_exact(A[0][mu] - B[0][mu]) and is_zero_exact(A[1][mu] - B[1][mu]) for mu in IDX) and is_zero_exact(A[2] - B[2])


ZERO4 = [zeros(4) for _ in IDX]
coef_printed = [None, sD / rho, 1 / rho, rho / (sA * S)]      # Eq. (EnergyKerr)


def eps_printed(pt, coefs=None):
    cf = coefs or coef_printed
    X = [zeros(4)] + [-(ii * hbar * c / 2) * pt(cf[i]) * gamma[i] for i in (1, 2, 3)]
    return bil_add((1, bil_gamma(X, ZERO4)), (1, bil(R=m * c**2 * gamma[0])))


def eps_after_red(V, Gs):
    """Eq. (EnergyAfterRed): chibar[-(i hbar c/2) chiE^i_k gamma^k Dfrak<->_i + m c^2] chi, i = spatial y = x^i."""
    X = [zeros(4)] + [-(ii * hbar * c / 2) * sum((V.E0[i, k] * gamma[k] for k in (1, 2, 3)), zeros(4)) for i in (1, 2, 3)]
    return bil_add((1, bil_gamma(X, Gs)), (1, bil(R=m * c**2 * gamma[0])))


def eps_psi_route(pt, VC, flip=+1, boost=True):
    """Route 2: eps_E = (sqrt(-g)/N) psibar[-(i hbar c/2)(gamma^nu - (n.gamma) n^nu) D<->_nu + m c^2] psi with Carter's gamma^mu, Gamma_mu,
    psi = A chi, psibar = chibar B, A = s C0 (1 + X), B = s C0 (1 - X), s^2 = N/sqrt(-g), C0^2 = (E0+1)/2; Phi = s^2 C0^2 and
    s C0 d(s C0) = d(Phi)/2 keep everything rational.  flip=-1: opposite rapidity; boost=False: rescaling only."""
    En = En_of(EC)
    Xs = flip * Xboost(En) if boost else zeros(4)
    Phi = (N / sqrt_mg) * ((En[0] + 1) / 2 if boost else 1)
    X0 = pt(Xs)
    dX = [pt(Dmat(Xs, mu)) for mu in IDX]
    Ph0 = pt(Phi)
    dPh = [pt(Dop(Phi, mu)) for mu in IDX]
    pref = pt(sqrt_mg / N)
    GC = Gamma_spinor(VC.om, +1)
    gw = VC.gam                                                  # Carter gamma^mu at pt
    nl, nu_ = pt(n_lo), pt(n_up)
    ngam = sum((nl[mu] * gw[mu] for mu in IDX), zeros(4))
    Y = [gw[nu] - ngam * nu_[nu] for nu in IDX]                  # h^{nu mu} gamma_mu
    Pp, Qp, Rp = [], [], zeros(4)
    k = -(ii * hbar * c / 2)
    for nu in IDX:
        BYA = Ph0 * (I4 - X0) * Y[nu] * (I4 + X0)
        BYdA = (I4 - X0) * Y[nu] * (dPh[nu] / 2 * (I4 + X0) + Ph0 * dX[nu])
        dBYA = (dPh[nu] / 2 * (I4 - X0) - Ph0 * dX[nu]) * Y[nu] * (I4 + X0)
        conn = Ph0 * (I4 - X0) * (Y[nu] * GC[nu] + GC[nu] * Y[nu]) * (I4 + X0)
        Pp.append(pref * k * gamma[0] * BYA)
        Qp.append(-pref * k * gamma[0] * BYA)
        Rp += pref * k * gamma[0] * (BYdA - dBYA + conn)
    Rp += pref * m * c**2 * gamma[0] * Ph0 * (I4 - X0) * (I4 + X0)
    return (Pp, Qp, Rp)


# ============================================================================ invariants + (e)
L.note("--- invariants and (e)")
k_, j_ = symbols("k j")
L.check("(e) {gamma^k, [gamma^0, gamma^j]} = -2 gamma^0 [gamma^k, gamma^j] for all spatial k, j (Sec. IV C)",
        all(is_zero_exact(acomm(gamma[k], comm(gamma[0], gamma[j])) + 2 * gamma[0] * comm(gamma[k], gamma[j])) for k in (1, 2, 3) for j in (1, 2, 3)))
L.check("(e) {gamma^k, gamma^i gamma^j} = 0 for i != j and k in {i, j} (only the totally antisymmetric part of omega_kij survives)",
        all(is_zero_exact(acomm(gamma[k], gamma[i] * gamma[j])) for k in (1, 2, 3) for i in (1, 2, 3) for j in (1, 2, 3) if i != j and k in (i, j)))
eps3 = lambda k, i, j: sp.LeviCivita(k, i, j)
for pt in PTS + [PT_SCHW]:
    if pt in (PTS[0], PTS_ERGO[0]):
        L.check(f"[{pt.label}] chain-rule derivative of chiE and of Carter's tetrad = plain sp.diff (exact)",
                chain_rule_ok(chiE_sym, pt) and chain_rule_ok(EC, pt))
    V = jet_checks("chiE (boosted Carter)", chiE_sym, pt)
    VsI = V.spin_connection(V.E0, V.dE, slot="I")
    Vtmp = type("Vtmp", (), {})()
    Vtmp.__dict__.update(V.__dict__)
    Vtmp.om = VsI
    control(L, f"[{pt.label}] nabla_mu gamma^nu = 0 with the alternative slot-I omega", not all(is_zero_exact(x) for row in nabla_gamma_residual(Vtmp, +1) for x in row))
    Gs = Gamma_spinor(V.om, +1)
    Sm = contraction(V, Gs)
    L.check(f"[{pt.label}] (e) chiE^mu_k {{gamma^k, Gamma^(chi)_mu}} = 0 exactly (spin-connection part of EnergyAfterRed)", is_zero_exact(Sm))
    L.check(f"[{pt.label}] (e) chiE^0_k = 0, so the mu-sum is the spatial y-sum of EnergyAfterRed", is_zero_exact(V.E0[0, 1:]))
    # sub-steps of the Sec. IV C argument
    dN = [pt(Dop(N, mu)) for mu in IDX]
    nab_n = Matrix(4, 4, lambda mu, nu: (dN[mu] if nu == 0 else 0) - pt(N) * V.Gam[0][mu][nu])   # nabla_mu n_nu
    Kx = Matrix(3, 3, lambda k, j: sum(V.E0[mu, k + 1] * V.E0[nu, j + 1] * nab_n[mu, nu] for mu in IDX for nu in IDX))
    om_k0j = Matrix(3, 3, lambda k, j: sum(V.E0[mu, k + 1] * V.om[mu][0][j + 1] for mu in IDX))
    L.check(f"[{pt.label}] (e) K_kj = chiE_k chiE_j nabla n symmetric, omega^(chi)_{{k0j}} = -K_kj (mixed terms drop)",
            is_zero_exact(Kx - Kx.T) and is_zero_exact(om_k0j + Kx))
    tot = sum(eps3(k, i, j) * sum(V.E0[mu, k] * V.om[mu][i][j] for mu in IDX) for k in (1, 2, 3) for i in (1, 2, 3) for j in (1, 2, 3))
    L.check(f"[{pt.label}] (e) totally antisymmetric spatial part eps^{{kij}} chiE^mu_k omega^(chi)_{{mu ij}} = 0", sp.expand(tot) == 0)
    # bilinear forms: route 1 (EnergyAfterRed) and route 2 (psi side) vs the printed eps_E^Kerr
    B1 = eps_after_red(V, Gs)
    L.check(f"[{pt.label}] (e) route 1: EnergyAfterRed (with Gamma^(chi)) = printed eps_E^Kerr, all coefficient matrices", bil_eq(B1, eps_printed(pt)))
    VC = jet_checks("Carter", EC, pt) if pt in (PTS[0], PTS_ERGO[0], PT_SCHW) else vierbein_jet(EC, pt)
    B2 = eps_psi_route(pt, VC)
    L.check(f"[{pt.label}] (e) route 2: density before the redefinition (S50) with Carter + psi = (-g)^(-1/4) sqrt(N) T^-1 chi = printed eps_E^Kerr",
            bil_eq(B2, eps_printed(pt)))
    if pt is PT_SCHW:
        continue
    control(L, f"[{pt.label}] (e) route 2 with the opposite rapidity", not bil_eq(eps_psi_route(pt, VC, flip=-1), eps_printed(pt)))
    control(L, f"[{pt.label}] (e) route 2 with Carter's tetrad and the rescaling only (no boost)", not bil_eq(eps_psi_route(pt, VC, boost=False), eps_printed(pt)))
    control(L, f"[{pt.label}] (e) spin-connection contraction with Carter's (unboosted) tetrad", not is_zero_exact(contraction(VC)))
    control(L, f"[{pt.label}] (e) printed eps_E^Kerr with coefficient sqrt(rho^2/A) sin instead of /sin",
            not bil_eq(B1, eps_printed(pt, [None, sD / rho, 1 / rho, rho * S / sA])))
    control(L, f"[{pt.label}] (e) printed eps_E^Kerr with Delta/rho^2 instead of sqrt(Delta/rho^2)",
            not bil_eq(B1, eps_printed(pt, [None, sD**2 / rho**2, 1 / rho, rho / (sA * S)])))
    control(L, f"[{pt.label}] (e) contraction with the slot-I omega (Gamma -> -Gamma): zero either way",
            not is_zero_exact(contraction(V, Gamma_spinor(VsI, +1))), expect="ND")

# controls with non-diagonal spatial dreibeins (what the vanishing really rests on)
L.note("--- (e) non-diagonal dreibeins: theta-dependent rotation of ZAMO, and the Carter x generic-boost start of S55 (d)")
Rth = eye(4)
Rth[1, 1], Rth[1, 3], Rth[3, 1], Rth[3, 3] = C, -S, S, C          # rotation by angle theta in the 1-3 plane
Erot = EZ * Rth


def boost_matrix(beta):
    beta = Matrix(beta)
    b2 = (beta.T * beta)[0, 0]
    gm = 1 / sp.sqrt(1 - b2)
    B = eye(4)
    B[0, 0] = gm
    for i in range(3):
        B[0, i + 1] = B[i + 1, 0] = gm * beta[i]
        for j in range(3):
            B[i + 1, j + 1] = (1 if i == j else 0) + (gm - 1) * beta[i] * beta[j] / b2
    return B


Lgen = boost_matrix([sp.Rational(6, 35), sp.Rational(9, 35), sp.Rational(18, 35)])
Rconst = eye(4)
Rconst[1:, 1:] = Matrix([[sp.Rational(1, 3), sp.Rational(-2, 3), sp.Rational(2, 3)], [sp.Rational(2, 3), sp.Rational(-1, 3), sp.Rational(-2, 3)],
                         [sp.Rational(2, 3), sp.Rational(2, 3), sp.Rational(1, 3)]])
chiE_gen = chiE_of(EC * Lgen)
chiE_rot = chiE_of(EC * Rconst)
for pt in (PTS[0], PTS_ERGO[0]):
    L.check(f"[{pt.label}] chain-rule derivative of the rotated ZAMO and of chiE(Carter.Lgen) = plain sp.diff", chain_rule_ok(Erot, pt) and chain_rule_ok(chiE_gen, pt))
    Vr = jet_checks("ZAMO rotated by theta in the 1-3 plane", Erot, pt)
    control(L, f"[{pt.label}] (e) contraction vanishes for the ZAMO frame rotated by a theta-dependent angle (non-diagonal dreibein)", not is_zero_exact(contraction(Vr)))
    Vg = jet_checks("chiE from the start Carter.Lgen (generic boost)", chiE_gen, pt)
    Sg = contraction(Vg)
    L.check(f"[{pt.label}] (e) start Carter.Lgen: chiE'_0 = n but the spin-connection contraction does NOT vanish (Wigner rotation R(x))",
            not is_zero_exact(Sg))
    totg = sp.expand(sum(eps3(k, i, j) * sum(Vg.E0[mu, k] * Vg.om[mu][i][j] for mu in IDX) for k in (1, 2, 3) for i in (1, 2, 3) for j in (1, 2, 3)))
    L.check(f"[{pt.label}] (e) start Carter.Lgen: the surviving term is exactly (1/2) eps^{{kij}} omega'_{{kij}} gamma^1 gamma^2 gamma^3 "
            f"(mixed part still drops), eps^{{kij}} omega'_{{kij}} = {totg}", totg != 0 and is_zero_exact(Sg - totg / 2 * gamma[1] * gamma[2] * gamma[3]))
    Vc = jet_checks("chiE from the start Carter.Rconst (constant rotation)", chiE_rot, pt)
    L.check(f"[{pt.label}] (e) start Carter.Rconst (constant rotation): non-diagonal dreibein, contraction still 0 (diagonal is sufficient, not necessary)",
            is_zero_exact(contraction(Vc)) and not is_zero_exact(Vc.E0[1:, 1:] - sp.diag(*[Vc.E0[i, i] for i in (1, 2, 3)])))

# ============================================================================ (h) N n^mu omega^(chi)_{mu IJ}
L.note("--- (h) spin-rotation coupling and shift")
# symbolic: d_0 and d_phi annihilate chiE, so omega_{mu IJ} = g_{nu lam} chiE^lam_I Gam^nu_{mu s} chiE^s_J for mu in {0, 3}
Nn = (N**2 * ginv[:, 0])                                       # N n^mu = N^2 g^{mu 0} = (1, 0, 0, Omega)
L.check("(h) N n^mu = (1, 0, 0, -N^phi) = tau^mu - N^mu (symbolic)", zero_symbolic(Nn - Matrix([1, 0, 0, -Nphi_claim])))
dg_sym = [Dmat(g, mu) for mu in IDX]
GamS = {mu: [[sum(ginv[nu, rr] * (dg_sym[s][rr, mu] - dg_sym[rr][mu, s]) for rr in IDX) / 2 for s in IDX] for nu in IDX] for mu in (0, 3)}
Gn = Matrix(4, 4, lambda nu, s: sum(Nn[mu] * GamS[mu][nu][s] for mu in (0, 3)))  # (N n^mu Gam^nu_{mu s})
omh = chiE_sym.T * g * Gn * chiE_sym                            # omh[I, J] = N n^mu omega^(chi)_{mu IJ}
varpi = sA * S / rho                                            # sqrt(-g_phiphi)
eN = [None, sD / rho, 1 / rho]                                  # chiE^r_1, chiE^theta_2
pred = zeros(4)
for k in (1, 2):
    pred[k, 3] = varpi / 2 * eN[k] * Dop(Nphi_claim, k)
    pred[3, k] = -pred[k, 3]
    pred[0, k] = eN[k] * Dop(N, k)                               # N n^mu omega_{mu 0 k} = chiE_k(N) (Eulerian acceleration)
    pred[k, 0] = -pred[0, k]
L.check("(h) closed form (Cartan structure eqs., signs predicted): N n.omega_{k3} = +(1/2) varpi chiE^i_k d_i N^phi (k=1,2), N n.omega_{12} = 0, "
        "N n.omega_{0k} = chiE^i_k d_i N, varpi = sqrt(A) sin/rho  (symbolic identity, all 16 entries)", zero_symbolic(omh - pred))
om13 = rS * a * sD * S * (P * (3 * r**2 - a**2) + a**2 * (a**2 - r**2) * S**2) / (2 * rho**2 * sA**3)
om23 = -rS * a**3 * r * sD**2 * S**2 * C / (rho**2 * sA**3)
L.check("(h) explicit: N n.omega_13 = r_S a sqrt(Delta) sin[(r^2+a^2)(3r^2-a^2) + a^2(a^2-r^2) sin^2]/(2 rho^2 A^(3/2)), "
        "N n.omega_23 = -r_S a^3 r Delta sin^2 cos/(rho^2 A^(3/2))  (symbolic)", zero_symbolic(Matrix([omh[1, 3] - om13, omh[2, 3] - om23])))
control(L, "(h) closed form with the opposite overall sign of the k3 components", not zero_symbolic(omh[1, 3] + pred[1, 3]))
# H_sr as a spin coupling
w = {(1, 2): symbols("w12"), (1, 3): symbols("w13"), (2, 3): symbols("w23")}
Wm = zeros(4)
for (i, j), v in w.items():
    Wm[i, j], Wm[j, i] = v, -v
Sig = [None, *[sp.diag(s_, s_) for s_ in (sigma_x, sigma_y, sigma_z)]]
Hsr = -(ii * hbar * c / 8) * sum((Wm[i, j] * comm(gamma[i], gamma[j]) for i in (1, 2, 3) for j in (1, 2, 3)), zeros(4))
L.check("(h) -(i hbar c/8) w_ij [g^i,g^j] = (hbar c/2)(-w23 Sigma^1 + w13 Sigma^2 - w12 Sigma^3), Sigma^k = diag(sigma^k, sigma^k)",
        is_zero_exact(Hsr - (hbar * c / 2) * (-w[(2, 3)] * Sig[1] + w[(1, 3)] * Sig[2] - w[(1, 2)] * Sig[3])))
for pt in PTS + [PT_SCHW]:
    V = vierbein_jet(chiE_sym, pt)
    Nn0 = pt(N)**2 * V.ginv0[:, 0]
    omh_pt = Matrix(4, 4, lambda I_, J_: sum(Nn0[mu] * V.om[mu][I_][J_] for mu in IDX))
    L.check(f"[{pt.label}] (h) jet route (derivatives included) = algebraic symbolic omh at the point", is_zero_exact(omh_pt - pt(omh)))
    vals = (pt(omh[1, 3]), pt(omh[2, 3]), pt(Nphi_claim))
    if pt is PT_SCHW:
        L.check(f"[{pt.label}] (h) a = 0: N n.omega_ij = 0 and N^phi = 0 (H = N eps_E)", all(v_ == 0 for v_ in vals) and pt(omh[1, 2]) == 0)
    else:
        L.check(f"[{pt.label}] (h) N n.omega_13 = {vals[0]}, N n.omega_23 = {vals[1]}, N^phi = {vals[2]}: all non-zero, N n.omega_12 = 0",
                all(v_ != 0 for v_ in vals) and pt(omh[1, 2]) == 0)

# ============================================================================ seam: Sec. IV C from Eq. (LagAfterADM)
L.note("--- seam: H from Eq. (LagAfterADM) vs the printed relation of Sec. IV C (free fermion)")
for pt in PTS + [PT_SCHW]:
    V = vierbein_jet(chiE_sym, pt)
    Gs = Gamma_spinor(V.om, +1)
    N0, Nsh = pt(N), pt(Matrix([0, 0, 0, Nphi_claim]))
    gchi = gamma_world(V.E0)                                   # gamma_chi^mu = chiE^mu_J gamma^J
    XL = [(ii * hbar * c / 2) * gamma[0]] + [(ii * hbar * c / 2) * N0 * gchi[i] for i in (1, 2, 3)]   # tau = delta_0
    Lag = bil_add((1, bil_gamma(XL, Gs)), (1, bil(R=-N0 * m * c**2 * gamma[0])))
    Schr = bil([(ii * hbar * c / 2) * I4 if mu == 0 else zeros(4) for mu in IDX], [-(ii * hbar * c / 2) * I4 if mu == 0 else zeros(4) for mu in IDX])
    Hder = bil_add((1, Schr), (-1, Lag))
    omh_pt = pt(omh)
    shift = bil([(ii * hbar * c / 2) * Nsh[mu] * I4 for mu in IDX], [-(ii * hbar * c / 2) * Nsh[mu] * I4 for mu in IDX])
    spin = bil(R=-(ii * hbar * c / 8) * sum((omh_pt[i, j] * comm(gamma[i], gamma[j]) for i in (1, 2, 3) for j in (1, 2, 3)), zeros(4)))
    Hpr = bil_add((N0, eps_after_red(V, Gs)), (1, shift), (1, spin))
    L.check(f"[{pt.label}] Sec. IV C: (i hbar/2) chi^dag d<->_t chi - L(LagAfterADM) = N eps_E + (i hbar c/2) N^mu chi^dag d<->_mu chi "
            f"- (i hbar c/8) N n.omega_ij chi^dag[g^i,g^j] chi", bil_eq(Hder, Hpr))
    Hpr2 = bil_add((N0, eps_printed(pt)), (1, shift), (1, spin))
    L.check(f"[{pt.label}] ... and with the printed eps_E^Kerr in place of eps_E", bil_eq(Hder, Hpr2))
    if pt is PT_SCHW:
        L.check(f"[{pt.label}] a = 0: H = N eps_E exactly", bil_eq(Hder, bil_add((N0, eps_printed(pt)),)))
        continue
    control(L, f"[{pt.label}] Sec. IV C with the spin-rotation term sign flipped", not bil_eq(Hder, bil_add((N0, eps_after_red(V, Gs)), (1, shift), (-1, spin))))
    control(L, f"[{pt.label}] Sec. IV C with the shift term sign flipped (N^phi -> -N^phi)", not bil_eq(Hder, bil_add((N0, eps_after_red(V, Gs)), (-1, shift), (1, spin))))
    control(L, f"[{pt.label}] Sec. IV C without the spin-rotation term", not bil_eq(Hder, bil_add((N0, eps_after_red(V, Gs)), (1, shift))))
L.finish()

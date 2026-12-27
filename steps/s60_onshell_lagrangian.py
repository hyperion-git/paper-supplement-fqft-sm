"""S60 -- The redefined Lagrangian vanishes on shell; H = (i hbar/2) chi^dag d<->_t chi on shell (Sec. IV C, Appendix A 1).

Claim.  For L of Eq. (LagAfterRed) = Eq. (LagAfterADM), with gauge field and boosted spin
connection, the exact off-shell identity
    L = (1/2) ( chibar . EL_chibar + EL_chi . chi ),
    EL_chibar = dL/dchibar - d_mu (dL/d(d_mu chibar)),   EL_chi = dL/dchi - d_mu (dL/d(d_mu chi)),
holds for commuting (c-number) spinor components, so L = 0 on shell and, with H defined by the Schroedinger form
(L = (i hbar/2) chi^dag d<->_t chi - H), H = (i hbar/2) chi^dag d<->_t chi pointwise on shell.  By-product: the off-shell identity
    chibar . EL_chibar - EL_chi . chi = i hbar c d_mu ( N chibar gamma_chi^mu chi ),
so the densitised current N chibar gamma_chi^mu chi (= sqrt(-g) psibar gamma^mu psi) is conserved on shell.

Method.  Literal EL operators on exact Taylor jets (_el60.py): fields as second-order polynomials in X = x - x0 with symbolic
coefficients, background (N, chiE, Gamma^(chi), A) as first-order polynomials with exact rational jets.  Backgrounds:
  G1, G2  Route G of _jets53 (generic vierbein, generic foliation and spatial coordinates, boosted vierbein with its own slot-J
          omega^(chi), gauge field); data identical to S54 (same seeds and random streams), so the S54 relation (Sec. IV C) is
          re-asserted on exactly these data;
  A1      Route A (ADM-adapted coordinates (ct, y), generic triad, lapse and shift jets; no boost code);
  orig    generic vierbein with its own omega and prefactor sqrt(-g) = |det e| (the original Lagrangian, Eq. (LagOriginal));
  any     arbitrary invertible "vierbein" jet, arbitrary positive prefactor jet, arbitrary complex 4x4 matrices in place of
          Gamma_mu (no Lorentz structure at all), gauge field: tests that the identity needs no condition on the background.
EL operator pinned independently: EL_chibar = N [i hbar c gamma_chi^mu (d_mu + (i/hbar) q A_mu + Gamma_mu + (1/2) d_mu ln(N/sqrt(-g)))
- m c^2] chi, which follows from contracting nabla_mu gamma_chi^nu = 0; it uses the Christoffel jet and therefore discriminates
wrong derivative jets, whereas the identity itself is blind to them (reported as NOT DISCRIMINATING).
Exact zero tests (expand); controls three-way.
"""
import random

from _el60 import *                                                   # noqa: F401,F403
from _el60 import Ledger3, hbar, c, m, q, iu, g0, X, AT0
import _jets53 as J

L3 = Ledger3("S60", "L = (1/2)(chibar.EL_chibar + EL_chi.chi) off shell; L = 0 and H = (i hbar/2) chi^dag d<->_t chi on shell")

U = SpinorJet("chi", val=J.u, d=J.du)                                 # chi (S54 symbols u, du)
W = SpinorJet("chib", row=True)                                       # chibar, varied independently
Vs = SpinorJet("chis", val=J.v, d=J.dv)                               # chi^* (S54 symbols v, dv), for the chi^* route
JR = JetRing([U, W])                                                  # sparse ring QQ_I[chi, chibar jets, X, hbar, c, m, q]
JRv = JetRing([U, Vs])                                                # same with chi^* as the second field
SECOND = U.second_order_symbols() | W.second_order_symbols()
Um, Wm = U.M(), W.M()
dUm = [U.dM(mu) for mu in IDX]
dWm = [W.dM(mu) for mu in IDX]
# chi^* = (chibar gamma^0)^T  <=>  v_a = (W g0)_a,  dv = (dW g0)
V_TO_W = {}
for a in IDX:
    V_TO_W[J.v[a]] = (Wm * g0)[0, a]
    for mu in IDX:
        V_TO_W[J.dv[mu][a]] = (dWm[mu] * g0)[0, a]


def background(R_, pref0, dpref, E0, dE, G0, dG, A0, dA):
    """X-dependent background as ring elements: pref(X), gamma^mu(X), Gamma_mu(X), A_mu(X) (first-order Taylor polynomials)."""
    prefR = R_.scalar(pref0, dpref)
    gamR = rgammas(R_, R_.matrix(E0, dE))
    GR = [R_.matrix(G0[mu], [dG[mu][nu] for nu in IDX]) for mu in IDX]
    AR = [R_.scalar(A0[mu], [dA[mu, nu] for nu in IDX]) for mu in IDX]
    return prefR, gamR, GR, AR


WG, dWG = JR.field(W)
UG, dUG = JR.field(U)


def build(pref0, dpref, E0, dE, G0, dG, A0, dA, wl=1, wr=1):
    """Ring Lagrangian with X-dependent background; returns (L(X), gamma(X), pref(X))."""
    prefR, gamR, GR, AR = background(JR, pref0, dpref, E0, dE, G0, dG, A0, dA)
    return lag_ring(JR, WG, dWG, UG, dUG, prefR, gamR, GR, AR, wl, wr), gamR, prefR


def el_pair(Lx):
    return euler_lagrange(JR, Lx, W), euler_lagrange(JR, Lx, U)


def bil_ring(gam_mu, pref=None):
    b = sum((WG[a_] * gam_mu[a_][b_] * UG[b_] for a_ in IDX for b_ in IDX), JR.R.zero)
    return b if pref is None else pref * b


def current_div(gamR, prefR):
    """d_mu (pref chibar gamma^mu chi) at the point, directly from the jets of pref, the vierbein and the fields."""
    return total_div(JR, [bil_ring(gamR[mu], prefR) for mu in IDX])


def el_formulas(pref0, dln, E0, G0, A0):
    """Covariant form of the EL operators (density-corrected Dirac operator), dln[mu] = d_mu ln(pref/sqrt(-g))."""
    gam = gammas_of(E0)
    ELW = pref0 * (iu * hbar * c * sum((gam[mu] * (dUm[mu] + (iu / hbar) * q * A0[mu] * Um + G0[mu] * Um + dln[mu] / 2 * Um)
                                        for mu in IDX), zeros(4, 1)) - m * c**2 * Um)
    ELU = -pref0 * (iu * hbar * c * sum(((dWm[mu] - Wm * ((iu / hbar) * q * A0[mu] * I4 + G0[mu]) + dln[mu] / 2 * Wm) * gam[mu]
                                         for mu in IDX), zeros(1, 4)) + m * c**2 * Wm)
    return ELW.applyfunc(sp.expand), ELU.T.applyfunc(sp.expand)


def lnsqrtg_derivs(V):
    """d_mu ln sqrt(-g) by two routes: Gamma^nu_{nu mu} and (1/2) g^{ab} d_mu g_{ab}; asserted equal."""
    r1 = [sp.expand(sum(V.Gam[nu][nu][mu] for nu in IDX)) for mu in IDX]
    r2 = [sp.expand((V.ginv0 * V.dg[mu]).trace() / 2) for mu in IDX]
    assert all(sp.expand(x - y) == 0 for x, y in zip(r1, r2))
    return r1


def identity_block(tag, pref0, dpref, E0, dE, G0, dG, A0, dA, dln=None, covariant=True):
    """The off-shell identities on one background.  Returns (L0, ELW, ELU, gamX, prefX)."""
    Lx, gamX, prefX = build(pref0, dpref, E0, dE, G0, dG, A0, dA)
    L0 = JR.expr(JR.at0(Lx))
    ELW, ELU = el_pair(Lx)
    wEL = sp.expand((Wm * ELW)[0, 0])
    ELu = sp.expand((ELU.T * Um)[0, 0])
    div = current_div(gamX, prefX)
    L3.check(f"{tag} seam: ring Lagrangian at the point = Expr Lagrangian lag_dirac (gauge term rearranged without 1/hbar in the ring)",
             is_zero(L0 - lag_dirac(Wm, dWm, Um, dUm, pref0, gammas_of(E0), G0, A0)))
    L3.check(f"{tag} EL operators contain no second derivatives of chi, chibar (first-order data suffice)",
             free_of(ELW, SECOND) and free_of(ELU, SECOND))
    L3.check(f"{tag} L = (1/2)(chibar.EL_chibar + EL_chi.chi) exactly, off shell", is_zero(L0 - (wEL + ELu) / 2))
    L3.check(f"{tag} chibar.EL_chibar - EL_chi.chi = i hbar c d_mu(pref chibar gamma^mu chi) exactly, off shell (Noether, U(1))",
             is_zero(wEL - ELu - iu * hbar * c * div))
    L3.check(f"{tag} chibar.EL_chibar alone = L + (i hbar c/2) d_mu(pref chibar gamma^mu chi) (the two boundary currents cancel in the sum)",
             is_zero(wEL - L0 - iu * hbar * c / 2 * div))
    L3.control(f"{tag} L = 0 off shell (L is visibly non-zero at the generic jet)", is_zero(L0))
    L3.control(f"{tag} factor 1 instead of 1/2: L = chibar.EL_chibar + EL_chi.chi", is_zero(L0 - (wEL + ELu)))
    L3.control(f"{tag} L = chibar.EL_chibar alone", is_zero(L0 - wEL))
    if covariant:
        ELWf, ELUf = el_formulas(pref0, dln, E0, G0, A0)
        L3.check(f"{tag} EL_chibar = pref[i hbar c gamma^mu(d_mu + (i/hbar) q A_mu + Gamma_mu + (1/2) d_mu ln(pref/sqrt(-g))) - m c^2] chi",
                 is_zero(ELW - ELWf))
        L3.check(f"{tag} EL_chi = -pref[i hbar c (d_mu chibar - chibar((i/hbar) q A_mu + Gamma_mu) + (1/2) d_mu ln(pref/sqrt(-g)) chibar) gamma^mu "
                 f"+ m c^2 chibar]", is_zero(ELU - ELUf))
        if any(x != 0 for x in dln):
            ELWn, _ = el_formulas(pref0, [0] * 4, E0, G0, A0)
            L3.control(f"{tag} EL_chibar formula without the density term (1/2) d ln(pref/sqrt(-g))", is_zero(ELW - ELWn))
    return L0, ELW, ELU, gamX, prefX, div


# ============================================================================ backgrounds G1, G2 (Route G, data of S54)
for seed, En, N0 in SEEDS_G:
    rng = random.Random(2000 + seed)                                  # identical stream to S54
    V = generic_vierbein_jet(seed)
    fol = foliation_normal(V, En, N0, rng)
    Fr = FrameJet(V, fol["n0"], fol["Dn"])
    Jco, Jvec, dy, tau, dx = foliation_coords(rng, fol["T1"])
    A0 = Matrix([rr(rng) for _ in IDX])
    rng2 = random.Random(8000 + seed)
    dA = rr_matrix(rng2, 4, 4)                                        # dA[mu, nu] = d_nu A_mu
    dG = [[rand_spin_matrix(rng2) for _ in IDX] for _ in IDX]         # d_nu Gamma_mu: not fixed by first jets, must drop out
    n0, n_up, dN = fol["n0"], Fr.n_up, fol["dN"]
    tag = f"[G{seed}]"
    # ------------------------------------------------------------ invariants
    L3.check(f"{tag} invariants: e^T E = 1, n.n = 1, lapse = {N0}, Jacobian (tau, d_i x) inverse to (d ct, d y)",
             is_zero(V.e0.T * V.E0 - eye(4)) and is_zero((n0.T * V.ginv0 * n0)[0, 0] - 1)
             and is_zero((fol['T1'].T * V.ginv0 * fol['T1'])[0, 0] - 1 / N0**2) and is_zero(Jco * Jvec - eye(4)))
    L3.check(f"{tag} nabla_mu gamma_chi^nu = 0 for the boosted vierbein with slot-J omega^(chi)", is_zero(nabla_gamma_residual(Fr)))
    L3.control(f"{tag} nabla_mu gamma_chi^nu = 0 with the alternative slot-I omega", is_zero(nabla_gamma_residual(Fr, om=Fr.om_I)))
    L3.check(f"{tag} chiE^mu_0 = n^mu (Schwinger time gauge)", is_zero(Fr.chiE[:, 0] - n_up))
    lnsg = lnsqrtg_derivs(V)
    dln = [sp.expand(dN[mu] / N0 - lnsg[mu]) for mu in IDX]
    G_act = Gamma_spinor(Fr.om, +1)
    # ------------------------------------------------------------ S54 relation (Sec. IV C) re-asserted on these data, chi^* variables
    gam_chi = gamma_world(Fr.chiE)
    gam_chi_y = [sum((dy[i][mu] * gam_chi[mu] for mu in IDX), zeros(4)) for i in range(3)]
    Nsh = (eye(4) - n_up * n0.T) * tau
    L_cov = sp.expand(N0 * ((iu * hbar * c / 2) * sum(J.lr(gam_chi[mu], mu, G_act, A0) for mu in IDX) - m * c**2 * (J.chibar() * J.u)[0, 0]))
    L_adm = sp.expand((iu * hbar * c / 2) * (sum(tau[nu] * J.lr(g0, nu, G_act, A0) for nu in IDX)
                                             + N0 * sum(dx[i][nu] * J.lr(gam_chi_y[i], nu, G_act, A0) for i in range(3) for nu in IDX))
                      - N0 * m * c**2 * (J.chibar() * J.u)[0, 0])
    schr = sp.expand((iu * hbar * c / 2) * sum(tau[nu] * J.lr_plain(nu) for nu in IDX))
    chidag_M_chi = lambda Mat: sp.expand((J.v.T * Mat * J.u)[0, 0])
    t_eps = sp.expand(N0 * eps_E(Fr, dy, dx, G_act, A0))
    t_shift = sp.expand((iu * hbar * c / 2) * sum(Nsh[mu] * J.lr_plain(mu) for mu in IDX))
    t_spin = sp.expand(-(iu * hbar * c / 8) * N0 * sum(n_up[mu] * Fr.om[mu][i][j] * chidag_M_chi(comm(gamma[i], gamma[j]))
                                                       for mu in IDX for i in SPATIAL for j in SPATIAL))
    t_gauge = sp.expand(q * c * N0 * sum(n_up[mu] * A0[mu] for mu in IDX) * chidag_M_chi(I4))
    H_claim = t_eps + t_shift + t_spin + t_gauge
    L3.check(f"{tag} S54 relation on these data: (i hbar/2) chi^dag d<->_t chi - L(LagAfterADM) = N eps_E + shift + spin + gauge (Sec. IV C)",
             is_zero(schr - L_adm - H_claim) and is_zero(L_cov - L_adm))
    # ------------------------------------------------------------ off-shell identities, actual omega^(chi)
    L0, ELW, ELU, gamX, prefX, div = identity_block(f"{tag}[actual omega^(chi)]", N0, dN, Fr.chiE, Fr.dchiE, G_act, dG, A0, dA, dln)
    L3.check(f"{tag} seam: the jet Lagrangian at the point = S54's LagAfterRed and LagAfterADM with chi^* = (chibar gamma^0)^T",
             is_zero(L0 - L_cov.xreplace(V_TO_W)))
    # chi^* route (S54 variables): gamma^0 EL_{chi^*} = EL_chibar, chi^dag.EL_{chi^*} = chibar.EL_chibar
    prefV, gamV, GV, AV = background(JRv, N0, dN, Fr.chiE, Fr.dchiE, G_act, dG, A0, dA)
    vG, dvG = JRv.field(Vs)
    uG, duG = JRv.field(U)
    g0R = JRv.const(g0)
    Wv = [sum((vG[b_] * g0R[b_][a_] for b_ in IDX), JRv.R.zero) for a_ in IDX]               # chibar = chi^dag gamma^0
    dWv = [[sum((dvG[mu][b_] * g0R[b_][a_] for b_ in IDX), JRv.R.zero) for a_ in IDX] for mu in IDX]
    Lv = lag_ring(JRv, Wv, dWv, uG, duG, prefV, gamV, GV, AV)
    ELv = euler_lagrange(JRv, Lv, Vs)
    L3.check(f"{tag} chi^* as the varied field: gamma^0 EL_(chi^*) = EL_chibar (d/dchibar = gamma^0 d/dchi^*), so chi^dag.EL_(chi^*) = chibar.EL_chibar",
             is_zero((g0 * ELv).xreplace(V_TO_W) - ELW))
    # ------------------------------------------------------------ controls on the same background
    Lone, gam1, pref1 = build(N0, dN, Fr.chiE, Fr.dchiE, G_act, dG, A0, dA, wl=2, wr=0)
    ELW1, ELU1 = el_pair(Lone)
    L0one = JR.expr(JR.at0(Lone))
    half1 = sp.expand(((Wm * ELW1)[0, 0] + (ELU1.T * Um)[0, 0]) / 2)
    L3.control(f"{tag} one-sided form L1 = N chibar[i hbar c gamma_chi D chi - m c^2] chi (differs from L by a divergence): L1 = (1/2)(...)",
               is_zero(L0one - half1))
    L3.check(f"{tag} ... its defect is exactly the divergence: L1 - (1/2)(chibar.EL + EL.chi) = (i hbar c/2) d_mu(N chibar gamma_chi^mu chi); "
             f"L1 = chibar.EL_chibar(L1) itself", is_zero(L0one - half1 - iu * hbar * c / 2 * div) and is_zero(L0one - (Wm * ELW1)[0, 0]))
    rngZ = random.Random(8500 + seed)
    ZR = JR.matrix(rand_complex_matrix(rngZ), [rand_complex_matrix(rngZ) for _ in IDX])
    Lz = build(N0, dN, Fr.chiE, Fr.dchiE, G_act, dG, A0, dA)[0] + bil_ring(ZR)
    ELWz, ELUz = el_pair(Lz)
    L3.control(f"{tag} arbitrary non-Hermitian non-derivative term chibar Z(x) chi added to L: identity still holds (blind to R by structure)",
               is_zero(JR.expr(JR.at0(Lz)) - ((Wm * ELWz)[0, 0] + (ELUz.T * Um)[0, 0]) / 2), expect="NOT DISCRIMINATING")
    rngE = random.Random(8600 + seed)
    dE_bad = [Fr.dchiE[mu] + rr_matrix(rngE, 4, 4) / 7 for mu in IDX]
    dN_bad = [dN[mu] + rr(rngE) for mu in IDX]
    Lb, gamb, prefb = build(N0, dN_bad, Fr.chiE, dE_bad, G_act, dG, A0, dA)
    ELWb, ELUb = el_pair(Lb)
    L3.control(f"{tag} wrong derivative jets dN, d chiE in the Lagrangian: the identity is blind to them",
               is_zero(JR.expr(JR.at0(Lb)) - ((Wm * ELWb)[0, 0] + (ELUb.T * Um)[0, 0]) / 2), expect="NOT DISCRIMINATING")
    ELWf, _ = el_formulas(N0, dln, Fr.chiE, G_act, A0)
    L3.control(f"{tag} wrong derivative jets dN, d chiE: the covariant EL formula (true Christoffel jet) detects them", is_zero(ELWb - ELWf))
    for om_name, om_x in (("slot-I omega", Fr.om_I), ("generic antisymmetric omega", rr_antisym_omega(random.Random(6000 + seed)))):
        Gx = Gamma_spinor(om_x, +1)
        _, ELWx, _, _, _, _ = identity_block(f"{tag}[{om_name}]", N0, dN, Fr.chiE, Fr.dchiE, Gx, dG, A0, dA, dln, covariant=False)
        ELWfx, _ = el_formulas(N0, dln, Fr.chiE, Gx, A0)
        L3.control(f"{tag}[{om_name}] covariant EL formula (needs nabla gamma_chi = 0)", is_zero(ELWx - ELWfx))
    # ------------------------------------------------------------ on shell: solve both EL equations for the tau-derivatives
    ut, uy = Matrix(sp.symbols("ut0:4")), [Matrix(sp.symbols(f"uy{i}_0:4")) for i in range(3)]
    wt, wy = Matrix(sp.symbols("wt0:4")), [Matrix(sp.symbols(f"wy{i}_0:4")) for i in range(3)]
    sub = {}
    for a in IDX:
        for mu in IDX:
            sub[J.du[mu][a]] = fol["T1"][mu] * ut[a] + sum(dy[i][mu] * uy[i][a] for i in range(3))
            sub[W.d[mu][a]] = fol["T1"][mu] * wt[a] + sum(dy[i][mu] * wy[i][a] for i in range(3))
    ELWs = ELW.xreplace(sub).applyfunc(sp.expand)
    ELUs = ELU.xreplace(sub).applyfunc(sp.expand)
    Mt = ELWs.jacobian(ut)
    Mw = ELUs.jacobian(wt)
    L3.check(f"{tag} coefficient of d_t chi in EL_chibar is i hbar c gamma^0 (N gamma_chi^mu d_mu ct = gamma^0): invertible",
             is_zero(Mt - iu * hbar * c * g0) and is_zero(Mw - iu * hbar * c * g0.T * (-1)))
    ut_sol = (-Mt.inv() * ELWs.xreplace({x: 0 for x in ut})).applyfunc(sp.expand)
    wt_sol = (-Mw.inv() * ELUs.xreplace({x: 0 for x in wt})).applyfunc(sp.expand)
    on = {**{ut[a]: ut_sol[a] for a in IDX}, **{wt[a]: wt_sol[a] for a in IDX}}
    on_u = {ut[a]: ut_sol[a] for a in IDX}
    shell = lambda e: sp.expand(sp.expand(sp.sympify(e).xreplace(sub)).xreplace(on))
    L3.check(f"{tag} on shell (both EL equations solved for d_t chi, d_t chibar): EL_chibar = EL_chi = 0", is_zero(ELWs.xreplace(on)) and is_zero(ELUs.xreplace(on)))
    L0s = shell(L0)
    L3.check(f"{tag} on shell: L = 0 pointwise", L0s == 0)
    Hs, Ss = shell(H_claim.xreplace(V_TO_W)), shell(schr.xreplace(V_TO_W))
    L3.check(f"{tag} on shell: N eps_E + shift + spin + gauge (Sec. IV C) = (i hbar/2) chi^dag d<->_t chi pointwise", sp.expand(Hs - Ss) == 0)
    L3.check(f"{tag} on shell: d_mu(N chibar gamma_chi^mu chi) = 0 (densitised current, = sqrt(-g) psibar gamma^mu psi)", shell(div) == 0)
    L3.control(f"{tag} on shell: H = -(i hbar/2) chi^dag d<->_t chi", sp.expand(Hs + Ss) == 0)
    L3.control(f"{tag} only EL_chibar = 0 imposed (d_t chibar left free): L = 0", sp.expand(sp.expand(L0.xreplace(sub)).xreplace(on_u)) == 0)
    divN = total_div(JR, [bil_ring(gamX[mu]) for mu in IDX])
    L3.control(f"{tag} on shell: the current without the lapse, chibar gamma_chi^mu chi, is conserved", shell(divN) == 0)

# ============================================================================ background A1 (Route A, ADM-adapted coordinates)
adm = random_adm_jet(1, kind="generic")
VA = adm.V
dNA = [sp.expand(-adm.N0**2 * adm.dchiE[mu][0, 0]) for mu in IDX]           # chiE^0_0 = 1/N
rngA = random.Random(8100)
A0A = Matrix([rr(rngA) for _ in IDX])
dAA = rr_matrix(rngA, 4, 4)
dGA = [[rand_spin_matrix(rngA) for _ in IDX] for _ in IDX]
L3.check("[A1] invariants: e^T E = 1, chiE^mu_0 = n^mu, nabla_mu gamma_chi^nu = 0 (ADM-adapted coordinates)",
         is_zero(VA.e0.T * VA.E0 - eye(4)) and is_zero(adm.chiE[:, 0] - adm.n_up) and is_zero(nabla_gamma_residual(adm)))
lnsgA = lnsqrtg_derivs(VA)
dlnA = [sp.expand(dNA[mu] / adm.N0 - lnsgA[mu]) for mu in IDX]
identity_block("[A1]", adm.N0, dNA, adm.chiE, adm.dchiE, Gamma_spinor(adm.om, +1), dGA, A0A, dAA, dlnA)

# ============================================================================ background orig (original Lagrangian, Eq. (LagOriginal))
Vo = generic_vierbein_jet(3)
dete = Vo.e0.det()
sg0 = abs(dete)                                                              # sqrt(-g) = |det e|, rational
dsg = [sp.expand(sg0 * (Vo.e0.inv() * Vo.de[mu]).trace()) for mu in IDX]     # d sqrt(-g) = sqrt(-g) tr(e^-1 de)
rngO = random.Random(8200)
A0O = Matrix([rr(rngO) for _ in IDX])
dAO = rr_matrix(rngO, 4, 4)
dGO = [[rand_spin_matrix(rngO) for _ in IDX] for _ in IDX]
lnsgO = lnsqrtg_derivs(Vo)
L3.check("[orig] invariants: e^T E = 1, nabla_mu gamma^nu = 0 (generic vierbein, own omega), d ln sqrt(-g) = tr(e^-1 de) = Gamma^nu_{nu mu}",
         is_zero(Vo.e0.T * Vo.E0 - eye(4)) and all(is_zero(x) for row in
                                                     [[Vo.dgam[mu][nu] + sum((Vo.Gam[nu][mu][s] * Vo.gam[s] for s in IDX), zeros(4))
                                                       + comm(Gamma_spinor(Vo.om)[mu], Vo.gam[nu]) for nu in IDX] for mu in IDX] for x in row)
         and all(sp.expand(dsg[mu] / sg0 - lnsgO[mu]) == 0 for mu in IDX))
identity_block("[orig: sqrt(-g) psibar[...]psi]", sg0, dsg, Vo.E0, Vo.dE, Gamma_spinor(Vo.om, +1), dGO, A0O, dAO, [0, 0, 0, 0])

# ============================================================================ background any (no structure at all)
rngG = random.Random(8300)
E_any = 2 * eye(4) + rr_matrix(rngG, 4, 4) / 5
dE_any = [rr_matrix(rngG, 4, 4) / 3 for _ in IDX]
G_any = [rand_complex_matrix(rngG) for _ in IDX]
dG_any = [[rand_complex_matrix(rngG) for _ in IDX] for _ in IDX]
pref_any, dpref_any = Rational(7, 3), [rr(rngG) for _ in IDX]
assert E_any.det() != 0
identity_block("[any: arbitrary vierbein-like jet, prefactor, complex Gamma, A]", pref_any, dpref_any, E_any, dE_any, G_any, dG_any,
               Matrix([rr(rngG) for _ in IDX]), rr_matrix(rngG, 4, 4), covariant=False)

L3.finish()

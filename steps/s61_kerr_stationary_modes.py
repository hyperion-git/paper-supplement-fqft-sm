"""S61 -- Kerr, stationary axial modes: Eulerian energy density in terms of the mode frequency (Eq. (EnergyKerrMode)).

Claim.  Kerr in Boyer-Lindquist coordinates (x^0 = ct, r, theta, phi), constant-time foliation, free fermion, boosted (ZAMO)
vierbein of Appendix A 1.  For chi = exp(-i omega t + i m phi) f(r, theta), i.e. d_0 chi = -(i omega/c) chi
(d_0 = d/d(ct)) and d_phi chi = i m chi, solving the equation of motion at the point:
    eps_E = (1/N) [ hbar (omega - m Omega) chi^dag chi - (hbar c/2) chi^dag (omegahat_13 Sigma^2 - omegahat_23 Sigma^1) chi ],
    Omega = -c N^phi = c r_S a r / A   (ZAMO angular velocity, rad/s),   omegahat_ij = N n^mu omega^(chi)_{mu ihat jhat},
    Sigma^k = diag(sigma^k, sigma^k).
Two routes:
  (i)  off shell for arbitrary f, d_r f, d_theta f:  N eps_E = hbar (omega - m Omega) chi^dag chi - spin term - L   (L != 0);
  (ii) on shell: d_r f and d_r f^* from the ORIGINAL Dirac equation for psi = K chi with Carter's tetrad and its own spin connection
       (independent of chiE, omega^(chi) and of the redefined Lagrangian), cross-checked against the density-corrected covariant
       operator of S60 with omega^(chi); then L = 0 and the formula, and the limit a = 0: eps_E = hbar omega chi^dag chi / N.
chi^* is varied independently with its own phase exp(+i omega2 t - i m2 phi); omega2 = omega, m2 = m afterwards (real omega, m).
Data: exact rational Kerr points of _kerr55 (4 outside the ergoregion, 2 inside, Schwarzschild), helper not modified.
Every check is an exact zero (expand at rational points; symbolic identities via zero_symbolic).  Controls three-way.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _kerr55 as K                                          # noqa: E402
from _el60 import (Ledger3, IDX, I4, Matrix, zeros, eye, sp, gamma, comm, iu, hbar, c, m, g0,   # noqa: E402
                   sigma_x, sigma_y, sigma_z, VierbeinJet, Gamma_spinor, gammas_of, lag_dirac, is_zero, Rational)

L3 = Ledger3("S61", "Kerr stationary modes: N eps_E = hbar(omega - m Omega) chi^dag chi - (hbar c/2) chi^dag(w13 S^2 - w23 S^1) chi [- L]")

omega, omega2, mz, m2 = sp.symbols("omega omega2 m_phi m2_phi", real=True)
U0, Ur, Uth = (Matrix(sp.symbols(f"{n}0:4")) for n in ("f", "fr", "fth"))          # chi, d_r chi, d_theta chi at the point (phase 1)
V0, Vr, Vth = (Matrix(sp.symbols(f"{n}0:4")) for n in ("g", "gr", "gth"))          # chi^*, d_r chi^*, d_theta chi^*
Sig = [None] + [sp.diag(s_, s_) for s_ in (sigma_x, sigma_y, sigma_z)]


def derivs(kappa=None):
    """d_mu chi and d_mu chi^* at the point for the mode ansatz; kappa = 1/c is d_0 = d/d(ct) (correct), kappa = 1 a control."""
    kappa = 1 / c if kappa is None else kappa
    du = [-(iu * omega * kappa) * U0, Ur, Uth, iu * mz * U0]
    dv = [(iu * omega2 * kappa) * V0, Vr, Vth, -iu * m2 * V0]
    return du, dv


# ----------------------------------------------------------------------------- symbolic geometry, derivatives precomputed once
EC = K.carter_E()
chiE_sym = K.chiE_of(EC)
dchiE_sym = [K.Dmat(chiE_sym, mu) for mu in IDX]
dEC_sym = [K.Dmat(EC, mu) for mu in IDX]
En_sym = K.En_of(EC)
Xs = K.Xboost(En_sym)
dXs = [K.Dmat(Xs, mu) for mu in IDX]
Phi = (K.N / K.sqrt_mg) * ((En_sym[0] + 1) / 2)                       # K = sqrt(Phi)(1 + X),  K^2 = Phi (1 + X)^2
dPhi = [K.Dop(Phi, mu) for mu in IDX]
dN_sym = [K.Dop(K.N, mu) for mu in IDX]
dsg_sym = [K.Dop(K.sqrt_mg, mu) for mu in IDX]
# closed forms of N n^mu omega^(chi)_{mu ihat jhat} derived in S56 (h)
om13_cf = K.rS * K.a * K.sD * K.S * (K.P * (3 * K.r**2 - K.a**2) + K.a**2 * (K.a**2 - K.r**2) * K.S**2) / (2 * K.rho**2 * K.sA**3)
om23_cf = -K.rS * K.a**3 * K.r * K.sD**2 * K.S**2 * K.C / (K.rho**2 * K.sA**3)
Omega_s = c * K.Omega                                                  # rad/s
L3.check("Omega = -c N^phi = c r_S a r / A (symbolic identity)", K.zero_symbolic(Omega_s + c * K.Nphi_claim)
         and K.zero_symbolic(Omega_s - c * K.rS * K.a * K.r / K.Apol))

# ----------------------------------------------------------------------------- spin term, re-derived from the commutator form
w12, w13, w23 = sp.symbols("w12 w13 w23", real=True)
Wsp = zeros(4)
for (i, j), w_ in (((1, 2), w12), ((1, 3), w13), ((2, 3), w23)):
    Wsp[i, j], Wsp[j, i] = w_, -w_
spin_comm = -(iu * hbar * c / 8) * sum((Wsp[i, j] * comm(gamma[i], gamma[j]) for i in (1, 2, 3) for j in (1, 2, 3)), zeros(4))
L3.check("-(i hbar c/8) w_ij [g^i, g^j] = (hbar c/2)(w13 Sigma^2 - w23 Sigma^1 - w12 Sigma^3), Sigma^k = diag(sigma^k, sigma^k)",
         is_zero(spin_comm - (hbar * c / 2) * (w13 * Sig[2] - w23 * Sig[1] - w12 * Sig[3])))
L3.check("[g^i, g^j] = -2 i eps_ijk Sigma^k (Dirac representation)",
         all(is_zero(comm(gamma[i], gamma[j]) + 2 * iu * sum((sp.LeviCivita(i, j, k) * Sig[k] for k in (1, 2, 3)), zeros(4)))
             for i in (1, 2, 3) for j in (1, 2, 3)))
L3.control("spin term with the opposite sign: (hbar c/2)(w23 Sigma^1 - w13 Sigma^2)",
           is_zero(spin_comm - (hbar * c / 2) * (w23 * Sig[1] - w13 * Sig[2] - w12 * Sig[3])))

# ----------------------------------------------------------------------------- allowed m: winding of the frame around the axis
# flat limit r_S = a = 0: the boosted frame equals Carter's (E^(n) = (1,0,0,0)) and its spatial legs are (e_r, e_theta, e_phi)
cp, sp_ = sp.symbols("cphi sphi", real=True)
flat = {K.rS: 0, K.a: 0}
flat_roots = {K.sD: K.r, K.rho: K.r, K.sA: K.r**2}
Ef = EC.xreplace(flat).xreplace(flat_roots)
chiEf = chiE_sym.xreplace(flat).xreplace(flat_roots)
# Jacobian d x_cart^i / d x^mu for (x, y, z) = (r S cphi, r S sphi, r C); d/dtheta: S -> C, C -> -S; d/dphi: cphi -> -sphi, sphi -> cphi
xyz = [K.r * K.S * cp, K.r * K.S * sp_, K.r * K.C]
dth = lambda e: sp.diff(e, K.S) * K.C - sp.diff(e, K.C) * K.S
dph = lambda e: -sp.diff(e, cp) * sp_ + sp.diff(e, sp_) * cp
Jac = Matrix(3, 4, lambda i, mu: [0, sp.diff(xyz[i], K.r), dth(xyz[i]), dph(xyz[i])][mu])
legs = (Jac * Ef[:, 1:]).applyfunc(sp.expand)                          # columns: Cartesian components of e_1, e_2, e_3
Rz = Matrix([[cp, -sp_, 0], [sp_, cp, 0], [0, 0, 1]])
Ry = Matrix([[K.C, 0, K.S], [0, 1, 0], [-K.S, 0, K.C]])
Pi = Matrix([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
L3.check("flat limit: boosted frame = Carter frame, spatial legs (e_r, e_theta, e_phi) = R_z(phi) R_y(theta) Pi in Cartesian components",
         is_zero(chiEf - Ef) and is_zero(legs - Rz * Ry * Pi) and Pi.det() == 1)
Tlift = lambda ch, sh: ch * I4 + sh * gamma[1] * gamma[2]               # T(phi), ch = cos(phi/2), sh = sin(phi/2)
c2, s2 = Rational(3, 5), Rational(4, 5)                                # a rational angle
T, Tinv = Tlift(c2, s2), Tlift(c2, -s2)
cphi, sphi = c2**2 - s2**2, 2 * s2 * c2
L3.check("spin lift of R_z(phi): T = cos(phi/2) + sin(phi/2) g^1 g^2 rotates (g^1, g^2) by phi (exact at cos(phi/2) = 3/5)",
         is_zero(T * Tinv - I4) and is_zero(T * gamma[1] * Tinv - (cphi * gamma[1] + sphi * gamma[2]))
         and is_zero(T * gamma[2] * Tinv - (-sphi * gamma[1] + cphi * gamma[2])))
L3.check("phi = 2 pi (cos(phi/2) = -1, sin(phi/2) = 0): R_z = 1 but T = -1 (supports m in Z + 1/2 for frame components; the step from here "
         "also uses regularity of the Cartesian frame on the axis, continuity of the lift along the phi-loop and persistence of the winding "
         "from the flat limit to Kerr, which are argued, not computed)", is_zero(Rz.xreplace({cp: 1, sp_: 0}) - eye(3)) and is_zero(Tlift(-1, 0) + I4))


def bilD(W_, dW_, U_, dU_, Mat, mu, G):
    """chibar Mat Dfrak<->_mu chi = chibar Mat (d chi + G chi) - (d chibar - chibar G) Mat chi."""
    return ((W_ * Mat * (dU_[mu] + G[mu] * U_)) - ((dW_[mu] - W_ * G[mu]) * Mat * U_))[0, 0]


def kerr_point(pt):
    tag = f"[{pt.label}]"
    is_schw = pt is K.PT_SCHW
    V = VierbeinJet(pt(chiE_sym), [pt(d) for d in dchiE_sym])
    VC = VierbeinJet(pt(EC), [pt(d) for d in dEC_sym])
    g0pt, dgpt, _ = K.metric_jets(K.g, pt)
    # -------------------------------------------------------------- invariants
    for name, VV in (("chiE (boosted Carter = ZAMO)", V), ("Carter", VC)):
        ok = (is_zero(VV.e0.T * VV.E0 - eye(4)) and is_zero(VV.g0 - g0pt) and all(is_zero(VV.dg[mu] - dgpt[mu]) for mu in IDX)
              and all(is_zero(x) for row in K.nabla_gamma_residual(VV, +1) for x in row))
        L3.check(f"{tag} invariants for {name}: e^T E = 1, jets reproduce Kerr (g, dg), nabla_mu gamma^nu = 0", ok)
    N0 = pt(K.N)
    n_lo = pt(K.n_lo)
    n_up = V.ginv0 * n_lo
    L3.check(f"{tag} chiE^mu_0 = n^mu, chiE^0_k = 0 (Schwinger gauge, tau = d_0)", is_zero(V.E0[:, 0] - n_up) and is_zero(V.E0[0, 1:]))
    Nn = N0 * n_up
    Nphi = pt(K.Nphi_claim)
    Om = pt(Omega_s)
    L3.check(f"{tag} N n^mu = (1, 0, 0, -N^phi) = tau^mu - N^mu, Omega = {pt(K.Omega)} c", is_zero(Nn - Matrix([1, 0, 0, -Nphi])))
    sg0 = pt(K.sqrt_mg)
    gt = sum((n_lo[mu] * VC.gam[mu] for mu in IDX), zeros(4)) / N0
    X0, dX = pt(Xs), [pt(d) for d in dXs]
    Ph0, dPh = pt(Phi), [pt(d) for d in dPhi]
    L3.check(f"{tag} K = sqrt(Phi)(1 + X) solves the defining equation: K sqrt(-g) gamma^0 gamma_t K = 1 (Carter gamma_t)",
             is_zero(sg0 * Ph0 * (I4 + X0) * g0 * gt * (I4 + X0) - I4))
    lnsg = [sp.expand(sum(V.Gam[nu][nu][mu] for nu in IDX)) for mu in IDX]
    L3.check(f"{tag} d_mu ln sqrt(-g): Gamma^nu_{{nu mu}} = d_mu(rho^2 sin)/(rho^2 sin)", all(sp.expand(lnsg[mu] - pt(dsg_sym[mu]) / sg0) == 0 for mu in IDX))
    dN = [pt(d) for d in dN_sym]
    dln = [sp.expand(dN[mu] / N0 - lnsg[mu]) for mu in IDX]
    Gs = Gamma_spinor(V.om, +1)
    GC = Gamma_spinor(VC.om, +1)
    gam = V.gam
    omh = [[sp.expand(sum(Nn[mu] * V.om[mu][i][j] for mu in IDX)) for j in IDX] for i in IDX]
    w13v, w23v = pt(om13_cf), pt(om23_cf)
    L3.check(f"{tag} omegahat_13 = {w13v}, omegahat_23 = {w23v} (jet route = closed forms of S56 (h)), omegahat_12 = 0",
             sp.expand(omh[1][3] - w13v) == 0 and sp.expand(omh[2][3] - w23v) == 0 and omh[1][2] == 0)
    if is_schw:
        L3.check(f"{tag} a = 0: Omega = 0, omegahat_ij = 0, N = {N0}", Om == 0 and w13v == 0 and w23v == 0 and N0 != 1)

    def densities(kappa=None, om2=omega2, mm2=m2):
        du, dv = derivs(kappa)
        dv = [x.xreplace({omega2: om2, m2: mm2}) for x in dv]
        W_ = V0.T * g0
        dW_ = [x.T * g0 for x in dv]
        L_red = lag_dirac(W_, dW_, U0, du, N0, gam, Gs, [0] * 4)                              # Eq. (LagAfterRed)
        XL = [g0] + [N0 * gam[i] for i in (1, 2, 3)]                                           # Eq. (LagAfterADM), tau = d_0
        L_adm = sp.expand((iu * hbar * c / 2) * sum(bilD(W_, dW_, U0, du, XL[mu], mu, Gs) for mu in IDX) - N0 * m * c**2 * (W_ * U0)[0, 0])
        eps = sp.expand(-(iu * hbar * c / 2) * sum(V.E0[i, k] * bilD(W_, dW_, U0, du, gamma[k], i, Gs) for i in (1, 2, 3) for k in (1, 2, 3))
                        + m * c**2 * (W_ * U0)[0, 0])                                          # Eq. (EnergyAfterRed)
        coef = [None, K.sD / K.rho, 1 / K.rho, K.rho / (K.sA * K.S)]                           # printed eps_E^Kerr (Eq. (EnergyKerr))
        noG = [zeros(4)] * 4
        eps_pr = sp.expand(-(iu * hbar * c / 2) * sum(pt(coef[i]) * bilD(W_, dW_, U0, du, gamma[i], i, noG) for i in (1, 2, 3))
                           + m * c**2 * (W_ * U0)[0, 0])
        schr = sp.expand((iu * hbar * c / 2) * ((V0.T * du[0])[0, 0] - (dv[0].T * U0)[0, 0]))  # (i hbar/2) chi^dag d<->_t chi, d_t = c d_0
        shift = sp.expand((iu * hbar * c / 2) * Nphi * ((V0.T * du[3])[0, 0] - (dv[3].T * U0)[0, 0]))
        spin = sp.expand(-(iu * hbar * c / 8) * sum(omh[i][j] * (V0.T * comm(gamma[i], gamma[j]) * U0)[0, 0] for i in (1, 2, 3) for j in (1, 2, 3)))
        return dict(du=du, dv=dv, W=W_, dW=dW_, L=L_red, L_adm=L_adm, eps=eps, eps_pr=eps_pr, schr=schr, shift=shift, spin=spin)

    D = densities(om2=omega, mm2=mz)
    vu = sp.expand((V0.T * U0)[0, 0])
    spinF = lambda s13=Sig[2], s23=Sig[1], sgn=1: sp.expand(sgn * (hbar * c / 2) * (V0.T * (w13v * s13 - w23v * s23) * U0)[0, 0])
    Fm = lambda sgn_m=-1, Omx=Om: sp.expand(hbar * (omega + sgn_m * mz * Omx) * vu)
    # -------------------------------------------------------------- invariants on these data
    L3.check(f"{tag} seam: LagAfterRed = LagAfterADM; EnergyAfterRed (with Gamma^(chi)) = printed eps_E^Kerr (ordinary derivatives)",
             is_zero(D["L"] - D["L_adm"]) and is_zero(D["eps"] - D["eps_pr"]))
    L3.check(f"{tag} S54 relation on these data: (i hbar/2) chi^dag d<->_t chi - L = N eps_E + shift + spin (Sec. IV C)",
             is_zero(D["schr"] - D["L"] - (N0 * D["eps"] + D["shift"] + D["spin"])))
    L3.check(f"{tag} mode ansatz: (i hbar/2) chi^dag d<->_t chi = hbar omega chi^dag chi, shift = +hbar m Omega chi^dag chi, "
             f"spin = (hbar c/2) chi^dag (w13 Sigma^2 - w23 Sigma^1) chi",
             is_zero(D["schr"] - hbar * omega * vu) and is_zero(D["shift"] - hbar * mz * Om * vu) and is_zero(D["spin"] - spinF()))
    # -------------------------------------------------------------- (i) off shell
    L3.check(f"{tag} (i) off shell: N eps_E = hbar(omega - m Omega) chi^dag chi - (hbar c/2) chi^dag(w13 Sigma^2 - w23 Sigma^1) chi - L",
             is_zero(N0 * D["eps"] - (Fm() - spinF() - D["L"])) and is_zero(N0 * D["eps_pr"] - (Fm() - spinF() - D["L"])))
    Dg = densities()
    L3.check(f"{tag} (i) chi^* with independent phase (omega2, m2): N eps_E = hbar[(omega+omega2)/2 - (m+m2) Omega/2] chi^dag chi - spin - L "
             f"(complex omega: omega -> Re omega)",
             is_zero(N0 * Dg["eps"] - (sp.expand(hbar * ((omega + omega2) / 2 - (mz + m2) * Om / 2) * vu) - spinF() - Dg["L"])))
    L3.control(f"{tag} (i) off shell without the -L term (L != 0 off shell)", is_zero(N0 * D["eps"] - (Fm() - spinF())))
    Dk = densities(kappa=1, om2=omega, mm2=mz)
    L3.control(f"{tag} (i) d_0 chi = -i omega chi (omega taken per unit ct, 1/c dropped)", is_zero(N0 * Dk["eps"] - (Fm() - spinF() - Dk["L"])))
    ndexp = "NOT DISCRIMINATING" if is_schw else "KILLED"
    L3.control(f"{tag} (i) omega + m Omega", is_zero(N0 * D["eps"] - (Fm(+1) - spinF() - D["L"])), expect=ndexp)
    L3.control(f"{tag} (i) Omega without c (dphi/d(ct), 1/length)", is_zero(N0 * D["eps"] - (Fm(-1, pt(K.Omega)) - spinF() - D["L"])), expect=ndexp)
    L3.control(f"{tag} (i) spin term with the opposite sign", is_zero(N0 * D["eps"] - (Fm() - spinF(sgn=-1) - D["L"])), expect=ndexp)
    L3.control(f"{tag} (i) spin term with Sigma^3 in place of Sigma^2", is_zero(N0 * D["eps"] - (Fm() - spinF(s13=Sig[3]) - D["L"])), expect=ndexp)
    L3.control(f"{tag} (i) spin term with Sigma^1 and Sigma^2 swapped", is_zero(N0 * D["eps"] - (Fm() - spinF(Sig[1], Sig[2]) - D["L"])), expect=ndexp)
    # -------------------------------------------------------------- (ii) on shell: original Dirac equation for psi = K chi
    du, dv = D["du"], D["dv"]
    Dpsi = [(dPh[mu] / (2 * Ph0)) * (I4 + X0) * U0 + dX[mu] * U0 + (I4 + X0) * du[mu] + GC[mu] * (I4 + X0) * U0 for mu in IDX]
    eqD = (iu * hbar * c * sum((VC.gam[mu] * Dpsi[mu] for mu in IDX), zeros(4, 1)) - m * c**2 * (I4 + X0) * U0).applyfunc(sp.expand)
    pb = V0.T * g0 * (I4 - X0)
    dpb = [dv[mu].T * g0 * (I4 - X0) + V0.T * g0 * ((dPh[mu] / (2 * Ph0)) * (I4 - X0) - dX[mu]) for mu in IDX]
    eqA = (iu * hbar * c * sum(((dpb[mu] - pb * GC[mu]) * VC.gam[mu] for mu in IDX), zeros(1, 4)) + m * c**2 * pb).T.applyfunc(sp.expand)

    def solve_lin(eq, unk):
        Jm = eq.jacobian(unk)
        return (-Jm.inv() * eq.xreplace({x: 0 for x in unk})).applyfunc(sp.expand), Jm

    Ur_D, JD = solve_lin(eqD, Ur)
    Vr_D, _ = solve_lin(eqA, Vr)
    L3.check(f"{tag} (ii) d_r coefficient of the psi Dirac equation i hbar c gamma_C^r (1 + X) is invertible (Delta > 0)", JD.det() != 0)
    # covariant operator of the redefined theory (S60), with omega^(chi) and the density term
    W_, dW_ = D["W"], D["dW"]
    eqC = (N0 * (iu * hbar * c * sum((gam[mu] * (du[mu] + Gs[mu] * U0 + dln[mu] / 2 * U0) for mu in IDX), zeros(4, 1)) - m * c**2 * U0)).applyfunc(sp.expand)
    eqCA = (-N0 * (iu * hbar * c * sum(((dW_[mu] - W_ * Gs[mu] + dln[mu] / 2 * W_) * gam[mu] for mu in IDX), zeros(1, 4)) + m * c**2 * W_)).T.applyfunc(sp.expand)
    Ur_C, _ = solve_lin(eqC, Ur)
    Vr_C, _ = solve_lin(eqCA, Vr)
    L3.check(f"{tag} (ii) d_r f from the psi Dirac equation (Carter, K) = from the redefined covariant operator (chiE, omega^(chi)); same for d_r f^*",
             is_zero(Ur_D - Ur_C) and is_zero(Vr_D - Vr_C))
    eqCn = (N0 * (iu * hbar * c * sum((gam[mu] * (du[mu] + Gs[mu] * U0) for mu in IDX), zeros(4, 1)) - m * c**2 * U0)).applyfunc(sp.expand)
    L3.control(f"{tag} (ii) redefined covariant operator without the density term (1/2) d ln(N/sqrt(-g))", is_zero(solve_lin(eqCn, Ur)[0] - Ur_D))
    on = {**{Ur[a]: Ur_D[a] for a in IDX}, **{Vr[a]: Vr_D[a] for a in IDX}}
    shell = lambda e: sp.expand(sp.sympify(e).xreplace(on))
    L_on, eps_on, epspr_on = shell(D["L"]), shell(D["eps"]), shell(D["eps_pr"])
    L3.check(f"{tag} (ii) on shell: L = 0 pointwise", L_on == 0)
    L3.check(f"{tag} (ii) on shell: N eps_E = hbar(omega - m Omega) chi^dag chi - (hbar c/2) chi^dag(w13 Sigma^2 - w23 Sigma^1) chi "
             f"(EnergyAfterRed and printed eps_E^Kerr)", is_zero(N0 * eps_on - (Fm() - spinF())) and is_zero(N0 * epspr_on - (Fm() - spinF())))
    L3.check(f"{tag} (ii) on shell: H (Sec. IV C) = hbar omega chi^dag chi", is_zero(shell(N0 * D["eps"] + D["shift"] + D["spin"]) - hbar * omega * vu))
    L3.control(f"{tag} (ii) on shell with omega + m Omega", is_zero(N0 * eps_on - (Fm(+1) - spinF())), expect=ndexp)
    L3.control(f"{tag} (ii) on shell with the spin term of opposite sign", is_zero(N0 * eps_on - (Fm() - spinF(sgn=-1))), expect=ndexp)
    L3.control(f"{tag} (ii) on shell with Sigma^3 in place of Sigma^2", is_zero(N0 * eps_on - (Fm() - spinF(s13=Sig[3]))), expect=ndexp)
    # wrong redefinition: opposite rapidity in K (X -> -X) gives a different d_r f, and then L != 0
    Dpsi_f = [(dPh[mu] / (2 * Ph0)) * (I4 - X0) * U0 - dX[mu] * U0 + (I4 - X0) * du[mu] + GC[mu] * (I4 - X0) * U0 for mu in IDX]
    eqDf = (iu * hbar * c * sum((VC.gam[mu] * Dpsi_f[mu] for mu in IDX), zeros(4, 1)) - m * c**2 * (I4 - X0) * U0).applyfunc(sp.expand)
    Ur_f, _ = solve_lin(eqDf, Ur)
    L3.control(f"{tag} (ii) d_r f from the psi Dirac equation with the opposite rapidity in K: L = 0",
               sp.expand(D["L"].xreplace({**{Ur[a]: Ur_f[a] for a in IDX}, **{Vr[a]: Vr_D[a] for a in IDX}})) == 0, expect=ndexp)
    # Hermiticity: chi^* = conj(chi) at Gaussian-rational data, real omega and m
    fnum = Matrix([Rational(1, 2) + iu, Rational(-2, 3), Rational(3, 5) - 2 * iu / 7, iu / 3])
    fthn = Matrix([Rational(2, 7), -iu * Rational(3, 4), Rational(1, 3) + iu / 5, Rational(-5, 6)])
    num = {**{U0[a]: fnum[a] for a in IDX}, **{Uth[a]: fthn[a] for a in IDX},
           **{V0[a]: sp.conjugate(fnum[a]) for a in IDX}, **{Vth[a]: sp.conjugate(fthn[a]) for a in IDX}}
    UrN = Ur_D.xreplace(num)
    VrN = Vr_D.xreplace(num)
    epsN = sp.expand(eps_on.xreplace(num))
    L3.check(f"{tag} (ii) chi^* = conj(chi): solved d_r f^* = conj(d_r f), on-shell eps_E real",
             is_zero(VrN - UrN.applyfunc(sp.conjugate)) and sp.expand(epsN - sp.conjugate(epsN)) == 0)
    if is_schw:
        L3.check(f"{tag} (ii) a = 0: eps_E = hbar omega chi^dag chi / N on shell (N = {N0})", is_zero(eps_on - hbar * omega * vu / N0))
        L3.control(f"{tag} (ii) a = 0: eps_E = hbar omega chi^dag chi (without 1/N)", is_zero(eps_on - hbar * omega * vu))


for pt in K.PTS + [K.PT_SCHW]:
    kerr_point(pt)
L3.finish()

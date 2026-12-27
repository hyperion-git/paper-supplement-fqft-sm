"""S65b -- The S65 identity in generic world coordinates (Route G) and its psi-side seam (Sec. IV C).

Second route for S65 (a), (b): the same statement
  H = (sqrt(-g)/N) n_mu tau_nu T^{mu nu} + q c tau^mu A_mu chi^dag chi + (i hbar c/4) d_rho(calS^{rho mu nu} N_mu d_nu ct) + R_rot + EOM
is tested in generic world coordinates x (not adapted to the foliation): generic vierbein jet, time function ct(x) with a random
Hessian, generic spatial coordinates y(x) (data stream identical to S54/S60), boosted vierbein chiE = E Lambda with its own slot-J
omega^(chi).  tau^mu = d x^mu/d(ct)|_y and its derivatives need the second derivatives of y^i(x): these 30 Hessian entries are
kept SYMBOLIC.  H and K_tau must not depend on them; the divergence term and R_rot each do, and the dependence must cancel in
their sum (a sharp test that the two terms are bookkept with the right relative normalisation).
psi-side seam: (sqrt(-g)/N) n_mu tau_nu T^{mu nu} computed from psi = (-g)^(-1/4) sqrt(N) T_{gamma0}^{-1} chi with the ORIGINAL vierbein E,
its own Gamma_mu and the printed tensor (Sec. IV C) equals the chi-form used in S65 -- for all 16 components of sqrt(-g) T^{mu nu}
(S51 checked only n_mu n_nu).  d_mu of the rescaling enters as free symbols and must drop out.
Exact zero tests (expand); controls three-way.
"""
import os
import random
import sys
import time

T_START = time.time()
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _jets65 import *                                   # noqa: E402,F401,F403
from _jets65 import Ledger3, SPATIAL, hbar, c, m, q, iu, g0, J, X, NS, nz, pieces, invariants, suite   # noqa: E402

L3 = Ledger3("S65b", "S65 identity in generic world coordinates (symbolic y-Hessians) + psi-side seam of (sqrt(-g)/N) n tau T")
u, v, du, dv = J.u, J.v, J.du, J.dv


def elapsed():
    return f"{time.time() - T_START:.0f}s"


def K_jet(En0, dEn):
    """Jet of T^{-1} = C^+_I(E^(n)) gamma^0 gamma^I (content identical to _energy50.K_jet / steps/s37; copied, not imported,
    because _energy50 defines q with different assumptions than _jets53)."""
    E0 = En0[0]
    Ev = En0[1:, :]
    Emag = sqrt(sum(Ev[i]**2 for i in range(3)))
    C0 = sqrt((E0 + 1) / 2)
    Cm = sqrt((E0 - 1) / 2)
    C = [C0, *[-Cm * Ev[i] / Emag for i in range(3)]]
    Tinv0 = sum((C[I_] * gamma[0] * gamma[I_] for I_ in IDX), zeros(4))
    dTinv = []
    for mu in IDX:
        dE0 = dEn[mu][0]
        dEv = dEn[mu][1:, :]
        dEmag = sum(Ev[i] * dEv[i] for i in range(3)) / Emag
        dC0 = dE0 / (4 * C0)
        dCm = dE0 / (4 * Cm)
        dC = [dC0, *[-(dCm * Ev[i] / Emag + Cm * dEv[i] / Emag - Cm * Ev[i] * dEmag / Emag**2) for i in range(3)]]
        dTinv.append(sum((dC[I_] * gamma[0] * gamma[I_] for I_ in IDX), zeros(4)))
    return Tinv0, dTinv


def lam_of(Tm, dTm, Ti, dTi):
    """M[I, J] with T gamma^I T^{-1} = M[I, J] gamma^J, and its jet."""
    M = Matrix(4, 4, lambda a, b: X((Tm * gamma[a] * Ti * eta[b, b] * gamma[b]).trace() / 4))
    dM = [Matrix(4, 4, lambda a, b: X(((dTm[l] * gamma[a] * Ti + Tm * gamma[a] * dTi[l]) * eta[b, b] * gamma[b]).trace() / 4)) for l in IDX]
    return M, dM


def lie(Xv, dXv, Yv, dYv):
    """[X, Y]^nu = X^l d_l Y^nu - Y^l d_l X^nu at the point."""
    return sum((Xv[l] * dYv[l] - Yv[l] * dXv[l] for l in IDX), zeros(4, 1)).applyfunc(X)


for seed, En, N0 in SEEDS_G:
    rng = random.Random(2000 + seed)                                  # identical stream to S54 / S60
    V = generic_vierbein_jet(seed)
    fol = foliation_normal(V, En, N0, rng)
    Fr = FrameJet(V, fol["n0"], fol["Dn"])
    Jco, Jvec, dy, tau, dx = foliation_coords(rng, fol["T1"])
    A = Matrix([rr(rng) for _ in IDX])
    tag = f"[G{seed}]"
    n_up = Fr.n_up

    def bg_with(Hy, tg_):
        """Background with second derivatives Hy[i] = d d y^i of the spatial coordinates (rational or symbolic)."""
        dJco = [Matrix.vstack(fol["S"][l, :], Hy[0][l, :], Hy[1][l, :], Hy[2][l, :]) for l in IDX]   # d_l of rows (d ct, d y^i)
        dJvec = [(-Jvec * dJco[l] * Jvec).applyfunc(X) for l in IDX]
        dtau = [dJvec[l][:, 0] for l in IDX]
        ddx = [[dJvec[l][:, i] for l in IDX] for i in SPATIAL]               # ddx[i-1][l] = d_l (d_i x)
        Nsh = (tau - N0 * n_up).applyfunc(X)
        dNsh = [(dtau[l] - fol["dN"][l] * n_up - N0 * Fr.dn_up[l]).applyfunc(X) for l in IDX]
        bg_ = dict(tag=tg_, N0=N0, dN=fol["dN"], chiE=Fr.chiE, dchiE=Fr.dchiE, V=V, om=Fr.om, n_lo=fol["n0"], n_up=n_up,
                   dn_lo=[fol["Dn"][l, :].T for l in IDX], dct=fol["T1"], ddct=fol["S"], tau=tau, dtau=dtau, Nsh=Nsh, dNsh=dNsh, A=A,
                   dy=dy, dx=dx, adapted=False)
        holo = (all(is_zero(lie(tau, dtau, dx[i - 1], ddx[i - 1])) for i in SPATIAL)
                and all(is_zero(lie(dx[i - 1], ddx[i - 1], dx[j - 1], ddx[j - 1])) for i in SPATIAL for j in SPATIAL)
                and all(X((dtau[l].T * fol["T1"])[0, 0] + (tau.T * fol["S"][:, l])[0, 0]) == 0 for l in IDX)
                and all(X((dtau[l].T * dy[i])[0, 0] + (tau.T * Hy[i][:, l])[0, 0]) == 0 for l in IDX for i in range(3)))
        return bg_, holo

    # ------------------------------------------------------------ full suite with rational Hessians of y^i(x)
    rngH = random.Random(6800 + seed)
    bg, holo = bg_with([rr_sym(rngH, 4) for _ in range(3)], tag)
    invariants(L3, bg)
    L3.check(f"{tag} coordinate basis holonomic to first order: [tau, d_i x] = 0, [d_i x, d_j x] = 0; d_l(tau.d ct) = 0, d_l(tau.d y^i) = 0", holo)
    P = suite(L3, bg, R_zero=False, onshell=False)
    print(f"  ... {tag} suite done ({elapsed()})")
    # ------------------------------------------------------------ symbolic Hessians: what may and may not depend on them
    hsym = [{(a, b): sp.Symbol(f"h{i}_{a}{b}") for a in IDX for b in range(a, 4)} for i in range(3)]
    HS = set(s_ for hd in hsym for s_ in hd.values())
    bgS, holoS = bg_with([Matrix(4, 4, lambda a, b: hsym[i][(min(a, b), max(a, b))]) for i in range(3)], tag + "[symbolic y-Hessians]")
    L3.check(f"{tag} symbolic y-Hessians (30 symbols): basis holonomic identically; d tau and d N^mu depend on them (not fixed by first-order data)",
             holoS and any(sp.sympify(x).free_symbols & HS for l in IDX for x in bgS["dtau"][l]))
    PS = pieces(bgS)
    fr = lambda e: not (sp.sympify(e).free_symbols & HS)
    L3.check(f"{tag} H, K_tau, gauge term and EL remainder are free of the 30 y-Hessian symbols", all(fr(PS[k_]) for k_ in ("H", "Ktau", "gauge_tau", "EOM")))
    L3.check(f"{tag} Div and R_rot each depend on the y-Hessians (through d tau, d N_mu) ...", not fr(PS["Div"]) and not fr(PS["Rrot"]))
    L3.check(f"{tag} ... and the dependence cancels in Div + R_rot", fr(X(PS["Div"] + PS["Rrot"])))
    L3.check(f"{tag} MAIN identity with symbolic y-Hessians: H = K_tau + q c tau.A chi^dag chi + Div + R_rot + EOM (all 30 Hessian entries free)",
             X(PS["H"] - PS["Ktau"] - PS["gauge_tau"] - PS["Div"] - PS["Rrot"] - PS["EOM"]) == 0)
    L3.control(f"{tag} Div - R_rot free of the Hessians (relative sign reversed)", fr(X(PS["Div"] - PS["Rrot"])))
    print(f"  ... {tag} symbolic-Hessian block done ({elapsed()})")
    # ------------------------------------------------------------ psi-side seam: printed tensor with the original vierbein
    S0, dS = K_jet(Fr.En, Fr.dEn)                                     # S = T_{gamma0}^{-1}
    T0 = S0.inv()
    dT = [(-(T0 * dS[l] * T0)).applyfunc(X) for l in IDX]
    Mb, dMb = lam_of(T0, dT, S0, dS)
    L3.check(f"{tag} seam: T^-1 = C^+_I g^0 g^I is rational; chiE = E Lambda(T) and d chiE = dE Lambda + E dLambda reproduce FrameJet (boost "
             f"matrix of CONVENTIONS.md, 'Boost components') to first order", all(x.is_Rational for x in list(S0.applyfunc(sp.re)) + list(S0.applyfunc(sp.im)))
             and is_zero(V.E0 * Mb - Fr.chiE) and all(is_zero(V.dE[l] * Mb + V.E0 * dMb[l] - Fr.dchiE[l]) for l in IDX))
    L3.check(f"{tag} seam: gamma^0 (T^-1)^dag gamma^0 = T (and for the jet), so psibar = f chibar T",
             is_zero(g0 * dagger(S0) * g0 - T0) and all(is_zero(g0 * dagger(dS[l]) * g0 - dT[l]) for l in IDX))
    sg = sp.Abs(V.e0.det())
    f0 = sqrt(N0 / sg)
    df = sp.symbols("df0:4")
    psi = f0 * S0 * u
    dpsi = [df[l] * S0 * u + f0 * dS[l] * u + f0 * S0 * du[l] for l in IDX]
    chb = v.T * g0
    psib = f0 * chb * T0
    dpsib = [df[l] * chb * T0 + f0 * (dv[l].T * g0) * T0 + f0 * chb * dT[l] for l in IDX]
    Gs = Gamma_spinor(V.om, +1)

    def T_psi(Gam_):
        Dpsi = [dpsi[l] + (iu / hbar) * q * A[l] * psi + Gam_[l] * psi for l in IDX]
        Dpsib = [dpsib[l] - psib * ((iu / hbar) * q * A[l] * I4 + Gam_[l]) for l in IDX]
        Bp = [[X((psib * V.gam[mu] * Dpsi[l] - Dpsib[l] * V.gam[mu] * psi)[0, 0]) for l in IDX] for mu in IDX]
        Bpu = [[X(sum(V.ginv0[nu, l] * Bp[mu][l] for l in IDX)) for nu in IDX] for mu in IDX]
        Lp = X((iu * hbar * c / 2) * sum(Bp[mu][mu] for mu in IDX) - m * c**2 * (psib * psi)[0, 0])
        return Matrix(4, 4, lambda a, b: X(sg * ((iu * hbar * c / 4) * (Bpu[a][b] + Bpu[b][a]) - V.ginv0[a, b] * Lp))), X(sg * Lp)

    Tp, Lp = T_psi(Gs)
    L3.check(f"{tag} seam: sqrt(-g) L(psi) = L(chi) (Eq. LagAfterRed) and d_mu of the rescaling drops out of all 16 components of sqrt(-g) T^{{mu nu}}[psi]",
             X(Lp - P["L"]) == 0 and all(sp.diff(Tp[a, b], df[l]) == 0 for a in IDX for b in IDX for l in IDX))
    L3.check(f"{tag} seam: sqrt(-g) T^{{mu nu}}[psi(chi)] (original E, Gamma) = chi-form calT^{{mu nu}} (chiE, Gamma^(chi)) for all 16 components",
             is_zero(Tp - P["Tsym"]))
    Kp = X(sum(fol["n0"][a] * P["tau_lo"][b] * Tp[a, b] for a in IDX for b in IDX) / N0)
    L3.check(f"{tag} seam: (sqrt(-g)/N) n_mu tau_nu T^{{mu nu}}[psi] = K_tau of S65 (chi form)", X(Kp - P["Ktau"]) == 0)
    Gconj = [T0 * Gs[l] * S0 for l in IDX]
    gam_chi = P["gam"]
    Bc = [[J.lr(gam_chi[mu], l, Gconj, A) for l in IDX] for mu in IDX]
    Bcu = [[X(sum(V.ginv0[nu, l] * Bc[mu][l] for l in IDX)) for nu in IDX] for mu in IDX]
    Lc = X(N0 * ((iu * hbar * c / 2) * sum(Bc[mu][mu] for mu in IDX) - m * c**2 * (chb * u)[0, 0]))
    Tc_chi = Matrix(4, 4, lambda a, b: X((iu * hbar * c / 4) * N0 * (Bcu[a][b] + Bcu[b][a]) - V.ginv0[a, b] * Lc))
    L3.control(f"{tag} seam with T Gamma T^-1 in place of Gamma^(chi) (derivative of the position-dependent boost dropped)", is_zero(Tp - Tc_chi))
    print(f"  ... {tag} psi seam done ({elapsed()})")

print(f"  [TIME] {elapsed()}")
L3.finish()

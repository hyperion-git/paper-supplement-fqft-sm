"""S65c -- The S65 identity on two exact backgrounds: rigidly rotating frame in flat spacetime and Kerr (Sec. IV C,
Appendix A 1; settings of S63 and S56).  Split from S65 for run time; objects and the suite are those of _jets65.

Identity under test (S65):
  H = (sqrt(-g)/N) n_mu tau_nu T^{mu nu} + q c tau^mu A_mu chi^dag chi + (i hbar c/4) d_rho(calS^{rho mu nu} N_mu d_nu ct) + R_rot + EOM.
 (c) Flat spacetime in rotating coordinates x = (ct, y), X = R_z(Omega t) y, foliation T = t, tau = d_{ct} + (Omega/c) d_phi (Killing):
     - identity in the co-rotating Cartesian triad and the cylindrical triad (both Lie dragged by tau: R_rot = 0) and in the inertial
       triad (rotates by -Omega t along tau: R_rot = +Omega chi^dag S_z chi, reproducing S63's H_in = H_cart + Omega S_z), with gauge field;
     - K_tau = T^00 - (Omega/c)(X x T^{0.})_z with the inertial components of the symmetric tensor;
     - inertial coordinates: T^00 = sym psi^dag h_D psi exactly; (X x T^{0.})/c = sym psi^dag (X x p + S) psi + spatial divergence + EL term,
       coefficients fitted (factor 1 in front of S); the canonical tensor gives X x p only.
     Together: int d^3y H = E - Omega.J on shell for fields vanishing at spatial infinity, E = int T^00, J = int X x T^{0i}/c.
 (d) Kerr, Boyer-Lindquist, constant-time foliation, ZAMO frame (boosted Carter tetrad), tau = d_t Killing, frame stationary
     (R_rot = 0): identity at all six S56 rational points (outside, cos < 0, counter-rotating, two in the ergoregion) with a gauge
     field; Schwarzschild limit.
Exact zero tests (expand), no floats, no simplify as zero test, no nsimplify.  Controls three-way.
"""
import os
import random
import sys
import time
from itertools import permutations

T_START = time.time()
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _jets65 import *                                   # noqa: E402,F401,F403
from _jets65 import (Ledger3, SPATIAL, hbar, c, m, q, iu, g0, J, X, NS, nz, SIG, fit, pieces, invariants, suite, unit)  # noqa: E402
import _kerr55 as KG                          # noqa: E402

L3 = Ledger3("S65c", "S65 identity on the rotating frame (flat) and on Kerr; int H = E - Omega.J with the symmetric tensor")
u, v, du, dv = J.u, J.v, J.du, J.dv
rr = J.rr


def elapsed():
    return f"{time.time() - T_START:.0f}s"


# ============================================================================ (c) flat spacetime, rotating coordinates
print("  --- (c) rigidly rotating frame (flat spacetime)")
t_, y1, y2, y3 = sp.symbols("t y1 y2 y3", real=True)
Om = sp.symbols("Omega", real=True)
Yv = (y1, y2, y3)


def dd(mu, f):
    if hasattr(f, "applyfunc"):
        return f.applyfunc(lambda w: dd(mu, w))
    return sp.diff(f, t_) / c if mu == 0 else sp.diff(f, Yv[mu - 1])


th = Om * t_
Cth, Sth = sp.cos(th), sp.sin(th)
Rz = Matrix([[Cth, -Sth, 0], [Sth, Cth, 0], [0, 0, 1]])
Xmap = Matrix([c * t_, *(Rz * Matrix(Yv))])
Jf = Matrix(4, 4, lambda A_, mu: dd(mu, Xmap[A_]))
vvec = Om * Matrix([-y2, y1, 0])
n_up_r = Matrix([1, *(-vvec / c)])
rho_ = sp.sqrt(y1**2 + y2**2)


def frame(col0, legs):
    E = zeros(4)
    E[:, 0] = col0
    for k in range(3):
        E[:, k + 1] = Matrix([0, *list(legs[k])])
    return E


E_cart = frame(n_up_r, [Matrix([1, 0, 0]), Matrix([0, 1, 0]), Matrix([0, 0, 1])])
E_cyl = frame(n_up_r, [Matrix([y1 / rho_, y2 / rho_, 0]), Matrix([-y2 / rho_, y1 / rho_, 0]), Matrix([0, 0, 1])])
E_in = frame(n_up_r, [Rz[a, :].T for a in range(3)])
Nsh_sym = Matrix([0, *(vvec / c)])


class Pt:
    def __init__(self, label, y, Omv, cth, sth):
        assert sp.expand(cth**2 + sth**2 - 1) == 0
        self.label, self.trig, self.vals = label, {Cth: cth, Sth: sth}, {y1: y[0], y2: y[1], y3: y[2], Om: Omv}

    def __call__(self, x):
        x = x if hasattr(x, "xreplace") else sp.sympify(x)
        return x.xreplace(self.trig).xreplace(self.vals)


PTR = [Pt("P1 (rho=5, Om=3c/17)", (Rational(7, 5), Rational(24, 5), Rational(7, 3)), 3 * c / 17, Rational(7, 25), Rational(24, 25)),
       Pt("P2 (rho=13/2, Om=-10c/97)", (Rational(119, 26), Rational(-60, 13), Rational(-2, 5)), -10 * c / 97, Rational(119, 169), Rational(-120, 169)),
       Pt("POUT (rho=10, |v|/c=6/5, outside the light cylinder)", (6, 8, 1), 3 * c / 25, Rational(7, 25), Rational(24, 25))]
A_in = Matrix([Rational(3, 7), Rational(-5, 11), Rational(2, 9), Rational(7, 13)])        # inertial A_A (constant)
Sz = (hbar / 2) * SIG[3]
for Pp in PTR:
    Omp = Pp(Om)
    Jf0 = Pp(Jf)
    Xp = Pp(Xmap)[1:, 0]
    for tri, Esym in (("cart", E_cart), ("cyl", E_cyl), ("inertial", E_in)):
        Vt = VierbeinJet(Pp(Esym), [Pp(dd(mu, Esym)) for mu in IDX])
        bgr = dict(tag=f"[{Pp.label}][{tri}]", N0=sp.Integer(1), dN=[0] * 4, chiE=Vt.E0, dchiE=Vt.dE, V=Vt, om=Vt.om, n_lo=unit(0),
                   n_up=Pp(n_up_r), dn_lo=[zeros(4, 1)] * 4, dct=unit(0), ddct=zeros(4), tau=unit(0), dtau=[zeros(4, 1)] * 4,
                   Nsh=Pp(Nsh_sym), dNsh=[Pp(dd(mu, Nsh_sym)) for mu in IDX], A=(Jf0.T * A_in).applyfunc(X),
                   dy=[unit(i) for i in SPATIAL], dx=[unit(i) for i in SPATIAL], adapted=True)
        tg = bgr["tag"]
        L3.check(f"{tg} metric of the frame = rotating Minkowski metric (g_00 = 1 - v^2/c^2, g_0i = -v_i/c, g_ij = -delta) = Jf^T eta Jf",
                 is_zero(Vt.g0 - Jf0.T * eta * Jf0))
        invariants(L3, bgr)
        Pr = suite(L3, bgr, R_zero=(tri != "inertial"), controls=(tri == "inertial" or Pp is PTR[0]))
        if tri == "inertial":
            L3.check(f"{tg} R_rot = +Omega chi^dag S_z chi (the inertial triad rotates by -Omega t along tau; S63: H_in = H_cart + Omega S_z)",
                     X(Pr["Rrot"] - Omp * (v.T * Sz * u)[0, 0]) == 0 and Pr["Rrot"] != 0)
            L3.control(f"{tg} R_rot = +Omega chi^dag S_z chi / 2 (factor 1/2)", X(Pr["Rrot"] - Omp * (v.T * Sz * u)[0, 0] / 2) == 0)
        T_in = (Jf0 * Pr["Tsym"] * Jf0.T).applyfunc(X)                                    # inertial components (sqrt(-g) = 1)
        Lz = X(Xp[0] * T_in[0, 2] - Xp[1] * T_in[0, 1])
        L3.check(f"{tg} K_tau = T^00 - (Omega/c)(X x T^(0.))_z in inertial components (tau = d_{{ct}} + (Omega/c) d_phi)",
                 X(Pr["Ktau"] - (T_in[0, 0] - Omp / c * Lz)) == 0)
        if Pp is PTR[0] and tri == "cart":
            L3.control(f"{tg} K_tau = T^00 + (Omega/c)(X x T^(0.))_z (opposite sense)", X(Pr["Ktau"] - (T_in[0, 0] + Omp / c * Lz)) == 0)
    print(f"  ... {Pp.label} done ({elapsed()})")

# ---------------------------------------------------------------------------- inertial coordinates: J density
print("  --- (c) inertial coordinates: X x T^(0i)/c = sym psi^dag (L + S) psi + divergence + EL term")
Zg = [zeros(4)] * 4
Z0 = Matrix([0, 0, 0, 0])
Bf = [[J.lr(gamma[mu], l, Zg, Z0) for l in IDX] for mu in IDX]
Bfu = [[X(sum(eta[nu, l] * Bf[mu][l] for l in IDX)) for nu in IDX] for mu in IDX]
psib = v.T * g0
Lf = X((iu * hbar * c / 2) * sum(Bf[mu][mu] for mu in IDX) - m * c**2 * (psib * u)[0, 0])
Tf = Matrix(4, 4, lambda a, b: X((iu * hbar * c / 4) * (Bfu[a][b] + Bfu[b][a]) - eta[a, b] * Lf))
Tfc = Matrix(4, 4, lambda a, b: X((iu * hbar * c / 2) * Bfu[a][b] - eta[a, b] * Lf))
alpha = [None] + [g0 * gamma[k] for k in SPATIAL]
hD = X(Rational(1, 2) * sum(-iu * hbar * c * (v.T * alpha[a] * du[a])[0, 0] + iu * hbar * c * (dv[a].T * alpha[a] * u)[0, 0] for a in SPATIAL)
       + m * c**2 * (v.T * g0 * u)[0, 0])
L3.check("[inertial] T^00 = sym psi^dag (c alpha.p + beta m c^2) psi exactly off shell (p^a = -i hbar d_a); E = int T^00", X(Tf[0, 0] - hD) == 0)
Ef = (iu * hbar * c * sum((gamma[mu] * du[mu] for mu in IDX), zeros(4, 1)) - m * c**2 * u)
Ebf = (-iu * hbar * c * sum((dv[mu].T * g0 * gamma[mu] for mu in IDX), zeros(1, 4)) - m * c**2 * psib)


def g3(trip):
    """gamma^{[a b c]} with weight 1/3!."""
    out = zeros(4)
    for p in permutations(range(3)):
        s_ = 1
        for i in range(3):
            for j in range(i + 1, 3):
                if p[i] > p[j]:
                    s_ = -s_
        out += s_ * gamma[trip[p[0]]] * gamma[trip[p[1]]] * gamma[trip[p[2]]]
    return out / 6


X0v = [Rational(7, 5), Rational(-12, 5), Rational(2, 3)]
eps = sp.LeviCivita
for k in SPATIAL:
    XT = X(sum(eps(k, l, a) * X0v[l - 1] * Tf[0, a] for l in SPATIAL for a in SPATIAL) / c)
    XTc = X(sum(eps(k, l, a) * X0v[l - 1] * Tfc[0, a] for l in SPATIAL for a in SPATIAL) / c)
    orb = X(Rational(1, 2) * sum(eps(k, l, a) * X0v[l - 1] * (-iu * hbar * (v.T * du[a])[0, 0] + iu * hbar * (dv[a].T * u)[0, 0])
                                 for l in SPATIAL for a in SPATIAL))
    spin = X((v.T * (hbar / 2) * SIG[k] * u)[0, 0])
    divk = 0
    eomk = 0
    for l in SPATIAL:
        for a in SPATIAL:
            e_ = eps(k, l, a)
            if e_ == 0:
                continue
            for b in SPATIAL:
                M_ = g0 * g3((b, a, 0))
                Sv = (v.T * M_ * u)[0, 0]
                dSv = (dv[b].T * M_ * u + v.T * M_ * du[b])[0, 0]
                divk += e_ * ((1 if l == b else 0) * Sv + X0v[l - 1] * dSv)
            s2 = comm(gamma[a], gamma[0]) / 2
            eomk += e_ * X0v[l - 1] * ((psib * s2 * Ef)[0, 0] - (Ebf * s2 * u)[0, 0])
    divk = X(-(iu * hbar / 4) * divk)
    eomk = X(eomk / (4 * c))
    f = fit(XT - orb, [spin, divk, eomk], ["s", "a", "e"])
    L3.check(f"[inertial] k={k}: (X x T^(0.))^k/c - sym psi^dag (X x p)^k psi = s psi^dag S^k psi + a (-(i hbar/4) d_b(eps^(kla) X^l calS^(ba0))) "
             f"+ e (1/(4c)) eps^(kla) X^l [psibar sig^(a0) E - Ebar sig^(a0) psi]: fit {f} (expected s = a = e = 1)",
             isinstance(f, dict) and f["s"] == 1 and f["a"] == 1 and f["e"] == 1)
    L3.check(f"[inertial] k={k}: canonical (unsymmetrized) tensor: (X x T_c^(0.))^k/c = sym psi^dag (X x p)^k psi exactly -- no spin",
             X(XTc - orb) == 0)
    L3.control(f"[inertial] k={k}: factor 1/2 in front of S", X(XT - orb - spin / 2 - divk - eomk) == 0)
    L3.control(f"[inertial] k={k}: factor 2 in front of S", X(XT - orb - 2 * spin - divk - eomk) == 0)
    L3.control(f"[inertial] k={k}: L alone (no S) with the same divergence and EL term", X(XT - orb - divk - eomk) == 0)
    L3.control(f"[inertial] k={k}: canonical tensor = orbital + spin + divergence + EL term", X(XTc - orb - spin - divk - eomk) == 0)
    L3.check(f"[inertial] k={k}: the spin density is not a divergence: Euler_(psi^*)(psi^dag S^k psi) = S^k psi != 0 (derivative-free, "
             f"unchanged by the on-shell elimination of d_0 psi)", nz(Matrix([sp.diff(spin, v[a]) for a in IDX])))
print(f"  ... inertial J density done ({elapsed()})")

# ============================================================================ (d) Kerr
print("  --- (d) Kerr: tau = d_t Killing, ZAMO frame (boosted Carter tetrad), S56 points")
chiE_K = KG.chiE_of(KG.carter_E())
NphiS = Matrix([0, 0, 0, KG.Nphi_claim])
rngK = random.Random(6700)
AK = Matrix([rr(rngK) for _ in IDX])
for pt in KG.PTS + [KG.PT_SCHW]:                         # all six S56 points (4 outside the ergoregion, 2 inside) + Schwarzschild
    Vk = KG.vierbein_jet(chiE_K, pt)
    N0 = pt(KG.N)
    dNk = [pt(KG.Dop(KG.N, mu)) for mu in IDX]
    n_lo = Matrix([N0, 0, 0, 0])
    bgk = dict(tag=f"[Kerr {pt.label}]", N0=N0, dN=dNk, chiE=Vk.E0, dchiE=Vk.dE, V=Vk, om=Vk.om, n_lo=n_lo, n_up=(Vk.ginv0 * n_lo).applyfunc(X),
               dn_lo=[dNk[l] * unit(0) for l in IDX], dct=unit(0), ddct=zeros(4), tau=unit(0), dtau=[zeros(4, 1)] * 4,
               Nsh=pt(NphiS), dNsh=[Matrix([0, 0, 0, pt(KG.Dop(KG.Nphi_claim, mu))]) for mu in IDX], A=AK,
               dy=[unit(i) for i in SPATIAL], dx=[unit(i) for i in SPATIAL], adapted=True)
    g0K, dgK, _ = KG.metric_jets(KG.g, pt)
    L3.check(f"{bgk['tag']} chiE jets reproduce the Kerr metric jets; d_0 chiE = 0 and d_0 g = 0 (stationary: tau = d_t Killing, frame Lie dragged)",
             is_zero(Vk.g0 - g0K) and all(is_zero(Vk.dg[l] - dgK[l]) for l in IDX) and is_zero(Vk.dE[0]) and is_zero(dgK[0]))
    if pt is KG.PT_SCHW:
        Pk = pieces(bgk)
        L3.check(f"{bgk['tag']} a = 0: N^mu = 0, so Div = EOM = R_rot = 0 and H = K_tau + q c tau.A chi^dag chi = N eps_E + q c N n.A chi^dag chi "
                 f"pointwise off shell", Pk["Div"] == 0 and Pk["EOM"] == 0 and Pk["Rrot"] == 0
                 and X(Pk["H"] - Pk["Ktau"] - Pk["gauge_tau"]) == 0 and X(Pk["Ktau"] - Pk["Neps"]) == 0)
        continue
    invariants(L3, bgk)
    Pk = suite(L3, bgk, R_zero=True, controls=(pt is KG.PTS[0] or pt is KG.PTS_ERGO[0]), omega_controls=(pt is KG.PTS[0]))
    L3.check(f"{bgk['tag']} Div != 0 pointwise and spin(tau.omega) = (i hbar c/4) calS d N d ct != 0 (both pieces present, R_rot = 0 by cancellation)",
             Pk["Div"] != 0 and Pk["spin_tau"] != 0 and X(Pk["spin_tau"] - Pk["SigShift"]) == 0)
    print(f"  ... Kerr {pt.label} done ({elapsed()})")

print(f"  [TIME] {elapsed()}")
L3.finish()

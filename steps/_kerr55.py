"""Shared Kerr data for steps S55, S56, S56b, S61 and S65c (Appendix A 1).

Geometry: Kerr in Boyer-Lindquist coordinates x^mu = (x^0 = ct, r, theta, phi), mostly-minus (common.eta = diag(+,-,-,-)).
Assumed sign of the spin parameter: a > 0 means rotation towards +phi, i.e. in mostly-minus
    g_{0 phi} = + r_S a r sin^2(theta) / varrho^2      (standard BL metric times -1);
a = J/(M c) has the dimension of a length, r_S = 2GM/c^2.

Exact representation
--------------------
Every quantity is a rational function of the symbols
    r, r_S, a, S = sin(theta), C = cos(theta), sD = sqrt(Delta), sA = sqrt(A), rho = varrho = sqrt(r^2 + a^2 C^2).
Derivatives use the chain rule (Dop): d/dr acts on r and on the roots via d sD/dr = Delta_r/(2 sD) etc.; d/dtheta acts as
C d/dS - S d/dC plus the roots.  d/dx^0 and d/dphi vanish on every geometric object (stationary, axisymmetric).
Two exact zero tests, neither of which uses simplify:
  * at_point(expr, pt): substitution of a rational point at which sqrt(Delta), varrho, sqrt(A) are all rational
    (consistency sD^2 = Delta etc. is asserted when the point is built), so every residual is an exact rational number;
  * zero_symbolic(expr): an identity test valid for all (r, r_S, a, theta).  Substitutions r_S = (r^2 + a^2 - sD^2)/r
    (so Delta = sD^2 exactly), S = 2u/(1+u^2), C = (1-u^2)/(1+u^2), rho = R/(1+u^2), sA = Q/(1+u^2); the numerator is a
    polynomial in (r, a, u, sD, R, Q) and is reduced modulo the monic relations
        R^2 = r^2 (1+u^2)^2 + a^2 (1-u^2)^2,    Q^2 = (r^2+a^2)^2 (1+u^2)^2 - 4 a^2 sD^2 u^2 ;
    the identity holds iff the reduced polynomial (degree <= 1 in R and in Q) vanishes identically.
"""
import sys, os
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_here))      # repository root (common.py)
from common import *                                                     # noqa: F401,F403

# ----------------------------------------------------------------------------- symbols
r, rS = symbols("r r_S", positive=True)
a = symbols("a", real=True)
S, C = symbols("S C", real=True)                 # sin(theta), cos(theta)
sD, sA, rho = symbols("sD sA rho", positive=True)  # sqrt(Delta), sqrt(A), varrho
hbar, c, m = symbols("hbar c m", positive=True)

Delta = r**2 - rS * r + a**2
rho2 = r**2 + a**2 * C**2
P = r**2 + a**2
Apol = P**2 - a**2 * Delta * S**2
ROOTS = {sD: Delta, rho: rho2, sA: Apol}

# chain rule for the roots
_dA_dr = sp.diff(Apol, r)
_dA_dth = sp.diff(Apol, S) * C - sp.diff(Apol, C) * S
DROOT = {
    1: {sD: sp.diff(Delta, r) / (2 * sD), rho: r / rho, sA: _dA_dr / (2 * sA)},
    2: {sD: sp.Integer(0), rho: -a**2 * S * C / rho, sA: _dA_dth / (2 * sA)},
}


def Dop(expr, mu):
    """d_mu of a stationary, axisymmetric expression in (r, S, C, roots); mu = 0..3 for (x^0, r, theta, phi)."""
    expr = sp.sympify(expr)
    if mu in (0, 3):
        return sp.Integer(0)
    if mu == 1:
        out = sp.diff(expr, r)
    else:
        out = C * sp.diff(expr, S) - S * sp.diff(expr, C)
    for k, v in DROOT[mu].items():
        if v != 0:
            out += sp.diff(expr, k) * v
    return out


def Dmat(M, mu):
    return M.applyfunc(lambda x: Dop(x, mu))


# ----------------------------------------------------------------------------- metric (mostly minus, x^0 = ct)
def kerr_metric(sign_A=+1, factor_g03=1):
    """g_{mu nu}.  sign_A/factor_g03 only for controls (sign_A=-1: wrong A; factor_g03 != 1: wrong frame dragging)."""
    A_ = P**2 - sign_A * a**2 * Delta * S**2
    g = zeros(4)
    g[0, 0] = 1 - rS * r / rho2
    g[0, 3] = g[3, 0] = factor_g03 * rS * a * r * S**2 / rho2
    g[1, 1] = -rho2 / Delta
    g[2, 2] = -rho2
    g[3, 3] = -A_ * S**2 / rho2
    return g


def ginv_sym(gm):
    """Inverse of a metric with the BL block structure (0,3) + diag(1,2)."""
    gi = zeros(4)
    det2 = gm[0, 0] * gm[3, 3] - gm[0, 3]**2
    gi[0, 0], gi[0, 3], gi[3, 0], gi[3, 3] = gm[3, 3] / det2, -gm[0, 3] / det2, -gm[0, 3] / det2, gm[0, 0] / det2
    gi[1, 1], gi[2, 2] = 1 / gm[1, 1], 1 / gm[2, 2]
    return gi


g = kerr_metric()
sqrt_mg = rho**2 * S                                 # claimed sqrt(-g) = varrho^2 sin(theta)
N = rho * sD / sA                                     # claimed lapse sqrt(Delta varrho^2 / A)
Nphi_claim = -rS * a * r / Apol                       # claimed azimuthal shift (dphi/d(ct) units)
Omega = rS * a * r / Apol                             # ZAMO angular velocity dphi/dx^0 (= -N^phi)
n_lo = Matrix([N, 0, 0, 0])                           # n_mu = N delta^0_mu (constant-time foliation)

# ----------------------------------------------------------------------------- Carter's canonical tetrad
def carter_dual(orient3=+1):
    """e[mu, I] of Carter's tetrad: w^0 = (sD/rho)(dx^0 - a S^2 dphi), w^1 = (rho/sD) dr, w^2 = rho dtheta,
    w^3 = orient3 (S/rho)((r^2+a^2) dphi - a dx^0)."""
    e = zeros(4)
    e[0, 0] = sD / rho
    e[3, 0] = -a * S**2 * sD / rho
    e[1, 1] = rho / sD
    e[2, 2] = rho
    e[0, 3] = -orient3 * a * S / rho
    e[3, 3] = orient3 * S * P / rho
    return e


def carter_E(orient3=+1):
    """E[mu, I]: E_0 = (P d_0 + a d_phi)/(rho sD), E_1 = (sD/rho) d_r, E_2 = d_theta/rho,
    E_3 = orient3 (d_phi + a S^2 d_0)/(rho S)."""
    E = zeros(4)
    E[0, 0] = P / (rho * sD)
    E[3, 0] = a / (rho * sD)
    E[1, 1] = sD / rho
    E[2, 2] = 1 / rho
    E[0, 3] = orient3 * a * S / rho
    E[3, 3] = orient3 / (rho * S)
    return E


def zamo_E():
    """Claimed ZAMO frame: E_0 = n = (d_0 + Omega d_phi)/N, E_1 = (sD/rho) d_r, E_2 = d_theta/rho, E_3 = rho/(sA S) d_phi."""
    E = zeros(4)
    E[0, 0] = 1 / N
    E[3, 0] = Omega / N
    E[1, 1] = sD / rho
    E[2, 2] = 1 / rho
    E[3, 3] = rho / (sA * S)
    return E


# ----------------------------------------------------------------------------- frame fixing (manuscript formulas)
def En_of(E):
    """E^(n)_I = n_mu E^mu_I."""
    return E.T * n_lo


def M_printed(En):
    """M[I, J] = Lambda_J^I from the printed components (Sec. III):
    Lambda_0^0 = E0, Lambda_i^0 = -E_i, Lambda_0^i = eta^{ij} E_j, Lambda_i^j = delta - E_i E_k eta^{kj}/(E0+1)."""
    E0 = En[0]
    Lam = zeros(4)                       # Lam[I, J] = Lambda_I^J
    Lam[0, 0] = E0
    for i in (1, 2, 3):
        Lam[i, 0] = -En[i]
        Lam[0, i] = eta[i, i] * En[i]
        for j in (1, 2, 3):
            Lam[i, j] = (1 if i == j else 0) - En[i] * En[j] * eta[j, j] / (E0 + 1)
    return Lam.T                         # M[I, J] = Lambda_J^I


def chiE_of(E):
    """Boosted vierbein chiE^mu_J = E^mu_I Lambda_J^I (Sec. III A)."""
    return E * M_printed(En_of(E))


def Xboost(En):
    """T_{gamma0}^{-1} = C0 (1 + X),  T_{gamma0} = C0 (1 - X),  X = -E_i gamma^0 gamma^i/(E0+1),  C0^2 = (E0+1)/2.
    (C^+_i/C^+_0 = -sqrt((E0-1)/(E0+1)) E_i/E^(n) = -E_i/(E0+1).)  Rational in E^(n): no nested radicals."""
    return -sum((En[i] * gamma[0] * gamma[i] for i in (1, 2, 3)), zeros(4)) / (En[0] + 1)


# ----------------------------------------------------------------------------- points
class Point:
    def __init__(self, label, r0, rS0, a0, S0, C0):
        self.label = label
        r0, rS0, a0, S0, C0 = map(sp.sympify, (r0, rS0, a0, S0, C0))
        assert all(v.is_Rational for v in (r0, rS0, a0, S0, C0)), label
        assert S0**2 + C0**2 == 1 and S0 > 0
        base = {r: r0, rS: rS0, a: a0, S: S0, C: C0}
        vals = {}
        for k, v in ROOTS.items():
            v0 = v.xreplace(base)
            root = sp.sqrt(v0)
            assert v0 > 0 and root.is_Rational, f"{label}: sqrt({k}) = sqrt({v0}) is not rational"
            assert root**2 == v0
            vals[k] = root
        self.sub = {**base, **vals}
        self.r, self.rS, self.a, self.S, self.C = r0, rS0, a0, S0, C0
        self.ergo = bool(g[0, 0].xreplace(self.sub) < 0)

    def __call__(self, expr):
        return at_point(expr, self)


def at_point(expr, pt):
    return sp.sympify(expr).xreplace(pt.sub) if not hasattr(expr, "applyfunc") else expr.xreplace(pt.sub)


# Rational Kerr points with rational sqrt(Delta), varrho, sqrt(A) (consistency
# asserted in Point).  All sub-extremal (2|a| < r_S) and outside the outer horizon (r > r_+).
PTS_OUT = [
    Point("P1 (r=3, rS=115/54, a=27/32, th<pi/2)", 3, sp.Rational(115, 54), sp.Rational(27, 32), sp.Rational(3, 5), sp.Rational(4, 5)),
    Point("P1m (P1 with cos<0, th>pi/2)", 3, sp.Rational(115, 54), sp.Rational(27, 32), sp.Rational(3, 5), -sp.Rational(4, 5)),
    Point("P2n (r=3, rS=506/189, a=-9/7: counter-rotating)", 3, sp.Rational(506, 189), -sp.Rational(9, 7), sp.Rational(3, 5), sp.Rational(4, 5)),
    Point("P3 (r=3, rS=1229/392, a=203/160)", 3, sp.Rational(1229, 392), sp.Rational(203, 160), sp.Rational(21, 29), sp.Rational(20, 29)),
]
PTS_ERGO = [
    Point("E1 (ergoregion: r=3, rS=411/112, a=12/7)", 3, sp.Rational(411, 112), sp.Rational(12, 7), sp.Rational(4, 5), sp.Rational(3, 5)),
    Point("E2 (ergoregion: r=3, rS=1295/338, a=29/16)", 3, sp.Rational(1295, 338), sp.Rational(29, 16), sp.Rational(21, 29), sp.Rational(20, 29)),
]
PTS = PTS_OUT + PTS_ERGO
PT_SCHW = Point("Schwarzschild (a=0, r=25, rS=9)", 25, 9, 0, sp.Rational(3, 5), sp.Rational(4, 5))


def r_plus(pt):
    return (pt.rS + sp.sqrt(pt.rS**2 - 4 * pt.a**2)) / 2


for _p in PTS + [PT_SCHW]:
    assert 2 * abs(_p.a) < _p.rS and _p.r > r_plus(_p), f"{_p.label}: not outside the outer horizon of a sub-extremal black hole"


# ----------------------------------------------------------------------------- symbolic identity test
u, R_, Q_ = symbols("u R Q", real=True)
_R2 = sp.expand(r**2 * (1 + u**2)**2 + a**2 * (1 - u**2)**2)
_Q2 = sp.expand((r**2 + a**2)**2 * (1 + u**2)**2 - 4 * a**2 * sD**2 * u**2)
_PARAM = {rS: (r**2 + a**2 - sD**2) / r, S: 2 * u / (1 + u**2), C: (1 - u**2) / (1 + u**2),
          rho: R_ / (1 + u**2), sA: Q_ / (1 + u**2)}


def zero_symbolic(expr):
    """Exact identity test for all (r, r_S, a, theta) (see module docstring).  Returns True iff expr == 0 identically."""
    if hasattr(expr, "applyfunc"):
        return all(zero_symbolic(x) for x in expr)
    z = sp.sympify(expr).xreplace(_PARAM)
    num, _den = sp.fraction(sp.together(z))
    num = sp.expand(num)
    if num == 0:
        return True
    poly = sp.Poly(num, R_, Q_)
    red = 0
    for (i, j), coeff in poly.terms():
        red += coeff * R_**(i % 2) * Q_**(j % 2) * _R2**(i // 2) * _Q2**(j // 2)
    return sp.expand(red) == 0


def is_zero_exact(M):
    """Exact zero test for an expression/Matrix with rational (complex) entries -- no simplify."""
    if hasattr(M, "applyfunc"):
        return all(sp.expand(x) == 0 for x in M)
    return sp.expand(M) == 0


def control(L, label, killed, expect="KILLED"):
    """Three-way mutation verdict.  killed=True: the check fails for the mutated input (residual non-zero).
    expect='ND' declares that the check is blind to the mutation by construction; if the mutation is killed nevertheless, the
    declaration is wrong and counts as a failure."""
    verdict = "KILLED" if killed else ("NOT DISCRIMINATING" if expect == "ND" else "SURVIVED")
    ok = verdict == ("NOT DISCRIMINATING" if expect == "ND" else "KILLED")
    L.check(f"control [{verdict}] {label}", ok)
    return verdict


# ----------------------------------------------------------------------------- jets and curvature at a point
_DCACHE = {}


def _metric_derivs(gsym):
    key = sp.srepr(gsym)
    if key not in _DCACHE:
        d1 = [Dmat(gsym, mu) for mu in IDX]
        d2 = [[Dmat(d1[mu], nu) for nu in IDX] for mu in IDX]
        _DCACHE[key] = (d1, d2)
    return _DCACHE[key]


def metric_jets(gsym, pt, order=1):
    """(g0, dg[mu], ddg[mu][nu]) at pt, from the chain-rule derivative (symbolic derivatives cached per metric)."""
    g0 = at_point(gsym, pt)
    d1, d2 = _metric_derivs(gsym)
    dg = [at_point(d1[mu], pt) for mu in IDX]
    if order == 1:
        return g0, dg, None
    ddg = [[at_point(d2[mu][nu], pt) for nu in IDX] for mu in IDX]
    return g0, dg, ddg


def christoffel_jet(g0, dg):
    gi = g0.inv()
    return gi, [[[sum(gi[nu, rr] * (dg[mu][rr, s] + dg[s][rr, mu] - dg[rr][mu, s]) for rr in IDX) / 2
                  for s in IDX] for mu in IDX] for nu in IDX]


def ricci_at(gsym, pt):
    """Ricci tensor R_{bd} = d_a Gam^a_{bd} - d_d Gam^a_{ba} + Gam^a_{ae} Gam^e_{bd} - Gam^a_{de} Gam^e_{ba} at pt (exact)."""
    g0, dg, ddg = metric_jets(gsym, pt, order=2)
    gi, Gam = christoffel_jet(g0, dg)
    dgi = [-gi * dg[e] * gi for e in IDX]
    dGam = [[[[sum(dgi[e][A, d] * (dg[b][d, cc] + dg[cc][d, b] - dg[d][b, cc]) for d in IDX) / 2
               + sum(gi[A, d] * (ddg[e][b][d, cc] + ddg[e][cc][d, b] - ddg[e][d][b, cc]) for d in IDX) / 2
               for cc in IDX] for b in IDX] for A in IDX] for e in IDX]          # dGam[e][A][b][cc] = d_e Gam^A_{b cc}
    Ric = zeros(4)
    for b in IDX:
        for d in IDX:
            Ric[b, d] = (sum(dGam[A][A][b][d] for A in IDX) - sum(dGam[d][A][b][A] for A in IDX)
                         + sum(Gam[A][A][e] * Gam[e][b][d] for A in IDX for e in IDX)
                         - sum(Gam[A][d][e] * Gam[e][b][A] for A in IDX for e in IDX))
    return Ric


def vierbein_jet(Esym, pt):
    """common.VierbeinJet from the exact chain-rule derivative of a symbolic vierbein E[mu, I]."""
    E0 = at_point(Esym, pt)
    dE = [at_point(Dmat(Esym, mu), pt) for mu in IDX]
    return VierbeinJet(E0, dE)


def nabla_gamma_residual(V, sign=+1):
    """nabla_mu gamma^nu = d_mu gamma^nu + Gam^nu_{mu s} gamma^s + [Gamma_mu, gamma^nu]  (Gamma_mu = sign*omega[g,g]/8)."""
    Gs = Gamma_spinor(V.om, sign)
    return [[V.dgam[mu][nu] + sum((V.Gam[nu][mu][s] * V.gam[s] for s in IDX), zeros(4)) + comm(Gs[mu], V.gam[nu])
             for nu in IDX] for mu in IDX]

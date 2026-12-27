"""S55 -- Kerr worked example, geometry and field redefinition (Appendix A 1).

Claims (Boyer-Lindquist (ct, r, theta, phi), constant-time foliation t = x^0/c, threading x^i = y^i, i.e. tau^mu = delta^mu_0):
 (a) sqrt(-g) = varrho^2 sin(theta),  N = sqrt(Delta varrho^2/A),  N^phi = -r_S a r/A   [N = (g^00)^(-1/2), N^mu = -N^2 g^{mu 0}]
 (b) Carter's canonical tetrad reproduces g; E^(n)_0 = (r^2+a^2)/sqrt(A), E^(n)_3 = a sqrt(Delta) sin(theta)/sqrt(A), E^(n)_{1,2} = 0
 (c) K = (varrho^2 sin)^(-1/2) (Delta varrho^2/A)^(1/4) T^{-1},  T^{-1} = exp(vartheta_3 g^0 g^3/2),  tanh vartheta_3 = -a sqrt(Delta) sin/(r^2+a^2)
 (d) chiE (manuscript formula) = ZAMO frame: chiE_0 = n, spatial legs tangent, dreibein diag(sqrt(Delta/rho^2), 1/rho, sqrt(rho^2/A)/sin);
     the same for any initial vierbein, up to a local spatial rotation, tested with Carter x generic Lorentz matrix
 (f) a -> 0: Schwarzschild, Delta/rho^2 -> 1 - r_S/r, T^{-1} -> 1
 (g) regularity: boost regular down to Delta = 0; rescaling regular for Delta > 0 incl. ergoregion, degenerate at Delta = 0
Invariants first: chain-rule derivative vs plain sp.diff, Ricci-flatness, e^T E = 1, tetrad reproduces g.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _kerr55 import *   # noqa: F401,F403
from _kerr55 import _PARAM  # noqa: F401

L = Ledger("S55", "Kerr: lapse/shift, Carter tetrad, K = rescaling x azimuthal boost, ZAMO frame, limits, regularity")


def ginv_sym(gm):
    """Inverse of a metric with the BL block structure (0,3) + diag(1,2)."""
    gi = zeros(4)
    det2 = gm[0, 0] * gm[3, 3] - gm[0, 3]**2
    gi[0, 0], gi[0, 3], gi[3, 0], gi[3, 3] = gm[3, 3] / det2, -gm[0, 3] / det2, -gm[0, 3] / det2, gm[0, 0] / det2
    gi[1, 1], gi[2, 2] = 1 / gm[1, 1], 1 / gm[2, 2]
    return gi


ginv = ginv_sym(g)
n_up = ginv * n_lo

# ============================================================================ invariants
L.note("--- invariants")
L.check("block inverse: g g^{-1} = 1 (symbolic identity)", zero_symbolic(g * ginv - eye(4)))
L.check("chain rule: D_mu(sD^2 - Delta) = D_mu(rho^2 - varrho^2) = D_mu(sA^2 - A) = 0 (symbolic, mu = r, theta)",
        all(zero_symbolic(Dop(k**2 - v, mu)) for k, v in ROOTS.items() for mu in (1, 2)))
# independent route for derivatives: plain sympy diff of explicit sin/cos/sqrt closed forms, evaluated at theta0
th = symbols("theta", real=True)
_expl = {S: sp.sin(th), C: sp.cos(th), sD: sp.sqrt(Delta), rho: sp.sqrt(r**2 + a**2 * sp.cos(th)**2),
         sA: sp.sqrt((r**2 + a**2)**2 - a**2 * Delta * sp.sin(th)**2)}


def diff_explicit(expr, mu, pt):
    ex = sp.sympify(expr).xreplace(_expl)
    d = sp.diff(ex, r) if mu == 1 else sp.diff(ex, th)
    # plain substitution: sqrt of the perfect-square rationals evaluates exactly (no nsimplify: it mangles rationals)
    return d.xreplace({sp.sin(th): pt.S, sp.cos(th): pt.C}).xreplace({r: pt.r, rS: pt.rS, a: pt.a})


chiE_sym = chiE_of(carter_E())
for pt in (PTS[0], PTS[1], PTS_ERGO[0]):
    ok = True
    for mu in (1, 2):
        Dc = at_point(Dmat(chiE_sym, mu), pt)
        De = chiE_sym.applyfunc(lambda x: diff_explicit(x, mu, pt))
        ok = ok and is_zero_exact(Dc - De)
    L.check(f"[{pt.label}] chain-rule d_r, d_theta of chiE = plain sp.diff of the sin/cos/sqrt closed form", ok)

for pt in PTS + [PT_SCHW]:
    L.check(f"[{pt.label}] Ricci_{{mu nu}} = 0 (exact second-order jets)", is_zero_exact(ricci_at(g, pt)))
for pt in (PTS[0], PTS_ERGO[0]):
    control(L, f"[{pt.label}] Ricci = 0 with wrong A = P^2 + a^2 Delta S^2", not is_zero_exact(ricci_at(kerr_metric(sign_A=-1), pt)))
    control(L, f"[{pt.label}] Ricci = 0 with g_03 doubled", not is_zero_exact(ricci_at(kerr_metric(factor_g03=2), pt)))

# ============================================================================ (a) sqrt(-g), lapse, shift
L.note("--- (a) sqrt(-g), N, N^phi")
L.check("(a) -det g = (varrho^2 sin theta)^2  =>  sqrt(-g) = varrho^2 sin theta for 0 < theta < pi (symbolic)",
        zero_symbolic(-g.det() - sqrt_mg**2))
L.check("(a) N^2 = 1/g^{00} = Delta varrho^2/A  (N = (g^00)^(-1/2), Sec. II B 2; symbolic)", zero_symbolic(1 / ginv[0, 0] - N**2))
L.check("(a) n_mu n^mu = 1 for n_mu = N delta^0_mu", zero_symbolic((n_lo.T * n_up)[0, 0] - 1))
tau = Matrix([1, 0, 0, 0])                           # tau^mu = d x^mu/d(ct) with x^i = y^i (Sec. II B 2)
Nshift = tau - N * n_up                              # N^mu = tau^mu - N n^mu
L.check("(a) N^mu = tau^mu - N n^mu = (0, 0, 0, -r_S a r/A)  (symbolic)", zero_symbolic(Nshift - Matrix([0, 0, 0, Nphi_claim])))
L.check("(a) N^mu = (0, -N^2 g^{i0}) (Sec. II B 2) and n_mu N^mu = 0", zero_symbolic(Matrix([Nshift[3] + N**2 * ginv[3, 0], (n_lo.T * Nshift)[0, 0]])))
lam = symbols("lambda", positive=True)
scal = {r: lam * r, rS: lam * rS, a: lam * a}
L.check("(a) dimensions: N is scale invariant, N^phi -> N^phi/lambda under (r, r_S, a) -> lambda (r, r_S, a): "
        "a is a length and N^phi = dphi/d(ct) has units 1/length", zero_symbolic(Matrix([
            (N**2).xreplace({sD: sD * lam, rho: rho * lam, sA: sA * lam**2}) - N**2,
            Nphi_claim.xreplace(scal) - Nphi_claim / lam])))
for pt in PTS:
    L.note(f"[{pt.label}] Omega = n^phi/n^0 = r_S a r/A = {pt(Omega)}  (same sign as a: frame dragging towards +phi for a>0)")
control(L, "(a) opposite sign N^phi = +r_S a r/A", not zero_symbolic(Nshift[3] - (-Nphi_claim)))
# coordinates (t, r, theta, phi) instead of (ct, ...): g_tt = c^2 g_00, g_t phi = c g_0phi
J = sp.diag(c, 1, 1, 1)
g_t = J.T * g * J
control(L, "(a) sqrt(-g) = varrho^2 sin theta in coordinates x^0 = t (gets a factor c)", not zero_symbolic(-g_t.det() - sqrt_mg**2))

# ============================================================================ (b) Carter's canonical tetrad
L.note("--- (b) Carter's tetrad")
eC, EC = carter_dual(+1), carter_E(+1)
L.check("(b) invariant e^T E = 1 (symbolic)", zero_symbolic(eC.T * EC - eye(4)))
L.check("(b) e eta e^T = g_{mu nu} (symbolic)", zero_symbolic(eC * eta * eC.T - g))
L.check("(b) E eta E^T = g^{mu nu} (symbolic)", zero_symbolic(EC * eta * EC.T - ginv))
L.check("(b) det e = +varrho^2 sin theta = +sqrt(-g): orientation-preserving w.r.t. (ct, r, theta, phi), E^0_0 > 0 time-oriented",
        zero_symbolic(eC.det() - sqrt_mg))
En = En_of(EC)
En_claim = Matrix([P / sA, 0, 0, a * sD * S / sA])
L.check("(b) E^(n)_I = n_mu E^mu_I = ((r^2+a^2)/sqrt A, 0, 0, a sqrt(Delta) sin/sqrt A)  (symbolic)", zero_symbolic(En - En_claim))
L.check("(b) E^(n) on the unit hyperboloid: E0^2 - E3^2 = 1", zero_symbolic(En[0]**2 - En[3]**2 - 1))
for pt in PTS:
    L.check(f"[{pt.label}] (b) exact point: e^T E = 1, metric, E^(n) as printed",
            is_zero_exact(pt(eC.T * EC - eye(4))) and is_zero_exact(pt(eC * eta * eC.T - g)) and is_zero_exact(pt(En - En_claim)))
eCm, ECm = carter_dual(-1), carter_E(-1)
L.check("(b) leg w^3 -> -w^3 still reproduces the metric (both orientations are vierbeins)", zero_symbolic(eCm * eta * eCm.T - g))
control(L, "(b) printed E^(n)_3 with the opposite leg orientation w^3 -> -w^3 (det e = -sqrt(-g))",
        not zero_symbolic(En_of(ECm) - En_claim))
L.check("(b) ... which gives E^(n)_3 = -a sqrt(Delta) sin/sqrt A and det e = -sqrt(-g)",
        zero_symbolic(Matrix([En_of(ECm)[3] + En_claim[3], eCm.det() + sqrt_mg])))

# ============================================================================ (c) K = rescaling x azimuthal boost
L.note("--- (c) K")
resc4_claim = (rho**2 * S)**-2 * (sD**2 * rho**2 / sA**2)       # ((varrho^2 sin)^(-1/2) (Delta varrho^2/A)^(1/4))^4
L.check("(c) ((-g)^(-1/4) N^(1/2))^4 = N^2/(-g) = [(varrho^2 sin)^(-1/2)(Delta varrho^2/A)^(1/4)]^4  (both factors > 0)",
        zero_symbolic(N**2 / (-g.det()) - resc4_claim))
L.check("(c) E^(n)_1 = E^(n)_2 = 0  =>  C^+_1 = C^+_2 = 0: T^{-1} = C^+_0 + C^+_3 g^0 g^3 is a boost along the local 3 (phi) leg",
        zero_symbolic(Matrix([En[1], En[2]])))
t3 = -a * sD * S / P                                             # printed tanh(vartheta_3)
# manuscript rule (Sec. III): vartheta_i / Arcosh(E0) = -E_i/E^(n); here E^(n) = |E3|, so vartheta_3 = -sgn(E3) Arcosh(E0)
# => tanh vartheta_3 = -sgn(E3) sqrt(E0^2-1)/E0 = -E3/E0.
L.check("(c) tanh(vartheta_3) = -E^(n)_3/E^(n)_0 equals the printed -a sqrt(Delta) sin/(r^2+a^2)  (symbolic)", zero_symbolic(-En[3] / En[0] - t3))
L.check("(c) 1 - tanh^2 = 1/E0^2  =>  cosh vartheta_3 = E^(n)_0 = cosh Arcosh E0, sinh vartheta_3 = -E^(n)_3", zero_symbolic((1 - t3**2) * En[0]**2 - 1))
Gam03 = gamma[0] * gamma[3]
L.check("(c) (g^0 g^3)^2 = 1", is_zero_exact(Gam03 * Gam03 - I4))
s_ = symbols("s", real=True)
Fs = sp.cosh(s_ / 2) * I4 + sp.sinh(s_ / 2) * Gam03
L.check("(c) F(s) = cosh(s/2) + sinh(s/2) g^0g^3 solves F' = (g^0g^3/2) F, F(0) = 1  =>  exp(vartheta g^0g^3/2) = cosh + sinh g^0g^3",
        is_zero_exact(sp.diff(Fs, s_) - Gam03 * Fs / 2) and Fs.subs(s_, 0) == I4)
for pt in PTS:
    E0v, E3v = pt(En[0]), pt(En[3])
    C0 = sp.sqrt((E0v + 1) / 2)
    C3 = -sp.sqrt((E0v - 1) / 2) * E3v / sp.Abs(E3v)           # C^+_3 (Sec. III), E^(n) = |E3|
    tv = pt(t3)
    ch = 1 / sp.sqrt(1 - tv**2)                                 # cosh vartheta from the printed tanh
    ch2 = sp.sqrt((ch + 1) / 2)
    sh2 = sp.sign(tv) * sp.sqrt((ch - 1) / 2)
    L.check(f"[{pt.label}] (c) C^+_0 = cosh(vartheta_3/2), C^+_3 = sinh(vartheta_3/2) for the printed tanh (exact)",
            is_zero_exact(Matrix([sp.radsimp(C0 - ch2), sp.radsimp(C3 - sh2)])))
    X = pt(Xboost(En))
    Tm, Tinv_un = (I4 - X), (I4 + X)                           # T = C0 (1 - X), T^{-1} = C0 (1 + X), C0^2 = (E0+1)/2
    C0sq = (E0v + 1) / 2
    L.check(f"[{pt.label}] (c) C0^2 (1 + X)(1 - X) = 1 and C0 (1 + X) = C^+_I g^0 g^I (printed C^+)",
            is_zero_exact(C0sq * Tinv_un * Tm - I4) and is_zero_exact((C0 * Tinv_un - (C0 * I4 + C3 * Gam03)).applyfunc(sp.radsimp)))
    gam_w = gamma_world(pt(EC))
    gamma_t = sum((pt(n_lo)[mu] * gam_w[mu] for mu in IDX), zeros(4)) / pt(N)
    L.check(f"[{pt.label}] (c) N T gamma_t T^{{-1}} = gamma^0  (frame fixing)", is_zero_exact(pt(N) * C0sq * Tm * gamma_t * Tinv_un - gamma[0]))
    K2 = pt(N / sqrt_mg) * C0sq * Tinv_un * Tinv_un          # K^2 = (-g)^(-1/2) N (T^{-1})^2
    Km2 = pt(sqrt_mg) * gamma[0] * gamma_t                    # K^{-2} = sqrt(-g) gamma^0 gamma_t (Sec. III)
    L.check(f"[{pt.label}] (c) K^2 * sqrt(-g) gamma^0 gamma_t = 1  (defining equation of K)", is_zero_exact(K2 * Km2 - I4))
    ev = Km2.eigenvals()
    L.check(f"[{pt.label}] (c) K^-2 Hermitian, eigenvalues (sqrt(-g)/N)(E0 -+ E3) > 0: {sorted(ev)}",
            Km2 == dagger(Km2) and all(e_ > 0 for e_ in ev) and set(ev) == {pt(sqrt_mg / N) * (E0v - E3v), pt(sqrt_mg / N) * (E0v + E3v)})
    control(L, f"[{pt.label}] (c) frame fixing with the opposite rapidity (tanh -> +a sqrt(Delta) sin/(r^2+a^2))",
            not is_zero_exact(pt(N) * C0sq * Tinv_un * gamma_t * Tm - gamma[0]))
    K2w = pt(N**2 / sqrt_mg) * C0sq * Tinv_un * Tinv_un      # wrong power: (Delta rho^2/A)^(1/2) instead of ^(1/4), i.e. N for sqrt(N)
    control(L, f"[{pt.label}] (c) defining equation with rescaling exponent 1/2 instead of 1/4 on (Delta rho^2/A)",
            not is_zero_exact(sp.expand(K2w * Km2) - I4))

# ============================================================================ (d) boosted vierbein = ZAMO frame
L.note("--- (d) ZAMO")
EZ = zamo_E()
L.check("(d) claimed ZAMO frame reproduces g^{mu nu}: E_Z eta E_Z^T = g^{-1} (symbolic)", zero_symbolic(EZ * eta * EZ.T - ginv))
L.check("(d) chiE^mu_J = E^mu_I Lambda_J^I (printed Lambda, Carter start) = ZAMO frame (symbolic identity, all 16 entries)",
        zero_symbolic(chiE_sym - EZ))
L.check("(d) chiE^mu_0 = n^mu = N g^{mu0}", zero_symbolic(chiE_sym[:, 0] - n_up))
L.check("(d) n_mu chiE^mu_khat = 0 and chiE^0_khat = 0 (spatial legs tangent to Sigma_t)", zero_symbolic(Matrix([*(n_lo.T * chiE_sym)[0, 1:], *chiE_sym[0, 1:]])))
dreibein = Matrix([[chiE_sym[i, k] for k in (1, 2, 3)] for i in (1, 2, 3)])
L.check("(d) spatial dreibein chiE^i_khat = diag(sqrt(Delta/rho^2), 1/rho, sqrt(rho^2/A)/sin)  (signs as printed)",
        zero_symbolic(dreibein - sp.diag(sD / rho, 1 / rho, rho / (sA * S))))
hup = ginv - n_up * n_up.T
hlo = g - n_lo * n_lo.T
for pt in PTS:
    E_ = pt(EC)
    En_ = pt(En)
    bracket = I4 - E_[:, 0] * pt(n_lo).T / (1 + En_[0])
    chiE_formula = pt(hup) * pt(hlo) * bracket * E_[:, 1:]      # Sec. III A
    X = pt(Xboost(En))
    C0sq = (En_[0] + 1) / 2
    Tm, Ti = C0sq * (I4 - X), (I4 + X)                          # T gamma T^{-1} = C0^2 (1-X) gamma (1+X)
    MT = zeros(4)
    for I_ in IDX:
        A_ = Tm * gamma[I_] * Ti
        for J_ in IDX:
            MT[I_, J_] = (A_ * eta[J_, J_] * gamma[J_]).trace() / 4
    L.check(f"[{pt.label}] (d) route 2: chiE^mu_ihat from the projector formula (Sec. III A) = ZAMO legs 1-3", is_zero_exact(chiE_formula - pt(EZ)[:, 1:]))
    L.check(f"[{pt.label}] (d) route 3: chiE = E M with T gamma^I T^-1 = M[I,J] gamma^J (boost from C^+) = ZAMO", is_zero_exact(E_ * MT - pt(EZ)))
    control(L, f"[{pt.label}] (d) Carter's tetrad without the boost is the ZAMO frame", not is_zero_exact(E_ - pt(EZ)))
    Mflip = M_printed(Matrix([En_[0], 0, 0, -En_[3]]))
    control(L, f"[{pt.label}] (d) boost with the opposite rapidity gives the ZAMO frame", not is_zero_exact(E_ * Mflip - pt(EZ)))

# wider statement: a second starting vierbein E' = E_Carter . Lmat with a generic constant proper Lorentz matrix
L.note("--- (d) wider statement: any initial vierbein is mapped onto the ZAMO frame, up to a local spatial rotation")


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


Lgen = boost_matrix([sp.Rational(6, 35), sp.Rational(9, 35), sp.Rational(18, 35)])  # generic direction (2,3,6)/7, |beta| = 3/5, gamma = 5/4
L03 = boost_matrix([0, 0, sp.Rational(3, 5)])
Rot = eye(4)
Rot[1:, 1:] = Matrix([[sp.Rational(1, 3), sp.Rational(-2, 3), sp.Rational(2, 3)], [sp.Rational(2, 3), sp.Rational(-1, 3), sp.Rational(-2, 3)],
                      [sp.Rational(2, 3), sp.Rational(2, 3), sp.Rational(1, 3)]])
for nm, Lm in (("generic boost", Lgen), ("boost in the 0-3 plane", L03), ("rotation", Rot), ("rotation x generic boost", Rot * Lgen)):
    L.check(f"(d) {nm}: Lmat eta Lmat^T = eta", is_zero_exact((Lm * eta * Lm.T - eta).applyfunc(sp.radsimp)))
Rmats = {}
for nm, Lm in (("generic boost", Lgen), ("boost in the 0-3 plane", L03), ("rotation", Rot), ("rotation x generic boost", Rot * Lgen)):
    for pt in (PTS[0], PTS[3], PTS_ERGO[0]):
        Ep = pt(EC) * Lm                                         # E'[mu, I] = E[mu, J] L[J, I]
        Enp = Ep.T * pt(n_lo)
        chiEp = (Ep * M_printed(Enp)).applyfunc(sp.radsimp)
        EZp = pt(EZ)
        Rm = (EZp.inv() * chiEp).applyfunc(sp.radsimp)            # chiE' = E_Z R
        Rs = Rm[1:, 1:]
        ok = (is_zero_exact(chiEp[:, 0] - pt(n_up)) and is_zero_exact((pt(n_lo).T * chiEp)[0, 1:])
              and is_zero_exact(Rm[0, :] - Matrix([[1, 0, 0, 0]])) and is_zero_exact(Rm[:, 0] - Matrix([1, 0, 0, 0]))
              and is_zero_exact((Rs.T * Rs - eye(3)).applyfunc(sp.radsimp)) and sp.radsimp(Rs.det() - 1) == 0)
        L.check(f"[{pt.label}] (d) start E_Carter.Lmat ({nm}): chiE'_0 = n, legs tangent, chiE' = E_ZAMO.R with R in SO(3)", ok)
        Rmats[(nm, pt.label)] = Rs
    if nm == "boost in the 0-3 plane":
        L.check(f"(d) start E_Carter.Lmat ({nm}): R = 1 at all points, i.e. exactly the diagonal ZAMO frame",
                all(is_zero_exact(Rmats[(nm, p.label)] - eye(3)) for p in (PTS[0], PTS[3], PTS_ERGO[0])))
    elif nm == "rotation":
        L.check(f"(d) start E_Carter.Lmat ({nm}): R = the same constant rotation at all points",
                all(is_zero_exact(Rmats[(nm, p.label)] - Rot[1:, 1:]) for p in (PTS[0], PTS[3], PTS_ERGO[0])))
    else:
        vals = [Rmats[(nm, p.label)] for p in (PTS[0], PTS[3], PTS_ERGO[0])]
        nondiag = all(not is_zero_exact(Rv - sp.diag(*[Rv[i, i] for i in range(3)])) for Rv in vals)
        # R depends on position only through the Carter->ZAMO rapidity a sqrt(Delta) sin/(r^2+a^2) (equal at P1 and P3 by
        # coincidence: 21/221 at both), so test that it is not constant over the three points
        varies = any(not is_zero_exact((vals[i] - vals[j]).applyfunc(sp.radsimp)) for i in range(3) for j in range(i))
        L.note(f"(d) {nm}: Carter->ZAMO tanh(rapidity) at the three points = {[p(a * sD * S / P) for p in (PTS[0], PTS[3], PTS_ERGO[0])]}")
        L.check(f"(d) start E_Carter.Lmat ({nm}): R is a non-trivial, position-dependent (Wigner) rotation -> dreibein NOT diagonal",
                nondiag and varies)

# ============================================================================ (f) a -> 0
L.note("--- (f) Schwarzschild limit")
a0 = {a: 0, sA: r**2, rho: r}                                  # at a = 0: sqrt(A) = r^2, varrho = r (sD^2 = r^2 - r_S r kept)
fS = 1 - rS / r


def at_a0(expr):
    return sp.sympify(expr).xreplace(a0) if not hasattr(expr, "applyfunc") else expr.xreplace(a0)


def zero_a0(expr):
    """identity at a = 0 (sD^2 = r^2 - r_S r imposed by sD = r w, r_S = r (1 - w^2), i.e. w = sqrt(1 - r_S/r))."""
    w = symbols("w", positive=True)
    z = at_a0(expr).xreplace({sD: r * w, rS: r * (1 - w**2)})
    if hasattr(z, "applyfunc"):
        return all(sp.cancel(x) == 0 for x in z)
    return sp.cancel(z) == 0


L.check("(f) a = 0 is consistent: A -> r^4, varrho^2 -> r^2", sp.expand(Apol.xreplace({a: 0}) - r**4) == 0 and sp.expand(rho2.xreplace({a: 0}) - r**2) == 0)
L.check("(f) Delta/varrho^2 -> 1 - r_S/r", zero_a0(sD**2 / rho**2 - fS))
L.check("(f) N^2 -> 1 - r_S/r (Sec. Newtonian / ledger S40), sqrt(-g) -> r^2 sin", zero_a0(Matrix([N**2 - fS, sqrt_mg - r**2 * S])))
L.check("(f) N^phi -> 0, tanh(vartheta_3) -> 0, E^(n)_I -> (1,0,0,0), X -> 0 (T^{-1} = C0(1+X) with C0^2 = (E0+1)/2 -> 1)",
        zero_a0(Matrix([Nphi_claim, t3, *(En - Matrix([1, 0, 0, 0])), (En[0] + 1) / 2 - 1])) and is_zero_exact(at_a0(Xboost(En))))
L.check("(f) chiE -> static Schwarzschild frame diag(1/N, N, 1/r, 1/(r sin))",
        zero_a0(chiE_sym - sp.diag(1 / (sD / r), sD / r, 1 / r, 1 / (r * S))))
L.check("(f) rescaling^4 -> (r^2 sin)^(-2) (1 - r_S/r)  (= ((-g)^(-1/4) N^(1/2))^4 of S40)", zero_a0(resc4_claim - (r**2 * S)**-2 * fS))
L.check("(f) printed eps_E^Kerr coefficients -> sqrt(1-r_S/r), 1/r, 1/(r sin)", zero_a0(Matrix([sD / rho - sD / r, 1 / rho - 1 / r, rho / (sA * S) - 1 / (r * S)])))
pt = PT_SCHW
L.check(f"[{pt.label}] (f) exact point: chiE = Carter = diag(1/N, N, 1/r, 1/(r sin)), X = 0",
        is_zero_exact(pt(chiE_sym) - pt(EC)) and is_zero_exact(pt(Xboost(En))) and pt(N**2) == 1 - pt.rS / pt.r)

# ============================================================================ (g) regularity
L.note("--- (g) regularity")
L.check("(g) A - (r^2+a^2) varrho^2 = a^2 r_S r sin^2  =>  A >= (r^2+a^2) varrho^2 > 0 for every r > 0 (any sign of Delta)",
        zero_symbolic(Apol - P * rho2 - a**2 * rS * r * S**2))
L.check("(g) (r^2+a^2)^2 - A = a^2 Delta sin^2  =>  E^(n)_0 >= 1 for Delta >= 0 (= 1 exactly at Delta = 0)",
        zero_symbolic(P**2 - Apol - a**2 * Delta * S**2))
L.check("(g) 1 - tanh^2 vartheta_3 = A/(r^2+a^2)^2 > 0  =>  |tanh| < 1, boost finite wherever Delta >= 0", zero_symbolic(1 - t3**2 - Apol / P**2))
for pt in PTS:
    hs = [pt(g[i, i]) for i in (1, 2, 3)]
    L.check(f"[{pt.label}] (g) ergo={pt.ergo}: g00={pt(g[0, 0])}; g^00 > 0, N > 0, n^0 = 1/N > 0, h_ij = g_ij negative definite, "
            f"E0 >= 1, |tanh| < 1",
            pt(ginv[0, 0]) > 0 and pt(N) > 0 and pt(n_up[0]) > 0 and all(x < 0 for x in hs) and pt(En[0]) >= 1 and abs(pt(t3)) < 1
            and is_zero_exact(pt(ginv[0, 0]) - 1 / pt(N)**2))
L.check("(g) the ergoregion points E1, E2 really have g_00 < 0 (tau = d_0 spacelike, coordinate observer not timelike)",
        all(p.ergo for p in PTS_ERGO) and not any(p.ergo for p in PTS_OUT))
# horizon limit: r_S = 5/2, a = 1 -> r_+ = 2, r_- = 1/2; r = 2 + eps^2, sqrt(Delta) = eps sqrt(3/2 + eps^2)
eps = symbols("epsilon", positive=True)
hz = {rS: sp.Rational(5, 2), a: 1, S: sp.Rational(3, 5), C: sp.Rational(4, 5)}
rv = 2 + eps**2
sDv = eps * sp.sqrt(sp.Rational(3, 2) + eps**2)
L.check("(g) horizon data: Delta(r = 2 + eps^2) = eps^2 (3/2 + eps^2) for r_S = 5/2, a = 1", sp.expand(Delta.xreplace(hz).xreplace({r: rv}) - sDv**2) == 0)


def hzv(expr):
    e = sp.sympify(expr).xreplace(hz)
    e = e.xreplace({sD: sDv, rho: sp.sqrt(rho2.xreplace(hz)), sA: sp.sqrt(Apol.xreplace(hz))}).xreplace({r: rv})
    return e


lim = lambda ex: sp.limit(hzv(ex), eps, 0, "+")
L.check("(g) Delta -> 0+: N -> 0, rescaling^4 -> 0 (K -> 0, not invertible: degenerate), tanh -> 0, E0 -> 1, C0^2 -> 1 (T -> 1)",
        [lim(N), lim(resc4_claim), lim(t3), lim(En[0]) - 1, lim((En[0] + 1) / 2) - 1] == [0, 0, 0, 0, 0])
dth_r = Dop(sp.atanh(t3), 1)                                   # d_r vartheta_3 (chain rule)
lead = lim(sD * dth_r)
# expected: sqrt(Delta) d_r vartheta_3 -> -a sin Delta'(r_+)/(2 (r_+^2 + a^2)) = -(3/5)(3/2)/10 = -9/100
L.check(f"(g) d_r vartheta_3 ~ Delta^(-1/2): lim sqrt(Delta) d_r vartheta_3 = {lead} = -a sin Delta'/(2(r_+^2+a^2)) != 0 "
        "(boost continuous, -> 1, but not C^1 at Delta = 0 in BL coordinates)", lead == -sp.Rational(9, 100))
# control: between the horizons (Delta < 0) the constant-time foliation is not spacelike
mid = {r: 1, rS: sp.Rational(5, 2), a: 1, S: sp.Rational(3, 5), C: sp.Rational(4, 5)}
g00inv = ginv[0, 0].xreplace(mid)
control(L, f"(g) 'g^00 > 0, N real' at r = 1 between the horizons (Delta = {Delta.xreplace(mid)} < 0): g^00 = {g00inv}", not (g00inv > 0))
L.note("(g) polar axis: the rescaling (varrho^2 sin)^(-1/2)(...)^(1/4) ~ sin^(-1/2) and chiE^phi_3 ~ 1/sin diverge at sin(theta) = 0 "
       "(coordinate singularity of BL, as r^2 sin(theta) in Schwarzschild); 'regular for all Delta > 0' holds off the axis.")
L.note("(g) Delta > 0 also holds for 0 < r < r_-; the exterior region is r > r_+ = (r_S + sqrt(r_S^2 - 4a^2))/2.")
L.finish()

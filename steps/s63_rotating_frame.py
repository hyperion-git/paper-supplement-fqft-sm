"""S63 -- Rigidly rotating frame in flat spacetime: geometry, co-moving vierbein, redefinition K, Hamiltonian density.
Background of the "Accelerated and rotating observer" example of Sec. IV D for vanishing acceleration, S64 contains its non-relativistic limit.

Setting: inertial coordinates (cT, X); rotating coordinates y with X = R_z(Omega t) y, T = t; world coordinates x^mu = (ct, y^i);
foliation t(x) = x^0/c.  Omega = Om z-hat, Om real (both signs tested).  Free fermion first; gauge field at the end of (d).

Claims:
 (a) sqrt(-g) = 1, N = 1, n^mu = inertial four-velocity, N^(y)i = (Omega x y)^i/c, tau timelike iff |Omega x y| < c.
 (b) co-moving vierbein E_0 = tau/|tau|, legs (radial, boosted azimuthal, z): E^(n)_I, prefactor sqrt(-g) E^(n)_0/N, odd
     time-derivative coefficient E^(n)_ihat/N.
 (c) K = T_{gamma0}^{-1} (no rescaling), rapidity, chiE = (n, rho-hat, phi-hat, z-hat).
 (d) H = chi^dag[c alpha.p + beta m c^2 - Omega.(L+S)]chi; Sec. IV C terms; dependence on the residual triad.
 (g) regularity / existence domains; K = 1 for starting vierbeins with E_0 = n.
Method: metric, vierbeins, K, spinor rotations symbolic in (t, y, Om, c); derivatives symbolic; then exact evaluation at
rational points (rational gamma_v, off the axis; one point outside the light cylinder, one on the axis).  Spinor densities are
represented by the exact coefficient matrices of the off-shell first-order bilinear
     sum_mu chi^dag P_mu d_mu chi + sum_mu (d_mu chi^dag) Q_mu chi + chi^dag R chi        (x^0 = ct, d_0 = (1/c) d_t),
with chi, chi^dag and their first derivatives independent: equality of densities = equality of all (P, Q, R), pointwise, off shell.
Zero tests: sympy expand == 0 on exact (rational / algebraic) numbers; trig identities by rational parametrization.  No simplify,
no floats, no nsimplify.  Controls three-way (Ledger3 of _jets53).
Independent oracle for (d): the inertial-frame Dirac Lagrangian, transformed by the coordinate change and a spinor rotation fixed
only by the Clifford condition S^{-1} gamma^A S = e^A_J gamma^J -- no vierbein, Christoffel or spin-connection code.
"""
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _jets53 import Ledger3                                               # noqa: E402  (puts the repository root on sys.path)
from common import (gamma, eta, IDX, I4, comm, dagger, VierbeinJet, christoffel, Gamma_spinor,   # noqa: E402
                    sigma_x, sigma_y, sigma_z)
import sympy as sp                                                        # noqa: E402
from sympy import Matrix, Rational, zeros, eye, symbols, sqrt, I as iu    # noqa: E402

L = Ledger3("S63", "rotating frame: geometry, co-moving vierbein, K, H = chi^dag[c a.p + b m c^2 - Omega.(L+S)]chi, regularity")

hbar, c, m = symbols("hbar c m", positive=True)
q = symbols("q", real=True)
t, y1, y2, y3, x0 = symbols("t y1 y2 y3 x0", real=True)
Om = symbols("Omega", real=True)
Y = (y1, y2, y3)
SP = (1, 2, 3)
g0m = gamma[0]
beta = g0m
alpha = [None] + [g0m * gamma[k] for k in SP]
Sig = [None] + [sp.diag(s_, s_) for s_ in (sigma_x, sigma_y, sigma_z)]   # Sigma^k = diag(sigma^k, sigma^k)
Z4 = zeros(4)


# ============================================================================= helpers
def Z(x):
    """Exact zero test (expand) for a scalar, Matrix or list of them."""
    if isinstance(x, (list, tuple)):
        return all(Z(w) for w in x)
    if hasattr(x, "applyfunc"):
        return all(sp.expand(w) == 0 for w in x)
    return sp.expand(x) == 0


def d(mu, f):
    """partial_mu with x^0 = c t:  d_0 = (1/c) d_t."""
    if hasattr(f, "applyfunc"):
        return f.applyfunc(lambda w: d(mu, w))
    return sp.diff(f, t) / c if mu == 0 else sp.diff(f, Y[mu - 1])


th = Om * t
Cth, Sth = sp.cos(th), sp.sin(th)
Ch2, Sh2 = sp.cos(th / 2), sp.sin(th / 2)
wpar = symbols("w", real=True)
_TRIG = {Cth: (1 - wpar**2) / (1 + wpar**2), Sth: 2 * wpar / (1 + wpar**2)}


def Z_trig(x):
    """Exact zero test for expressions polynomial in cos(Om t), sin(Om t): rational parametrization, numerator == 0."""
    if hasattr(x, "applyfunc"):
        return all(Z_trig(w) for w in x)
    z = sp.together(sp.expand(x).xreplace(_TRIG))
    return sp.expand(sp.numer(z)) == 0


def vec4(a0, v3):
    return Matrix([a0, *list(v3)])


def frame(col0, legs):
    E = zeros(4)
    E[:, 0] = col0
    for k in range(3):
        E[:, k + 1] = legs[k]
    return E


class Pt:
    """Rational evaluation point: y, Om (a rational multiple of c), and cos/sin of Om t and Om t/2 (rational or algebraic)."""

    def __init__(self, label, y, Omv, cth, sth, chh, shh):
        assert sp.expand(cth**2 + sth**2 - 1) == 0 and sp.expand(chh**2 - shh**2 - cth) == 0 and sp.expand(2 * chh * shh - sth) == 0
        self.label = label
        self.trig = {Cth: cth, Sth: sth, Ch2: chh, Sh2: shh}
        self.vals = {y1: y[0], y2: y[1], y3: y[2], Om: Omv}

    def __call__(self, x):
        x = x if hasattr(x, "xreplace") else sp.sympify(x)
        return x.xreplace(self.trig).xreplace(self.vals)


# ============================================================================= (a) geometry
print("  --- (a) geometry of the rotating coordinates")
Rz = Matrix([[Cth, -Sth, 0], [Sth, Cth, 0], [0, 0, 1]])
Xmap = Matrix([c * t, *(Rz * Matrix(Y))])                       # X^A(x), X^0 = cT = ct
Jf = Matrix(4, 4, lambda A, mu: d(mu, Xmap[A]))                 # Jf[A, mu] = dX^A/dx^mu
g_tr = Jf.T * eta * Jf                                          # metric pulled back from Minkowski
vvec = Om * Matrix([-y2, y1, 0])                                # v = Omega x y
v2 = (vvec.T * vvec)[0, 0]
g = zeros(4)
g[0, 0] = 1 - v2 / c**2
ginv = zeros(4)
ginv[0, 0] = 1
for i in range(3):
    g[0, i + 1] = g[i + 1, 0] = -vvec[i] / c
    g[i + 1, i + 1] = -1
    ginv[0, i + 1] = ginv[i + 1, 0] = -vvec[i] / c
    for j in range(3):
        ginv[i + 1, j + 1] = -(1 if i == j else 0) + vvec[i] * vvec[j] / c**2
L.check("metric pulled back from (cT, X): g_00 = 1 - |Omega x y|^2/c^2, g_0i = -(Omega x y)_i/c, g_ij = -delta_ij (exact, rational param. of cos/sin)",
        Z_trig(g_tr - g))
L.check("g g^{-1} = 1 with g^00 = 1, g^0i = -v^i/c, g^ij = -delta + v^i v^j/c^2", Z(g * ginv - eye(4)))
L.check("det g = -1  =>  sqrt(-g) = 1", Z(g.det() + 1))
coords = [x0, y1, y2, y3]                                       # g is t-independent, so d/dx^0 = 0 on it


def riemann_all(gm, gi, pt=None):
    Gm = christoffel(gm, gi, coords)
    out = []
    for r_ in IDX:
        for s_ in IDX:
            for a_ in IDX:
                for b_ in IDX:
                    val = (sp.diff(Gm[r_][b_][s_], coords[a_]) - sp.diff(Gm[r_][a_][s_], coords[b_])
                           + sum(Gm[r_][a_][l_] * Gm[l_][b_][s_] - Gm[r_][b_][l_] * Gm[l_][a_][s_] for l_ in IDX))
                    out.append(val if pt is None else pt(val))
    return out


L.check("flatness: all 256 components R^rho_{sigma mu nu} = 0 in the rotating coordinates (symbolic, Levi-Civita)", Z(riemann_all(g, ginv)))
# control: centrifugal term doubled (an ADM metric with lapse^2 = 1 - v^2/c^2) is curved
NN2 = 1 - v2 / c**2
gm_bad = g.copy()
gm_bad[0, 0] = 1 - 2 * v2 / c**2
gi_bad = zeros(4)
gi_bad[0, 0] = 1 / NN2
for i in range(3):
    gi_bad[0, i + 1] = gi_bad[i + 1, 0] = -(vvec[i] / c) / NN2
    for j in range(3):
        gi_bad[i + 1, j + 1] = -(1 if i == j else 0) + vvec[i] * vvec[j] / c**2 / NN2

# foliation t(x) = x^0/c
dct = Matrix([1, 0, 0, 0])                                     # d_mu (c t(x))
Nl = 1 / sqrt((dct.T * ginv * dct)[0, 0])
n_lo = Nl * dct
n_up = ginv * n_lo
tau = Matrix([1, 0, 0, 0])                                     # x^mu(t, y) = (ct, y)  =>  tau^mu = d x^mu/d(ct)
Nsh = tau - Nl * n_up                                          # N^mu = tau^mu - N n^mu
Ny = Nsh[1:, 0]                                                # N^(y)i = N^mu d_mu y^i  (d_mu y^i = delta^i_mu)
L.check("lapse N = (g^{mu nu} d_mu ct d_nu ct)^(-1/2) = 1; n_mu = delta^0_mu; n.n = 1",
        Z(Nl - 1) and Z((n_lo.T * n_up)[0, 0] - 1))
L.check("n^mu = (1, -(Omega x y)/c); pushed forward to (cT, X): n^A = (1, 0, 0, 0) = inertial four-velocity (exact)",
        Z(n_up - vec4(1, -vvec / c)) and Z_trig(Jf * n_up - Matrix([1, 0, 0, 0])))
L.check("tau^mu = N n^mu + N^mu with N^mu = (0, (Omega x y)/c), n_mu N^mu = 0;  N^(y)i = +(Omega x y)^i/c",
        Z(Ny - vvec / c) and Z((n_lo.T * Nsh)[0, 0]))
L.check("same shift from the constant-time formula (Sec. II B 2): N^mu = (0, dx^i/d(ct) - N^2 g^{i0}) with dx^i/d(ct)|_y = 0",
        Z(Matrix([0, *[-Nl**2 * ginv[i, 0] for i in SP]]) - Nsh))
L.control("shift with the opposite sign, N^(y)i = -(Omega x y)^i/c", Z(Ny + vvec / c))
h_lo = g - n_lo * n_lo.T
h_up = ginv - n_up * n_up.T
L.check("projected induced metric h^(y)_ij = h^(y)ij = -delta_ij (flat slices T = const)", Z(h_lo[1:, 1:] + eye(3)) and Z(h_up[1:, 1:] + eye(3)))
L.check("g_{mu nu} tau^mu tau^nu = 1 - Omega^2 (y1^2 + y2^2)/c^2  (tau timelike iff |Omega x y| < c)",
        Z((tau.T * g * tau)[0, 0] - (1 - Om**2 * (y1**2 + y2**2) / c**2)))

# ----------------------------------------------------------------------------- points
P1 = Pt("P1 (rho=5, Om=3c/17: |v|/c=15/17, gamma=17/8)", (Rational(7, 5), Rational(24, 5), Rational(7, 3)), 3 * c / 17,
        Rational(7, 25), Rational(24, 25), Rational(4, 5), Rational(3, 5))
P2 = Pt("P2 (rho=13/2, Om=-10c/97 <0: |v|/c=65/97, gamma=97/72)", (Rational(119, 26), Rational(-60, 13), Rational(-2, 5)), -10 * c / 97,
        Rational(119, 169), Rational(-120, 169), Rational(12, 13), Rational(-5, 13))
P3 = Pt("P3 (rho=5, Om=3c/25: |v|/c=3/5, gamma=5/4, irrational C^+)", (-4, 3, Rational(5, 7)), 3 * c / 25,
        Rational(3, 5), Rational(-4, 5), 2 / sqrt(5), -1 / sqrt(5))
POUT = Pt("POUT (rho=10, Om=3c/25: |v|/c=6/5, outside the light cylinder)", (6, 8, 1), 3 * c / 25,
          Rational(7, 25), Rational(24, 25), Rational(4, 5), Rational(3, 5))
PAX = Pt("PAX (on the axis, rho=0)", (0, 0, Rational(3, 2)), 3 * c / 25, Rational(7, 25), Rational(24, 25), Rational(4, 5), Rational(3, 5))
PIN = (P1, P2, P3)
for P in PIN + (POUT,):
    L.check(f"[{P.label}] g(tau,tau) = {P(g[0, 0])}", (P(g[0, 0]) > 0) == (P not in (POUT,)))
L.control("[P1] Riemann of the mutated metric (g_00 = 1 - 2 v^2/c^2) vanishes", Z(riemann_all(gm_bad, gi_bad, P1)))


# ============================================================================= frame / density machinery
def jet(Esym, P):
    """common.VierbeinJet from the exact symbolic derivatives of E[mu, I] at P."""
    return VierbeinJet(P(Esym), [P(d(mu, Esym)) for mu in IDX])


def nabla_gamma(V, om):
    Gs = Gamma_spinor(om, +1)
    return [V.dgam[mu][nu] + sum((V.Gam[nu][mu][s] * V.gam[s] for s in IDX), Z4) + comm(Gs[mu], V.gam[nu]) for mu in IDX for nu in IDX]


def invariants(tag, Esym, P, slot_control=True):
    V = jet(Esym, P)
    ok_e = Z(V.e0.T * V.E0 - eye(4))
    ok_g = Z(V.g0 - P(g)) and all(Z(V.dg[mu] - P(d(mu, g))) for mu in IDX) and Z(V.E0 * eta * V.E0.T - P(ginv))
    ok_a = all(Z(V.om[mu][a_][b_] + V.om[mu][b_][a_]) for mu in IDX for a_ in IDX for b_ in IDX)
    ok_n = Z(nabla_gamma(V, V.om))
    L.check(f"[{P.label}] {tag}: e^T E = 1; tetrad jets reproduce (g, dg) and g^-1; omega_mu IJ antisymmetric; nabla_mu gamma^nu = 0 (16)",
            ok_e and ok_g and ok_a and ok_n)
    if slot_control:
        L.control(f"[{P.label}] {tag}: nabla gamma = 0 with the alternative slot-I omega", Z(nabla_gamma(V, V.spin_connection(V.E0, V.dE, slot="I"))))
    return V


class Bil:
    """sum_mu chi^dag P[mu] d_mu chi + sum_mu (d_mu chi^dag) Q[mu] chi + chi^dag R chi."""

    def __init__(self, P=None, Q=None, R=None):
        self.P = [P[k] if P is not None else Z4 for k in IDX]
        self.Q = [Q[k] if Q is not None else Z4 for k in IDX]
        self.R = R if R is not None else Z4

    def __add__(self, o):
        return Bil([a + b for a, b in zip(self.P, o.P)], [a + b for a, b in zip(self.Q, o.Q)], self.R + o.R)

    def __sub__(self, o):
        return self + (-1) * o

    def __rmul__(self, s):
        return Bil([s * a for a in self.P], [s * a for a in self.Q], s * self.R)

    def zero(self):
        return Z(self.P) and Z(self.Q) and Z(self.R)

    def transform(self, M0, dM):
        """density of chi' with chi = M chi'  (M at the point and its first derivatives dM[mu])."""
        Md = dagger(M0)
        P = [Md * self.P[k] * M0 for k in IDX]
        Q = [Md * self.Q[k] * M0 for k in IDX]
        R = Md * self.R * M0 + sum((Md * self.P[k] * dM[k] + dagger(dM[k]) * self.Q[k] * M0 for k in IDX), Z4)
        return Bil(P, Q, R)


def same(A, B):
    return (A - B).zero()


def bil_gamma(X, Gs, A=None):
    """chibar X^mu D<->_mu chi, D = d + (i/hbar) q A + Gamma (Eqs. (DerSymmBEfore), (SymmDer))."""
    R = g0m * sum((X[k] * Gs[k] + Gs[k] * X[k] for k in IDX), Z4)
    if A is not None:
        R = R + sum((2 * iu * q * A[k] / hbar * g0m * X[k] for k in IDX), Z4)
    return Bil([g0m * X[k] for k in IDX], [-g0m * X[k] for k in IDX], R)


def bil_R(Rm):
    return Bil(R=Rm)


SCHR = Bil([iu * hbar * c / 2 * I4, Z4, Z4, Z4], [-iu * hbar * c / 2 * I4, Z4, Z4, Z4])     # (i hbar/2) chi^dag d<->_t chi


def bil_sym(Mk, R0):
    """(1/2)[chi^dag (h chi) + (h chi)^dag chi],  h = sum_k Mk[k] (-i hbar d_k) + R0  (k = 1..3; contravariant p^k = -i hbar d_k)."""
    return Bil([Z4] + [-iu * hbar / 2 * Mk[k] for k in range(3)], [Z4] + [iu * hbar / 2 * dagger(Mk[k]) for k in range(3)], (R0 + dagger(R0)) / 2)


def bil_one(Mk, R0):
    """chi^dag (h chi), one-sided."""
    return Bil([Z4] + [-iu * hbar * Mk[k] for k in range(3)], None, R0)


def bil_div(Wk, divW):
    """d_k (chi^dag W^k chi)."""
    return Bil([Z4] + list(Wk), [Z4] + list(Wk), divW)


def lag_cov(V, Gs, pref=1, A=None):
    """pref * chibar[(i hbar c/2) gamma^mu D<->_mu - m c^2] chi  (Eq. (LagOriginal) with pref = sqrt(-g); Eq. (LagAfterRed) with pref = N)."""
    return pref * (bil_gamma([(iu * hbar * c / 2) * V.gam[mu] for mu in IDX], Gs, A) + bil_R(-m * c**2 * g0m))


def lag_adm(V, Gs, N0, A=None):
    """Eq. (LagAfterADM), with tau = delta_0, d_i x = delta_i, d y^i = delta^i:
       chibar[(i hbar c/2)(gamma^0 D<->_t + N gamma_chi^(y)i D<->_i) - N m c^2] chi."""
    X = [(iu * hbar * c / 2) * g0m] + [(iu * hbar * c / 2) * N0 * V.gam[i] for i in SP]
    return bil_gamma(X, Gs, A) + bil_R(-N0 * m * c**2 * g0m)


def eps_after(V, Gs, A=None):
    """Eq. (EnergyAfterRed): chibar[-(i hbar c/2) chiE^i_k gamma^k Dfrak<->_i + m c^2] chi."""
    X = [Z4] + [-(iu * hbar * c / 2) * sum((V.E0[i, k] * gamma[k] for k in SP), Z4) for i in SP]
    return bil_gamma(X, Gs, A) + bil_R(m * c**2 * g0m)


def wmat(V, Nn):
    """w_ij = N n^mu omega_{mu ij} (3x3, hatted spatial)."""
    return Matrix(3, 3, lambda i, j: sp.expand(sum(Nn[mu] * V.om[mu][i + 1][j + 1] for mu in IDX)))


def spin_term(w):
    return bil_R(-(iu * hbar * c / 8) * sum((w[i - 1, j - 1] * comm(gamma[i], gamma[j]) for i in SP for j in SP), Z4))


def shift_term(Nshp):
    return Bil([(iu * hbar * c / 2) * Nshp[mu] * I4 for mu in IDX], [-(iu * hbar * c / 2) * Nshp[mu] * I4 for mu in IDX])


def M_printed(En):
    """M[I, J] = Lambda_J^I from the printed boost components (Sec. III)."""
    E0 = En[0]
    Lam = zeros(4)                                               # Lam[I, J] = Lambda_I^J
    Lam[0, 0] = E0
    for i in SP:
        Lam[i, 0] = -En[i]
        Lam[0, i] = eta[i, i] * En[i]
        for j in SP:
            Lam[i, j] = (1 if i == j else 0) - En[i] * En[j] * eta[j, j] / (E0 + 1)
    return Lam.T


def Lambda_of(T, Tinv):
    """M[I, J] = Lambda_J^I with T gamma^I T^{-1} = Lambda_J^I gamma^J."""
    M = zeros(4)
    for I_ in IDX:
        A = (T * gamma[I_] * Tinv).applyfunc(sp.expand)
        for J_ in IDX:
            M[I_, J_] = sp.expand((A * eta[J_, J_] * gamma[J_]).trace() / 4)
    return M


g12 = gamma[1] * gamma[2]
L.check("gamma^1 gamma^2 = -i Sigma^3  and  (gamma^0 gamma^2)^2 = 1", Z(g12 + iu * Sig[3]) and Z((g0m * gamma[2])**2 - I4))

# ============================================================================= (b) co-moving vierbein
print("  --- (b) co-moving vierbein, normal projections, even/odd parts before the redefinition")
rho = sqrt(y1**2 + y2**2)
bs = Om * rho / c                                              # signed |v|/c: v = Om rho phi-hat
gv = 1 / sqrt(1 - bs**2)
rhat = Matrix([y1 / rho, y2 / rho, 0])
phat = Matrix([-y2 / rho, y1 / rho, 0])
zhat = Matrix([0, 0, 1])
E_cm = frame(vec4(gv, [0, 0, 0]), [vec4(0, rhat), vec4(bs * gv, phat / gv), vec4(0, zhat)])
E_cyl = frame(n_up, [vec4(0, rhat), vec4(0, phat), vec4(0, zhat)])          # Eulerian frame, cylindrical triad
E_cart = frame(n_up, [vec4(0, Matrix([1, 0, 0])), vec4(0, Matrix([0, 1, 0])), vec4(0, zhat)])   # co-rotating Cartesian triad
E_in = frame(n_up, [vec4(0, Rz[a, :].T) for a in range(3)])                 # inertial axes: e_a^i = dy^i/dX^a = R_{a i}
L.check("inertial triad: pushed forward to (cT, X) the legs are the unit vectors e_a (exact)",
        all(Z_trig(Jf * E_in[:, a + 1] - Matrix([0] + [1 if b == a else 0 for b in range(3)])) for a in range(3)))
L.check("E_cm^mu_0 = tau^mu/|tau| (|tau| = sqrt(g_00) = 1/gamma_v), symbolic", Z(E_cm[:, 0] - tau / sqrt(g[0, 0])))
# (expand does not decide gamma_v (1 - b^2) = 1/gamma_v symbolically once the product is split into a sum; evaluated exactly at
#  the rational points instead -- a false non-zero of the symbolic test, not a failure of the identity)
L.check("boosted azimuthal leg = gamma_v (phi-hat + beta n) and E_cm_0 = gamma_v (n + beta phi-hat): pure boost of (n, rho, phi, z) along phi-hat "
        "(exact at P1, P2, P3)",
        all(Z(P_(E_cm[:, 2] - gv * (E_cyl[:, 2] + bs * n_up))) and Z(P_(E_cm[:, 0] - gv * (n_up + bs * E_cyl[:, 2]))) for P_ in PIN))
L.control("[P1] boosted azimuthal leg with the opposite boost sense, gamma_v (phi-hat - beta n)", Z(P1(E_cm[:, 2] - gv * (E_cyl[:, 2] - bs * n_up))))

for P in PIN:
    V = invariants("co-moving vierbein", E_cm, P)
    En = (V.E0.T * P(n_lo)).applyfunc(sp.expand)               # E^(n)_I = n_mu E^mu_I
    gam_, b_ = P(gv), P(bs)
    L.check(f"[{P.label}] E^(n)_I = (gamma_v, 0, gamma_v Om rho/c, 0) = {list(En)}", Z(En - Matrix([gam_, 0, gam_ * b_, 0])))
    # velocity of the co-rotating observer relative to n, components along the Eulerian legs (rho-hat, phi-hat, z-hat)
    u_ = V.E0[:, 0]
    nu_ = (P(n_lo).T * u_)[0, 0]
    wv = (u_ - nu_ * P(n_up)) / nu_
    wcomp = Matrix([-(P(E_cyl)[:, k].T * P(g) * wv)[0, 0] for k in SP])        # w^khat (contravariant), v^khat/c
    L.check(f"[{P.label}] relative velocity v^khat/c = {list(wcomp)} along (rho, phi, z); E^(n)_khat = +gamma_v v^khat/c = -gamma_v eta_kk v^khat/c",
            Z(wcomp - Matrix([0, b_, 0])) and Z(En[1:, 0] - gam_ * wcomp))
    L.control(f"[{P.label}] E^(n)_khat = -gamma_v v^khat/c (sign of the lowered-index reading)", Z(En[1:, 0] + gam_ * wcomp))
    # even/odd split before the redefinition (s42 structure, placeholders for the derivatives)
    Dt = symbols("Dt")
    Di = symbols("D1:4")
    Nv, sqmg = 1, 1
    gam_t = sum((En[I_] * gamma[I_] for I_ in IDX), Z4) / Nv
    Ey = V.E0[1:, :]                                              # E^{i(y)}_I = E^mu_I d_mu y^i
    op = iu * hbar * (gam_t * Dt + sum((Ey[i, I_] * gamma[I_] * Di[i] for i in range(3) for I_ in IDX), Z4))
    Ecl = iu * hbar * (En[0] / Nv * Dt + sum(Ey[i, 0] * Di[i] for i in range(3))) * g0m
    Ocl = iu * hbar * sum(((En[k] / Nv * Dt + sum(Ey[i, k] * Di[i] for i in range(3))) * gamma[k] for k in SP), Z4)
    L.check(f"[{P.label}] i hbar(gamma_t D_t + gamma^(y)i D_i) = E + O (Sec. IV D) with E even, O odd", Z(op - Ecl - Ocl))
    L.check(f"[{P.label}] temporal prefactor sqrt(-g) E^(n)_0/N = gamma_v = {gam_} (not 1); E^(i y)_0 = 0 (no spatial derivative in E)",
            Z(sqmg * En[0] / Nv - gam_) and Z(Ey[:, 0]))
    Odt =[sp.expand((sp.diff(Ocl, Dt) * gamma[k]).trace() / 4 * eta[k, k] / (iu * hbar)) for k in SP]   # coefficient of i hbar gamma^k D_t
    L.check(f"[{P.label}] odd part: foliation-time derivative i hbar (E^(n)_khat/N) gamma^khat D_t with E^(n)_khat/N = {Odt} (khat = rho, phi, z)",
            Z(Matrix(Odt) - Matrix([0, gam_ * b_, 0])))
    L.control(f"[{P.label}] temporal prefactor 1 instead of gamma_v", Z(Ecl - iu * hbar * (Dt + sum(Ey[i, 0] * Di[i] for i in range(3))) * g0m))
    L.control(f"[{P.label}] odd time-derivative coefficient with the opposite sign", Z(Matrix(Odt) - Matrix([0, -gam_ * b_, 0])))
    L.control(f"[{P.label}] no time derivative in the odd part", Z(Matrix(Odt)))
    # temporal kinetic kernel of L(psi): coefficient of psi^dag d_t psi is (i hbar/2) sqrt(-g) gamma^0 gamma_t
    Gcm = Gamma_spinor(V.om, +1)
    Lpsi = lag_cov(V, Gcm, pref=1)
    Kker = Lpsi.P[0] / (iu * hbar * c / 2)
    L.check(f"[{P.label}] temporal kernel of L(psi) = sqrt(-g) gamma^0 gamma_t = gamma_v (1 + beta gamma^0 gamma^2) != 1 (no Schroedinger form)",
            Z(Kker - gam_ * (I4 + b_ * g0m * gamma[2])) and not Z(Kker - I4))

# ============================================================================= (c) redefinition K
print("  --- (c) K = T_{gamma0}^{-1}, rapidity, boosted vierbein chiE")
C0s = sqrt((gv + 1) / 2)
Ksym = C0s * (I4 - (gv * bs) * g0m * gamma[2] / (gv + 1))     # C^+_I gamma^0 gamma^I in rational form (C^+_i/C^+_0 = -E_i/(E0+1))
for P in PIN:
    V = jet(E_cm, P)
    En = (V.E0.T * P(n_lo)).applyfunc(sp.expand)
    E0n = En[0]
    Emag = sqrt(sum(En[i]**2 for i in SP))
    Cp = [sqrt((E0n + 1) / 2)] + [-sqrt((E0n - 1) / 2) * En[i] / Emag for i in SP]      # Sec. III
    gam_t = sum((En[I_] * gamma[I_] for I_ in IDX), Z4)                                   # N = 1
    Km2 = 1 * g0m * gam_t                                                                  # sqrt(-g) gamma^0 gamma_t = K^{-2}
    Kf = 1 * 1 * sum((Cp[I_] * g0m * gamma[I_] for I_ in IDX), Z4)                       # (-g)^{-1/4} sqrt(N) = 1
    L.check(f"[{P.label}] K = (-g)^(-1/4) sqrt(N) C^+_I gamma^0 gamma^I = C^+_I gamma^0 gamma^I solves K K^{-2} K = 1, K Hermitian; C^+ = {Cp}",
            Z(Kf * Km2 * Kf - I4) and Z(Kf - dagger(Kf)))
    L.check(f"[{P.label}] rational form of K equals Sec. III (used for the derivatives of K)", Z(P(Ksym) - Kf))
    # rapidity: e^theta = sqrt((1 - bs)/(1 + bs)), T^{-1} = cosh(theta/2) + sinh(theta/2) gamma^0 gamma^2
    b_ = P(bs)
    eth = sqrt((1 - b_) / (1 + b_))
    eh = sqrt(eth)
    Texp = (eh + 1 / eh) / 2 * I4 + (eh - 1 / eh) / 2 * g0m * gamma[2]
    L.check(f"[{P.label}] T_gamma0^{{-1}} = exp(theta_2 gamma^0 gamma^2/2) with tanh theta_2 = -Om rho/c = {-b_}, theta_2 = ln({eth}); "
            f"cosh theta_2 = E^(n)_0, theta_1 = theta_3 = 0",
            Z(Texp - Kf) and Z((eth + 1 / eth) / 2 - E0n) and Z((eth - 1 / eth) / (eth + 1 / eth) + b_))
    L.check(f"[{P.label}] direction (Sec. III): theta_ihat/Arcosh(E^(n)_0) = -E^(n)_ihat/E^(n): sign(theta_2) = -sign(Om)",
            (eth < 1) == (P(Om) > 0) and Z(En[1]) and Z(En[3]))
    Tflip = (eh + 1 / eh) / 2 * I4 - (eh - 1 / eh) / 2 * g0m * gamma[2]
    L.control(f"[{P.label}] boost with the opposite rapidity solves the defining equation", Z(Tflip * Km2 * Tflip - I4))
    L.control(f"[{P.label}] K with an extra rescaling sqrt(E^(n)_0) solves the defining equation", Z(E0n * Kf * Km2 * Kf - I4))
    # boosted vierbein, three routes
    chiE_L = (V.E0 * M_printed(En)).applyfunc(sp.expand)
    T_ = Kf.inv()
    chiE_T = (V.E0 * Lambda_of(T_, Kf)).applyfunc(sp.expand)
    hu, hl, nl = P(h_up), P(h_lo), P(n_lo)
    chiE_printed = Matrix(4, 3, lambda mu, ih: sp.expand(sum(V.E0[nu, ih + 1] * hu[mu, r_] * hl[r_, al] * ((1 if al == nu else 0) - nl[nu] * V.E0[al, 0] / (1 + E0n))
                                                      for nu in IDX for r_ in IDX for al in IDX)))
    target = P(E_cyl)
    L.check(f"[{P.label}] chiE = E Lambda (Sec. III A) = E Lambda(T) (T gamma^I T^-1) = explicit formula = (n, rho-hat, phi-hat, z-hat)",
            Z(chiE_L - target) and Z(chiE_T - target) and Z(chiE_printed - target[:, 1:]))
    L.check(f"[{P.label}] T gamma_cm^mu T^-1 = gamma_cyl^mu for all mu", all(Z(T_ * V.gam[mu] * Kf - sum((target[mu, J_] * gamma[J_] for J_ in IDX), Z4)) for mu in IDX))
    yv = [P(y1), P(y2)]
    r0 = P(rho)
    Jc = Matrix([[yv[0] / r0, yv[1] / r0, 0], [-yv[1] / r0**2, yv[0] / r0**2, 0], [0, 0, 1]])    # d(rho, phi, z)/d(y1, y2, y3)
    L.check(f"[{P.label}] boosted dreibein in rotating cylindrical coordinates (rho, phi, z) = diag(1, 1/rho, 1), chiE^0_ihat = 0",
            Z(Jc * chiE_L[1:, 1:] - sp.diag(1, 1 / r0, 1)) and Z(chiE_L[0, 1:]))
    L.control(f"[{P.label}] chiE claimed to be the co-rotating Cartesian triad", Z(chiE_L - P(E_cart)))
    L.control(f"[{P.label}] chiE claimed to be the inertial Cartesian triad (Om t != 0)", Z(chiE_L - P(E_in)))
    Xp = P(Xmap)[1:, 0]
    rin = Matrix([Xp[0], Xp[1], 0]) / sqrt(Xp[0]**2 + Xp[1]**2)                          # inertial radial unit vector at X
    pin = Matrix([-Xp[1], Xp[0], 0]) / sqrt(Xp[0]**2 + Xp[1]**2)
    Jinv = P(Jf).inv()
    leg_r, leg_p = Jinv * vec4(0, rin), Jinv * vec4(0, pin)
    L.control(f"[{P.label}] the inertial cylindrical triad differs from the co-rotating cylindrical triad (it does not: same vectors)",
              Z(leg_r - chiE_L[:, 1]) and Z(leg_p - chiE_L[:, 2]), expect="NOT DISCRIMINATING")
    # seam: L(psi = K chi) with the co-moving tetrad == Eq. (LagAfterRed) with chiE and omega^(chi)
    dK = [P(d(mu, Ksym)) for mu in IDX]
    Vc = invariants("boosted vierbein chiE (cylindrical)", E_cyl, P, slot_control=False)
    Lpsi = lag_cov(V, Gamma_spinor(V.om, +1), pref=1)
    Lchi = lag_cov(Vc, Gamma_spinor(Vc.om, +1), pref=1)
    L.check(f"[{P.label}] seam: L(psi = K chi) (Eq. (LagOriginal), co-moving tetrad, dK terms included) = Eq. (LagAfterRed) with chiE, omega^(chi) (Eq. (LagAfterRed))",
            same(Lpsi.transform(Kf, dK), Lchi))
    L.check(f"[{P.label}] temporal kernel after the redefinition = 1 (Schroedinger form)", Z(Lchi.P[0] / (iu * hbar * c / 2) - I4))
    L.control(f"[{P.label}] seam with the opposite rapidity", same(Lpsi.transform(Tflip, [P(d(mu, C0s * (I4 + (gv * bs) * g0m * gamma[2] / (gv + 1)))) for mu in IDX]), Lchi))

# ============================================================================= (d) Hamiltonian density in three residual triads
print("  --- (d) H in the co-rotating Cartesian, cylindrical (= K output) and inertial triads; oracle; gauge statements")
Sz = hbar / 2 * Sig[3]
T_phi = {s_: None for s_ in (1, -1)}
chh = sqrt((rho + y1) / (2 * rho))
shh = y2 / (2 * rho * chh)                                     # cos(phi/2), sin(phi/2) for -pi < phi < pi
Tphi_sym = {s_: chh * I4 + s_ * shh * g12 for s_ in (1, -1)}
Tt_sym = {s_: Ch2 * I4 + s_ * Sh2 * g12 for s_ in (1, -1)}
cP = Ch2 * chh - Sh2 * shh                                     # cos((Om t + phi)/2)
sP = Sh2 * chh + Ch2 * shh                                     # sin((Om t + phi)/2)
Scyl_sym = {s_: cP * I4 + s_ * sP * g12 for s_ in (1, -1)}
Ain = Matrix(symbols("Ain0:4", real=True))                     # inertial A_A (A_0 = phi/c, A_a = -A-vector_a)


def H_parts(V, P, A=None):
    Gs = Gamma_spinor(V.om, +1)
    Nn = P(Nl * n_up)
    w = wmat(V, Nn)
    Hdef = SCHR - lag_adm(V, Gs, 1, A)
    eps = eps_after(V, Gs, A)
    sh_ = shift_term(P(Nsh))
    sp_ = spin_term(w)
    ga_ = bil_R(q * c * sum(Nn[mu] * A[mu] for mu in IDX) * I4) if A is not None else Bil()
    return dict(Gs=Gs, w=w, Hdef=Hdef, eps=eps, shift=sh_, spin=sp_, gauge=ga_, Lcov=lag_cov(V, Gs, 1, A), Ladm=lag_adm(V, Gs, 1, A))


def oracle(P, Esym, Ssym):
    """Inertial Dirac Lagrangian psi_in-bar[(i hbar c/2) gamma^A d<->_A - m c^2] psi_in, d_A = (dx^mu/dX^A) d_mu, psi_in = S chi."""
    Jinv = P(Jf).inv()                                          # Jinv[mu, A] = dx^mu/dX^A
    PA = [(iu * hbar * c / 2) * g0m * gamma[A_] for A_ in IDX]
    Pmu = [sum((Jinv[mu, A_] * PA[A_] for A_ in IDX), Z4) for mu in IDX]
    Lps = Bil(Pmu, [-x for x in Pmu], -m * c**2 * g0m)
    S0 = P(Ssym)
    return Lps.transform(S0, [P(d(mu, Ssym)) for mu in IDX]), S0, Jinv


def clifford_ok(S0, P, Esym, Jinv=None):
    """S^{-1} gamma^A S = e^A_J gamma^J with e^A_J = dX^A/dx^mu E^mu_J (legs in inertial components)."""
    eA = P(Jf) * P(Esym)
    Si = S0.inv()
    return all(Z(Si * gamma[A_] * S0 - sum((eA[A_, J_] * gamma[J_] for J_ in IDX), Z4)) for A_ in IDX)


for P in PIN + (POUT,):
    vp, Omp = P(vvec), P(Om)
    tri = {"cart": E_cart, "cyl": E_cyl, "inertial": E_in}
    Vs, Hs = {}, {}
    for name, Esym in tri.items():
        V = invariants(f"Schwinger-gauge frame ({name} triad)", Esym, P, slot_control=(name == "cart"))
        Vs[name] = V
        Hs[name] = hp = H_parts(V, P)
        En = (V.E0.T * P(n_lo)).applyfunc(sp.expand)
        L.check(f"[{P.label}] {name}: E^(n)_I = (1, 0, 0, 0)  =>  K^{{-2}} = sqrt(-g) gamma^0 gamma_t = 1, K = 1 (positive root)",
                Z(En - Matrix([1, 0, 0, 0])) and Z(g0m * sum((En[I_] * gamma[I_] for I_ in IDX), Z4) - I4))
        L.check(f"[{P.label}] {name}: Eq. (LagAfterRed) = Eq. (LagAfterADM)", same(hp["Lcov"], hp["Ladm"]))
        L.check(f"[{P.label}] {name}: s54 relation (Sec. IV C): (i hbar/2) chi^dag d<->_t chi - L = N eps_E + shift + spin-rotation  [N n.omega_ij = {list(hp['w'])}]",
                same(hp["Hdef"], hp["eps"] + hp["shift"] + hp["spin"]))
        L.check(f"[{P.label}] {name}: boost parts omega^(chi)_{{mu 0 jhat}} = 0 for all mu (nabla_mu n_nu = 0: inertial normal)",
                all(Z(V.om[mu][0][j]) for mu in IDX for j in SP))
    # ---------------- co-rotating Cartesian triad: the claimed form, term by term
    hc = Hs["cart"]
    L.check(f"[{P.label}] cart: N n^mu omega^(chi)_{{mu 12}} = Om/c = {Omp / c}, other spatial components 0",
            Z(hc["w"] - Matrix([[0, Omp / c, 0], [-Omp / c, 0, 0], [0, 0, 0]])))
    eps_cl = bil_sym([c * alpha[k] for k in SP], beta * m * c**2)
    shift_cl = bil_sym([-vp[k] * I4 for k in range(3)], Z4)
    spin_cl = bil_R(-Omp * Sz)
    L.check(f"[{P.label}] cart: N eps_E = sym chi^dag[c alpha.p + beta m c^2]chi (flat Dirac density in the co-rotating triad)", same(hc["eps"], eps_cl))
    L.check(f"[{P.label}] cart: shift term (i hbar c/2) N^mu chi^dag d<->_mu chi = sym chi^dag[-Omega.L]chi, L = y x p, p = -i hbar grad_y", same(hc["shift"], shift_cl))
    L.check(f"[{P.label}] cart: spin term -(i hbar c/8) N n.omega_ij chi^dag[g^i,g^j]chi = chi^dag[-Omega.S]chi, S = (hbar/2) Sigma", same(hc["spin"], spin_cl))
    Mk_full = [c * alpha[k + 1] - vp[k] * I4 for k in range(3)]
    R_full = beta * m * c**2 - Omp * Sz
    Hcl = bil_sym(Mk_full, R_full)
    L.check(f"[{P.label}] cart: H = (1/2)[chi^dag(h chi) + (h chi)^dag chi], h = c alpha.p + beta m c^2 - Omega.(L+S), exactly, pointwise, off shell",
            same(hc["Hdef"], Hcl))
    L.check(f"[{P.label}] cart: one-sided chi^dag h chi = symmetrized form - (i hbar/2) d_k[chi^dag (c alpha^k - v^k) chi]  (div v = 0)",
            same(bil_one(Mk_full, R_full), Hcl - (iu * hbar / 2) * bil_div(Mk_full, Z4)))
    L.control(f"[{P.label}] cart: H equals the one-sided chi^dag h chi pointwise", same(hc["Hdef"], bil_one(Mk_full, R_full)))
    L.control(f"[{P.label}] cart: opposite sign of Omega.L", same(hc["Hdef"], bil_sym([c * alpha[k + 1] + vp[k] * I4 for k in range(3)], R_full)))
    L.control(f"[{P.label}] cart: opposite sign of Omega.S", same(hc["Hdef"], bil_sym(Mk_full, beta * m * c**2 + Omp * Sz)))
    L.control(f"[{P.label}] cart: S = hbar Sigma (factor 1 instead of 1/2)", same(hc["Hdef"], bil_sym(Mk_full, beta * m * c**2 - Omp * hbar * Sig[3])))
    L.control(f"[{P.label}] cart: Sigma^1 instead of Sigma^3", same(hc["Hdef"], bil_sym(Mk_full, beta * m * c**2 - Omp * hbar / 2 * Sig[1])))
    L.control(f"[{P.label}] cart: shift term with -Omega x y (N^mu -> -N^mu)", same(hc["Hdef"], hc["eps"] + shift_term(-P(Nsh)) + hc["spin"]))
    L.control(f"[{P.label}] inertial triad silently used: H(inertial) = claimed co-rotating form", same(Hs["inertial"]["Hdef"], Hcl))
    # EMT route for eps_E (K = 1 here, psi = chi): (sqrt(-g)/N) n n T^{mu nu} = (i hbar c/2) chibar gamma_n D<->_n chi - L
    Vc_ = Vs["cart"]
    gn = sum((P(n_lo)[mu] * Vc_.gam[mu] for mu in IDX), Z4)
    epsT = bil_gamma([(iu * hbar * c / 2) * gn * P(n_up)[nu] for nu in IDX], hc["Gs"]) - hc["Lcov"]
    L.check(f"[{P.label}] cart: eps_E from n_mu n_nu T^mu nu (Sec. IV C) = Eq. (EnergyAfterRed) (normal derivatives cancel off shell)", same(epsT, hc["eps"]))
    # ---------------- cylindrical triad (the output of K from the co-moving vierbein)
    hy = Hs["cyl"]
    Vy = Vs["cyl"]
    L.check(f"[{P.label}] cyl: N n^mu omega^(chi)_{{mu ihat jhat}} = 0 (the cylindrical triad is Fermi-Walker along n): spin term of Sec. IV C vanishes",
            Z(hy["w"]))
    L.control(f"[{P.label}] cyl: spin term of Sec. IV C = chi^dag[-Omega.S]chi in the gauge produced by K", same(hy["spin"], spin_cl))
    eps_cyl_cl = bil_sym([c * sum((alpha[kk] * Vy.E0[i, kk] for kk in SP), Z4) for i in SP], beta * m * c**2)
    L.check(f"[{P.label}] cyl: eps_E = sym chi^dag[c alpha^khat chiE^i_khat p_i + beta m c^2]chi (spin-connection part drops, Sec. IV C)", same(hy["eps"], eps_cyl_cl))
    L.check(f"[{P.label}] cyl: H = eps_E + sym chi^dag[-Om p_phi]chi, p_phi = -i hbar (y1 d_2 - y2 d_1): all of -Omega.J sits in the shift term",
            same(hy["Hdef"], eps_cyl_cl + shift_cl))
    # spinor rotation relating the cylindrical and Cartesian frames (time independent)
    good = [s_ for s_ in (1, -1) if all(Z(P(Tphi_sym[s_]) * Vs["cart"].gam[mu] * P(Tphi_sym[s_]).inv() - Vy.gam[mu]) for mu in IDX)]
    L.check(f"[{P.label}] T_phi = cos(phi/2) + s sin(phi/2) gamma^1 gamma^2 maps gamma_cart^mu -> gamma_cyl^mu for exactly one sign: s = {good}", len(good) == 1)
    sphi = good[0]
    Tp0, dTp = P(Tphi_sym[sphi]), [P(d(mu, Tphi_sym[sphi])) for mu in IDX]
    L.check(f"[{P.label}] gauge (static rotation, tau^mu d_mu T_phi = 0): L_cyl[T_phi chi] = L_cart[chi]", same(hy["Lcov"].transform(Tp0, dTp), hc["Lcov"]))
    L.check(f"[{P.label}] gauge: H_cyl[T_phi chi] = H_cart[chi] pointwise; eps_E invariant", same(hy["Hdef"].transform(Tp0, dTp), hc["Hdef"])
            and same(hy["eps"].transform(Tp0, dTp), hc["eps"]))
    L.check(f"[{P.label}] gauge: shift_cyl[T_phi chi] = shift_cart[chi] + chi^dag(-Omega S_z)chi  (shift + spin invariant, not separately)",
            same(hy["shift"].transform(Tp0, dTp), hc["shift"] + spin_cl) and not same(hy["shift"].transform(Tp0, dTp), hc["shift"]))
    # ---------------- inertial triad (time-dependent residual rotation)
    hi = Hs["inertial"]
    Vi = Vs["inertial"]
    L.check(f"[{P.label}] inertial: N n.omega_ij = 0 (spin term vanishes)", Z(hi["w"]))
    eps_in_cl = bil_sym([c * sum((alpha[a_] * Vi.E0[i, a_] for a_ in SP), Z4) for i in SP], beta * m * c**2)
    L.check(f"[{P.label}] inertial: H = sym chi^dag[c alpha^a R_ai(Om t) p_i + beta m c^2 - Omega.L]chi (explicitly t-dependent, no spin term)",
            same(hi["Hdef"], eps_in_cl + shift_cl) and not Z(Vi.dE[0]))
    good_t = [s_ for s_ in (1, -1) if all(Z(P(Tt_sym[s_]) * Vs["cart"].gam[mu] * P(Tt_sym[s_]).inv() - Vi.gam[mu]) for mu in IDX)]
    L.check(f"[{P.label}] T_t = cos(Om t/2) + s sin(Om t/2) gamma^1 gamma^2 maps gamma_cart -> gamma_inertial for exactly one sign: s = {good_t}", len(good_t) == 1)
    Tt0, dTt = P(Tt_sym[good_t[0]]), [P(d(mu, Tt_sym[good_t[0]])) for mu in IDX]
    L.check(f"[{P.label}] gauge (rotation along tau): L_in[T_t chi] = L_cart[chi]; eps_E invariant", same(hi["Lcov"].transform(Tt0, dTt), hc["Lcov"])
            and same(hi["eps"].transform(Tt0, dTt), hc["eps"]))
    L.check(f"[{P.label}] gauge: H_in[T_t chi] = H_cart[chi] + chi^dag(+Omega S_z)chi  (the spin-rotation energy is carried by d_t T_t)",
            same(hi["Hdef"].transform(Tt0, dTt), hc["Hdef"] + bil_R(Omp * Sz)))
    L.control(f"[{P.label}] H invariant under the time-dependent rotation to the inertial triad", same(hi["Hdef"].transform(Tt0, dTt), hc["Hdef"]))
    # ---------------- oracle: inertial Lagrangian + coordinate change + spinor rotation
    for name, Esym, Sfam in (("cart", E_cart, Tt_sym), ("cyl", E_cyl, Scyl_sym), ("inertial", E_in, {1: I4, -1: I4})):
        okS = [s_ for s_ in (1, -1) if clifford_ok(P(Sfam[s_]), P, Esym)]
        Lor, S0, _ = oracle(P, Esym, Sfam[okS[0]])
        Hor = SCHR - Lor
        L.check(f"[{P.label}] oracle {name}: S fixed by the Clifford condition (s = {okS}); L_oracle = L (vierbein route) and H_oracle = H (Sec. IV C route)",
                (len(okS) == 1 or name == "inertial") and same(Lor, Hs[name]["Lcov"]) and same(Hor, Hs[name]["Hdef"]))
    Lor_c, _, _ = oracle(P, E_cart, Tt_sym[good_t[0]])
    L.check(f"[{P.label}] oracle cart: H = sym chi^dag[c alpha.p + beta m c^2 - Omega.(L+S)]chi with no spin-connection code (sign of -Omega.S)",
            same(SCHR - Lor_c, Hcl))
    L.control(f"[{P.label}] oracle cart with the wrong spinor-rotation sense (S^-1 instead of S)",
              same(SCHR - oracle(P, E_cart, Tt_sym[-good_t[0]])[0], Hcl))

# ---------------- gauge field (Cartesian co-rotating triad, P1)
print("  --- (d) gauge field")
for P in (P1, P2):
    V = jet(E_cart, P)
    A_rot = (P(Jf).T * Ain).applyfunc(sp.expand)               # A_mu = dX^A/dx^mu A_A
    hpA = H_parts(V, P, A_rot)
    Nn = P(Nl * n_up)
    L.check(f"[{P.label}] n^mu A_mu (rotating) = A_0 (inertial) = phi/c", Z(sum(Nn[mu] * A_rot[mu] for mu in IDX) - Ain[0]))
    L.check(f"[{P.label}] with A: (i hbar/2) chi^dag d<->_t chi - L = N eps_E + shift + spin + q c N n^mu A_mu chi^dag chi (Sec. IV C)",
            same(hpA["Hdef"], hpA["eps"] + hpA["shift"] + hpA["spin"] + hpA["gauge"]))
    vp, Omp = P(vvec), P(Om)
    Avec_rot = [-A_rot[k] for k in SP]                          # contravariant spatial vector potential along the co-rotating axes
    hA = bil_sym([c * alpha[k + 1] - vp[k] * I4 for k in range(3)],
                 beta * m * c**2 - Omp * Sz - q * c * sum((alpha[k] * Avec_rot[k - 1] for k in SP), Z4) + q * c * Ain[0] * I4)
    L.check(f"[{P.label}] with A: H = sym chi^dag[c alpha.(p - q A) + beta m c^2 + q phi_inertial - Omega.(y x p + S)]chi (canonical L)", same(hpA["Hdef"], hA))
    hA_kin = bil_sym([c * alpha[k + 1] - vp[k] * I4 for k in range(3)],
                     beta * m * c**2 - Omp * Sz - q * c * sum((alpha[k] * Avec_rot[k - 1] for k in SP), Z4) + q * c * A_rot[0] * I4)
    L.check(f"[{P.label}] equivalently q phi_inertial = q c A_0(rot) + q v.A  (A_0(rot) = (phi - v.A)/c)",
            Z(c * Ain[0] - (c * A_rot[0] + sum(vp[k] * Avec_rot[k] for k in range(3)))))
    L.control(f"[{P.label}] with A: q c A_0(rotating) in place of q c n^mu A_mu", same(hpA["Hdef"], hA_kin))

# ============================================================================= (g) regularity
print("  --- (g) regularity and existence domains")
basis = Matrix.hstack(*[(g0m * gamma[I_]).reshape(16, 1) for I_ in IDX])
L.check("1, gamma^0 gamma^1, gamma^0 gamma^2, gamma^0 gamma^3 linearly independent (rank 4): with sqrt(-g) = N = 1, K = 1 iff E^(n)_I = delta^0_I iff E^mu_0 = n^mu",
        basis.rank() == 4)
bb_ = symbols("b_", real=True)
invC0sq = 2 * sqrt(1 - bb_**2) / (1 + sqrt(1 - bb_**2))               # 1/(C^+_0)^2 as a function of b = Om rho/c
L.check("co-moving tetrad: (C^+_0)^2 = (gamma_v + 1)/2 and 1/(C^+_0)^2 = 2 sqrt(1-b^2)/(1 + sqrt(1-b^2)) at P1-P3 (exact); "
        "this continuous function vanishes at |b| = 1, so C^+_0 and K diverge at the light cylinder; gamma_v^2 (1 - b^2) = 1",
        Z(C0s**2 - (gv + 1) / 2) and all(Z(P_(1 / C0s**2) - invC0sq.xreplace({bb_: P_(bs)})) for P_ in PIN)
        and invC0sq.xreplace({bb_: 1}) == 0 and invC0sq.xreplace({bb_: -1}) == 0 and all(Z(P_(gv**2 * (1 - bs**2)) - 1) for P_ in PIN))
phs = symbols("varphi", real=True)
Tf = lambda ph: sp.cos(ph / 2) * I4 - sp.sin(ph / 2) * g12              # T_phi (sign s = -1 found in (d))
L.check("spinor lift of the cylindrical triad is double valued: T_phi(phi + 2 pi) = -T_phi(phi), so chi_cyl = T_phi chi_cart is "
        "antiperiodic in phi (p_phi = -i hbar d_phi on chi_cyl has the half-integer spectrum of J_z)", Z(Tf(phs + 2 * sp.pi) + Tf(phs)))
bb = symbols("b", positive=True)
L.check("rapidity |theta| = artanh|b|: e^{|theta|} = sqrt((1+b)/(1-b)) is unbounded as b -> 1 (pole of (1+b)/(1-b))",
        sp.limit((1 + bb) / (1 - bb), bb, 1, "-") == sp.oo)
L.check(f"[{POUT.label}] g(tau, tau) = {POUT(g[0, 0])} < 0: no tetrad with E_0 parallel to tau (gamma_v = {POUT(gv)} not real)",
        POUT(g[0, 0]) < 0 and POUT(gv).has(iu))
for P in (PAX,):
    for name, Esym in (("cart", E_cart), ("inertial", E_in)):
        V = invariants(f"Schwinger-gauge frame ({name} triad) on the axis", Esym, P, slot_control=False)
        hp = H_parts(V, P)
        vp, Omp = P(vvec), P(Om)
        if name == "cart":
            L.check(f"[{P.label}] cart on the axis: H = claimed form exactly", same(hp["Hdef"], bil_sym([c * alpha[k + 1] - vp[k] * I4 for k in range(3)], beta * m * c**2 - Omp * Sz)))
        else:
            L.check(f"[{P.label}] inertial on the axis: s54 relation holds", same(hp["Hdef"], hp["eps"] + hp["shift"] + hp["spin"]))
    L.check(f"[{P.label}] cylindrical triad and co-moving radial/azimuthal legs undefined on the axis (rho = 0 in a denominator)",
            P(rhat[0]).has(sp.zoo) or P(rhat[0]) is sp.nan or P(1 / rho) == sp.zoo)
# a co-moving tetrad that is regular on the axis: pure boost of the co-rotating Cartesian Eulerian frame along v
for P in PIN:
    En_c = Matrix([P(gv), *(P(gv) * P(vvec) / c)])               # target E^(n) of the boosted frame (contravariant v along Cartesian axes)
    b3 = P(vvec) / c
    bsq = (b3.T * b3)[0, 0]
    Bm = eye(4)
    Bm[0, 0] = P(gv)
    for i in range(3):
        Bm[0, i + 1] = Bm[i + 1, 0] = P(gv) * b3[i]
        for j in range(3):
            Bm[i + 1, j + 1] = (1 if i == j else 0) + (P(gv) - 1) * b3[i] * b3[j] / bsq
    Eb = P(E_cart) * Bm                                          # E_J = e_K B^K_J
    Enb = (Eb.T * P(n_lo)).applyfunc(sp.expand)
    L.check(f"[{P.label}] pure boost of the co-rotating Cartesian Eulerian frame along v: E_0 = tau/|tau|, E^(n) = (gamma, gamma v/c); "
            f"K maps it back onto the co-rotating Cartesian triad (no Wigner rotation)",
            Z(Eb[:, 0] - P(E_cm)[:, 0]) and Z(Enb - En_c) and Z(Eb * M_printed(Enb) - P(E_cart)))
L.finish()

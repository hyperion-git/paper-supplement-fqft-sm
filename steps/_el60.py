"""Shared machinery for steps S60 and S61 (on-shell value of the redefined Lagrangian, Eqs. (LagAfterRed), (LagAfterADM)).

Literal Euler-Lagrange operators of a first-order Lagrangian on exact jets at a test point.  Every field is replaced by a
polynomial in the displacement X from the point (value, first and second derivatives as independent symbols), every background
coefficient (lapse, boosted vierbein, spin connection, gauge field) by its first-order Taylor polynomial with exact rational
coefficients, and
    EL_F = dL/dF - d/dX^mu [ dL/d(d_mu F) ]   at X = 0
is evaluated by differentiation and substitution, without any hand-derived form of the field equation.

Speed: the Lagrangian with X-dependent background has ~3000 terms, on which sympy's Expr diff costs seconds per call.  The EL
route therefore works in a sparse polynomial ring over the Gaussian rationals QQ_I (sympy.polys.rings) whose generators are
all field symbols, X, hbar, c, m, q; results are converted back to sympy expressions for every comparison.  The gauge term is
written as (i hbar c/2)(i q/hbar) A (wl + wr) chibar gamma chi = -(c q/2)(wl + wr) A chibar gamma chi (no division by hbar in the
ring); the seam check in S60 compares the ring Lagrangian with the Expr Lagrangian `lag_dirac` at the point.

Spinor components are commuting (c-number) symbols; chi and chibar (or chi and chi^*) are varied independently.
Conventions: CONVENTIONS.md (mostly minus, Dirac representation, E[mu, I] storage, slot-J omega,
Gamma_mu = +omega_{mu IJ}[g^I, g^J]/8, D_mu chi = (d_mu + (i/hbar) q A_mu + Gamma_mu) chi).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _jets53 import *                                   # noqa: E402,F401,F403  (common + jets of S53/S54)
from _jets53 import Ledger3, hbar, c, m, q, iu, g0      # noqa: E402,F401
from sympy.polys.rings import ring                      # noqa: E402
from sympy.polys.domains import QQ_I                    # noqa: E402

X = sp.symbols("X0:4", real=True)                       # displacement from the test point, x^mu - x0^mu
AT0 = {x: 0 for x in X}


class SpinorJet:
    """Independent c-number spinor field with an exact second-order Taylor polynomial at the point.
    row=False: column (chi); row=True: row (chibar or chi^dagger).  val[a], d[mu][a], dd[(mu,nu)][a] are symbols;
    `taylor` maps val and d symbols to their X-polynomials (used only inside the total derivative of the EL operator)."""

    def __init__(self, name, row=False, val=None, d=None):
        self.row = row
        self.val = list(val) if val is not None else [sp.Symbol(f"{name}_{a}") for a in IDX]
        self.d = [list(x) for x in d] if d is not None else [[sp.Symbol(f"{name}_d{mu}_{a}") for a in IDX] for mu in IDX]
        self.dd = {(mu, nu): [sp.Symbol(f"{name}_dd{mu}{nu}_{a}") for a in IDX] for mu in IDX for nu in range(mu, 4)}
        poly = []
        for a in IDX:
            p = self.val[a] + sum(self.d[mu][a] * X[mu] for mu in IDX)
            p += sum(self.dd[(min(mu, nu), max(mu, nu))][a] * X[mu] * X[nu] for mu in IDX for nu in IDX) / 2
            poly.append(sp.expand(p))
        self.poly = poly
        self.taylor = {}
        for a in IDX:
            self.taylor[self.val[a]] = poly[a]
            for mu in IDX:
                self.taylor[self.d[mu][a]] = sp.diff(poly[a], X[mu])

    def symbols(self):
        return self.val + [s for row in self.d for s in row] + [s for v in self.dd.values() for s in v]

    def second_order_symbols(self):
        return {s for v in self.dd.values() for s in v}

    def M(self):
        return Matrix([self.val]) if self.row else Matrix(self.val)

    def dM(self, mu):
        return Matrix([self.d[mu]]) if self.row else Matrix(self.d[mu])


# ----------------------------------------------------------------------------- Expr helpers (point values)
def gammas_of(E):
    """gamma^mu = E^mu_J gamma^J for a vierbein E[mu, J]."""
    return [sum((E[mu, J] * gamma[J] for J in IDX), zeros(4)) for mu in IDX]


def lag_dirac(W, dW, U, dU, pref, gam, G, A, wl=1, wr=1):
    """pref * { (i hbar c/2) sum_mu [ wl W gam^mu (dU_mu + (i/hbar) q A_mu U + G_mu U)
                                      - wr (dW_mu - W((i/hbar) q A_mu + G_mu)) gam^mu U ]  - m c^2 W U }   (sympy Expr).
    W: 1x4 (chibar), dW[mu]: 1x4, U: 4x1, dU[mu]: 4x1.  wl = wr = 1 is Eq. (LagAfterRed) with pref = N."""
    tot = 0
    for mu in IDX:
        Dm = (iu / hbar) * q * A[mu] * I4 + G[mu]
        tot += wl * (W * gam[mu] * (dU[mu] + Dm * U))[0, 0] - wr * ((dW[mu] - W * Dm) * gam[mu] * U)[0, 0]
    return sp.expand(pref * ((iu * hbar * c / 2) * tot - m * c**2 * (W * U)[0, 0]))


# ----------------------------------------------------------------------------- sparse-ring EL machinery
class JetRing:
    """Polynomial ring QQ_I[field symbols, X, hbar, c, m, q] with the Taylor substitutions of the given SpinorJets."""

    def __init__(self, jets):
        syms = []
        for F in jets:
            syms += F.symbols()
        syms += list(X) + [hbar, c, m, q]
        self.R, *gens = ring(syms, QQ_I)
        self.gen = dict(zip(syms, gens))
        self.Xg = [self.gen[x] for x in X]
        self.X0 = [(g_, 0) for g_ in self.Xg]
        self.taylor = [(self.gen[s], self.R(p)) for F in jets for s, p in F.taylor.items()]
        self.hb, self.c, self.m, self.q = (self.gen[s] for s in (hbar, c, m, q))
        self.i = self.R(iu)

    def __call__(self, e):
        return self.R(sp.sympify(e))

    def expr(self, p):
        return sp.expand(p.as_expr())

    def at0(self, p):
        return p.subs(self.X0)

    def scalar(self, v0, dv):
        """First-order Taylor polynomial v0 + dv_mu X^mu (exact rationals) as a ring element."""
        return self(v0) + sum((self(dv[mu]) * self.Xg[mu] for mu in IDX), self.R.zero)

    def matrix(self, M0, dM):
        """Entry-wise first-order Taylor polynomial of a matrix, as nested lists of ring elements."""
        return [[self.scalar(M0[i, j], [dM[mu][i, j] for mu in IDX]) for j in range(M0.shape[1])] for i in range(M0.shape[0])]

    def const(self, M):
        return [[self(M[i, j]) for j in range(M.shape[1])] for i in range(M.shape[0])]

    def field(self, F):
        """(value list, derivative lists) of a SpinorJet as ring generators."""
        return [self.gen[s] for s in F.val], [[self.gen[s] for s in F.d[mu]] for mu in IDX]


def rmatmul(A, B):
    n, k, l_ = len(A), len(B), len(B[0])
    return [[sum((A[i][r] * B[r][j] for r in range(k)), A[0][0].ring.zero) for j in range(l_)] for i in range(n)]


def rgammas(JR, Erow):
    """gamma^mu as nested lists of ring elements from a ring vierbein E[mu][J]."""
    gJ = [JR.const(gamma[J]) for J in IDX]
    return [[[sum((Erow[mu][J] * gJ[J][a][b] for J in IDX), JR.R.zero) for b in IDX] for a in IDX] for mu in IDX]


def lag_ring(JR, W, dW, U, dU, pref, gam, G, A, wl=1, wr=1):
    """Ring version of lag_dirac (same Lagrangian; gauge term written without 1/hbar, see module docstring).
    W, U: lists of 4 generators; dW[mu], dU[mu]: lists; pref, A[mu]: ring elements; gam[mu], G[mu]: 4x4 nested lists."""
    ih2 = JR.i * JR.hb * JR.c / 2
    kin, conn, gauge = JR.R.zero, JR.R.zero, JR.R.zero
    for mu in IDX:
        gG = rmatmul(gam[mu], G[mu])
        Gg = rmatmul(G[mu], gam[mu])
        for a_ in IDX:
            for b_ in IDX:
                gab = gam[mu][a_][b_]
                kin += wl * W[a_] * gab * dU[mu][b_] - wr * dW[mu][a_] * gab * U[b_]
                conn += W[a_] * (wl * gG[a_][b_] + wr * Gg[a_][b_]) * U[b_]
                gauge += A[mu] * W[a_] * gab * U[b_]
    mass = sum((W[a_] * U[a_] for a_ in IDX), JR.R.zero)
    return pref * (ih2 * (kin + conn) - JR.c * JR.q * (wl + wr) / 2 * gauge - JR.m * JR.c**2 * mass)


def euler_lagrange(JR, L, F):
    """EL_a = dL/dF_a - d/dX^mu [dL/d(d_mu F_a)] at X = 0 (ring), for a SpinorJet F; returns a 4x1 sympy Matrix.
    The total derivative substitutes the Taylor polynomials of ALL fields (dL/d(d_mu F) contains the other field)."""
    val, der = JR.field(F)
    out = []
    for a_ in IDX:
        t1 = JR.at0(L.diff(val[a_]))
        t2 = sum((JR.at0(L.diff(der[mu][a_]).compose(JR.taylor).diff(JR.Xg[mu])) for mu in IDX), JR.R.zero)
        out.append(JR.expr(t1 - t2))
    return Matrix(out)


def total_div(JR, Vmu):
    """sum_mu d/dX^mu V^mu(X) at X = 0, the fields replaced by their Taylor polynomials (ring)."""
    return JR.expr(sum((JR.at0(Vmu[mu].compose(JR.taylor).diff(JR.Xg[mu])) for mu in IDX), JR.R.zero))


def free_of(expr_or_mat, syms):
    items = list(expr_or_mat) if hasattr(expr_or_mat, "applyfunc") else [expr_or_mat]
    return all(not (sp.sympify(e).free_symbols & syms) for e in items)


def rand_spin_matrix(rng):
    """Random rational element omega_{IJ}[g^I, g^J]/8 of the spinor Lorentz algebra (generic antisymmetric omega)."""
    tot = zeros(4)
    for I_ in IDX:
        for J_ in range(I_ + 1, 4):
            tot += rr(rng) * 2 * sigma_gen(I_, J_)
    return tot


def rand_complex_matrix(rng):
    """Arbitrary complex rational 4x4 matrix (no Lorentz-algebra structure; used to show that the identity needs none)."""
    return Matrix(4, 4, lambda i, j: rr(rng) + iu * rr(rng))

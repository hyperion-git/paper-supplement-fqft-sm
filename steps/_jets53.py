"""Shared exact jets for steps S53, S54 and later (Sec. IV C "Eulerian energy density as an observable").

Uses the ledger primitives of common.py.  Conventions: CONVENTIONS.md
(mostly minus, Dirac representation, E[mu, I] storage, omega with the derivative on the SECOND local slot J, Gamma_mu =
+omega_{mu IJ}[g^I, g^J]/8, D_mu chi = (d_mu + (i/hbar) q A_mu + Gamma_mu) chi).

Two independent constructions of a Schwinger-gauge ("boosted") vierbein chiE with chiE^mu_0 = n^mu, n_mu chiE^mu_ihat = 0:

  Route G (general foliation, generic world coordinates x):
      generic vierbein jet E (value + first derivatives, random rationals without 0 and +-1);
      time function ct(x) with jet d_mu ct = n_mu/N0 (n_mu = e_mu^J E^(n)_J from a rational hyperboloid point, so N = N0 exactly)
      and a random symmetric second-derivative matrix S_{mu nu} = d_mu d_nu ct;
      d_mu N = -(1/2) N0^3 [d_mu g^{ab} d_a ct d_b ct + 2 g^{ab} S_{mu a} d_b ct],  d_mu n_nu = d_mu N d_nu ct + N0 S_{mu nu};
      boosted vierbein chiE = E M(E^(n)) with the rational boost matrix M[I, J] = Lambda_J^I of CONVENTIONS.md, 'Boost components',
      differentiated through E^(n)_I(x) = n_mu E^mu_I (chain rule; exact).
  Route A (ADM-adapted coordinates x = (ct, y^1, y^2, y^3)):
      chiE^mu_0 = n^mu = (1/N, -N^i/N),  chiE^mu_ihat = (0, F^i_ihat)  with rational first-order jets of N, N^i, F in all four
      coordinates; the metric, Christoffel symbols and omega follow from VierbeinJet.  No boost code involved.
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)          # repository root (common.py)
sys.path.insert(0, REPO)
from common import *          # noqa: E402,F401,F403  (gamma, eta, IDX, VierbeinJet, K_matrix, hyperboloid_point, Ledger, ...)
from common import Ledger     # noqa: E402

SPATIAL = (1, 2, 3)
hbar, c, m = sp.symbols("hbar c m", positive=True)
q = sp.symbols("q", real=True)
iu = sp.I
g0 = gamma[0]
g123 = gamma[1] * gamma[2] * gamma[3]


def eps3(k, i, j):
    """Permutation symbol on hatted spatial indices 1..3 (eps^{123} = +1), a pure number."""
    return sp.LeviCivita(k, i, j)


def is_zero_list(mats):
    return all(is_zero(M) for M in mats)


# ----------------------------------------------------------------------------- rationals without 0 and +-1
_NUMS = (2, 3, 4, 5, 7, 8, 9, 11)
_DENS = (3, 5, 7, 11, 13)


def rr(rng):
    while True:
        v = Rational(rng.choice(_NUMS) * rng.choice((-1, 1)), rng.choice(_DENS))
        if v not in (0, 1, -1):
            return v


def rr_matrix(rng, n, k):
    return Matrix(n, k, lambda i, j: rr(rng))


def rr_sym(rng, n):
    S = zeros(n)
    for i in range(n):
        for j in range(i, n):
            S[i, j] = S[j, i] = rr(rng)
    return S


def rr_antisym_omega(rng):
    """Generic rational array om[mu][I][J], antisymmetric in (I, J)."""
    om = [[[0] * 4 for _ in IDX] for _ in IDX]
    for mu in IDX:
        for I in IDX:
            for J in range(I + 1, 4):
                v = rr(rng)
                om[mu][I][J], om[mu][J][I] = v, -v
    return om


# ----------------------------------------------------------------------------- ledger with three-way controls
class Ledger3(Ledger):
    """Ledger whose controls are reported KILLED / SURVIVED / NOT DISCRIMINATING.
    control(label, residual_is_zero, expect): residual_is_zero is the exact zero test of the MUTATED identity.
      expect="KILLED"            -> the mutation must make the identity fail; SURVIVED counts as a ledger failure.
      expect="NOT DISCRIMINATING" -> the check is known to be blind to this mutation (reported, so nobody relies on it);
                                    an unexpected KILLED also counts as a failure (the stated understanding is wrong)."""

    def __init__(self, step, title):
        super().__init__(step, title)
        self.controls = []

    def control(self, label, residual_is_zero, expect="KILLED"):
        self.n += 1
        if expect == "KILLED":
            outcome = "SURVIVED" if residual_is_zero else "KILLED"
        else:
            outcome = "NOT DISCRIMINATING" if residual_is_zero else "KILLED"
        ok = outcome == expect
        if not ok:
            self.fails += 1
        self.controls.append((label, outcome, expect, ok))
        print(f"  [{'PASS' if ok else 'FAIL'}] control -> {outcome:18s} (expected {expect}): {label}")
        return ok

    def finish(self):
        k = sum(1 for _, o, _, _ in self.controls if o == "KILLED")
        s = sum(1 for _, o, _, _ in self.controls if o == "SURVIVED")
        nd = sum(1 for _, o, _, _ in self.controls if o == "NOT DISCRIMINATING")
        print(f"  [SUMMARY] controls: {k} KILLED, {s} SURVIVED, {nd} NOT DISCRIMINATING")
        super().finish()


# ----------------------------------------------------------------------------- generic vierbein jet (Route G background)
def generic_vierbein_jet(seed):
    rng = random.Random(1000 + seed)
    E0 = 2 * eye(4) + rr_matrix(rng, 4, 4) / 5
    assert E0.det() != 0
    dE = [rr_matrix(rng, 4, 4) / 4 for _ in IDX]
    return VierbeinJet(E0, dE)


# seed, rational hyperboloid point E^(n)_I (rational C^+ so T_{gamma0} is rational), lapse N0 != 1
SEEDS_G = (
    (1, hyperboloid_point(), Rational(3, 2)),                                                   # E0 = 17/8, |E| = 15/8
    (2, hyperboloid_point(Rational(41, 9), (Rational(2, 7), Rational(3, 7), Rational(6, 7))), Rational(2, 5)),  # 41/9, 40/9
)

# ----------------------------------------------------------------------------- rational boost matrix and its jet
_X = sp.symbols("X0:4")


def _M_formula(X):
    """M[I, J] = Lambda_J^I(E^(n)) per CONVENTIONS.md, 'Boost components' (Main.tex frame fixing):
    Lambda_0^0 = E0, Lambda_ihat^0 = -E_ihat, Lambda_0^ihat = eta^{ihat jhat} E_jhat, Lambda_ihat^jhat = delta + E_ihat E_jhat/(E0 + 1)."""
    E0, Ev = X[0], X[1:]
    M = zeros(4)
    M[0, 0] = E0
    for i in range(3):
        M[0, i + 1] = -Ev[i]          # Lambda_i^0
        M[i + 1, 0] = -Ev[i]          # Lambda_0^i = eta^{ij} E_j
        for j in range(3):
            M[j + 1, i + 1] = (1 if i == j else 0) + Ev[i] * Ev[j] / (E0 + 1)   # Lambda_i^j
    return M


_MX = _M_formula(_X)
_dMX = [_MX.diff(x) for x in _X]


def boost_jet(En, dEn):
    sub = dict(zip(_X, list(En)))
    M0 = _MX.subs(sub).applyfunc(sp.expand)
    dMI = [d.subs(sub) for d in _dMX]
    dM = [sum((dMI[I] * dEn[mu][I] for I in IDX), zeros(4)).applyfunc(sp.expand) for mu in IDX]
    return M0, dM


# ----------------------------------------------------------------------------- unit timelike covector jets
def dginv_of(V):
    return [(-V.ginv0 * V.dg[mu] * V.ginv0).applyfunc(sp.expand) for mu in IDX]


def foliation_normal(V, En, N0, rng):
    """n_mu = N d_mu(ct) for a time function with d_mu ct = n0_mu/N0 and random symmetric d_mu d_nu ct.
    Returns dict with n0 (lower), T1 = d ct, S = dd ct, dN, Dn[mu, nu] = d_mu n_nu."""
    n0 = V.e0 * En
    T1 = n0 / N0
    S = rr_sym(rng, 4)
    dginv = dginv_of(V)
    Q = (T1.T * V.ginv0 * T1)[0, 0]
    assert Q == 1 / N0**2
    dQ = [(T1.T * dginv[mu] * T1)[0, 0] + 2 * (S[mu, :] * V.ginv0 * T1)[0, 0] for mu in IDX]
    dN = [sp.expand(-Rational(1, 2) * N0**3 * dQ[mu]) for mu in IDX]
    Dn = Matrix(4, 4, lambda mu, nu: dN[mu] * T1[nu] + N0 * S[mu, nu])
    return dict(n0=n0, T1=T1, S=S, dN=dN, Dn=Dn, N0=N0)


def non_ho_normal(V, En, rng):
    """Unit timelike covector u with the same value as the foliation normal at the point but a generic first derivative
    (normalisation kept to first order); generically NOT hypersurface orthogonal (control)."""
    u0 = V.e0 * En
    W = rr_matrix(rng, 4, 4)
    dginv = dginv_of(V)
    lam = [-Rational(1, 2) * (u0.T * dginv[mu] * u0)[0, 0] - (W[mu, :] * V.ginv0 * u0)[0, 0] for mu in IDX]
    Du = Matrix(4, 4, lambda mu, a: W[mu, a] + lam[mu] * u0[a])
    return dict(n0=u0, Dn=Du)


def frobenius(n0, Dn):
    """n_[alpha d_mu n_nu] components (zero iff hypersurface orthogonal to first order)."""
    out = []
    for a in IDX:
        for b in range(a + 1, 4):
            for d in range(b + 1, 4):
                A = lambda x, y: Dn[x, y] - Dn[y, x]
                out.append(sp.expand(n0[a] * A(b, d) + n0[b] * A(d, a) + n0[d] * A(a, b)))
    return Matrix(out)


class FrameJet:
    """Schwinger-gauge vierbein jet built from a unit timelike covector jet (n0, Dn) on the metric of V (Route G)."""

    def __init__(self, V, n0, Dn):
        self.V, self.n0, self.Dn = V, n0, Dn
        self.dginv = dginv_of(V)
        self.n_up = V.ginv0 * n0
        self.dn_up = [(self.dginv[mu] * n0 + V.ginv0 * Dn[mu, :].T).applyfunc(sp.expand) for mu in IDX]
        self.En = (V.E0.T * n0).applyfunc(sp.expand)
        self.dEn = [(V.dE[mu].T * n0 + V.E0.T * Dn[mu, :].T).applyfunc(sp.expand) for mu in IDX]
        self.M0, dM = boost_jet(self.En, self.dEn)
        self.chiE = (V.E0 * self.M0).applyfunc(sp.expand)
        self.dchiE = [(V.dE[mu] * self.M0 + V.E0 * dM[mu]).applyfunc(sp.expand) for mu in IDX]
        self.Gam = V.Gam
        self.g, self.ginv = V.g0, V.ginv0
        self.om = V.spin_connection(self.chiE, self.dchiE)               # Eq. (modSpin), slot J (manuscript)
        self.om_I = V.spin_connection(self.chiE, self.dchiE, slot="I")   # alternative slot (control)
        self.nabla_n = Matrix(4, 4, lambda mu, nu: sp.expand(Dn[mu, nu] - sum(V.Gam[l][mu][nu] * n0[l] for l in IDX)))


class ADMFrameJet:
    """Route A: Schwinger-gauge vierbein in adapted coordinates x = (ct, y), built directly from lapse, shift and triad jets."""

    def __init__(self, N0, dN, S0, dS, F0, dF):
        # dS[i, mu] = d_mu N^i ;  dF[mu][i, ihat] = d_mu F^i_ihat
        self.N0, self.S0, self.F0 = N0, S0, F0
        E0 = zeros(4)
        E0[0, 0] = 1 / N0
        for i in range(3):
            E0[i + 1, 0] = -S0[i] / N0
            for a in range(3):
                E0[i + 1, a + 1] = F0[i, a]
        dE = []
        for mu in IDX:
            D = zeros(4)
            D[0, 0] = -dN[mu] / N0**2
            for i in range(3):
                D[i + 1, 0] = -(dS[i, mu] * N0 - S0[i] * dN[mu]) / N0**2
                for a in range(3):
                    D[i + 1, a + 1] = dF[mu][i, a]
            dE.append(D)
        self.V = V = VierbeinJet(E0, dE)
        self.chiE, self.dchiE = E0, dE
        self.Gam, self.g, self.ginv = V.Gam, V.g0, V.ginv0
        self.om = V.om
        self.om_I = V.spin_connection(E0, dE, slot="I")
        self.n0 = Matrix([N0, 0, 0, 0])
        self.n_up = V.ginv0 * self.n0


def random_adm_jet(seed, kind="diagonal", tamper=None):
    """kind: 'diagonal' (diagonal triad, diagonal derivative jets), 'generic' (full triad), 'diag_point' (diagonal at the
    point, off-diagonal first derivatives), 'diag_slice' (diagonal with diagonal spatial derivatives, i.e. diagonal on the
    slice Sigma_t, but off-diagonal time derivative), 'permuted' (permutation of a diagonal triad).
    tamper: None, or 'background' -> same triad and spatial triad derivatives, but different lapse, shift and t-derivative data."""
    rng = random.Random(7000 + seed)
    N0 = abs(rr(rng)) + 1                 # positive lapse != 1
    dN = [rr(rng) for _ in IDX]
    S0 = Matrix([rr(rng) for _ in range(3)])
    dS = rr_matrix(rng, 3, 4)
    f = [rr(rng) for _ in range(3)]
    if kind in ("diagonal", "diag_point", "diag_slice"):
        F0 = sp.diag(*f)
    elif kind == "permuted":
        F0 = Matrix([[0, f[0], 0], [0, 0, f[1]], [f[2], 0, 0]])
    else:
        F0 = rr_matrix(rng, 3, 3)
    dF = []
    for mu in IDX:
        if kind == "diagonal" or (kind == "diag_slice" and mu != 0):
            dF.append(sp.diag(*[rr(rng) for _ in range(3)]))
        elif kind == "permuted":
            a, b, cc = (rr(rng) for _ in range(3))
            dF.append(Matrix([[0, a, 0], [0, 0, b], [cc, 0, 0]]))
        else:
            dF.append(rr_matrix(rng, 3, 3))
    if tamper == "background":
        rng2 = random.Random(9100 + seed)
        N0 = abs(rr(rng2)) + 2
        dN = [rr(rng2) for _ in IDX]
        S0 = Matrix([rr(rng2) for _ in range(3)])
        dS = rr_matrix(rng2, 3, 4)
        dF[0] = rr_matrix(rng2, 3, 3) if kind != "diagonal" else sp.diag(*[rr(rng2) for _ in range(3)])
    return ADMFrameJet(N0, dN, S0, dS, F0, dF)


# ----------------------------------------------------------------------------- frame diagnostics
def nabla_gamma_residual(Fr, om=None, sign=+1):
    """nabla_mu gamma_chi^nu = d_mu gamma_chi^nu + Gamma^nu_{mu s} gamma_chi^s + [Gamma^(chi)_mu, gamma_chi^nu] for all mu, nu."""
    om = om if om is not None else Fr.om
    G = Gamma_spinor(om, sign)
    gam = gamma_world(Fr.chiE)
    out = []
    for mu in IDX:
        for nu in IDX:
            dg_ = sum((Fr.dchiE[mu][nu, J] * gamma[J] for J in IDX), zeros(4))
            out.append(dg_ + sum((Fr.Gam[nu][mu][s] * gam[s] for s in IDX), zeros(4)) + comm(G[mu], gam[nu]))
    return Matrix.vstack(*out)


def frame_A(Fr, om):
    """A_{k i j} = chiE^mu_k omega_{mu i j} for hatted spatial k, i, j (dict)."""
    return {(k, i, j): sp.expand(sum(Fr.chiE[mu, k] * om[mu][i][j] for mu in IDX))
            for k in SPATIAL for i in SPATIAL for j in SPATIAL}


def epsA(Fr, om):
    A = frame_A(Fr, om)
    return sp.expand(sum(eps3(k, i, j) * A[(k, i, j)] for k in SPATIAL for i in SPATIAL for j in SPATIAL))


def epsC_lie(Fr):
    """eps^{kij} C_{ikj}, C_{ikj} = g(e_i, [e_k, e_j]) with the Lie bracket from the vierbein jet (no Christoffel symbols)."""
    def lie(k, j):
        return Matrix([sum(Fr.chiE[nu, k] * Fr.dchiE[nu][mu, j] - Fr.chiE[nu, j] * Fr.dchiE[nu][mu, k] for nu in IDX) for mu in IDX])
    tot = 0
    for k in SPATIAL:
        for i in SPATIAL:
            for j in SPATIAL:
                e = eps3(k, i, j)
                if e != 0:
                    tot += e * (Fr.chiE[:, i].T * Fr.g * lie(k, j))[0, 0]
    return sp.expand(tot)


def coframe_helicity(F0, dF_spatial):
    """H_cf = eps^{pmn} sum_a theta^a_p d_m theta^a_n with theta = F^{-1} (3x3), d_m = d/dy^m; dF_spatial[m-1] = d_m F."""
    th = F0.inv()
    dth = [-th * dF_spatial[mm] * th for mm in range(3)]
    tot = 0
    for p in range(3):
        for mm in range(3):
            for n in range(3):
                e = sp.LeviCivita(p, mm, n)
                if e != 0:
                    tot += e * sum(th[a, p] * dth[mm][a, n] for a in range(3))
    return sp.expand(tot)


def mixed_part_kernel(Fr, om):
    """sum_{mu,k} chiE^mu_k {gamma^k, Gamma^mix_mu}, Gamma^mix_mu = (omega_{mu0j}[g^0,g^j] + omega_{muj0}[g^j,g^0])/8."""
    tot = zeros(4)
    for mu in IDX:
        Gmix = sum(((om[mu][0][j] * comm(gamma[0], gamma[j]) + om[mu][j][0] * comm(gamma[j], gamma[0])) / 8 for j in SPATIAL), zeros(4))
        tot += sum((Fr.chiE[mu, k] * acomm(gamma[k], Gmix) for k in SPATIAL), zeros(4))
    return tot.applyfunc(sp.expand)


def spatial_part_kernel(Fr, om):
    tot = zeros(4)
    for mu in IDX:
        Gsp = sum((om[mu][i][j] * comm(gamma[i], gamma[j]) / 8 for i in SPATIAL for j in SPATIAL), zeros(4))
        tot += sum((Fr.chiE[mu, k] * acomm(gamma[k], Gsp) for k in SPATIAL), zeros(4))
    return tot.applyfunc(sp.expand)


def full_kernel(Fr, om, sign=+1, factor=Rational(1, 8)):
    """sum_{mu,k} chiE^mu_k {gamma^k, Gamma_mu}, Gamma_mu = sign*factor*omega_{mu IJ}[g^I,g^J]."""
    tot = zeros(4)
    for mu in IDX:
        G = sign * factor * sum((om[mu][I][J] * comm(gamma[I], gamma[J]) for I in IDX for J in IDX), zeros(4))
        tot += sum((Fr.chiE[mu, k] * acomm(gamma[k], G) for k in SPATIAL), zeros(4))
    return tot.applyfunc(sp.expand)


# ----------------------------------------------------------------------------- symbolic spinors (independent chi, chi^*)
u = Matrix(sp.symbols("u0:4"))                       # chi
v = Matrix(sp.symbols("v0:4"))                       # chi^* (chi^dagger = v^T)
du = [Matrix(sp.symbols(f"du{mu}_0:4")) for mu in IDX]   # d_mu chi
dv = [Matrix(sp.symbols(f"dv{mu}_0:4")) for mu in IDX]   # d_mu chi^*


def chibar():
    return v.T * g0


def D_chi(mu, G, A):
    return du[mu] + (iu / hbar) * q * A[mu] * u + G[mu] * u


def D_chibar(mu, G, A):
    return dv[mu].T * g0 - chibar() * ((iu / hbar) * q * A[mu] * I4 + G[mu])


def lr(Mat, mu, G, A):
    """chibar Mat D<->_mu chi = chibar Mat (D_mu chi) - (D_mu chibar) Mat chi   (Eqs. (DerSymmBEfore), (SymmDer), Sec. III A)."""
    return sp.expand((chibar() * Mat * D_chi(mu, G, A) - D_chibar(mu, G, A) * Mat * u)[0, 0])


def lr_plain(mu):
    """chi^dagger d<->_mu chi = chi^dagger (d_mu chi) - (d_mu chi^dagger) chi."""
    return sp.expand((v.T * du[mu] - dv[mu].T * u)[0, 0])


def foliation_coords(rng, T1):
    """Generic spatial coordinates at the point: rows d_mu y^i; returns (dy, tau, dx) with tau^mu, d_i x^mu from the inverse Jacobian."""
    Jco = Matrix.vstack(T1.T, (2 * eye(4) + rr_matrix(rng, 4, 4) / 5)[1:, :])
    Jvec = Jco.inv()
    dy = [Jco[i, :].T for i in SPATIAL]
    tau = Jvec[:, 0]
    dx = [Jvec[:, i] for i in SPATIAL]
    return Jco, Jvec, dy, tau, dx


def chiE_y(Fr, dy):
    """chiE^{i(y)}_J = chiE^mu_J d_mu y^i  as a 3x4 matrix [i-1, J]."""
    return Matrix(3, 4, lambda i, J: sp.expand(sum(Fr.chiE[mu, J] * dy[i][mu] for mu in IDX)))


def eps_E(Fr, dy, dx, G, A):
    """Eq. (EnergyAfterRed): chibar[-(i hbar c/2) chiE^{i(y)}_ihat gamma^ihat D<->^{(y)}_i + m c^2] chi,
    D<->^{(y)}_i = (d_i x^nu) D<->_nu."""
    Ey = chiE_y(Fr, dy)
    kin = 0
    for i in range(3):
        for a in SPATIAL:
            if Ey[i, a] != 0:
                kin += Ey[i, a] * sum(dx[i][nu] * lr(gamma[a], nu, G, A) for nu in IDX)
    return sp.expand(-(iu * hbar * c / 2) * kin + m * c**2 * (chibar() * u)[0, 0])

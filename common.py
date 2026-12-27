"""Shared primitives for the step-by-step sympy verification ledger of Main.tex.

Conventions (as stated in Main.tex, Sec. II):
  * mostly-minus Minkowski metric eta = diag(+1,-1,-1,-1)
  * Dirac representation of the constant gamma matrices gamma^I
  * world index mu, local Lorentz index I, both 0..3
  * vierbein E^mu_I (inverse), dual vierbein e_mu^I, with E^mu_I e_mu^J = delta_I^J
  * stored as sympy Matrices  E[mu, I]  and  e[mu, I]  (row = world index).
    Hence  e^T * E = 1  and  E = (e^{-1})^T.

Everything is exact (sympy Rational / symbolic), no floats.

The module-level switch OMEGA_SLOT selects the slot order of the spin connection:
  * "J" (the default, and the convention of the manuscript)
        omega_{mu IJ} = g_{nu lambda} E^lambda_I ( d_mu E^nu_J + Gamma^nu_{mu sigma} E^sigma_J ),
    used together with  Gamma_mu = + omega_{mu IJ} [gamma^I, gamma^J] / 8.
  * "I" puts the derivative on the first local slot instead; since omega is antisymmetric this is the
    same object with the opposite sign.  It is the asserted control: steps S02, S36 and S37, and many steps from
    S50 on, assert that this alternative FAILS the corresponding identities, which is what makes those checks
    discriminating.
Independently of the switch, S02, S36 and S37 hard-code the opposite sign of Gamma_mu as a control
and assert that it fails as well.
"""
import sys
import sympy as sp
from sympy import Matrix, Rational, eye, zeros, I as i_unit, sqrt, simplify, symbols

# ----------------------------------------------------------------------------- basics
eta = sp.diag(1, -1, -1, -1)
IDX = range(4)

sigma_x = Matrix([[0, 1], [1, 0]])
sigma_y = Matrix([[0, -i_unit], [i_unit, 0]])
sigma_z = Matrix([[1, 0], [0, -1]])
I2 = eye(2)
Z2 = zeros(2)


def block(a, b, c, d):
    return Matrix(sp.BlockMatrix([[a, b], [c, d]]))


# Dirac representation
gamma = [
    block(I2, Z2, Z2, -I2),
    block(Z2, sigma_x, -sigma_x, Z2),
    block(Z2, sigma_y, -sigma_y, Z2),
    block(Z2, sigma_z, -sigma_z, Z2),
]
gamma5 = i_unit * gamma[0] * gamma[1] * gamma[2] * gamma[3]
I4 = eye(4)


def acomm(A, B):
    return A * B + B * A


def comm(A, B):
    return A * B - B * A


def dagger(A):
    return A.conjugate().T


def sigma_gen(I, J):
    """Spinor generator [gamma^I, gamma^J]/8 as used in T = exp(lambda_IJ [g^I,g^J]/8)."""
    return comm(gamma[I], gamma[J]) / 8


def J_vec(I, J):
    """Standard vector generators of the Lorentz group, (J^{IJ})^K_L = eta^{IK} delta^J_L - eta^{JK} delta^I_L.
    Returned as a Matrix M with M[K, L] = (J^{IJ})^K_L  (first index up, second down)."""
    M = zeros(4)
    for K in IDX:
        for L in IDX:
            M[K, L] = eta[I, K] * (1 if J == L else 0) - eta[J, K] * (1 if I == L else 0)
    return M


# ----------------------------------------------------------------------------- vierbein helpers
def metric_from_e(e):
    """g_{mu nu} = e_mu^I e_nu^J eta_IJ  with e[mu, I]."""
    return e * eta * e.T


def inverse_vierbein(e):
    """E[mu, I] such that E^mu_I e_mu^J = delta_I^J, i.e. e^T E = 1  =>  E = (e^{-1})^T."""
    return (e.inv()).T


def gamma_world(E):
    """gamma^mu = E^mu_I gamma^I, list indexed by mu."""
    return [sum((E[mu, I] * gamma[I] for I in IDX), zeros(4)) for mu in IDX]


def christoffel(g, ginv, coords):
    """Gamma^nu_{mu sigma} = 1/2 g^{nu rho}(d_mu g_{rho sigma} + d_sigma g_{rho mu} - d_rho g_{mu sigma}).
    Returns nested list Gam[nu][mu][sigma]."""
    dg = [[[sp.diff(g[r, s], coords[m]) for s in IDX] for r in IDX] for m in IDX]  # dg[m][r][s] = d_m g_rs
    Gam = [[[0] * 4 for _ in IDX] for _ in IDX]
    for nu in IDX:
        for mu in IDX:
            for s in IDX:
                Gam[nu][mu][s] = sum(
                    ginv[nu, r] * (dg[mu][r][s] + dg[s][r][mu] - dg[r][mu][s]) for r in IDX
                ) / 2
    return Gam


# Slot convention of omega (Main.tex line 444):
#   omega_{mu IJ} = g_{nu lambda} E^lambda_I ( d_mu E^nu_J + Gamma^nu_{mu sigma} E^sigma_J )     derivative on the SECOND slot J
# The alternative order puts the derivative on the first slot I; since omega is antisymmetric the two differ by a sign.
OMEGA_SLOT = "J"      # "J" = manuscript convention; "I" = alternative slot order, the asserted control (see the module docstring)


def spin_connection_paper(E, g, Gam, coords, slot=None):
    """omega_{mu IJ} per Main.tex line 444 (see OMEGA_SLOT). Returns nested list om[mu][I][J]."""
    slot = slot or OMEGA_SLOT
    om = [[[0] * 4 for _ in IDX] for _ in IDX]
    for mu in IDX:
        for A in IDX:      # A = slot carrying the derivative
            nablaE = [sp.diff(E[nu, A], coords[mu]) + sum(Gam[nu][mu][s] * E[s, A] for s in IDX) for nu in IDX]
            for B in IDX:
                val = sum(g[nu, lam] * E[lam, B] * nablaE[nu] for nu in IDX for lam in IDX)
                if slot == "I":
                    om[mu][A][B] = val
                else:
                    om[mu][B][A] = val
    return om


def Gamma_spinor(om, sign=+1):
    """Gamma_mu = sign * omega_{mu IJ} [gamma^I, gamma^J]/8 ; list indexed by mu."""
    return [sign * sum((om[mu][I][J] * sigma_gen(I, J) for I in IDX for J in IDX), zeros(4)) for mu in IDX]


def is_zero(M):
    """Exact zero test for a Matrix/expression with rational (possibly complex) entries, or a list of them: expand, compare.
    An empty argument is an error, not a zero."""
    if isinstance(M, (list, tuple)):
        assert len(M) > 0, "zero test of an empty list"
        return all(is_zero(x) for x in M)
    if hasattr(M, "applyfunc"):
        assert M.rows * M.cols > 0, "zero test of an empty matrix"
        return M.applyfunc(sp.expand) == zeros(*M.shape)
    return sp.expand(M) == 0


def rsimp(z):
    """Robust zero-test simplifier: expand in exponentials (handles cosh/sinh/cos/sin identities), then simplify."""
    try:
        return sp.simplify(sp.expand(sp.together(z).rewrite(sp.exp)))
    except Exception:
        return sp.simplify(z)


# ----------------------------------------------------------------------------- reporting
class Ledger:
    def __init__(self, step, title):
        self.step, self.title = step, title
        self.fails = 0
        self.n = 0
        print(f"=== {step}: {title}")

    def check(self, label, expr_is_zero, simp=None):
        """expr_is_zero: sympy expression/Matrix that must simplify to zero, or a bool."""
        simp = simp or rsimp
        self.n += 1
        if isinstance(expr_is_zero, (bool, sp.logic.boolalg.BooleanAtom)):
            ok = bool(expr_is_zero)
        else:
            z = expr_is_zero
            if hasattr(z, "applyfunc"):
                assert z.rows * z.cols > 0, f"empty matrix passed to the check: {label}"
                z = z.applyfunc(simp)
                ok = z == zeros(*z.shape)
            else:
                ok = simp(z) == 0
        tag = "PASS" if ok else "FAIL"
        if not ok:
            self.fails += 1
        print(f"  [{tag}] {label}")
        return ok

    def note(self, text):
        print(f"  [NOTE] {text}")

    def finish(self):
        status = "OK" if self.fails == 0 else f"{self.fails} FAILED"
        print(f"--- {self.step}: {self.n} checks, {status}")
        sys.exit(0 if self.fails == 0 else 1)


# ----------------------------------------------------------------------------- test data (exact first-order jets)
# A "jet" of a field F at the test point is the pair (F0, dF) with F0 = F(x0) and dF[mu] = d_mu F(x0), exact rationals.
# All manuscript identities checked in this ledger involve at most first derivatives of the vierbein.

def rand_rational_matrix(seed, n=4, m=4, lo=-3, hi=3, den=(1, 2, 3)):
    import random
    rng = random.Random(seed)
    return Matrix(n, m, lambda i, j: Rational(rng.randint(lo, hi), rng.choice(den)))


class VierbeinJet:
    """Exact jet of a generic vierbein at a point: E0 = E(x0), dE[mu] = d_mu E(x0)  (E stored as E[mu, I]).
    Derived: e0, de, g0, dg, ginv0, Christoffel Gam[nu][mu][sigma], spin connection om[mu][I][J] (paper formula),
    gamma^mu, d_mu gamma^nu."""

    def __init__(self, E0, dE):
        self.E0, self.dE = E0, dE
        self.e0 = (E0.inv()).T                          # e^T E = 1
        # d(e^T) E + e^T dE = 0  =>  d(e^T) = -e^T dE e^T  =>  de = -e dE^T e
        self.de = [-self.e0 * dE[mu].T * self.e0 for mu in IDX]
        self.g0 = self.e0 * eta * self.e0.T
        self.dg = [self.de[mu] * eta * self.e0.T + self.e0 * eta * self.de[mu].T for mu in IDX]
        self.ginv0 = E0 * eta * E0.T
        self.Gam = [[[sum(self.ginv0[nu, r] * (self.dg[mu][r, s] + self.dg[s][r, mu] - self.dg[r][mu, s]) for r in IDX) / 2
                      for s in IDX] for mu in IDX] for nu in IDX]
        self.om = self.spin_connection(E0, dE)
        self.gam = gamma_world(E0)
        self.dgam = [[sum((dE[mu][nu, I] * gamma[I] for I in IDX), zeros(4)) for nu in IDX] for mu in IDX]  # dgam[mu][nu] = d_mu gamma^nu

    def spin_connection(self, E0, dE, slot=None):
        """omega_{mu IJ} per Main.tex line 444 (see OMEGA_SLOT) for a vierbein jet (E0, dE) on THIS metric
        (used for the LLT-transformed and boosted vierbeins, which share g and Gamma)."""
        slot = slot or OMEGA_SLOT
        om = [[[0] * 4 for _ in IDX] for _ in IDX]
        for mu in IDX:
            for A in IDX:
                nab = [dE[mu][nu, A] + sum(self.Gam[nu][mu][s] * E0[s, A] for s in IDX) for nu in IDX]
                for B in IDX:
                    val = sp.expand(sum(self.g0[nu, lam] * E0[lam, B] * nab[nu] for nu in IDX for lam in IDX))
                    if slot == "I":
                        om[mu][A][B] = val
                    else:
                        om[mu][B][A] = val
        return om


def test_jet(seed=1, scale=Rational(1, 3)):
    E0 = eye(4) + rand_rational_matrix(seed, den=(4, 5, 6)) * scale
    dE = [rand_rational_matrix(seed * 10 + mu, den=(3, 5, 7)) / 4 for mu in IDX]
    return VierbeinJet(E0, dE)


# ----------------------------------------------------------------------------- hyperboloid points for E^(n)_I
def hyperboloid_point(E0=Rational(17, 8), direction=(Rational(3, 5), Rational(4, 5), 0)):
    """Rational point E^(n)_I on the unit hyperboloid: E0^2 - |E_vec|^2 = 1, spatial part along a rational unit vector.
    Default: E0 = cosh(2 ln 2) = 17/8, |E_vec| = 15/8, giving rational C^pm_I."""
    Emag = sqrt(E0**2 - 1)
    assert sum(d**2 for d in direction) == 1
    return Matrix([E0, *[Emag * d for d in direction]])


def K_matrix(En, branch=+1):
    """Matrix part C^pm_I gamma^0 gamma^I of K (Main.tex line 645-648) for a hyperboloid point En = E^(n)_I."""
    E0 = En[0]
    Emag = sqrt(sum(En[i]**2 for i in (1, 2, 3)))
    C0 = sqrt((E0 + branch) / 2)
    Ci = [-sqrt((E0 - branch) / 2) * En[i] / Emag for i in (1, 2, 3)]
    C = [C0, *Ci]
    return sum((C[I] * gamma[0] * gamma[I] for I in IDX), zeros(4)), C


def hyperboloid_symbolic(direction=(Rational(3, 5), Rational(4, 5), 0)):
    """Symbolic hyperboloid point parametrized by s = sinh(theta/2) > 0, c = cosh(theta/2) = sqrt(1+s^2):
    E0 = cosh(theta) = 1 + 2 s^2,  E_i = -sinh(theta) u_i = -2 s c u_i.  Returns (En, s, c)."""
    s = symbols("s", positive=True)
    c = sqrt(1 + s**2)
    En = Matrix([1 + 2 * s**2, *[-2 * s * c * d for d in direction]])
    return En, s, c

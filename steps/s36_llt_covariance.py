"""S36 -- LLT covariance of the Dirac operator as stated in Sec. II A (lines 450-452), tested on exact jets.

Statement: with psi' = T psi, T = exp(lambda_IJ(x)[g^I,g^J]/8), E'^mu_I = Lambda_J^I E^mu_J,
            gamma'^mu D'_mu psi' = T gamma^mu D_mu psi,   D_mu = d_mu + Gamma_mu,   Gamma_mu = s * omega_{mu IJ}[g^I,g^J]/8 (paper: s = +1),
            omega'_{mu IJ} computed from E' by the SAME formula (line 444: derivative on slot J).
The transformed vierbein is taken as forced by gamma'^mu = E'^mu_I gamma^I = T gamma^mu T^{-1} (so the test is independent of the
J^{IJ} sign convention); S01 showed this coincides with the printed law E' = Lambda_J^I E for the standard J^{IJ}.
Cases (all exact): (i) finite pure boost lambda_01(x) with rational jet, (ii) finite pure rotation lambda_12(x), (iii) infinitesimal
generic lambda_IJ(x) (all six generators, first order in eps), each on a generic curved background vierbein jet.
Also: the naive Leibniz form  Gamma'_mu = T Gamma_mu T^{-1} - (d_mu T) T^{-1}  is compared with the omega' formula for both signs s.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *

L = Ledger("S36", "LLT covariance of gamma^mu D_mu (Sec. II A), exact jets")
eps = symbols("eps")

def trunc1(z):
    """Truncate a polynomial in eps to first order (infinitesimal-LLT case)."""
    z = sp.expand(z)
    return z.subs(eps, 0) + eps * sp.diff(z, eps).subs(eps, 0)

def intertwiner_jet(T0, dT, T0inv, tr=lambda z: sp.expand(z)):
    """M[J,I], dM[mu][J,I] with T gamma^J T^-1 = M[J,I] gamma^I."""
    M = zeros(4); dM = [zeros(4) for _ in IDX]
    for J in IDX:
        A = (T0 * gamma[J] * T0inv).applyfunc(tr)
        dA = [(dT[mu] * gamma[J] * T0inv - T0 * gamma[J] * T0inv * dT[mu] * T0inv).applyfunc(tr) for mu in IDX]
        for I in IDX:
            M[J, I] = tr((A * eta[I, I] * gamma[I]).trace() / 4)
            for mu in IDX:
                dM[mu][J, I] = tr((dA[mu] * eta[I, I] * gamma[I]).trace() / 4)
        assert is_zero((A - sum((M[J, I] * gamma[I] for I in IDX), zeros(4))).applyfunc(tr))
    return M, dM

def covariance_residuals(V, T0, dT, order=None):
    """Return dict sign -> residual matrix of gamma'^mu D'_mu (T psi) - T gamma^mu D_mu psi at the point (psi, dpsi symbolic)."""
    tr = trunc1 if order is not None else (lambda z: sp.expand(z))
    T0inv = (I4 - (T0 - I4)) if order is not None else T0.inv()      # infinitesimal: (1 + eps S)^-1 = 1 - eps S + O(eps^2)
    M, dM = intertwiner_jet(T0, dT, T0inv, tr)
    E1 = V.E0 * M                                        # E'[mu, I] = E[mu, J] M[J, I]
    dE1 = [V.dE[mu] * M + V.E0 * dM[mu] for mu in IDX]
    assert is_zero((E1 * eta * E1.T - V.ginv0).applyfunc(tr)), "metric must be LLT invariant"
    om1 = V.spin_connection(E1, dE1)                     # same g, Gamma (metric invariant)
    gam1 = gamma_world(E1)
    psi = Matrix(symbols("p0:4")); dpsi = [Matrix(symbols(f"d{m}p0:4")) for m in IDX]
    res = {}
    for sgn in (+1, -1):
        G0 = Gamma_spinor(V.om, sgn); G1 = Gamma_spinor(om1, sgn)
        lhs = sum((gam1[m] * (dT[m] * psi + T0 * dpsi[m] + G1[m] * T0 * psi) for m in IDX), zeros(4, 1))
        rhs = T0 * sum((V.gam[m] * (dpsi[m] + G0[m] * psi) for m in IDX), zeros(4, 1))
        r = (lhs - rhs).applyfunc(sp.expand)
        if order is not None:
            r = r.applyfunc(lambda z: sp.expand(sp.diff(z, eps).subs(eps, 0)))   # O(eps) coefficient
        res[sgn] = r
        # Leibniz form of the transformed connection
        leib = [(T0 * G0[m] * T0inv - dT[m] * T0inv).applyfunc(tr) for m in IDX]
        d = Matrix.vstack(*[(G1[m] - leib[m]) for m in IDX]).applyfunc(sp.expand)
        if order is not None:
            d = d.applyfunc(lambda z: sp.expand(sp.diff(z, eps).subs(eps, 0)))
        res[("leibniz", sgn)] = d
    return res

V = test_jet(1)
cases = {}
# (i) finite boost lambda_01: T = cosh(l/2) + sinh(l/2) g^0 g^1, l0 = 2 ln 2 -> cosh(l0/2) = 5/4, sinh = 3/4 ; dl rational
c, s = Rational(5, 4), Rational(3, 4)
dl = [Rational(1, 3), Rational(-2, 5), Rational(1, 7), Rational(2, 3)]
G01 = gamma[0] * gamma[1]
cases["finite boost lambda_01(x)"] = (c * I4 + s * G01, [dl[m] / 2 * (s * I4 + c * G01) for m in IDX], None)
# (ii) finite rotation lambda_12: T = exp(l [g^1,g^2]/4) = cos(l/2) + sin(l/2) g^1 g^2 ; choose cos = 3/5, sin = 4/5
G12 = gamma[1] * gamma[2]
assert is_zero(G12 * G12 + I4)
cs, sn = Rational(3, 5), Rational(4, 5)
cases["finite rotation lambda_12(x)"] = (cs * I4 + sn * G12, [dl[m] / 2 * (-sn * I4 + cs * G12) for m in IDX], None)
# (iii) infinitesimal generic: T = 1 + eps * Sigma(x), Sigma = lambda_IJ [g,g]/8 with lambda_IJ(x0) = 0 + ..., all six generators
lam0 = rand_rational_matrix(21); lam0 = lam0 - lam0.T
dlam = [rand_rational_matrix(31 + m) for m in IDX]; dlam = [d - d.T for d in dlam]
Sig0 = sum((lam0[I, J] * sigma_gen(I, J) for I in IDX for J in IDX), zeros(4))
dSig = [sum((dlam[m][I, J] * sigma_gen(I, J) for I in IDX for J in IDX), zeros(4)) for m in IDX]
cases["infinitesimal generic lambda_IJ(x), O(eps)"] = (I4 + eps * Sig0, [eps * dSig[m] for m in IDX], 1)

for name, (T0, dT, order) in cases.items():
    res = covariance_residuals(V, T0, dT, order)
    for sgn in (+1, -1):
        tag = "paper sign +" if sgn > 0 else "opposite sign -"
        ok = res[sgn] == zeros(4, 1)
        okL = res[("leibniz", sgn)] == zeros(16, 4)
        if sgn > 0:
            L.check(f"[{name}] covariance gamma'^mu D'_mu (T psi) = T gamma^mu D_mu psi with Gamma = +omega[g,g]/8 (manuscript omega)", ok)
            L.check(f"[{name}] Gamma'_mu (from omega' of E') = T Gamma_mu T^-1 - (dT) T^-1 with Gamma = +omega/8 (manuscript omega)", okL)
        else:
            L.check(f"[{name}] control: with Gamma = -omega[g,g]/8 (= alternative slot-I omega) covariance and Leibniz form both FAIL", (not ok) and (not okL))
L.finish()

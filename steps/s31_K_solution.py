"""S31 -- Explicit solution K = (-g)^{-1/4} sqrt(N) C^pm_I gamma^0 gamma^I (lines 645-652) and its uniqueness within the Clifford span.

  (a) K^pm is Hermitian
  (b) (K^pm)^{-2} = sqrt(-g) gamma^0 gamma_t   for both branches
  (c) C^pm_I C^pm_J eta^IJ = +-1
  (d) uniqueness: the ansatz K = (-g)^{-1/4} sqrt(N) (a 1 + b X/|E|), X = E_i gamma^0 gamma^i (Clifford structures built from K^{-2}),
      inserted in K^2 = (K^{-2})^{-1} = N(E0 - X)/sqrt(-g) gives a^2 + b^2 = E0, 2ab = -|E|; sympy solve returns exactly four real solutions
      = {+-K^+, +-K^-}; the two with global minus sign are the footnote's trivial copies.
  (e) sqrt(-g) psibar gamma_t psi = chibar gamma^0 chi = chi^dagger chi  <=>  sqrt(-g) K gamma^0 gamma_t K = 1   (both branches)
  (f) rest-energy term: sqrt(-g) psibar psi = chi^dagger K gamma^0 K chi sqrt(-g);  K^+ gamma^0 K^+ = (N/sqrt(-g)) gamma^0  (=> N m c^2 chibar chi),
      K^- gamma^0 K^- = -(N/sqrt(-g)) gamma^0  (minus branch reverses the sign of the rest-energy term, line 669)
  (g) continuous limit |E| = 0: E0 = 1 and K^+ = (-g)^{-1/4} sqrt(N) 1 (no gamma matrices), lines 730-732
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *

L = Ledger("S31", "Explicit K, both branches, uniqueness in the Clifford span, rest-energy sign")
sg, N = symbols("sqrtmg N", positive=True)
for label, En in (("17/8 point", hyperboloid_point()), ("5/4 point generic dir", hyperboloid_point(Rational(5, 4), (Rational(2, 7), Rational(3, 7), Rational(6, 7))))):
    gamma_t = sum((En[I] * gamma[I] for I in IDX), zeros(4)) / N
    Kinv2_target = sg * gamma[0] * gamma_t
    for branch in (+1, -1):
        Kmat, C = K_matrix(En, branch)
        K = sg**Rational(-1, 2) * sqrt(N) * Kmat
        L.check(f"[{label}] K^{'+' if branch>0 else '-'} Hermitian", (K - dagger(K)).applyfunc(sp.simplify))
        L.check(f"[{label}] (K^{'+' if branch>0 else '-'})^-2 = sqrt(-g) gamma^0 gamma_t", (K.inv() * K.inv() - Kinv2_target).applyfunc(sp.simplify))
        L.check(f"[{label}] C^{'+' if branch>0 else '-'}_I C_J eta^IJ = {branch}", sp.simplify(sum(C[I] * C[J] * eta[I, J] for I in IDX for J in IDX) - branch))
        L.check(f"[{label}] sqrt(-g) K gamma^0 gamma_t K = 1  (<=> sqrt(-g) psibar gamma_t psi = chibar gamma^0 chi, branch {branch})", (K * gamma[0] * sg * gamma_t * K - I4).applyfunc(sp.simplify))
        L.check(f"[{label}] K gamma^0 K = ({branch}) N/sqrt(-g) gamma^0  (rest-energy sign, branch {branch})", (K * gamma[0] * K - branch * N / sg * gamma[0]).applyfunc(sp.simplify))
    # (d) uniqueness
    a, b = symbols("a b", real=True)
    E0 = En[0]; Emag = sqrt(sum(En[i]**2 for i in (1, 2, 3)))
    X = sum((En[i] * gamma[0] * gamma[i] for i in (1, 2, 3)), zeros(4))
    Kans = a * I4 + b * X / Emag                                  # times (-g)^{-1/4} sqrt(N)
    eq = (Kans * Kans - (E0 * I4 - X)).applyfunc(sp.expand)      # K^2 (-g)^{1/2}/N = N... : K^2 = N/sqrt(-g) (E0 - X)
    eqs = list({e for e in eq if e != 0})
    sols = sp.solve(eqs, [a, b], dict=True)
    Cp = K_matrix(En, +1)[1]; Cm = K_matrix(En, -1)[1]
    expected = {(Cp[0], -sqrt((E0 - 1) / 2)), (-Cp[0], sqrt((E0 - 1) / 2)), (Cm[0], -sqrt((E0 + 1) / 2)), (-Cm[0], sqrt((E0 + 1) / 2))}
    same = lambda s_, e_: sp.simplify(s_[a] - e_[0]) == 0 and sp.simplify(s_[b] - e_[1]) == 0
    L.check(f"[{label}] Clifford-span ansatz has exactly 4 real solutions = {{+-K^+, +-K^-}}",
            len(sols) == 4 and len(expected) == 4 and all(sum(same(s_, e_) for s_ in sols) == 1 for e_ in expected))
# (g) continuous limit
th = symbols("theta", nonnegative=True)
En_th = Matrix([sp.cosh(th), -sp.sinh(th), 0, 0])
Kmat, C = K_matrix(En_th, +1)
L.check("|E| -> 0: C^+_0 -> 1 and C^+_i -> 0 (K^+ -> (-g)^{-1/4} sqrt(N) 1)", Matrix([sp.limit(C[0], th, 0) - 1, sp.limit(C[1], th, 0)]))
L.finish()

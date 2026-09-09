"""S30 -- Defining equation of the redefinition and properties of K^{-2} (Sec. III, lines 634-641).

  (a) Requirement sqrt(-g) psibar gamma_t psi = chibar gamma^0 chi with psi = K chi, psi^dagger = chi^dagger K, K Hermitian
      <=>  sqrt(-g) K gamma^0 gamma_t K = gamma^0  <=>  (if K commutes with gamma^0 gamma_t)  K^{-2} = sqrt(-g) gamma^0 gamma_t.
      Checked: the printed K^{-2} = sqrt(-g) gamma^0 gamma_t solves  K gamma^0 (sqrt(-g) gamma_t) K = gamma^0  for the K of S31 (there).
  (b) det K^{-2} = (-g)^2 / N^4
  (c) K^{-2} is Hermitian
  (d) K^{-2} positive definite iff E^(n)_0 > 0 (eigenvalues sqrt(-g)(E0 +- |E|)/N, with E0^2 - |E|^2 = 1)
  (e) gamma^0 gamma_t = (E0 + E_i gamma^0 gamma^i)/N ; its inverse is N (E0 - E_i gamma^0 gamma^i)
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *

L = Ledger("S30", "K^{-2} = sqrt(-g) gamma^0 gamma_t: determinant, Hermiticity, positivity")
sg, N = symbols("sqrtmg N", positive=True)
th = symbols("theta", positive=True)
for label, En in (("rational point 17/8", hyperboloid_point()),
                  ("rational point, generic direction", hyperboloid_point(Rational(5, 4), (Rational(2, 7), Rational(3, 7), Rational(6, 7)))),
                  ("symbolic cosh/sinh", Matrix([sp.cosh(th), -sp.sinh(th) * Rational(3, 5), -sp.sinh(th) * Rational(4, 5), 0]))):
    gamma_t = sum((En[I] * gamma[I] for I in IDX), zeros(4)) / N
    Kinv2 = sg * gamma[0] * gamma_t
    L.check(f"[{label}] E^(n)_I E^(n)_J eta^IJ = 1", (En.T * eta * En)[0, 0] - 1)
    L.check(f"[{label}] det K^{{-2}} = (-g)^2 / N^4", Kinv2.det() - sg**4 / N**4)
    L.check(f"[{label}] K^{{-2}} Hermitian", Kinv2 - dagger(Kinv2))
    ev = list(Kinv2.eigenvals().items())
    L.note(f"[{label}] eigenvalues of K^-2: {[sp.simplify(e) for e, mult in ev]}")
    L.check(f"[{label}] positive definite (E^(n)_0 > 0)", all(sp.simplify(e / (sg / N)).is_positive for e, _ in ev))
    X = sum((En[i] * gamma[0] * gamma[i] for i in (1, 2, 3)), zeros(4))
    L.check(f"[{label}] gamma^0 gamma_t = (E0 + E_i gamma^0 gamma^i)/N", gamma[0] * gamma_t - (En[0] * I4 + X) / N)
    L.check(f"[{label}] (gamma^0 gamma_t)^{{-1}} = N (E0 - E_i gamma^0 gamma^i)", (gamma[0] * gamma_t) * (N * (En[0] * I4 - X)) - I4)
L.finish()

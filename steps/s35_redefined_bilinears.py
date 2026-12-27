"""S35 -- Effect of the full redefinition psi = (-g)^{-1/4} sqrt(N) T^{-1} chi on the bilinears (lines 693-697, 754-771, 658).

  (a) psibar = chibar (-g)^{-1/4} sqrt(N) T   (uses gamma^0 (T^{-1})^dagger gamma^0 = T)
  (b) sqrt(-g) psibar gamma_t psi = chibar gamma^0 chi              (matrix identity sqrt(-g) K gamma^0 gamma_t K = 1, cf. S31)
  (c) sqrt(-g) psibar psi = N chibar chi                              (rest energy N m c^2)
  (d) anticommutator: chi = K^{-1} psi, chibar = psibar gamma^0 K^{-1} gamma^0  =>  {chi, chibar} = K^{-1} (N^2 gamma_t/sqrt(-g)) gamma^0 K^{-1} gamma^0 = gamma^0
  (e) canonical momentum pi_chi = (i hbar/2) chibar gamma^0 follows from (b) with the temporal derivative (kinetic term chibar gamma^0 d_t chi)
  (f) rescaling psi = f(x) chi with real scalar f: the symmetrized derivative kills d f:  f^2 [ chibar gamma^mu d chi - (d chibar) gamma^mu chi ]
  (g) the T part: psibar gamma^mu D_mu psi - (D_mu psibar) gamma^mu psi  with psi = T^{-1} chi  equals
      chibar gamma_chi^mu (d_mu + Gamma^chi_mu) chi - (d_mu chibar - chibar Gamma^chi_mu) gamma_chi^mu chi   with
      Gamma^chi_mu = T Gamma_mu T^{-1} + T d_mu(T^{-1})   -- checked as an algebraic identity with symbolic dT, Gamma, gamma^mu, spinors
      and a generic rational T
  (h) diffeomorphism weight: sqrt(-g~) = |det|^{-1} sqrt(-g), N~ = N, T~ = T  =>  K~^{-1} = |det|^{-1/2} K^{-1}, i.e. chi~ = |det|^{-1/2} chi;
      vierbein and d_mu(ct) transformed with a generic Jacobian, K^{-1} computed anew
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *

L = Ledger("S35", "Redefined bilinears: Born rule, rest energy, anticommutator, derivative bookkeeping")
sg, N, hbar = symbols("sqrtmg N hbar", positive=True)
for label, En in (("17/8 point", hyperboloid_point()), ("5/4 generic dir", hyperboloid_point(Rational(5, 4), (Rational(2, 7), Rational(3, 7), Rational(6, 7))))):
    Tinv, C = K_matrix(En, +1)
    T = Tinv.inv()
    K = sg**Rational(-1, 2) * sqrt(N) * Tinv
    gamma_t = sum((En[I] * gamma[I] for I in IDX), zeros(4)) / N
    L.check(f"[{label}] gamma^0 (T^-1)^dagger gamma^0 = T  (=> psibar = chibar (-g)^-1/4 sqrt(N) T)", gamma[0] * dagger(Tinv) * gamma[0] - T)
    L.check(f"[{label}] sqrt(-g) K gamma^0 gamma_t K = 1  (sqrt(-g) psibar gamma_t psi = chibar gamma^0 chi)", (sg * K * gamma[0] * gamma_t * K - I4).applyfunc(sp.simplify))
    L.check(f"[{label}] sqrt(-g) K gamma^0 K = N gamma^0  (sqrt(-g) psibar psi = N chibar chi)", (sg * K * gamma[0] * K - N * gamma[0]).applyfunc(sp.simplify))
    Kinv = K.inv()
    L.check(f"[{label}] K^-1 (N^2 gamma_t/sqrt(-g)) gamma^0 K^-1 gamma^0 = gamma^0  ({{chi, chibar}} = gamma^0)", (Kinv * (N**2 * gamma_t / sg) * gamma[0] * Kinv * gamma[0] - gamma[0]).applyfunc(sp.simplify))
    # y coordinates: density sqrt(-g^(y)) = N sqrt(-h); K_y = (N sqrt(-h))^{-1/2} sqrt(N) T^{-1}; kernel N gamma_t/sqrt(-h) (footnote line 623)
    sh = symbols("sqrtmh", positive=True)
    Ky = (N * sh)**Rational(-1, 2) * sqrt(N) * Tinv
    Kyinv = Ky.inv()
    L.check(f"[{label}] y-coordinate footnote: K_y^-1 (N gamma_t/sqrt(-h)) gamma^0 K_y^-1 gamma^0 = gamma^0  ({{chi, chibar}} = gamma^0 delta^3)", (Kyinv * (N * gamma_t / sh) * gamma[0] * Kyinv * gamma[0] - gamma[0]).applyfunc(sp.simplify))
# (f) rescaling
f = sp.Function("f", real=True)
x = symbols("x", real=True)
chi = Matrix([sp.Function(f"c{a}")(x) for a in range(4)]); chibar = Matrix([sp.Function(f"cb{a}")(x) for a in range(4)]).T
G = Matrix(4, 4, lambda i, j: symbols(f"g{i}{j}"))
psi = f(x) * chi; psibar = f(x) * chibar
lhs = (psibar * G * sp.diff(psi, x) - sp.diff(psibar, x) * G * psi)[0, 0]
rhs = f(x)**2 * (chibar * G * sp.diff(chi, x) - sp.diff(chibar, x) * G * chi)[0, 0]
L.check("rescaling psi = f chi: symmetrized derivative gives f^2 (chibar g dchi - dchibar g chi), no df terms", sp.expand(lhs - rhs))
# (g) T part, purely algebraic: T is a generic rational matrix, everything else (dT, Gamma, gamma^mu, spinors) is symbolic
import random
rng = random.Random(7)
Tm = Matrix(4, 4, lambda i, j: Rational(rng.randint(-3, 3), rng.choice((1, 2, 3)))) + 2 * eye(4)
dT = Matrix(4, 4, lambda i, j: symbols(f"dT{i}{j}"))
Gm = Matrix(4, 4, lambda i, j: symbols(f"G{i}{j}")); gm = Matrix(4, 4, lambda i, j: symbols(f"gm{i}{j}"))
ch = Matrix(symbols("c0:4")); dch = Matrix(symbols("dc0:4")); chb = Matrix(symbols("b0:4")).T; dchb = Matrix(symbols("db0:4")).T
S = Tm.inv()
dS = -S * dT * S                      # d(T^-1) = -T^-1 dT T^-1
psi_s = S * ch; dpsi = dS * ch + S * dch
psib_s = chb * Tm; dpsib = dchb * Tm + chb * dT
lhs = (psib_s * gm * (dpsi + Gm * psi_s) - (dpsib - psib_s * Gm) * gm * psi_s)[0, 0]
gam_chi = Tm * gm * S
Gchi = Tm * Gm * S + Tm * dS
rhs = (chb * gam_chi * (dch + Gchi * ch) - (dchb - chb * Gchi) * gam_chi * ch)[0, 0]
L.check("psi = T^-1 chi: kinetic bilinear = chibar gamma_chi (d + Gamma^chi) chi - (d chibar - chibar Gamma^chi) gamma_chi chi with Gamma^chi = T Gamma T^-1 + T d(T^-1)",
        sp.expand(lhs - rhs) == 0)
rhs_c = (chb * gam_chi * (dch + (Gchi - 2 * Tm * dS) * ch) - (dchb - chb * (Gchi - 2 * Tm * dS)) * gam_chi * ch)[0, 0]
L.check("control: the inhomogeneous term with the opposite sign, T Gamma T^-1 - T d(T^-1), FAILS", sp.expand(lhs - rhs_c) != 0)
# (h) diffeo weight: chi = K^{-1} psi with K^{-1} = (-g)^{1/4} N^{-1/2} T and psi a scalar.  The vierbein and d_mu(ct) are transformed with a
#     generic Jacobian, and N, E^(n), sqrt(-g) and K^{-1} are computed anew from the transformed quantities.
#     d_mu(ct) = e_mu^I E^(n)_I/N is chosen such that N = 3/2 and E^(n) are rational; only sqrt(sqrt(-g)/N) remains irrational.
V = test_jet(5)
dct = V.E0.inv().T * hyperboloid_point() / Rational(3, 2)
Jac = eye(4) * 2 + rand_rational_matrix(77, den=(3, 5, 7))                                 # d x~^mu/d x^nu


def redefinition(E, dt_lo):
    """N^-2, E^(n)_I/N, sqrt(-g) (all rational) and K^{-1} for the vierbein E^mu_I and the foliation gradient d_mu(ct)."""
    N2inv = (dt_lo.T * E * eta * E.T * dt_lo)[0, 0]
    EnN = E.T * dt_lo                                                                      # E^(n)_I/N = E^mu_I d_mu(ct)
    sgm = 1 / sp.Abs(E.det())
    Nl = 1 / sqrt(N2inv)
    return N2inv, EnN, sgm, sqrt(sgm / Nl) * K_matrix(Nl * EnN, +1)[0].inv()


N2i, En1, sg1, Kinv1 = redefinition(V.E0, dct)
N2t, En2, sg2, Kinv2 = redefinition(Jac * V.E0, Jac.inv().T * dct)
absJ = sp.Abs(Jac.det())
L.check("data: timelike future-directed d_mu(ct), |det(dx~/dx)| not 0 or 1", bool(N2i > 0 and En1[0] > 0 and absJ not in (0, 1)))
L.check("generic Jacobian: N and E^(n)_I (hence T) are unchanged, sqrt(-g~) = |det(dx~/dx)|^{-1} sqrt(-g)", Matrix([N2t - N2i, *(En2 - En1), sg2 - sg1 / absJ]))
L.check("chi~ = |det(dx~/dx)|^{-1/2} chi (line 658): K~^{-1} = |det|^{-1/2} K^{-1}", (Kinv2 - Kinv1 / sqrt(absJ)).applyfunc(sp.simplify))
L.check("control: chi is neither a scalar nor a full density (K~^{-1} differs from K^{-1} and from |det|^{-1} K^{-1})",
        all(sp.simplify((Kinv2 - w * Kinv1)[0, 0]) != 0 for w in (1, 1 / absJ)))
L.finish()

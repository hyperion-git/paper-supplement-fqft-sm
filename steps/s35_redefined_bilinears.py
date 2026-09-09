"""S35 -- Effect of the full redefinition psi = (-g)^{-1/4} sqrt(N) T^{-1} chi on the bilinears (lines 693-697, 754-771, 658).

  (a) psibar = chibar (-g)^{-1/4} sqrt(N) T   (uses gamma^0 (T^{-1})^dagger gamma^0 = T)
  (b) sqrt(-g) psibar gamma_t psi = chibar gamma^0 chi              (matrix identity sqrt(-g) K gamma^0 gamma_t K = 1, cf. S31)
  (c) sqrt(-g) psibar psi = N chibar chi                              (rest energy N m c^2)
  (d) anticommutator: chi = K^{-1} psi, chibar = psibar gamma^0 K^{-1} gamma^0  =>  {chi, chibar} = K^{-1} (N^2 gamma_t/sqrt(-g)) gamma^0 K^{-1} gamma^0 = gamma^0
  (e) canonical momentum pi_chi = (i hbar/2) chibar gamma^0 follows from (b) with the temporal derivative (kinetic term chibar gamma^0 d_t chi)
  (f) rescaling psi = f(x) chi with real scalar f: the symmetrized derivative kills d f:  f^2 [ chibar gamma^mu d chi - (d chibar) gamma^mu chi ]
  (g) the T part: psibar gamma^mu D_mu psi - (D_mu psibar) gamma^mu psi  with psi = T^{-1} chi  equals
      chibar gamma_chi^mu (d_mu + Gamma^chi_mu) chi - (d_mu chibar - chibar Gamma^chi_mu) gamma_chi^mu chi   with
      Gamma^chi_mu = T Gamma_mu T^{-1} + T d_mu(T^{-1})   -- checked as an algebraic identity with symbolic T, dT, Gamma, spinors
  (h) diffeomorphism weight: chi = K^{-1} psi ~ (-g)^{1/4} psi, sqrt(-g~) = |det|^{-1} sqrt(-g), N~ = N  =>  chi~ = |det|^{-1/2} chi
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
# (g) T part, purely algebraic with symbolic matrices
Tm = Matrix(4, 4, lambda i, j: symbols(f"T{i}{j}")); dT = Matrix(4, 4, lambda i, j: symbols(f"dT{i}{j}"))
Gm = Matrix(4, 4, lambda i, j: symbols(f"G{i}{j}")); gm = Matrix(4, 4, lambda i, j: symbols(f"gm{i}{j}"))
ch = Matrix(symbols("c0:4")); dch = Matrix(symbols("dc0:4")); chb = Matrix(symbols("b0:4")).T; dchb = Matrix(symbols("db0:4")).T
Tinv_s = sp.MatrixSymbol("Ti", 4, 4)  # avoid explicit inverse: use identity d(T^-1) = -T^-1 dT T^-1 symbolically
# Work with T^-1 =: S as independent symbolic matrix and impose T S = 1 only through the identity d(S) = -S dT S.
S = Matrix(4, 4, lambda i, j: symbols(f"S{i}{j}"))
dS = -S * dT * S
psi_s = S * ch; dpsi = dS * ch + S * dch
psib_s = chb * Tm; dpsib = dchb * Tm + chb * dT
lhs = (psib_s * gm * (dpsi + Gm * psi_s) - (dpsib - psib_s * Gm) * gm * psi_s)[0, 0]
gam_chi = Tm * gm * S
Gchi = Tm * Gm * S + Tm * dS
rhs = (chb * gam_chi * (dch + Gchi * ch) - (dchb - chb * Gchi) * gam_chi * ch)[0, 0]
diff = sp.expand(lhs - rhs)
# impose T S = 1: substitute products via the relation (T S)_{ij} = delta_{ij} — do it by evaluating on a random exact instance
import random
rng = random.Random(7)
Tnum = Matrix(4, 4, lambda i, j: Rational(rng.randint(-3, 3), rng.choice((1, 2, 3)))) + 2 * eye(4)
sub = {Tm[i, j]: Tnum[i, j] for i in IDX for j in IDX}
sub.update({S[i, j]: Tnum.inv()[i, j] for i in IDX for j in IDX})
L.check("psi = T^-1 chi: kinetic bilinear = chibar gamma_chi (d + Gamma^chi) chi - (d chibar - chibar Gamma^chi) gamma_chi chi with Gamma^chi = T Gamma T^-1 + T d(T^-1)",
        sp.expand(diff.subs(sub)))
# (h) diffeo weight: chi = K^{-1} psi with K^{-1} = (-g)^{1/4} N^{-1/2} T; under x -> x~: psi scalar, T scalar (LLT matrix), N scalar,
#     sqrt(-g~) = |det(dx~/dx)|^{-1} sqrt(-g) (line 459).  Compute chi~/chi from K^{-1} directly.
Jdet = symbols("J", positive=True)   # |det d x~/d x|
Kinv_x = sg**Rational(1, 2) * N**Rational(-1, 2) * T
Kinv_xt = (sg / Jdet)**Rational(1, 2) * N**Rational(-1, 2) * T
ratio = sp.simplify(Kinv_xt[0, 0] / Kinv_x[0, 0])
L.check("chi~ = |det(dx~/dx)|^{-1/2} chi (line 658), from K^-1 and the density law of sqrt(-g)", sp.simplify(ratio - Jdet**Rational(-1, 2)))
L.check("control: chi is not a scalar (ratio != 1) and not a full density (ratio != |det|^-1)", ratio != 1 and sp.simplify(ratio - 1 / Jdet) != 0)
L.finish()

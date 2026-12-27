"""S22 -- Graded canonical brackets and the Dirac bracket (Sec. II C 3).

Printed statements:
  * symmetric graded Poisson bracket  {psi_a, pi_psi,b}_P = +delta_ab delta_sigma;
  * with the opposite Grassmann-derivative convention for pi_psibar:  {psibar_a, pi_psibar,b}_P = -delta_ab delta_sigma;
    all other fundamental brackets vanish;
  * second-class constraints  phi_1 = pi_psi - (i hbar/2) sqrt(-g) psibar gamma_t,   phi_2 = pi_psibar + (i hbar/2) sqrt(-g) gamma_t psi;
  * Dirac bracket  {psi_a, psibar_b}_D = N^2 gamma_t,ab / (i hbar sqrt(-g)),   quantized by  i hbar {,}_D -> {,}.

Claims:
  (a) the printed brackets and the printed constraints together give the printed Dirac bracket; {psi, psi}_D = {psibar, psibar}_D = 0 and
      the Dirac bracket is symmetric, as required for an anticommutator;
  (b) the sign of the second fundamental bracket is needed: with +delta for the pair (psibar, pi_psibar) the constraint matrix vanishes,
      so the constraints would be first class and no Dirac bracket would exist;
  (c) after the redefinition (sqrt(-g) gamma_t -> gamma^0) the same calculation gives {chi_a, chibar_b} = gamma^0_ab.
  (d) (pi_psi psi - psibar pi_psibar)/(i hbar) = sqrt(-g) psibar gamma_t psi, the integrand of the inner product.
Method: linear functions of (psi, psibar, pi_psi, pi_psibar) at one point are coefficient vectors F, G, and {F, G}_P = F^T Omega G with
the constant matrix Omega of the fundamental brackets.  gamma_t is taken at two rational points E^(n)_I of the unit hyperboloid.
S21 obtains the same Dirac bracket from an antisymmetric (c-number) bracket.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *

L = Ledger("S22", "Graded canonical brackets, constraints and Dirac bracket")
hbar, sg, N = symbols("hbar sqrtmg N", positive=True)
NV = 16                                    # psi (0-3), psibar (4-7), pi_psi (8-11), pi_psibar (12-15)
ex = lambda M: M.applyfunc(lambda z: sp.factor(sp.expand(z)))


def unit(k):
    return Matrix([1 if i == k else 0 for i in range(NV)])


def omega(sign_bar):
    """Graded (symmetric) fundamental brackets {psi, pi_psi} = +1 and {psibar, pi_psibar} = sign_bar."""
    Om = zeros(NV)
    for a in range(4):
        Om[a, 8 + a] = Om[8 + a, a] = 1
        Om[4 + a, 12 + a] = Om[12 + a, 4 + a] = sign_bar
    return Om


def constraints(M, s1=-1, s2=+1):
    """Rows phi_1,a = pi_psi,a + s1 (i hbar/2)(psibar M)_a and phi_2,a = pi_psibar,a + s2 (i hbar/2)(M psi)_a."""
    half = i_unit * hbar / 2
    p1 = [unit(8 + a) + s1 * half * sum((unit(4 + d) * M[d, a] for d in range(4)), zeros(NV, 1)) for a in range(4)]
    p2 = [unit(12 + a) + s2 * half * sum((unit(d) * M[a, d] for d in range(4)), zeros(NV, 1)) for a in range(4)]
    return Matrix.hstack(*p1, *p2)


def dirac(Om, Phi):
    """Matrix of Dirac brackets of all 16 variables, or None if the constraint matrix is singular."""
    C = ex(Phi.T * Om * Phi)
    if C.rank() < 8:
        return None, C
    return ex(Om - Om * Phi * C.inv() * Phi.T * Om), C


for tag, En in (("E0 = 17/8", hyperboloid_point()),
                ("E0 = 41/9", hyperboloid_point(Rational(41, 9), (Rational(2, 7), Rational(3, 7), Rational(6, 7))))):
    gamma_t = sum((En[I] * gamma[I] for I in IDX), zeros(4)) / N
    M = sg * gamma_t
    L.check(f"[{tag}] invariant: gamma_t^2 = 1/N^2", ex(gamma_t * gamma_t - I4 / N**2))
    Phi = constraints(M)
    D, C = dirac(omega(-1), Phi)
    L.check(f"[{tag}] printed brackets and constraints: the constraint matrix is invertible (second class)", D is not None)
    L.check(f"[{tag}] {{phi_1a, phi_2b}} = i hbar sqrt(-g) (gamma_t)_ba, {{phi_1, phi_1}} = {{phi_2, phi_2}} = 0",
            ex(Matrix.vstack(C[:4, 4:] - i_unit * hbar * M.T, C[:4, :4], C[4:, 4:])))
    target = N**2 * gamma_t / (i_unit * hbar * sg)
    L.check(f"[{tag}] (a) {{psi_a, psibar_b}}_D = N^2 gamma_t,ab/(i hbar sqrt(-g))", ex(D[:4, 4:8] - target))
    L.check(f"[{tag}] (a) {{psi, psi}}_D = {{psibar, psibar}}_D = 0", ex(Matrix.vstack(D[:4, :4], D[4:8, 4:8])))
    L.check(f"[{tag}] (a) the Dirac bracket is symmetric and annihilates all constraints", ex(D - D.T) == zeros(NV) and ex(D * Phi) == zeros(NV, 8))
    L.check(f"[{tag}] (a) i hbar {{psi_a, psibar_b}}_D = N^2 gamma_t/sqrt(-g) inverts the kinetic kernel sqrt(-g) gamma_t",
            ex(i_unit * hbar * D[:4, 4:8] * M - I4))
    D2, C2 = dirac(omega(+1), Phi)
    L.check(f"[{tag}] (b) control: with {{psibar, pi_psibar}}_P = +delta the constraint matrix vanishes and no Dirac bracket exists",
            D2 is None and C2 == zeros(8))
    D3, _ = dirac(omega(-1), constraints(M, s2=-1))
    L.check(f"[{tag}] (b) control: with the opposite sign in phi_2 (printed brackets kept) no Dirac bracket exists either", D3 is None)

D, _ = dirac(omega(-1), constraints(gamma[0]))
f, fb = Matrix(symbols("f0:4", commutative=False)), Matrix(symbols("fb0:4", commutative=False)).T   # the order psibar ... psi is kept
# momenta from the constraint vectors Phi used above (second hyperboloid point): phi = pi + (part linear in psi, psibar) = 0
var = Matrix([*f, *fb])
pi = Matrix([[-sum((Phi[k, a] * var[k] for k in range(8)), sp.S(0)) for a in range(4)]])
pibar = Matrix([-sum((Phi[k, 4 + a] * var[k] for k in range(8)), sp.S(0)) for a in range(4)])
target = sg / N * (fb * sum((En[I] * gamma[I] for I in IDX), zeros(4)) * f)                         # sqrt(-g) psibar gamma_t psi
L.check("(d) (pi_psi psi - psibar pi_psibar)/(i hbar) = sqrt(-g) psibar gamma_t psi", is_zero((pi * f - fb * pibar) / (i_unit * hbar) - target))
L.check("(d) control: with + psibar pi_psibar the two terms cancel instead", is_zero(pi * f + fb * pibar) and not is_zero(target))
L.check("(c) redefined field, kernel gamma^0:  i hbar {chi_a, chibar_b}_D = gamma^0_ab", ex(i_unit * hbar * D[:4, 4:8] - gamma[0]))
L.finish()

"""S21 -- Canonical momentum, Dirac bracket and anticommutator (Sec. II C 3, lines 603-621).

  (a) pi_psi = dL/d(d_t psi) with d_t psi = c tau^nu d_nu psi:  L contains sqrt(-g)(i hbar c/2) psibar gamma_t tau^nu d_nu psi
      = sqrt(-g)(i hbar/2) psibar gamma_t d_t psi  =>  pi_psi = (i hbar/2) sqrt(-g) psibar gamma_t   (bookkeeping check)
      In y coordinates the density is sqrt(-g^(y)) = N sqrt(-h) and gamma_t = n_mu gamma^mu/N  =>  pi^(y) = (i hbar/2) sqrt(-h) psibar n_mu gamma^mu.
  (b) Dirac bracket from the printed second-class constraints
        phi_1 = pi_psi - (i hbar/2) sqrt(-g) psibar gamma_t,   phi_2 = pi_psibar + (i hbar/2) sqrt(-g) gamma_t psi
      and the printed fundamental bracket {psi_a, pi_psi,b}_P = delta_ab (and the same for psibar).
      Linear functions have c-number brackets, so we represent them as coefficient vectors over (psi, psibar, pi, pibar) and
      {F, G} = F^T Omega G.  Two conventions for Omega are tried:
        - "c-number" (antisymmetric) bracket: {pi, psi} = -{psi, pi}   -> this is the convention under which the printed
          opposite signs of the two constraints arise (naive derivatives d/d(psi_dot) of psibar M psi_dot and of -psibar_dot M psi).
        - graded-symmetric bracket for odd variables: {pi, psi} = +{psi, pi}.
      Claim (line 610): {psi_a, psibar_b}_D = N^2 gamma_t,ab / (i hbar sqrt(-g)).
  (c) Quantization i hbar {,}_D -> {,} gives {psi_a, psibar_b} = N^2 gamma_t/sqrt(-g) = N n_mu gamma^mu / sqrt(-g)   (lines 617-621),
      i.e. the inverse of the kinetic kernel sqrt(-g) gamma_t.  Footnote: in y coordinates N gamma_t / sqrt(-h).
  (d) Minkowski limit: {psi, psibar} = gamma^0, i.e. {psi, psi^dagger} = 1.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *

L = Ledger("S21", "Canonical momentum, Dirac bracket, anticommutator")
hbar, sg, N, sh = symbols("hbar sqrtmg N sqrtmh", positive=True)
# generic gamma_t: E^(n)_I gamma^I / N with a hyperboloid point (exact)
En = hyperboloid_point()
ngamma = sum((En[I] * gamma[I] for I in IDX), zeros(4))       # n_mu gamma^mu = E^(n)_I gamma^I
gamma_t = ngamma / N
M = sg * gamma_t                                             # kinetic kernel: L ∋ (i hbar/2) psibar M d_t psi

# (c) first: inverse kernel identity (convention independent)
L.check("(sqrt(-g) gamma_t)^{-1} = N^2 gamma_t / sqrt(-g)", (M.inv() - N**2 * gamma_t / sg).applyfunc(sp.simplify))
L.check("N^2 gamma_t / sqrt(-g) = N n_mu gamma^mu / sqrt(-g)", (N**2 * gamma_t / sg - N * ngamma / sg).applyfunc(sp.simplify))
L.check("y coordinates: with sqrt(-g^(y)) = N sqrt(-h):  N^2 gamma_t / sqrt(-g^(y)) = N gamma_t / sqrt(-h)", (N**2 * gamma_t / (N * sh) - N * gamma_t / sh).applyfunc(sp.simplify))
L.check("kernel N^2 gamma_t gamma^0 / sqrt(-g) (i.e. {psi,psi^dagger}) is Hermitian", (N**2 * gamma_t * gamma[0] / sg - dagger(N**2 * gamma_t * gamma[0] / sg)).applyfunc(sp.simplify))
eig = (N**2 * gamma_t * gamma[0] / sg).eigenvals()
L.check("... and positive definite for E^(n)_0 > 0", all(sp.simplify(ev) > 0 for ev in eig))
En_mink = Matrix([1, 0, 0, 0])                                  # E = delta  =>  E^(n)_I = n_I = delta^0_I
gamma_t_mink = sum((En_mink[I] * gamma[I] for I in IDX), zeros(4)) / N
L.check("Minkowski limit (E=delta, N=1, sqrt(-g)=1): N^2 gamma_t/sqrt(-g) = gamma^0", ((N**2 * gamma_t_mink / sg).subs({N: 1, sg: 1}) - gamma[0]).applyfunc(sp.simplify))

# (b) Dirac bracket engine for linear functions.  Basis ordering: psi_a (0-3), psibar_a (4-7), pi_a (8-11), pibar_a (12-15)
def dirac_bracket(Omega, M):
    n = 16
    def vec(**kw):
        v = zeros(n, 1)
        for k, val in kw.items():
            v[k] = val
        return v
    e = lambda k: Matrix([1 if i == k else 0 for i in range(n)])
    psi = [e(a) for a in range(4)]; psibar = [e(4 + a) for a in range(4)]; pi = [e(8 + a) for a in range(4)]; pibar = [e(12 + a) for a in range(4)]
    # constraints as printed (line 610)
    phi1 = [pi[a] - (i_unit * hbar / 2) * sum((psibar[c] * M[c, a] for c in range(4)), zeros(n, 1)) for a in range(4)]   # (psibar M)_a
    phi2 = [pibar[a] + (i_unit * hbar / 2) * sum((M[a, c] * psi[c] for c in range(4)), zeros(n, 1)) for a in range(4)]   # (M psi)_a
    phis = phi1 + phi2
    br = lambda F, G: (F.T * Omega * G)[0, 0]
    C = Matrix(8, 8, lambda i, j: br(phis[i], phis[j]))
    if C.det() == 0:
        return None
    Cinv = C.inv()
    D = zeros(4)
    for a in range(4):
        for b in range(4):
            D[a, b] = br(psi[a], psibar[b]) - sum(br(psi[a], phis[i]) * Cinv[i, j] * br(phis[j], psibar[b]) for i in range(8) for j in range(8))
    return D.applyfunc(sp.simplify)

# fundamental brackets {psi_a, pi_b} = delta, {psibar_a, pibar_b} = delta  (printed), others zero
Omega_c = zeros(16)          # c-number (antisymmetric) convention
Omega_g = zeros(16)          # graded-symmetric convention
for a in range(4):
    Omega_c[a, 8 + a] = 1; Omega_c[8 + a, a] = -1; Omega_c[4 + a, 12 + a] = 1; Omega_c[12 + a, 4 + a] = -1
    Omega_g[a, 8 + a] = 1; Omega_g[8 + a, a] = 1; Omega_g[4 + a, 12 + a] = 1; Omega_g[12 + a, 4 + a] = 1
D_c = dirac_bracket(Omega_c, M)
target = N**2 * gamma_t / (i_unit * hbar * sg)
L.check("printed constraints + antisymmetric (c-number) Poisson bracket  =>  {psi_a, psibar_b}_D = N^2 gamma_t,ab/(i hbar sqrt(-g))", (D_c - target).applyfunc(sp.simplify))
D_g = dirac_bracket(Omega_g, M)
L.note(f"printed constraints + graded-symmetric bracket: constraint matrix invertible? {D_g is not None} "
       "(with a symmetric odd-odd bracket the two printed constraint signs make C degenerate; consistent graded treatment needs the same sign in both constraints, "
       "and then reproduces the same kernel up to the convention-dependent overall sign).")
L.check("quantization i hbar {,}_D -> {,}:  {psi_a, psibar_b} = N^2 gamma_t/sqrt(-g)", (i_unit * hbar * D_c - N**2 * gamma_t / sg).applyfunc(sp.simplify))
L.finish()

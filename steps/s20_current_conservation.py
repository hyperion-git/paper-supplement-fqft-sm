"""S20 -- Ingredients of the current-conservation argument (Sec. II C 2, lines 565-567).

The manuscript sums the Dirac equation  i hbar c gamma^mu D_mu psi = m c^2 psi  and its adjoint to get
   sqrt(-g) nabla_mu(psibar gamma^mu psi) = d_mu( sqrt(-g) psibar gamma^mu psi ) = 0, using nabla_mu gamma^mu = 0.
Blocked here:
  (a) Dirac adjoint of the spin-connection term: (Gamma_mu psi)^dagger gamma^0 = - psibar Gamma_mu, i.e. gamma^0 Gamma_mu^dagger gamma^0 = -Gamma_mu,
      for real omega -- this is what makes D_mu psibar = d_mu psibar - psibar Gamma_mu the adjoint of D_mu psi.   (line 437)
  (b) d_mu sqrt(-g) = sqrt(-g) Gamma^nu_{nu mu}  (exact jets) => d_mu(sqrt(-g) V^mu) = sqrt(-g) nabla_mu V^mu.
  (c) nabla_mu gamma^mu = 0 : see S02 (holds with the manuscript omega; fails for the alternative slot-I omega).
  (d) Formal sum: with the two equations of motion, (D_mu psibar) gamma^mu psi + psibar gamma^mu D_mu psi = 0; together with (a)-(c)
      this is nabla_mu j^mu = 0. Checked as an algebraic identity on symbolic spinor components with symbolic Gamma-matrices.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *

L = Ledger("S20", "Current conservation: adjoint structure and density identity")
V = test_jet(1)
G = Gamma_spinor(V.om, +1)
L.check("gamma^0 Gamma_mu^dagger gamma^0 = -Gamma_mu (real omega)", Matrix.vstack(*[gamma[0] * dagger(G[m]) * gamma[0] + G[m] for m in IDX]))
# (b) d_mu sqrt(-g): d(det g) = det g * tr(g^-1 dg)  ->  d sqrt(-g) = sqrt(-g) * (1/2) tr(g^-1 dg) ; compare with Gamma^nu_{nu mu}
ok = True
for m in IDX:
    half_tr = (V.ginv0 * V.dg[m]).trace() / 2
    ok &= sp.simplify(half_tr - sum(V.Gam[n][n][m] for n in IDX)) == 0
L.check("(1/2) g^{rho sigma} d_mu g_{rho sigma} = Gamma^nu_{nu mu}  (=> d_mu sqrt(-g) = sqrt(-g) Gamma^nu_{nu mu})", ok)
# (d) formal identity: for arbitrary matrices A_mu (Gamma_mu), vectors psi, dpsi_mu (values of d_mu psi), the combination
# (d_mu psibar - psibar A_mu) gamma^mu psi + psibar gamma^mu (d_mu psi + A_mu psi) = d_mu(psibar gamma^mu psi) - psibar [ ... ] with the
# [A_mu, gamma^mu] pieces combining into psibar [gamma^mu, A_mu] psi -- i.e. exactly the connection part of nabla_mu gamma^mu.
psi = Matrix(symbols("p0:4")); dpsi = [Matrix(symbols(f"d{m}p0:4")) for m in IDX]
psibar = Matrix(symbols("q0:4")).T; dpsibar = [Matrix(symbols(f"d{m}q0:4")).T for m in IDX]   # independent symbols for the adjoint
A = [Matrix(4, 4, lambda i, j: symbols(f"A{m}_{i}{j}")) for m in IDX]
lhs = sum(((dpsibar[m] - psibar * A[m]) * V.gam[m] * psi + psibar * V.gam[m] * (dpsi[m] + A[m] * psi) for m in IDX), zeros(1))
rhs = sum((dpsibar[m] * V.gam[m] * psi + psibar * V.gam[m] * dpsi[m] + psibar * comm(V.gam[m], A[m]) * psi for m in IDX), zeros(1))
L.check("(D psibar) gamma psi + psibar gamma (D psi) = d(psibar gamma psi)|_{gamma fixed} + psibar [gamma^mu, Gamma_mu] psi", sp.expand(lhs[0] - rhs[0]))
L.note("=> with d_mu gamma^mu + Gamma^nu_{nu mu} gamma^mu = -[Gamma_mu, gamma^mu] (nabla gamma = 0) the sum of Dirac and adjoint equations gives d_mu(sqrt(-g) j^mu) = 0.")
L.note("Dependency: the step needs nabla_mu gamma^mu = 0, which S02 verifies for Gamma_mu = +omega[g,g]/8 with the manuscript omega (derivative on slot J).")
L.finish()

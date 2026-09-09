"""S02 -- Vierbein, metric, Christoffel symbols, spin connection: consistency of the Sec. II definitions (CONVENTIONS: lines 404-444).

Blocked here on exact first-order jets of a generic (non-diagonal, coordinate-dependent) vierbein at a point:
  (a) E^mu_I e_mu^J = delta_I^J and E^mu_I e_nu^I = delta^mu_nu  (mutual inverses; e^T E = 1 storage)
  (b) g^{mu nu} g_{nu rho} = delta ;  {gamma^mu, gamma^nu} = 2 g^{mu nu}
  (c) Christoffel symbols symmetric and metric compatible (invariant sanity check of the jet machinery)
  (d) omega_{mu IJ} (paper formula, derivative on slot J) is antisymmetric in IJ  (metricity, invariant check)
  (e) vierbein postulate  d_mu E^nu_I + Gamma^nu_{mu rho} E^rho_I + omega_{mu I}^J E^nu_J = 0  (line 444)
  (f) nabla_mu gamma^mu = d_mu gamma^mu + Gamma^mu_{mu nu} gamma^nu + [Gamma_mu, gamma^mu] = 0  with Gamma_mu = +omega[g,g]/8
      (used at line 567 for current conservation); the opposite sign and the alternative slot order are tested as controls.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *

L = Ledger("S02", "Vierbein / metric / Christoffel / spin-connection consistency")
for seed in (1, 2):
    V = test_jet(seed)
    E0, e0, g0, ginv0, Gam, om = V.E0, V.e0, V.g0, V.ginv0, V.Gam, V.om
    L.check(f"[seed {seed}] E^mu_I e_mu^J = delta_I^J  (e^T E = 1)", e0.T * E0 - I4)
    L.check(f"[seed {seed}] E^mu_I e_nu^I = delta^mu_nu (E e^T = 1)", E0 * e0.T - I4)
    L.check(f"[seed {seed}] g^{{mu nu}} g_{{nu rho}} = delta", ginv0 * g0 - I4)
    L.check(f"[seed {seed}] {{gamma^mu, gamma^nu}} = 2 g^{{mu nu}}",
            all(is_zero(acomm(V.gam[m], V.gam[n]) - 2 * ginv0[m, n] * I4) for m in IDX for n in IDX))
    L.check(f"[seed {seed}] Christoffel symmetric", all(Gam[n][m][s] == Gam[n][s][m] for n in IDX for m in IDX for s in IDX))
    L.check(f"[seed {seed}] nabla_mu g_{{rho sigma}} = 0",
            all(sp.simplify(V.dg[m][r, s] - sum(Gam[l][m][r] * g0[l, s] + Gam[l][m][s] * g0[r, l] for l in IDX)) == 0
                for m in IDX for r in IDX for s in IDX))
    L.check(f"[seed {seed}] omega_{{mu IJ}} = -omega_{{mu JI}}", all(om[m][I][J] + om[m][J][I] == 0 for m in IDX for I in IDX for J in IDX))
    L.check(f"[seed {seed}] vierbein postulate dE + Gamma E + omega_{{mu I}}^J E_J = 0 (manuscript sign)",
            all(sp.simplify(V.dE[m][n, I] + sum(Gam[n][m][r] * E0[r, I] for r in IDX) + sum(om[m][I][J] * eta[J, J] * E0[n, J] for J in IDX)) == 0
                for m in IDX for I in IDX for n in IDX))
    # alternative slot order written out literally (independent of common.py): omega^(I)_{mu IJ} = g_{nu lam} E^lam_J (d_mu E^nu_I + Gamma E_I)
    om_old = [[[sp.expand(sum(g0[nu, lam] * E0[lam, J] * (V.dE[m][nu, I] + sum(Gam[nu][m][r] * E0[r, I] for r in IDX)) for nu in IDX for lam in IDX))
                for J in IDX] for I in IDX] for m in IDX]
    L.check(f"[seed {seed}] alternative slot-I omega (literal formula) equals minus the manuscript omega", all(om_old[m][I][J] + om[m][I][J] == 0 for m in IDX for I in IDX for J in IDX))
    L.check(f"[seed {seed}] control: the opposite postulate sign (dE + Gamma E - omega_{{mu I}}^J E_J) FAILS with the manuscript omega",
            not all(sp.simplify(V.dE[m][n, I] + sum(Gam[n][m][r] * E0[r, I] for r in IDX) - sum(om[m][I][J] * eta[J, J] * E0[n, J] for J in IDX)) == 0
                    for m in IDX for I in IDX for n in IDX))
    def nabla_gamma(sign):
        G = Gamma_spinor(om, sign)
        tot = zeros(4)
        for m in IDX:
            tot += V.dgam[m][m] + sum((Gam[m][m][n] * V.gam[n] for n in IDX), zeros(4)) + comm(G[m], V.gam[m])
        return tot.applyfunc(sp.expand)
    L.check(f"[seed {seed}] nabla_mu gamma^mu = 0 with Gamma_mu = +omega[g,g]/8 and the manuscript omega", nabla_gamma(+1))
    L.check(f"[seed {seed}] control: with Gamma_mu = -omega[g,g]/8 (= alternative slot-I omega) nabla_mu gamma^mu != 0", nabla_gamma(-1) != zeros(4))
L.finish()

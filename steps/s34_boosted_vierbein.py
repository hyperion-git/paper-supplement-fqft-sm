"""S34 -- Boosted vierbein and boosted gamma matrices (lines 701-705).

  chiE^mu_J = E^mu_I Lambda_J^I,  gamma_chi^mu = T gamma^mu T^{-1} = chiE^mu_J gamma^J,
  chiE^mu_0 = n^mu,  chiE^mu_ihat = E^nu_ihat h^{mu rho} h_{rho alpha} [ delta^alpha_nu - n_nu E^alpha_0 / (1 + E^(n)_0) ],
  n_mu chiE^mu_0 = 1, n_mu chiE^mu_ihat = 0,  {gamma_chi^mu, gamma_chi^nu} = 2 g^{mu nu},  n_mu gamma_chi^mu = gamma^0.
Exact data: generic rational vierbein E, normal built from a rational hyperboloid point: n_mu = e_mu^J E^(n)_J (so E^(n)_I = n_mu E^mu_I exactly).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *

L = Ledger("S34", "Boosted vierbein chiE and gamma_chi")
for seed, En in ((1, hyperboloid_point()), (2, hyperboloid_point(Rational(5, 4), (Rational(2, 7), Rational(3, 7), Rational(6, 7))))):
    V = test_jet(seed)
    E, e, g, ginv = V.E0, V.e0, V.g0, V.ginv0
    n_lo = e * En                                   # n_mu = e_mu^J E^(n)_J
    n_up = ginv * n_lo
    L.check(f"[seed {seed}] n_mu n^mu = 1 and n_mu E^mu_I = E^(n)_I", Matrix.vstack(Matrix([(n_lo.T * n_up)[0, 0] - 1]), (E.T * n_lo - En)))
    Tinv, C = K_matrix(En, +1)
    T = Tinv.inv()
    # Lambda_J^I from T g^I T^-1 = Lambda_J^I g^J : M[I, J] = Lambda_J^I
    M = zeros(4)
    for I in IDX:
        A = (T * gamma[I] * Tinv).applyfunc(sp.expand)
        for J in IDX:
            M[I, J] = sp.expand((A * eta[J, J] * gamma[J]).trace() / 4)
    chiE = E * M                                    # chiE[mu, J] = E[mu, I] M[I, J] = E^mu_I Lambda_J^I
    gam_chi = [T * V.gam[mu] * Tinv for mu in IDX]
    L.check(f"[seed {seed}] gamma_chi^mu = T gamma^mu T^-1 = chiE^mu_J gamma^J", Matrix.vstack(*[gam_chi[mu] - sum((chiE[mu, J] * gamma[J] for J in IDX), zeros(4)) for mu in IDX]))
    L.check(f"[seed {seed}] chiE^mu_0 = n^mu", chiE[:, 0] - n_up)
    h_up = ginv - n_up * n_up.T; h_lo = g - n_lo * n_lo.T
    proj = (h_up * h_lo)                            # h^{mu rho} h_{rho alpha}
    bracket = I4 - E[:, 0] * n_lo.T / (1 + En[0])   # [alpha, nu] = delta^alpha_nu - n_nu E^alpha_0/(1+E0)
    chiE_spatial_formula = proj * bracket * E[:, 1:]
    L.check(f"[seed {seed}] chiE^mu_ihat = E^nu_ihat h^{{mu rho}} h_{{rho alpha}}[delta^alpha_nu - n_nu E^alpha_0/(1+E0)]", chiE[:, 1:] - chiE_spatial_formula)
    L.check(f"[seed {seed}] n_mu chiE^mu_0 = 1, n_mu chiE^mu_ihat = 0 (Schwinger time gauge)", (n_lo.T * chiE) - Matrix([[1, 0, 0, 0]]))
    L.check(f"[seed {seed}] {{gamma_chi^mu, gamma_chi^nu}} = 2 g^{{mu nu}}", all(is_zero(acomm(gam_chi[m], gam_chi[n]) - 2 * ginv[m, n] * I4) for m in IDX for n in IDX))
    L.check(f"[seed {seed}] chiE eta chiE^T = g^{{mu nu}} (LLT leaves the metric invariant)", chiE * eta * chiE.T - ginv)
    L.check(f"[seed {seed}] n_mu gamma_chi^mu = gamma^0", sum((n_lo[m] * gam_chi[m] for m in IDX), zeros(4)) - gamma[0])
L.finish()

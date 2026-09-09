"""S38 -- Redefined Lagrangian in the ADM basis (lines 738-747) and its Clifford algebra.

  N gamma_chi^mu Dfrak_mu = N[(n_mu gamma_chi^mu / N) Dfrak_t + gamma_chi^(y)i Dfrak_i] = gamma^0 Dfrak_t + N gamma_chi^(y)i Dfrak_i
  since n_mu gamma_chi^mu = gamma^0 (S34);  mass term N m c^2.
  Clifford: {gamma^0,gamma^0}/N^2 = 2/N^2, {gamma^0, gamma_chi^(y)i}/N = -2 N^(y)i/N^2, {gamma_chi^(y)i, gamma_chi^(y)j} = 2(h^(y)ij + N^i N^j/N^2).
Exact data: vierbein E, hyperboloid point -> n_mu = e_mu^J E^(n)_J; foliation Jacobian with d_mu(ct) = n_mu / N0 for a rational N0 != 1
(so the lapse is N = N0 exactly and all N powers are exercised) and generic d_mu y^i.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *

L = Ledger("S38", "ADM decomposition after redefinition")
D = Matrix(symbols("D0 D1 D2 D3"))
Nsym = symbols("N", positive=True)
for seed, En in ((1, hyperboloid_point()), (2, hyperboloid_point(Rational(5, 4), (Rational(2, 7), Rational(3, 7), Rational(6, 7))))):
    V = test_jet(seed)
    E, e, g, ginv = V.E0, V.e0, V.g0, V.ginv0
    n_lo = e * En; n_up = ginv * n_lo
    Tinv, C = K_matrix(En, +1); T = Tinv.inv()
    gam_chi = [(T * V.gam[mu] * Tinv).applyfunc(sp.expand) for mu in IDX]
    # symbolic-N bookkeeping: n gamma_chi / N = gamma^0/N
    L.check(f"[seed {seed}] n_mu gamma_chi^mu / N = gamma^0 / N", (sum((n_lo[m] * gam_chi[m] for m in IDX), zeros(4)) / Nsym - gamma[0] / Nsym).applyfunc(sp.expand))
    # foliation with d(ct) = n (N = 1), generic spatial coordinates
    N0 = Rational(3, 2) if seed == 1 else Rational(2, 5)
    Jco = Matrix.vstack(n_lo.T / N0, (eye(4) + rand_rational_matrix(200 + seed, den=(3, 4, 5)) / 3)[1:, :])
    Jvec = Jco.inv(); dct = Jco[0, :].T; dy = [Jco[i, :].T for i in (1, 2, 3)]; tau = Jvec[:, 0]; dx = [Jvec[:, i] for i in (1, 2, 3)]
    N = 1 / sqrt((dct.T * ginv * dct)[0, 0])
    L.check(f"[seed {seed}] lapse N = {N0} (non-degenerate) for this foliation data", N - N0)
    Nshift = tau - N * n_up; Ny = [(Nshift.T * dy[i])[0, 0] for i in range(3)]
    h_up = ginv - n_up * n_up.T; hy_up = Matrix(3, 3, lambda i, j: (dy[i].T * h_up * dy[j])[0, 0])
    gam_chi_y = [sum((dy[i][m] * gam_chi[m] for m in IDX), zeros(4)) for i in range(3)]
    Dt = (tau.T * D)[0, 0]; Di = [(dx[i].T * D)[0, 0] for i in range(3)]
    lhs = N * sum((gam_chi[m] * D[m] for m in IDX), zeros(4))
    rhs = gamma[0] * Dt + N * sum((gam_chi_y[i] * Di[i] for i in range(3)), zeros(4))
    L.check(f"[seed {seed}] N gamma_chi^mu D_mu = gamma^0 D_t^(tau) + N gamma_chi^(y)i D_i^(y)", (lhs - rhs).applyfunc(sp.expand))
    L.check(f"[seed {seed}] {{gamma^0, gamma_chi^(y)i}}/N = -2 N^(y)i/N^2", Matrix.vstack(*[(acomm(gamma[0], gam_chi_y[i]) / N + 2 * Ny[i] / N**2 * I4).applyfunc(sp.expand) for i in range(3)]))
    L.check(f"[seed {seed}] {{gamma_chi^(y)i, gamma_chi^(y)j}} = 2(h^(y)ij + N^i N^j/N^2)",
            Matrix.vstack(*[(acomm(gam_chi_y[i], gam_chi_y[j]) - 2 * (hy_up[i, j] + Ny[i] * Ny[j] / N**2) * I4).applyfunc(sp.expand) for i in range(3) for j in range(3)]))
    L.note(f"[seed {seed}] shift N^(y)i = {Ny} (nonzero, so the N^i N^j term is exercised)")
L.finish()

"""S12 -- Lagrangian in ADM basis and the ADM Clifford algebra (Sec. II C 1, lines 549-558).

  (a) gamma^mu D_mu = gamma_t D_t^(tau) + gamma^(y)i D_i^(y)   with gamma_t = n_mu gamma^mu/N, D_t^(tau) = tau^nu D_nu,
      gamma^(y)i = gamma^mu d_mu y^i, D_i^(y) = (d_i x^nu) D_nu   -- checked as a matrix identity with a symbolic vector D_nu
  (b) {gamma_t, gamma_t} = 2/N^2
  (c) {gamma_t, gamma^(y)i} = -2 N^(y)i / N^2
  (d) {gamma^(y)i, gamma^(y)j} = 2 (h^(y)ij + N^(y)i N^(y)j / N^2)
  (e) compact form {gamma^(y)Omega, gamma^(y)Xi} = 2 g^(y)Omega Xi with gamma^(y)t = gamma_t
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *

L = Ledger("S12", "ADM-basis Lagrangian decomposition and Clifford algebra")
D = Matrix(symbols("D0 D1 D2 D3"))   # placeholder for D_nu (commuting bookkeeping symbols)
for seed in (1, 4):
    V = test_jet(seed)
    g, ginv, gam = V.g0, V.ginv0, V.gam
    Jco = eye(4) + rand_rational_matrix(100 + seed, den=(3, 4, 5)) / 3
    Jvec = Jco.inv()
    dct = Jco[0, :].T; dy = [Jco[i, :].T for i in (1, 2, 3)]
    tau = Jvec[:, 0]; dx = [Jvec[:, i] for i in (1, 2, 3)]
    N = 1 / sqrt((dct.T * ginv * dct)[0, 0]); n_lo = N * dct; n_up = ginv * n_lo
    Nshift = tau - N * n_up; Ny = [(Nshift.T * dy[i])[0, 0] for i in range(3)]
    h_up = ginv - n_up * n_up.T
    hy_up = Matrix(3, 3, lambda i, j: (dy[i].T * h_up * dy[j])[0, 0])
    gamma_t = sum((n_lo[m] * gam[m] for m in IDX), zeros(4)) / N
    gamma_y = [sum((dy[i][m] * gam[m] for m in IDX), zeros(4)) for i in range(3)]
    lhs = sum((gam[m] * D[m] for m in IDX), zeros(4))
    Dt = (tau.T * D)[0, 0]; Di = [(dx[i].T * D)[0, 0] for i in range(3)]
    rhs = gamma_t * Dt + sum((gamma_y[i] * Di[i] for i in range(3)), zeros(4))
    L.check(f"[seed {seed}] gamma^mu D_mu = gamma_t D_t^(tau) + gamma^(y)i D_i^(y)", lhs - rhs)
    L.check(f"[seed {seed}] {{gamma_t, gamma_t}} = 2/N^2", acomm(gamma_t, gamma_t) - 2 / N**2 * I4)
    L.check(f"[seed {seed}] {{gamma_t, gamma^(y)i}} = -2 N^(y)i/N^2", Matrix.vstack(*[acomm(gamma_t, gamma_y[i]) + 2 * Ny[i] / N**2 * I4 for i in range(3)]))
    L.check(f"[seed {seed}] {{gamma^(y)i, gamma^(y)j}} = 2 (h^(y)ij + N^i N^j/N^2)",
            Matrix.vstack(*[acomm(gamma_y[i], gamma_y[j]) - 2 * (hy_up[i, j] + Ny[i] * Ny[j] / N**2) * I4 for i in range(3) for j in range(3)]))
    L.check(f"[seed {seed}] control: the naive form {{gamma^(y)i,gamma^(y)j}} = 2 h^(y)ij (no shift term) FAILS for this nonzero shift",
            (not all(is_zero(acomm(gamma_y[i], gamma_y[j]) - 2 * hy_up[i, j] * I4) for i in range(3) for j in range(3))) and any(v != 0 for v in Ny))
    gy = Jco * ginv * Jco.T
    gam_y_all = [gamma_t] + gamma_y
    L.check(f"[seed {seed}] {{gamma^(y)Omega, gamma^(y)Xi}} = 2 g^(y)Omega Xi", Matrix.vstack(*[acomm(gam_y_all[a], gam_y_all[b]) - 2 * gy[a, b] * I4 for a in IDX for b in IDX]))
L.finish()

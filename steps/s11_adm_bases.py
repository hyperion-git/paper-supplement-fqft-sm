"""S11 -- ADM vector / co-vector bases, completeness, shift, projected metrics (Sec. II C, lines 539-545).

Exact rational data: generic constant vierbein E (-> g), generic invertible Jacobian
   Jco[0, mu] = d_mu(ct),  Jco[i, mu] = d_mu y^i   (co-vector basis rows),
   its inverse gives the vector basis  tau^mu = Jvec[mu, 0],  d_i x^mu = Jvec[mu, i].
Checks:
  (a) duality relations tau^mu d_mu ct = 1, (d_i x^mu) d_mu y^j = delta, mixed = 0            (line 540)
  (b) completeness delta^mu_nu = tau^mu d_nu ct + (d_i x^mu) d_nu y^i = tau^mu n_nu/N + ...      (lines 540, 549)
  (c) tau^mu = N n^mu + N^mu with n_mu N^mu = 0   (line 487);  N^(y)i := N^mu d_mu y^i;  n^mu d_mu y^i = -N^(y)i/N
  (d) h^{mu nu} = h^(y)ij (d_i x^mu)(d_j x^nu)                                                    (line 541)
  (e) h_{mu nu} = h^(y)_ij [N^(y)i n_mu/N + d_mu y^i][N^(y)j n_nu/N + d_nu y^j]                  (line 543)
  (f) h^(y)ij h^(y)_jk = delta^i_k                                                                 (line 544)
  (g) g^(y)Omega Xi := g^{mu nu} d_mu y^Omega d_nu y^Xi  has  g^(y)tt = 1/N^2, g^(y)ti = -N^i/N^2, g^(y)ij = h^ij + N^i N^j/N^2   (line 558)
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *

L = Ledger("S11", "ADM bases, completeness, shift, projected metrics")
c = symbols("c", positive=True)
for seed in (1, 4):
    V = test_jet(seed)
    g, ginv = V.g0, V.ginv0
    Jco = eye(4) + rand_rational_matrix(100 + seed, den=(3, 4, 5)) / 3      # rows: d_mu(ct), d_mu y^i ; must have timelike row 0
    Jvec = Jco.inv()                                                          # columns: tau^mu, d_i x^mu
    dct = Jco[0, :].T                                                          # d_mu(ct)
    dy = [Jco[i, :].T for i in (1, 2, 3)]                                     # d_mu y^i
    tau = Jvec[:, 0]
    dx = [Jvec[:, i] for i in (1, 2, 3)]                                      # d_i x^mu
    # foliation
    norm2 = (dct.T * ginv * dct)[0, 0]                                        # c^2 g^{mu nu} d_mu t d_nu t
    assert norm2 > 0, "test gradient must be timelike"
    N = 1 / sqrt(norm2)
    n_lo = N * dct
    n_up = ginv * n_lo
    L.check(f"[seed {seed}] n_mu n^mu = 1", (n_lo.T * n_up)[0, 0] - 1)
    # (a)
    L.check(f"[seed {seed}] tau^mu d_mu ct = 1, (d_i x^mu) d_mu y^j = delta_i^j, mixed = 0", Jco * Jvec - I4)
    # (b)
    compl = tau * dct.T + sum((dx[i] * dy[i].T for i in range(3)), zeros(4))
    L.check(f"[seed {seed}] completeness delta = tau d(ct) + d_i x d y^i", compl - I4)
    L.check(f"[seed {seed}] n_nu / N = d_nu(ct)", n_lo / N - dct)
    # (c)
    Nshift = tau - N * n_up
    L.check(f"[seed {seed}] n_mu N^mu = 0", (n_lo.T * Nshift)[0, 0])
    Ny = [(Nshift.T * dy[i])[0, 0] for i in range(3)]
    L.check(f"[seed {seed}] n^mu d_mu y^i = -N^(y)i / N", Matrix([(n_up.T * dy[i])[0, 0] + Ny[i] / N for i in range(3)]))
    # (d)-(f)
    h_up = ginv - n_up * n_up.T
    h_lo = g - n_lo * n_lo.T
    hy_up = Matrix(3, 3, lambda i, j: (dy[i].T * h_up * dy[j])[0, 0])
    hy_lo = Matrix(3, 3, lambda i, j: (dx[i].T * h_lo * dx[j])[0, 0])
    L.check(f"[seed {seed}] h^{{mu nu}} = h^(y)ij d_i x^mu d_j x^nu", h_up - sum((hy_up[i, j] * dx[i] * dx[j].T for i in range(3) for j in range(3)), zeros(4)))
    w = [Ny[i] * n_lo / N + dy[i] for i in range(3)]
    L.check(f"[seed {seed}] h_{{mu nu}} = h^(y)_ij [N^i n_mu/N + d_mu y^i][N^j n_nu/N + d_nu y^j]", h_lo - sum((hy_lo[i, j] * w[i] * w[j].T for i in range(3) for j in range(3)), zeros(4)))
    L.check(f"[seed {seed}] h^(y)ij h^(y)_jk = delta", hy_up * hy_lo - eye(3))
    # (g)
    gy = Jco * ginv * Jco.T                                                    # g^(y)Omega Xi
    L.check(f"[seed {seed}] g^(y)tt = 1/N^2", gy[0, 0] - 1 / N**2)
    L.check(f"[seed {seed}] g^(y)ti = -N^(y)i/N^2", Matrix([gy[0, i + 1] + Ny[i] / N**2 for i in range(3)]))
    L.check(f"[seed {seed}] g^(y)ij = h^(y)ij + N^i N^j/N^2", Matrix(3, 3, lambda i, j: gy[i + 1, j + 1] - hy_up[i, j] - Ny[i] * Ny[j] / N**2))
L.finish()

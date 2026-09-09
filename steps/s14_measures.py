"""S14 -- Hypersurface measures and determinants (Sec. II C 2, lines 577-590).

  (a) sqrt(-g^(y)) = |det(dx/dy)| sqrt(-g): density transformation of the metric determinant under x -> y = (ct, y^i)
      so that  d sigma sqrt(-g) = d^3y sqrt(-g^(y))  with  d sigma = d^4x delta(ct(x) - ct) = d^3y |det(dx/dy)|.
  (b) In adapted coordinates y^Omega, g^(y)_{Omega Xi} has the ADM block form and  det g^(y) = -N^2 (-det h^(y)_ij)  =>  sqrt(-g^(y)) = N sqrt(-h).
  (c) d Sigma := d sigma sqrt(-g)/N  equals  d^3y sqrt(-h)   (combining a, b).
  (d) sqrt(-g) in x coordinates: from g_{mu nu} = e eta e^T:  sqrt(-g) = |det e|.
Exact rational data as in S11.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *

L = Ledger("S14", "Hypersurface measures: sqrt(-g^(y)) = N sqrt(-h), d Sigma = d sigma sqrt(-g)/N")
for seed in (1, 4):
    V = test_jet(seed)
    g, ginv, e = V.g0, V.ginv0, V.e0
    Jco = eye(4) + rand_rational_matrix(100 + seed, den=(3, 4, 5)) / 3      # d y^Omega / d x^mu
    Jvec = Jco.inv()                                                          # d x^mu / d y^Omega
    dct = Jco[0, :].T; dy = [Jco[i, :].T for i in (1, 2, 3)]; tau = Jvec[:, 0]; dx = [Jvec[:, i] for i in (1, 2, 3)]
    N = 1 / sqrt((dct.T * ginv * dct)[0, 0]); n_lo = N * dct; n_up = ginv * n_lo
    Nshift = tau - N * n_up
    h_lo = g - n_lo * n_lo.T
    hy_lo = Matrix(3, 3, lambda i, j: (dx[i].T * h_lo * dx[j])[0, 0])
    gy_lo = Jvec.T * g * Jvec                                                 # g^(y)_{Omega Xi} = g_{mu nu} dx^mu/dy^Omega dx^nu/dy^Xi
    L.check(f"[seed {seed}] sqrt(-g) = |det e|", sp.sqrt(-g.det()) - sp.Abs(e.det()))
    L.check(f"[seed {seed}] -g^(y) = det(dx/dy)^2 (-g)", -gy_lo.det() - Jvec.det()**2 * (-g.det()))
    # ADM block form: g^(y)_tt = N^2 + N_i N^i (with N_i = h_ij N^j <= 0 contribution), g^(y)_ti = h^(y)_ij N^j, g^(y)_ij = h^(y)_ij
    Ny = [(Nshift.T * dy[i])[0, 0] for i in range(3)]
    Nlo = [sum(hy_lo[i, j] * Ny[j] for j in range(3)) for i in range(3)]
    L.check(f"[seed {seed}] g^(y)_ij = h^(y)_ij", gy_lo[1:, 1:] - hy_lo)
    L.check(f"[seed {seed}] g^(y)_ti = h^(y)_ij N^(y)j", Matrix([gy_lo[0, i + 1] - Nlo[i] for i in range(3)]))
    L.check(f"[seed {seed}] g^(y)_tt = N^2 + h^(y)_ij N^i N^j", gy_lo[0, 0] - N**2 - sum(Nlo[i] * Ny[i] for i in range(3)))
    L.check(f"[seed {seed}] det g^(y) = N^2 det h^(y)_ij   (=> sqrt(-g^(y)) = N sqrt(-h))", gy_lo.det() - N**2 * hy_lo.det())
    L.check(f"[seed {seed}] sqrt(-g^(y)) = N sqrt(-h)  (both sides positive)", sp.sqrt(-gy_lo.det()) - N * sp.sqrt(-hy_lo.det()))
    # (c): d Sigma = d sigma sqrt(-g)/N with d sigma = d^3y |det dx/dy|  ->  d^3y |det dx/dy| sqrt(-g)/N = d^3y sqrt(-g^(y))/N = d^3y sqrt(-h)
    L.check(f"[seed {seed}] |det(dx/dy)| sqrt(-g) / N = sqrt(-h)", sp.Abs(Jvec.det()) * sp.sqrt(-g.det()) / N - sp.sqrt(-hy_lo.det()))
L.finish()

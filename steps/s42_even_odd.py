"""S42 -- Even/odd decomposition of the Lagrangian before and after redefinition (Sec. IV C, lines 860-885).

  Before: sqrt(-g) psibar (i hbar c/2)(gamma_t D_t + gamma^(y)i D_i) psi, with gamma_t = E^(n)_I gamma^I/N and gamma^(y)i = E^i(y)_I gamma^I
    => E<-> = i hbar (E^(n)_0/N D_t + E^i(y)_0 D_i) gamma^0  (even),  O<-> = i hbar (E^(n)_ihat/N D_t + E^i(y)_ihat D_i) gamma^ihat (odd), kappa = sqrt(-g)
       [so that c E/2 + c O/2 = (i hbar c/2)(gamma_t D_t + gamma^(y)i D_i)]
  After:  chibar[(i hbar c/2)(gamma^0 Dfrak_t + N gamma_chi^(y)i Dfrak_i)] chi = N chibar (c E_chi/2 + c O_chi/2) chi with
       E_chi = i hbar (Dfrak_t/N + chiE^i(y)_0 Dfrak_i) gamma^0,  O_chi = i hbar chiE^i(y)_ihat Dfrak_i gamma^ihat  -- no time derivative in the odd part,
       because chiE^(n)_ihat = n_mu chiE^mu_ihat = 0 (Schwinger gauge, S34).
  Flat space (E = delta, N = 1, y = x): E = i hbar gamma^0 D_t, O = i hbar delta^i_ihat gamma^ihat D_i, kappa = 1;
       D_t = tau^mu D_mu is the derivative with respect to x^0bar = ct, printed as D_0bar in the revised manuscript.
Checked as exact matrix identities (derivative symbols commuting placeholders) with the S38 data.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *

L = Ledger("S42", "Even/odd split before and after redefinition")
hbar, Nsym = symbols("hbar N", positive=True)
Dt = symbols("Dt"); Di = symbols("D1 D2 D3")
def even_part(A): return Matrix(sp.BlockMatrix([[A[:2, :2], zeros(2)], [zeros(2), A[2:, 2:]]]))
def odd_part(A): return A - even_part(A)
for seed, En in ((1, hyperboloid_point()), (2, hyperboloid_point(Rational(5, 4), (Rational(2, 7), Rational(3, 7), Rational(6, 7))))):
    V = test_jet(seed)
    E, e, ginv = V.E0, V.e0, V.ginv0
    n_lo = e * En; n_up = ginv * n_lo
    Jco = Matrix.vstack(n_lo.T, (eye(4) + rand_rational_matrix(200 + seed, den=(3, 4, 5)) / 3)[1:, :])
    dy = [Jco[i, :].T for i in (1, 2, 3)]
    # before: gamma_t D_t + gamma^(y)i D_i  with gamma_t = E^(n)_I gamma^I / N (N symbolic bookkeeping), gamma^(y)i = (E^T dy^i)_I gamma^I
    Ey = [E.T * dy[i] for i in range(3)]                       # E^i(y)_I = E^mu_I d_mu y^i
    op = i_unit * hbar * (sum((En[I] * gamma[I] for I in IDX), zeros(4)) / Nsym * Dt + sum((Ey[i][I] * gamma[I] * Di[i] for i in range(3) for I in IDX), zeros(4)))
    Ecl = i_unit * hbar * (En[0] / Nsym * Dt + sum(Ey[i][0] * Di[i] for i in range(3))) * gamma[0]
    Ocl = i_unit * hbar * sum(((En[k] / Nsym * Dt + sum(Ey[i][k] * Di[i] for i in range(3))) * gamma[k] for k in (1, 2, 3)), zeros(4))
    L.check(f"[seed {seed}] before: i hbar(gamma_t D_t + gamma^(y)i D_i) = E + O with printed E, O", (op - Ecl - Ocl).applyfunc(sp.expand))
    L.check(f"[seed {seed}] before: E is even, O is odd (Dirac rep.)", Matrix.vstack(odd_part(Ecl), even_part(Ocl)).applyfunc(sp.expand))
    L.check(f"[seed {seed}] before: O contains the time derivative with coefficient E^(n)_ihat/N != 0", sp.expand(Ocl.diff(Dt)) != zeros(4))
    # after
    Tinv, C = K_matrix(En, +1); T = Tinv.inv()
    chiE = zeros(4)
    for mu in IDX:
        A = (T * V.gam[mu] * Tinv).applyfunc(sp.expand)
        for J in IDX:
            chiE[mu, J] = sp.expand((A * eta[J, J] * gamma[J]).trace() / 4)
    chiEy = [chiE.T * dy[i] for i in range(3)]
    op_after = i_unit * hbar * (gamma[0] * Dt + Nsym * sum((chiEy[i][J] * gamma[J] * Di[i] for i in range(3) for J in IDX), zeros(4)))   # gamma^0 D_t + N gamma_chi^(y)i D_i
    Echi = i_unit * hbar * (Dt / Nsym + sum(chiEy[i][0] * Di[i] for i in range(3))) * gamma[0]
    Ochi = i_unit * hbar * sum(((sum(chiEy[i][k] * Di[i] for i in range(3))) * gamma[k] for k in (1, 2, 3)), zeros(4))
    L.check(f"[seed {seed}] after: i hbar(gamma^0 D_t + N gamma_chi^(y)i D_i) = N (E_chi + O_chi) with printed E_chi, O_chi", (op_after - Nsym * (Echi + Ochi)).applyfunc(sp.expand))
    L.check(f"[seed {seed}] after: E_chi even, O_chi odd", Matrix.vstack(odd_part(Echi), even_part(Ochi)).applyfunc(sp.expand))
    L.check(f"[seed {seed}] after: O_chi has no time derivative", Ochi.diff(Dt))
    L.check(f"[seed {seed}] after: chiE^(n)_ihat = n_mu chiE^mu_ihat = 0 (reason)", (n_lo.T * chiE)[:, 1:])
# flat space
Ef = i_unit * hbar * gamma[0] * Dt; Of = i_unit * hbar * sum((gamma[k] * Di[k - 1] for k in (1, 2, 3)), zeros(4))
L.check("flat: i hbar gamma^mu D_mu = E + O with E = i hbar gamma^0 D_t, O = i hbar gamma^i D_i", (i_unit * hbar * (gamma[0] * Dt + sum((gamma[k] * Di[k - 1] for k in (1, 2, 3)), zeros(4))) - Ef - Of).applyfunc(sp.expand))
L.finish()

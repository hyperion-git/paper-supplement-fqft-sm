"""S45 -- Linearized normal and boosted vierbein around flat spacetime (Sec. IV B).

Setting: g_{mu nu} = eta_{mu nu} + eps h_{mu nu}, symmetric initial vierbein E^mu_I = delta^mu_I - (eps/2) eta^{mu s} h_{s I}, unit normal
n_mu = delta^0_mu (1 + eps h_00/2) + eps delta^i_mu dn_i with an arbitrary spatial perturbation dn_i.
Printed components, first order in eps:
  (a) n^0 = 1 - h_00/2,   n^i = -delta^i_J delta^k_K eta^{JK} (h_{k0} - dn_k);
  (b) chiE^mu_0 = n^mu,   chiE^0_ihat = -delta^j_ihat dn_j,   chiE^j_ihat = E^j_ihat,
where chiE^mu_J gamma^J = T_{gamma0} gamma^mu T_{gamma0}^{-1} and T_{gamma0} is the frame-fixing boost of E^(n)_I = n_mu E^mu_I.
The spin-connection term that follows from this vierbein is the subject of S41, S58 and S59.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *

L = Ledger("S45", "Linearized normal vector and boosted vierbein components")
eps = symbols("eps")
h = Matrix(4, 4, lambda m, n: symbols(f"h{min(m, n)}{max(m, n)}", real=True))
dn = symbols("dn1:4", real=True)
o0 = lambda M: M.applyfunc(lambda z: sp.expand(z).subs(eps, 0))
o1 = lambda M: M.applyfunc(lambda z: sp.expand(sp.diff(sp.expand(z), eps).subs(eps, 0)))
both = lambda M: Matrix.vstack(o0(M), o1(M))      # the two orders are kept in separate rows, so that they cannot cancel
ginv = eta - eps * eta * h * eta
E = eye(4) - eps * Rational(1, 2) * eta * h
n_lo = Matrix([1 + eps * h[0, 0] / 2, *[eps * d for d in dn]])
L.check("invariants: E eta E^T = g^-1 and g^{mu nu} n_mu n_nu = 1 through O(eps)",
        Matrix.vstack(both(E * eta * E.T - ginv), both(Matrix([(n_lo.T * ginv * n_lo)[0, 0] - 1])).row_join(zeros(2, 3))))
n_up = ginv * n_lo
L.check("(a) n^0 = 1 - h_00/2", both(Matrix([n_up[0] - (1 - eps * h[0, 0] / 2)])))
pr_ni = Matrix([-sum(eta[i, k] * (h[k, 0] - dn[k - 1]) for k in (1, 2, 3)) for i in (1, 2, 3)])
L.check("(a) n^i = -eta^{ik}(h_k0 - dn_k)", both(n_up[1:, :] - eps * pr_ni))
L.check("(a) control: with +dn_k instead of -dn_k this FAILS", not is_zero(o1(n_up)[1:, :] - pr_ni.subs({d: -d for d in dn}, simultaneous=True)))
# frame-fixing boost: T^-1 = C^+_I gamma^0 gamma^I, C^+_0 = sqrt((E0+1)/2) = 1 + O(eps^2), C^+_i = -E_i/sqrt(2(E0+1)) = -E_i/2 + O(eps^2)
En = E.T * n_lo
L.check("E^(n)_0 = 1 + O(eps^2)", both(Matrix([En[0] - 1])))
X = sum((o1(En)[i] * gamma[0] * gamma[i] for i in (1, 2, 3)), zeros(4)) / 2
T, Tinv = I4 + eps * X, I4 - eps * X
gam = gamma_world(E)
L.check("invariant: n_mu T gamma^mu T^-1 = gamma^0 (the defining property of T_{gamma0}) through O(eps)",
        both(sum((n_lo[m] * T * gam[m] * Tinv for m in IDX), zeros(4)) - gamma[0]))
rot = [T * gam[m] * Tinv for m in IDX]
chiE = Matrix(4, 4, lambda m, J: sp.expand((rot[m] * eta[J, J] * gamma[J]).trace() / 4))
C0, C1, E1 = o0(chiE), o1(chiE), o1(E)
L.check("zeroth order: chiE^mu_J = delta^mu_J", C0 - eye(4))
L.check("(b) chiE^mu_0 = n^mu", C1[:, 0] - o1(n_up))
L.check("(b) chiE^0_ihat = -dn_ihat", Matrix([C1[0, i] + dn[i - 1] for i in (1, 2, 3)]))
L.check("(b) chiE^j_ihat = E^j_ihat", C1[1:, 1:] - E1[1:, 1:])
L.check("(b) control: the initial vierbein itself has E^0_ihat = -h_0i/2, not -dn_i", is_zero(Matrix([E1[0, i] + h[0, i] / 2 for i in (1, 2, 3)]))
        and not is_zero(Matrix([E1[0, i] + dn[i - 1] for i in (1, 2, 3)])))
L.check("time gauge: n_mu chiE^mu_ihat = 0 through O(eps)", both((n_lo.T * chiE)[:, 1:]))
L.finish()

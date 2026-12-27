"""S10 -- Foliation normal, lapse, induced metric (Sec. II B, lines 469-485).

(a) to (c) are fully symbolic: generic symmetric g^{mu nu} (10 symbols), generic gradient d_mu t (4 symbols), c.  (d) keeps d_mu t and c
symbolic and uses a generic rational vierbein.
  (a) n_mu = N d_mu(ct), N = 1/sqrt(c^2 g^{mu nu} d_mu t d_nu t)  =>  n_mu n^mu = 1
  (b) h_{mu nu} = g_{mu nu} - n_mu n_nu ;  h^mu_nu := g^{mu rho} h_{rho nu} projects: h^mu_nu n^nu = 0, h^mu_rho h^rho_nu = h^mu_nu
  (c) h^{mu nu} = g^{mu nu} - n^mu n^nu  and  h^{sigma rho} d_sigma(ct) = 0   (line 541)
  (d) gamma_t := n_mu gamma^mu / N = gamma^mu d_mu(ct)   (line 546)   and  gamma_t^2 = 1/N^2
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *

L = Ledger("S10", "Normal vector, lapse, induced metric")
c = symbols("c", positive=True)
G = sp.Matrix(4, 4, lambda i, j: symbols(f"G{min(i,j)}{max(i,j)}", real=True))   # g^{mu nu}
dt = Matrix(symbols("t0 t1 t2 t3", real=True))                                   # d_mu t
ginv = G
g = G.inv()                                                                       # g_{mu nu} (symbolic inverse)
N = 1 / sqrt(c**2 * (dt.T * ginv * dt)[0, 0])
n_lo = N * c * dt                                                                 # n_mu
n_up = ginv * n_lo                                                                # n^mu
L.check("n_mu n^mu = 1", sp.simplify((n_lo.T * n_up)[0, 0] - 1))

h_lo = g - n_lo * n_lo.T
h_mixed = ginv * h_lo                                                             # h^mu_nu
L.check("h^mu_nu n^nu = 0", (h_mixed * n_up).applyfunc(sp.simplify))
L.check("h^mu_rho h^rho_nu = h^mu_nu (projector)", (h_mixed * h_mixed - h_mixed).applyfunc(sp.simplify))
h_up = ginv - n_up * n_up.T
L.check("h^{mu nu} = g^{mu rho} g^{nu sigma} h_{rho sigma}", (h_up - ginv * h_lo * ginv).applyfunc(sp.simplify))
L.check("h^{sigma rho} d_sigma(ct) = 0", (h_up * (c * dt)).applyfunc(sp.simplify))

# (d) gamma_t on a generic constant vierbein E (algebraic identity, exact rationals) with the symbolic foliation
V = test_jet(3)
E0 = V.E0
ginv_num = V.ginv0
sub = {G[i, j]: ginv_num[i, j] for i in IDX for j in IDX if i <= j}
gam = V.gam
gamma_t_a = sum((n_lo[m] * gam[m] for m in IDX), zeros(4)) / N
gamma_t_b = sum((c * dt[m] * gam[m] for m in IDX), zeros(4))
L.check("gamma_t = n_mu gamma^mu / N = gamma^mu d_mu(ct)", (gamma_t_a - gamma_t_b).subs(sub).applyfunc(sp.simplify))
L.check("gamma_t^2 = 1/N^2", (gamma_t_b * gamma_t_b - I4 / N**2).subs(sub).applyfunc(sp.simplify))
L.finish()
